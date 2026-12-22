#!/usr/bin/env bash
# CLI smoke test (CI, Gate 4): a headless demo recorded by `tensortrace record`, the recording
# diffed against itself (every gate at zero error), exported to Perfetto / JSONL / CSV (rows
# checked against the recording) and replayed in an 80x24 pseudo-terminal.
#
#   scripts/ci_smoke.sh [BUILD_DIR]     default: build/release; needs script(1) from util-linux
#
# Work files go to a fresh mktemp directory under $TMPDIR (removed at exit); the session is
# /tt_smoke_<pid>. Set PYTHON to choose the interpreter used for the JSON checks (python3).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${1:-$ROOT/build/release}"
BIN="$(cd "$BUILD/bin" 2>/dev/null && pwd)" || { echo "ci_smoke: $BUILD/bin not found" >&2; exit 1; }
PYTHON="${PYTHON:-python3}"
for exe in tensortrace tensortrace_demo; do
  [[ -x "$BIN/$exe" ]] || { echo "ci_smoke: $BIN/$exe not found: build the preset first" >&2; exit 1; }
done
command -v script >/dev/null || { echo "ci_smoke: script(1) (util-linux) is required" >&2; exit 1; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/tensortrace-smoke.XXXXXX")"
NAME="/tt_smoke_$$"
REC=""
cleanup() {
  if [[ -n "$REC" ]]; then kill "$REC" 2>/dev/null || true; fi
  rm -rf "$WORK"
}
trap cleanup EXIT
cd "$WORK"
step() { printf 'ci_smoke: %s\n' "$*"; }

# 1. record waits for the session; the demo then publishes two seeded requests in real time
"$BIN/tensortrace" record --session "$NAME" -o run.ttrc --json > record.json 2> record.log &
REC=$!
sleep 0.3
"$BIN/tensortrace" demo --headless --name "$NAME" --requests 2 --decode-tokens 16 --seed 42 \
  --capacity 8192 > demo.log 2>&1
wait "$REC"
REC=""
published="$(grep -o '[0-9]* packets published (0 errors)' demo.log | cut -d' ' -f1)"
step "demo: $(tail -n 1 demo.log)"
step "record: $(cat record.json)"
"$PYTHON" - "$published" <<'EOF'
import json, sys
r = json.load(open("record.json"))
want = int(sys.argv[1])
assert r["ok"] and r["stopped"] == "closed", r
assert r["packets"] == want and r["dropped"] == 0 and r["corrupt"] == 0, (r, want)
EOF

# 2. the session is gone once its producer closed it
"$BIN/tensortrace" list --json > list.json
"$PYTHON" - "$NAME" <<'EOF'
import json, sys
assert all(s["name"] != sys.argv[1] for s in json.load(open("list.json")))
EOF
step "list: $NAME closed and removed"

# 3. a run against itself: zero error on every gate
"$BIN/tensortrace" diff run.ttrc run.ttrc --max-l2 0 --min-cosine 1 > diff.txt
step "diff self: exit 0 ($(grep -c . diff.txt) report lines)"

# 4. exports, checked against the recording
"$BIN/tensortrace" export run.ttrc --format perfetto -o run.perfetto.json -q
"$BIN/tensortrace" export run.ttrc --format jsonl -o run.jsonl -q
"$BIN/tensortrace" export run.ttrc --format csv -o run.csv -q
"$PYTHON" - "$published" <<'EOF'
import csv, json, sys
want = int(sys.argv[1])
trace = json.load(open("run.perfetto.json"))
events = trace["traceEvents"]
assert any(e.get("ph") == "X" for e in events) and trace.get("metadata"), "no slices / metadata"
lines = open("run.jsonl", encoding="utf-8").read().splitlines()
assert json.loads(lines[0])["type"] == "header" and len(lines) == want + 1, len(lines)
rows = list(csv.reader(open("run.csv", encoding="utf-8", newline="")))
assert len(rows) == want + 1, len(rows)
print(f"ci_smoke: export: Perfetto {len(events)} events, JSONL {len(lines) - 1} packets, "
      f"CSV {len(rows) - 1} rows")
EOF

# 5. replay in an 80x24 pty: every panel drawn, SIGINT after 6 s exits 128 + 2
rc=0
TERM=xterm-256color script -qfec "stty cols 80 rows 24; timeout --preserve-status -s INT 6 \
'$BIN/tensortrace' replay run.ttrc --speed 0" /dev/null > replay.typescript 2>&1 || rc=$?
[[ $rc -eq 130 ]] || { echo "ci_smoke: replay exited $rc, expected 130" >&2; exit 1; }
for title in TOPOLOGY STREAM ATTENTION METRICS ANOMALIES FLAME; do
  grep -aq "$title" replay.typescript || { echo "ci_smoke: replay did not draw $title" >&2; exit 1; }
done
grep -aq "replay of run.ttrc: $published of $published packets (complete)" replay.typescript || {
  echo "ci_smoke: no complete replay summary" >&2
  exit 1
}
step "replay: 6/6 panels at 80x24, $published of $published packets, exit 130 after SIGINT"
[[ ! -e "/dev/shm$NAME" ]] || { echo "ci_smoke: /dev/shm$NAME left behind" >&2; exit 1; }
step "OK"
