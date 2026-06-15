"""
torch_hook.py — PyTorch / HuggingFace instrumentation shim for TensorTrace

Usage (standalone):
    python torch_hook.py --model meta-llama/Llama-3-8B-Instruct --prompt "Hello"

Usage (embedded in your own script):
    from scripts.torch_hook import install_hooks, remove_hooks
    handles = install_hooks(model)
    model.generate(...)
    remove_hooks(handles)
"""

import argparse
import math
import mmap
import os
import struct
import threading
import time
from typing import Optional

import torch
import torch.nn as nn

SHM_NAME      = "/tensortrace"
RING_CAPACITY  = 512
MAX_LAYER_NAME = 64
MAX_ATTN_DIM   = 32
MAX_SHAPE_DIMS = 8

_KIND = {"embed":1,"embedding":1,"self_attn":2,"attn":2,"attention":2,
         "mlp":3,"norm":4,"layernorm":4,"linear":5,"act":6,"silu":6,"gelu":6}

_DTYPE = {torch.float32:0, torch.float16:1, torch.bfloat16:2, torch.int8:3, torch.int32:4}

ANOM_NONE=0; ANOM_MAX=1; ANOM_MIN=2; ANOM_NAN=3; ANOM_INF=4; ANOM_OOM=5

_PKT = struct.Struct(
    "=QQQ" + f"{MAX_LAYER_NAME}s" + "BBBB" + "B7x" +
    f"{MAX_SHAPE_DIMS}q" + "B3x" + "ffff" + "BBBx" +
    f"{MAX_ATTN_DIM*MAX_ATTN_DIM}f"
)
_PKT_SIZE  = _PKT.size
_HDR_SIZE  = 64
_RING_SIZE = _HDR_SIZE + _PKT_SIZE * RING_CAPACITY

_shm_buf: Optional[mmap.mmap] = None
_shm_fd:  Optional[int]       = None
_pkt_id   = 0
_pkt_lock = threading.Lock()
_t_lock   = threading.Lock()
_t_starts: dict = {}

def _shm_open():
    global _shm_fd, _shm_buf
    try:
        path = f"/dev/shm{SHM_NAME}"
        fd   = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        os.ftruncate(fd, _RING_SIZE)
        buf  = mmap.mmap(fd, _RING_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        struct.pack_into("=QQ", buf, 0, 0, 0)
        _shm_fd  = fd
        _shm_buf = buf
        print(f"[TensorTrace] shm ready  size={_RING_SIZE//1024:.1f} KB")
    except Exception as exc:
        print(f"[TensorTrace] shm open failed: {exc}")

def _write_pkt(pkt_id, ts_ns, lat_ns, name, kind, device, didx, anomaly,
               ndim, shape, dtype, mean, mx, mn, sparsity,
               attn_data, attn_rows, attn_cols):
    if _shm_buf is None:
        return
    whead  = struct.unpack_from("=Q", _shm_buf, 0)[0]
    slot   = whead % RING_CAPACITY
    offset = _HDR_SIZE + slot * _PKT_SIZE
    name_b = name.encode()[:MAX_LAYER_NAME-1].ljust(MAX_LAYER_NAME, b'\x00')
    shp    = (shape + [0]*MAX_SHAPE_DIMS)[:MAX_SHAPE_DIMS]
    has_a  = 1 if attn_data else 0
    ar     = min(attn_rows, MAX_ATTN_DIM)
    ac     = min(attn_cols, MAX_ATTN_DIM)
    flat   = [0.0] * (MAX_ATTN_DIM * MAX_ATTN_DIM)
    if attn_data:
        for r in range(ar):
            for c in range(ac):
                flat[r*MAX_ATTN_DIM+c] = float(attn_data[r*attn_cols+c])
    _shm_buf.seek(offset)
    _shm_buf.write(_PKT.pack(
        pkt_id, ts_ns, lat_ns, name_b, kind, device, didx, anomaly,
        ndim, *shp, dtype, mean, mx, mn, sparsity, has_a, ar, ac, *flat
    ))
    struct.pack_into("=Q", _shm_buf, 0, whead+1)

def _kind(name):
    low = name.lower()
    for k,v in _KIND.items():
        if k in low: return v
    return 0

def _stats(t: torch.Tensor):
    try:
        fp = t.detach().float().cpu().flatten()
        n  = fp.numel()
        if n == 0: return 0.,0.,0.,0.
        if n > 65536:
            fp = fp[torch.randperm(n, device="cpu")[:65536]]
        return float(fp.mean()), float(fp.max()), float(fp.min()), float((fp.abs()<1e-3).float().mean())
    except Exception:
        return 0.,0.,0.,0.

def _attn(t: torch.Tensor):
    try:
        fp = t.detach().float().cpu()
        if fp.dim() == 4: fp = fp[0,0]
        elif fp.dim() == 3: fp = fp[0]
        if fp.dim() < 2: return None,0,0
        r,c = min(fp.shape[-2],MAX_ATTN_DIM), min(fp.shape[-1],MAX_ATTN_DIM)
        return fp[:r,:c].flatten().tolist(), r, c
    except Exception:
        return None,0,0

def _hooks(name):
    def pre(module, inputs):
        with _t_lock: _t_starts[name] = time.monotonic_ns()

    def post(module, inputs, output):
        global _pkt_id
        end = time.monotonic_ns()
        with _t_lock: start = _t_starts.pop(name, end)

        t = output
        if isinstance(output, (tuple, list)):
            for x in output:
                if isinstance(x, torch.Tensor): t=x; break
        if not isinstance(t, torch.Tensor): return

        mean,mx,mn,sp = _stats(t)
        anom = (ANOM_NAN if (math.isnan(mean) or math.isnan(mx)) else
                ANOM_INF if (math.isinf(mx) or math.isinf(mn)) else
                ANOM_MAX if mx > 6.0 else
                ANOM_MIN if mn < -6.0 else ANOM_NONE)

        ad,ar,ac = None,0,0
        nl = name.lower()
        if ("attn" in nl or "attention" in nl) and t.dim()>=2 and t.shape[-1]==t.shape[-2] and t.shape[-1]<=MAX_ATTN_DIM:
            ad,ar,ac = _attn(t)

        with _pkt_lock:
            pid = _pkt_id; _pkt_id+=1

        ndim  = min(t.dim(), MAX_SHAPE_DIMS)
        shape = list(t.shape[:ndim])
        dev   = 1 if t.device.type=="cuda" else 0
        didx  = t.device.index or 0
        dtype = _DTYPE.get(t.dtype, 99)

        _write_pkt(pid, time.monotonic_ns(), end-start,
                   name, _kind(name), dev, didx, anom,
                   ndim, shape, dtype, mean, mx, mn, sp,
                   ad, ar, ac)

    return pre, post

def install_hooks(model: nn.Module, prefix="") -> list:
    _shm_open()
    handles = []
    for mname, module in model.named_modules():
        if not mname: continue
        full = (prefix+"."+mname).lstrip(".")
        pre, post = _hooks(full)
        handles.append(module.register_forward_pre_hook(pre))
        handles.append(module.register_forward_hook(post))
    print(f"[TensorTrace] {len(handles)//2} hooks installed on {type(model).__name__}")
    return handles

def remove_hooks(handles: list):
    for h in handles: h.remove()
    print(f"[TensorTrace] {len(handles)} hooks removed")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",          required=True)
    ap.add_argument("--prompt",         default="Explain transformers in one sentence.")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--device",         default="auto")
    args = ap.parse_args()

    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError:
        raise SystemExit("pip install transformers")

    print(f"[TensorTrace] loading {args.model}...")
    tok   = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map=args.device)
    model.eval()

    handles = install_hooks(model)
    inputs  = tok(args.prompt, return_tensors="pt").to(model.device)
    print("[TensorTrace] running — open tensortrace in another terminal")

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens)

    print("\n[TensorTrace] output:\n" + tok.decode(out[0], skip_special_tokens=True))
    remove_hooks(handles)
    if _shm_buf: _shm_buf.close()
    if _shm_fd is not None: os.close(_shm_fd)

if __name__ == "__main__":
    main()
