# syntax=docker/dockerfile:1
# Reproducible CPU-only build + test + demo image for TensorTrace.
#
#   docker build -t tensortrace .
#   docker run --rm -it tensortrace          # live demo (producer + TUI), needs a TTY
#
# Stage 1 builds with the release preset and runs the C++ test suite; the image fails to
# build if any test fails. Stage 2 carries only the binaries, the hook library and the
# demo script.

FROM ubuntu:24.04 AS build
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN cmake --preset release \
 && cmake --build --preset release -j"$(nproc)" \
 && ctest --preset release

FROM ubuntu:24.04 AS runtime
RUN useradd --create-home --uid 10001 tt
COPY --from=build /src/build/release/bin/ /opt/tensortrace/build/release/bin/
COPY --from=build /src/build/release/lib/ /opt/tensortrace/build/release/lib/
COPY --from=build --chmod=0755 /src/scripts/run_demo.sh /opt/tensortrace/scripts/run_demo.sh
ENV LD_LIBRARY_PATH=/opt/tensortrace/build/release/lib \
    PATH=/opt/tensortrace/build/release/bin:$PATH
USER tt
WORKDIR /home/tt
CMD ["/opt/tensortrace/scripts/run_demo.sh"]
