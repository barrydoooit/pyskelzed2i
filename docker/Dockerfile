FROM stereolabs/zed:5.6-devel-cuda13.0-ubuntu24.04 AS builder

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src/pyzedskel2
COPY CMakeLists.txt pyproject.toml LICENSE NOTICE README.md ./
COPY include ./include
COPY src ./src
COPY tests ./tests
COPY python ./python

RUN cmake -S . -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH=/usr/local/zed \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined" \
        -DZS2_BUILD_EXAMPLES=OFF \
        -DZS2_BUILD_TESTS=ON \
        -DZS2_BUILD_VISUALIZER=OFF \
    && cmake --build build -j"$(nproc)"

# Build minimal fallback stubs for NVDEC/NVENC so live USB ZED capture and
# CUDA/TensorRT depth + skeleton inference work on headless Linux servers
# that do not install libnvidia-decode / libnvidia-encode. Placed AFTER system
# library paths in LD_LIBRARY_PATH so real host libraries always take precedence.
RUN mkdir -p /opt/video-stubs \
    && cat <<'EOF' > /tmp/nvcuvid_stub.c
#define STUB(name) int name(void) { return 801; /* CUDA_ERROR_NOT_SUPPORTED */ }
STUB(cuvidCreateDecoder)
STUB(cuvidCreateVideoParser)
STUB(cuvidCtxLockCreate)
STUB(cuvidCtxLockDestroy)
STUB(cuvidDecodePicture)
STUB(cuvidDestroyDecoder)
STUB(cuvidDestroyVideoParser)
STUB(cuvidGetDecodeStatus)
STUB(cuvidGetDecoderCaps)
STUB(cuvidMapVideoFrame64)
STUB(cuvidParseVideoData)
STUB(cuvidReconfigureDecoder)
STUB(cuvidUnmapVideoFrame64)
EOF
RUN cat <<'EOF' > /tmp/nvenc_stub.c
#define STUB(name) int name(void) { return 2; /* NV_ENC_ERR_UNSUPPORTED_DEVICE */ }
STUB(NvEncodeAPICreateInstance)
STUB(NvEncodeAPIGetMaxSupportedVersion)
EOF
RUN gcc -shared -fPIC -O2 -Wl,-soname,libnvcuvid.so.1 /tmp/nvcuvid_stub.c -o /opt/video-stubs/libnvcuvid.so.1 \
    && gcc -shared -fPIC -O2 -Wl,-soname,libnvidia-encode.so.1 /tmp/nvenc_stub.c -o /opt/video-stubs/libnvidia-encode.so.1

FROM stereolabs/zed:5.6-runtime-cuda13.0-ubuntu24.04 AS runtime

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip curl ca-certificates \
        libglib2.0-0 libusb-1.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/zed-venv
ENV PATH="/opt/zed-venv/bin:${PATH}"

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        "numpy>=1.26" \
        "fastapi>=0.115" \
        "uvicorn[standard]>=0.30" \
        "opencv-python-headless>=4.10" \
        "websockets>=13"

COPY --from=builder /src/pyzedskel2/lib/libzedskel2_sdk.so* /opt/pyzedskel2/lib/
COPY --from=builder /src/pyzedskel2/lib/libzedskel2_cond_fix.so* /opt/pyzedskel2/lib/
COPY --from=builder /src/pyzedskel2/bin/test_abi_layout /opt/pyzedskel2/bin/test_abi_layout
COPY --from=builder /opt/video-stubs/libnvcuvid.so.1 /opt/pyzedskel2/video-stubs/libnvcuvid.so.1
COPY --from=builder /opt/video-stubs/libnvidia-encode.so.1 /opt/pyzedskel2/video-stubs/libnvidia-encode.so.1
COPY --from=builder /src/pyzedskel2/python /opt/pyzedskel2/python
COPY --from=builder /src/pyzedskel2/pyproject.toml /src/pyzedskel2/LICENSE /src/pyzedskel2/NOTICE /src/pyzedskel2/README.md /opt/pyzedskel2/
RUN pip install --no-cache-dir --no-deps /opt/pyzedskel2

ENV ZEDSKEL2_SDK_LIB=/opt/pyzedskel2/lib/libzedskel2_sdk.so
ENV LD_PRELOAD=/opt/pyzedskel2/lib/libzedskel2_cond_fix.so
ENV LD_LIBRARY_PATH="/opt/pyzedskel2/lib:/usr/local/zed/lib:/usr/local/cuda/lib64:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/opt/pyzedskel2/video-stubs"
ENV PYTHONUNBUFFERED=1

WORKDIR /app
COPY docker/app /app/app

CMD ["sh", "-c", "exec uvicorn app.server:app --host ${ZED_BIND_HOST:-0.0.0.0} --port ${ZED_PORT:-8765} --ws-ping-interval 20 --ws-ping-timeout 20 --ws-per-message-deflate false"]
