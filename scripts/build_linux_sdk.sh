#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build"
ZED_ROOT="${ZED_SDK_ROOT_DIR:-/usr/local/zed}"
STAGE_RUNTIME=0
BUILD_VIZ=OFF

while [[ $# -gt 0 ]]; do
    case "$1" in
        --zed-root)
            ZED_ROOT="$2"
            shift 2
            ;;
        --stage-runtime)
            STAGE_RUNTIME=1
            shift
            ;;
        --with-visualizer)
            BUILD_VIZ=ON
            shift
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ ! -d "${ZED_ROOT}" ]]; then
    echo "Stereolabs ZED SDK not found at ${ZED_ROOT}. Install ZED SDK or pass --zed-root <path>." >&2
    exit 1
fi

cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="${ZED_ROOT}" \
    -DZS2_BUILD_EXAMPLES=ON \
    -DZS2_BUILD_TESTS=ON \
    -DZS2_BUILD_VISUALIZER="${BUILD_VIZ}"

cmake --build "${BUILD_DIR}" -j"$(nproc)"

SO_PATH="${REPO_ROOT}/lib/libzedskel2_sdk.so"
echo "Built: ${SO_PATH}"

if [[ "${STAGE_RUNTIME}" -eq 1 ]]; then
    STAGE_LIB="${HOME}/.local/share/zedskel2-runtime/lib"
    mkdir -p "${STAGE_LIB}"
    cp -a "${REPO_ROOT}/lib/libzedskel2_sdk.so"* "${STAGE_LIB}/"
    if [[ -e "${REPO_ROOT}/lib/libzedskel2_cond_fix.so" ]]; then
        cp -a "${REPO_ROOT}/lib/libzedskel2_cond_fix.so"* "${STAGE_LIB}/"
    fi
    echo "Staged runtime libraries to: ${STAGE_LIB}"
fi
