#!/usr/bin/env bash
# Run in a fresh InfiniLM checkout with initialized submodules.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
modules="$root/third_party/InfiniCore/submodules"
: "${MACA_PATH:=/opt/maca}"
: "${JOBS:=8}"
work=$(mktemp -d "${TMPDIR:-/tmp}/gemma4-metax.XXXXXXXX")
echo "Build tree: $work"
export MACA_PATH
export INFINI_ROOT=${INFINI_ROOT:-"$work/sdk"}
mkdir -p "$INFINI_ROOT"
INFINI_ROOT=$(cd "$INFINI_ROOT" && pwd)
export MACA_CLANG_PATH="${MACA_CLANG_PATH:-$MACA_PATH/mxgpu_llvm/bin}"
export PATH="$MACA_CLANG_PATH:$MACA_PATH/bin:$MACA_PATH/tools/cu-bridge/bin:$PATH"
export CPLUS_INCLUDE_PATH="$INFINI_ROOT/include:$MACA_PATH/include:${CPLUS_INCLUDE_PATH:-}"
export LIBRARY_PATH="$INFINI_ROOT/lib:$MACA_PATH/lib:${LIBRARY_PATH:-}"
export PYTHON_INCLUDE_DIR="$(python -c 'import sysconfig;print(sysconfig.get_path("include"))')"
export PYBIND11_INCLUDE="$(python -c 'import pybind11;print(pybind11.get_include())')"
export INFINILM_GEMMA4=1 INFINILM_CXX11_ABI=1
export PYTHONPATH="$root/python:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$root/python/infinilm/_lib:$INFINI_ROOT/lib:$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib:${LD_LIBRARY_PATH:-}"
# Keep submodules untouched. InfiniOps and InfiniRT generate sources in-tree.
for name in InfiniRT InfiniCCL InfiniOps; do
    if [[ ! -e "$modules/$name/.git" ]]; then
        echo "Initialize InfiniCore submodule $name first" >&2
        exit 1
    fi
    mkdir "$work/$name"
    git -C "$modules/$name" -c core.autocrlf=false archive HEAD | tar xf - -C "$work/$name"
done
for patch in media-providers optional-cxx; do
    (cd "$work/InfiniOps" && git apply "$here/patches/infiniops-$patch.patch")
done
common=(-DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" -DCMAKE_INSTALL_LIBDIR=lib
        -DCMAKE_BUILD_TYPE=Release -DWITH_METAX=ON -DAUTO_DETECT_DEVICES=OFF
        "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=1 -I$MACA_PATH/tools/cu-bridge/include")
build() {
    local name=$1
    shift
    cmake -S "$work/$name" -B "$work/build/$name" "${common[@]}" "$@"
    cmake --build "$work/build/$name" --parallel "$JOBS"
    cmake --install "$work/build/$name"
}
build InfiniRT -DWITH_CPU=ON
build InfiniCCL -DWITH_MCCL=ON -DBUILD_EXAMPLES=OFF
build InfiniOps -DWITH_CPU=ON -DWITH_TORCH=OFF -DWITH_LINKED=OFF \
    -DPython_EXECUTABLE="$(command -v python)" -DOpenMP_CXX_LIB_NAMES=omp \
    "-DOpenMP_omp_LIBRARY=$MACA_PATH/mxgpu_llvm/lib/libomp.so" \
    "-DINFINI_RT_ROOT=$INFINI_ROOT" "-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=$root/third_party/json" \
    "-DINFINIOPS_EXTRA_CXX_OPS=$(cat "$here/optional_ops.txt")"
cd "$root"
xmake f -y -m release --cxx11-abi=1
xmake build -j "$JOBS" _infinilm
xmake install infinilm_runtime
xmake install _infinilm
xmake build -j "$JOBS" test_gemma4_ascend_ops
python -c 'from infinilm import _core'
printf 'SDK installed at %s\n' "$INFINI_ROOT"
