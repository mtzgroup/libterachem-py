#!/usr/bin/env bash
# Build the libterachem-py wheel against a libterachem-py-rt build directory and
# repair it into a manylinux_2_28 wheel.
#
#   ./build.sh TERACHEM_BUILD [extra Meson setup args...]
#
# Meant to run inside the mtzgroup/libtcpy-rt-build Docker image, with the TeraChem
# source mounted where TERACHEM_BUILD's staged include/ symlinks point. TERACHEM_BUILD
# must expose {include, lib}. The Meson build dir is kept in build/auto/.
set -euo pipefail
cd "$(dirname "$0")"

rt=${1:?usage: build.sh TERACHEM_BUILD [meson setup args...]}
shift $(( $# > 0 ? 1 : 0 ))
jobs=${NINJA_JOBS:-$(nproc)}

rm -rf dist/raw
python -m build --wheel --no-isolation --outdir dist/raw \
  -Cbuild-dir=build/auto \
  -Csetup-args="-Dterachem=$rt" \
  "${@/#/-Csetup-args=}" \
  -Ccompile-args="-j$jobs"

# The boxes come from libterachem-py-rt. Keep them and CUDA libraries out of the wheel.
auditwheel repair --plat manylinux_2_28_x86_64 --only-plat \
  --exclude 'lib*box.so.*' --exclude 'libcu*.so.*' --exclude 'libnvJitLink.so.*' \
  --wheel-dir dist dist/raw/*.whl
ls -lh dist/*.whl
