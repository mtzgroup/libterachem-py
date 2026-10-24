#!/usr/bin/env bash
# Build the libterachem-py wheel against a libterachem-py-rt build directory and
# repair it into a wheel of the oldest manylinux policy it satisfies.
#
#   ./build.sh TERACHEM_BUILD [extra Meson setup args...]
#
# Meant to run inside the mtzgroup/libtcpy-rt-build Docker image (or any env with
# python-build, auditwheel, patchelf, the oldest supported python, and system compilers)
# with the TeraChem source mounted where TERACHEM_BUILD's staged include/ symlinks point.
# TERACHEM_BUILD must expose {include, lib}. The Meson build dir is kept in build/auto/.
set -euo pipefail
cd "$(dirname "$0")"

rt=${1:?usage: build.sh TERACHEM_BUILD [meson setup args...]}
shift $(( $# > 0 ? 1 : 0 ))
jobs=${NINJA_JOBS:-$(nproc)}

rm -rf dist/raw
python -m build --wheel --outdir dist/raw \
  -Cbuild-dir=build/auto \
  -Csetup-args="-Dterachem=$rt" \
  "${@/#/-Csetup-args=}" \
  -Ccompile-args="-j$jobs"

# The boxes come from libterachem-py-rt. Keep them and CUDA libraries out of the wheel.
auditwheel repair --only-plat \
  --exclude 'lib*box.so.*' --exclude 'libcu*.so.*' --exclude 'libnvJitLink.so.*' \
  --wheel-dir dist dist/raw/*.whl
ls -lh dist/*.whl
