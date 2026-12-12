#!/bin/bash
# Build libgistar from this checkout (Metal, pinned Hexcore radius API) and run
# the build-once radius scaling sweep. Extra arguments go to scale_sweep.py,
# e.g. --host-check, --sample-fp64 256, --sizes 100000 1000000, --trials 1.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"
python="${PYTHON:-python3}"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT
bash "$root/metal/build_native.sh" "$build/libgistar.dylib"
cd "$here"
"$python" scale_sweep.py --library "$build/libgistar.dylib" --output "${OUTPUT:-$here/results}" "$@"
