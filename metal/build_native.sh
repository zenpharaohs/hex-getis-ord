#!/bin/bash
set -eu
src="$(cd "$(dirname "$0")" && pwd)"
radius="${HEXCORE_ROOT:-$src/../third_party/hexcore}/native/radius"
output="${1:-$PWD/libgistar.dylib}"
if [[ ! -f "$radius/hexcore_radius.h" ]]; then
    echo 'Initialize the pinned dependency with git submodule update --init, or set HEXCORE_ROOT.' >&2
    exit 1
fi
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT
"$radius/build_metal.sh" "$build/libhexcore_radius.a"
clang++ -std=c++17 -O3 -ffp-contract=off -dynamiclib -install_name @rpath/libgistar.dylib \
    -I"$radius" -I"$src/../include" "$src/adapter.cpp" "$build/libhexcore_radius.a" \
    -framework Metal -framework Foundation -o "$output"
