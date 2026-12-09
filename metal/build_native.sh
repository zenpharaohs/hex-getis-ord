#!/bin/bash
set -eu
src="$(cd "$(dirname "$0")" && pwd)"
output="${1:-$PWD/libgistar.dylib}"
build="$(mktemp -d)"
trap 'rm -rf "$build"' EXIT
{
  echo 'static constexpr char shader_source[]=R"GISTAR('
  awk '/^#include "traverse.h"/ {while ((getline line < header)>0) print line; next} {print}' header="$src/traverse.h" "$src/radius.metal"
  echo ')GISTAR";'
} > "$build/shader_source.h"
clang++ -std=c++17 -O3 -ffp-contract=off -fobjc-arc -dynamiclib -install_name @rpath/libgistar.dylib -framework Metal -framework Foundation -I"$build" "$src/native.mm" "$src/bulk.mm" -o "$output"
