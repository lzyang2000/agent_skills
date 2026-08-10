#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
build_dir="${TMPDIR:-/tmp}/make-strobe-figures"
binary="$build_dir/apple_foreground_mask"
source_file="$script_dir/apple_foreground_mask.m"

mkdir -p "$build_dir"
if [ ! -x "$binary" ] || [ "$source_file" -nt "$binary" ]; then
  clang -fobjc-arc -fmodules -fmodules-cache-path="$build_dir/module-cache" \
    -framework Foundation \
    -framework Vision \
    -framework CoreImage \
    -framework CoreGraphics \
    "$source_file" -o "$binary"
fi

exec "$binary" "$@"
