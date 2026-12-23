#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

# Downloads Halide 22.1.0's C++ library from its halide-bin wheel into DIR, for musym-bench's halide answerer.
# usage: setup_halide.sh DIR, then configure with -DMUSYM_HALIDE_DIR=DIR/halide (ADAPTERS.md)
set -euo pipefail
Dir=${1:?usage: setup_halide.sh DIR}
mkdir -p "$Dir/wheel"
# Only the wheel's C++ library is used, so the wheel's Python version does not matter.
python3 -m pip download -q halide-bin==22.1.0 --no-deps --only-binary=:all: --python-version 3.13 \
    --platform manylinux_2_28_x86_64 -d "$Dir/wheel"
unzip -q -o "$Dir"/wheel/halide_bin-22.1.0-*.whl 'halide/include/*' 'halide/lib64/libHalide.so*' -d "$Dir"
echo "-DMUSYM_HALIDE_DIR=$Dir/halide"
