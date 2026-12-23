#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tensordyne, Inc.

# Builds SymEngine at a fixed commit into DIR with its default options (GMP integers, no thread safety), for the
# SymEngine comparison (README.md). Pass the compiler musym is built with, so both libraries share one code generator.
# usage: setup_symengine.sh DIR [CXX] [CC], then configure with -DSymEngine_DIR=DIR/install/lib/cmake/symengine
set -euo pipefail
Dir=${1:?usage: setup_symengine.sh DIR [CXX] [CC]}
Cxx=${2:-clang++}
Cc=${3:-clang}
# SymEngine main on 2026-11-13, after v0.15.0.
Commit=b0921c47d9a8f5683c95fc34fdf0047d1505dc78
mkdir -p "$Dir"
if [ ! -d "$Dir/src/.git" ]; then
    git clone -q https://github.com/symengine/symengine.git "$Dir/src"
fi
git -C "$Dir/src" fetch -q origin "$Commit"
git -C "$Dir/src" checkout -q "$Commit"
# BUILD_BENCHMARKS builds SymEngine's own benchmark programs, which `crosscheck` runs unmodified.
cmake -S "$Dir/src" -B "$Dir/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$Cxx" \
    -DCMAKE_C_COMPILER="$Cc" -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=ON -DINTEGER_CLASS=gmp \
    -DCMAKE_INSTALL_PREFIX="$Dir/install" >"$Dir/configure.log"
cmake --build "$Dir/build" -j "$(nproc)" >"$Dir/build.log"
cmake --install "$Dir/build" >"$Dir/install.log"
echo "-DSymEngine_DIR=$Dir/install/lib/cmake/symengine"
echo "upstream benchmarks: $Dir/build/benchmarks"
