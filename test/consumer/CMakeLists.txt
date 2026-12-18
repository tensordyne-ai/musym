# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026 Tensordyne, Inc.

# Test find_package with an installed musym. Set MUSYM_SOURCE_DIR to test add_subdirectory with a source tree.
cmake_minimum_required(VERSION 3.25)
project(musym_consumer LANGUAGES CXX)

set(MUSYM_SOURCE_DIR "" CACHE PATH "Path to a musym source tree to build as a subproject")
if(MUSYM_SOURCE_DIR)
    add_subdirectory(${MUSYM_SOURCE_DIR} musym)
else()
    find_package(musym 0.3 REQUIRED)
endif()

add_executable(musym_consumer main.cpp)
target_link_libraries(musym_consumer PRIVATE musym::musym)

enable_testing()
add_test(NAME musym_consumer COMMAND musym_consumer)
