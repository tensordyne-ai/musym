# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026 Tensordyne, Inc.

# The parent project builds only musym-suite. This standalone comparison also builds symengine-suite when CMake finds
# SymEngine. See setup_symengine.sh and the benchmark README.
cmake_minimum_required(VERSION 3.25)
project(musym_symengine_bench CXX)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(MUSYM_BUILD_TESTS OFF)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. musym)

add_executable(musym_suite MusymSuite.cpp)
set_target_properties(musym_suite PROPERTIES OUTPUT_NAME musym-suite)
target_link_libraries(musym_suite PRIVATE musym::musym)

find_package(SymEngine CONFIG)
if(SymEngine_FOUND)
    add_executable(symengine_suite SymEngineSuite.cpp)
    set_target_properties(symengine_suite PROPERTIES OUTPUT_NAME symengine-suite)
    target_include_directories(symengine_suite SYSTEM PRIVATE ${SYMENGINE_INCLUDE_DIRS})
    target_link_libraries(symengine_suite PRIVATE ${SYMENGINE_LIBRARIES})
else()
    message(STATUS "SymEngine not found: symengine-suite is not built (setup_symengine.sh)")
endif()
