# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026 Tensordyne, Inc.

# Build an extension that exchanges values with musym as described in python/README.md. Set -DPython_EXECUTABLE=<python>
# to the interpreter in an environment with musym and nanobind installed.
cmake_minimum_required(VERSION 3.26)
project(musym_test_extension LANGUAGES CXX)

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module Development.SABIModule)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir OUTPUT_VARIABLE nanobind_ROOT
                OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)
# musym's headers include fmt, and the package's libmusym does not export it.
find_package(fmt REQUIRED)

# Link the installed package's library. The wheel omits headers, so use the matching musym source tree.
set(MUSYM_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.." CACHE PATH "The musym source directory")
execute_process(
    COMMAND "${Python_EXECUTABLE}" -P -c
            "import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec('musym').origin).parent)"
    OUTPUT_VARIABLE musym_package_dir OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
file(GLOB musym_library "${musym_package_dir}/libmusym.so.*" "${musym_package_dir}/libmusym.*.dylib")
list(LENGTH musym_library musym_library_count)
if(NOT musym_library_count EQUAL 1)
    message(FATAL_ERROR "Expected one libmusym in ${musym_package_dir}, found: ${musym_library}")
endif()
add_library(musym::musym SHARED IMPORTED)
set_target_properties(musym::musym PROPERTIES IMPORTED_LOCATION "${musym_library}")
target_include_directories(musym::musym INTERFACE "${MUSYM_SOURCE_DIR}/lib/include" "${MUSYM_SOURCE_DIR}/core/include")
target_compile_features(musym::musym INTERFACE cxx_std_23)
target_link_libraries(musym::musym INTERFACE fmt::fmt)

# Match the NB_DOMAIN and STABLE_ABI of musym._musym so both modules share a nanobind type registry.
nanobind_add_module(musym_test_extension STABLE_ABI NB_STATIC NB_DOMAIN musym extension.cpp)
target_link_libraries(musym_test_extension PRIVATE musym::musym)
# Load the package's libmusym at run time instead of a copy.
set_target_properties(musym_test_extension PROPERTIES BUILD_RPATH "${musym_package_dir}")
