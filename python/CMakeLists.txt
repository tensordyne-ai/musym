# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026 Tensordyne, Inc.

# pyproject.toml builds musym._musym and libmusym from this directory. FindPython requires CMake 3.26 or later for
# Development.SABIModule.
cmake_minimum_required(VERSION 3.26)
project(musym_python LANGUAGES CXX)

# Build musym as a subproject so its tests and install rules default to off. This keeps headers out of the wheel.
add_subdirectory(.. musym)

# scikit-build-core selects the Stable ABI component for wheel.py-api via SKBUILD_SABI_COMPONENT.
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})
# Ask Python for nanobind's CMake directory because setting CMAKE_PREFIX_PATH to find fmt or ISL can replace the
# nanobind entry from scikit-build-core.
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir OUTPUT_VARIABLE nanobind_ROOT
                OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)

# Modules that exchange musym values need the same NB_DOMAIN to share a nanobind type registry and the same libmusym to
# share the expression context and reasoning caches.
nanobind_add_module(
    _musym
    STABLE_ABI
    NB_STATIC
    NB_DOMAIN
    musym
    src/Module.cpp
    src/ReasoningBindings.cpp
    src/SymIntBindings.cpp
    src/SymPredicateBindings.cpp)
target_link_libraries(_musym PRIVATE musym::musym)

# Export from libmusym only the symbols that libmusym.map selects, and hide the symbols of the archives linked into the
# extension module, so that code linked into either statically does not interpose on other copies in the process. The
# extension module still exports weak symbols: inline functions, template instantiations and type information. ELF
# linkers only.
if(NOT APPLE)
    set(musym_version_script ${CMAKE_CURRENT_SOURCE_DIR}/libmusym.map)
    target_link_options(musym PRIVATE "LINKER:--version-script=${musym_version_script}")
    set_property(TARGET musym APPEND PROPERTY LINK_DEPENDS ${musym_version_script})
    target_link_options(_musym PRIVATE "LINKER:--exclude-libs,ALL")
endif()

# Wheels cannot store symbolic links. Match VERSION to SOVERSION so the library filename matches its SONAME, then skip
# the unversioned link with NAMELINK_SKIP.
get_target_property(musym_soversion musym SOVERSION)
set_target_properties(musym PROPERTIES VERSION ${musym_soversion})
# Keep shared fmt and ISL libraries found via CMAKE_PREFIX_PATH on the runtime search path.
set_target_properties(_musym musym PROPERTIES INSTALL_RPATH_USE_LINK_PATH ON)
if(APPLE)
    set_target_properties(_musym PROPERTIES INSTALL_RPATH "@loader_path")
else()
    set_target_properties(_musym PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()
install(TARGETS _musym musym LIBRARY DESTINATION musym NAMELINK_SKIP)
