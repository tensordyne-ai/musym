# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026 Tensordyne, Inc.

cmake_minimum_required(VERSION 3.25)

project(
    musym
    VERSION 0.2.0
    DESCRIPTION "Symbolic integer expressions with reasoning under explicit facts"
    LANGUAGES CXX)

option(MUSYM_BUILD_TESTS "Build musym's tests" ${PROJECT_IS_TOP_LEVEL})
option(MUSYM_INSTALL "Generate install rules for the musym CMake package" ${PROJECT_IS_TOP_LEVEL})

# Report unsupported toolchains at configure time. Clang 18 supports explicit object parameters, but libstdc++ does not
# expose std::expected to it.
include(CheckCXXSourceCompiles)
block()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(_cxx23_test "#include <expected>\nint main() { std::expected<int, int> const E { 0 }; ")
string(APPEND _cxx23_test
       "return *E + [](this auto const& Self, int N) -> int { return N == 0 ? 0 : Self(N - 1); }(1); }")
check_cxx_source_compiles("${_cxx23_test}" MUSYM_HAVE_CXX23_FEATURES)
endblock()
if(NOT MUSYM_HAVE_CXX23_FEATURES)
    message(FATAL_ERROR "musym requires C++23 explicit object parameters and std::expected. Use GCC 14+, Clang 19+ "
                        "or Apple Clang 17+. Found ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}.")
endif()
# With libc++, Clang 18 passes the check but crashes compiling a recursive lambda with an explicit object parameter in
# core/Expr.cpp.
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 19)
    message(FATAL_ERROR "musym requires Clang 19 or later. Clang 18 crashes while compiling core/Expr.cpp. "
                        "Found Clang ${CMAKE_CXX_COMPILER_VERSION}.")
endif()

# Reuse fmt::fmt when the parent project supplies it.
if(NOT TARGET fmt::fmt)
    find_package(fmt REQUIRED)
endif()
# Use the isl::isl target from a CMake package such as Conan's, or find ISL through pkg-config.
find_package(isl CONFIG QUIET)
if(NOT TARGET isl::isl)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(isl REQUIRED IMPORTED_TARGET isl)
    # ISL built with IMath lists <srcdir>/imath_wrap in isl.pc. Remove this build-tree include path because CMake checks
    # that the imported target's include directories exist. ISL's installed headers do not use it.
    get_target_property(isl_include_dirs PkgConfig::isl INTERFACE_INCLUDE_DIRECTORIES)
    if(isl_include_dirs)
        list(FILTER isl_include_dirs EXCLUDE REGEX "(^|/)imath_wrap$")
        set_target_properties(PkgConfig::isl PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${isl_include_dirs}")
    endif()
    add_library(isl::isl ALIAS PkgConfig::isl)
endif()

# Define musym_core before musym, which embeds the archive.
add_subdirectory(core)
add_subdirectory(lib)
# Put the major and minor version in the library name because a minor version may break the ABI before 1.0.
set_property(TARGET musym PROPERTY VERSION ${PROJECT_VERSION})
set_property(TARGET musym PROPERTY SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR})

if(MUSYM_BUILD_TESTS)
    find_package(Catch2 3 REQUIRED)
    include(Catch)
    enable_testing()
    add_subdirectory(test/core)
    add_subdirectory(test/lib)
endif()

if(MUSYM_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    install(TARGETS musym EXPORT musym-targets FILE_SET HEADERS FILE_SET core_headers)
    # Apache-2.0 requires the license text in every redistribution. CMAKE_INSTALL_DOCDIR names the first project that
    # includes GNUInstallDirs, which is not musym when musym is embedded.
    install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/musym)

    set(_package_install_dir ${CMAKE_INSTALL_LIBDIR}/cmake/musym)
    install(EXPORT musym-targets NAMESPACE musym:: DESTINATION ${_package_install_dir})
    configure_package_config_file(cmake/musym-config.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/musym-config.cmake
                                  INSTALL_DESTINATION ${_package_install_dir})
    # Require a matching minor version because the API may change before 1.0.
    write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/musym-config-version.cmake
                                     COMPATIBILITY SameMinorVersion)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/musym-config.cmake ${CMAKE_CURRENT_BINARY_DIR}/musym-config-version.cmake
            DESTINATION ${_package_install_dir})
endif()
