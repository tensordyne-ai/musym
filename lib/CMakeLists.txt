# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026 Tensordyne, Inc.

# Use a shared library so libraries and extension modules in the same process share musym's expression context and
# reasoning caches.
add_library(musym SHARED)
add_library(musym::musym ALIAS musym)
target_sources(
    musym
    PRIVATE Canonicalize.cpp
            CoreAccess.cpp
            Difference.cpp
            FactPoints.cpp
            IslBridge.cpp
            IslDiagnostics.cpp
            IslTranslate.cpp
            PreparedFacts.cpp
            Print.cpp
            Prove.cpp
            QueryFacts.cpp
            RangeAnalysis.cpp
            Reasoning.cpp
            ReasoningPolicy.cpp
            SymEnv.cpp
            SymInt.cpp
            SymIntNode.cpp
            SymPredicate.cpp
    PUBLIC FILE_SET
           HEADERS
           BASE_DIRS
           include
           FILES
           include/musym/Canonicalize.hpp
           include/musym/Declarations.hpp
           include/musym/Difference.hpp
           include/musym/Errors.hpp
           include/musym/Pinned.hpp
           include/musym/Prove.hpp
           include/musym/QueryFacts.hpp
           include/musym/RangeAnalysis.hpp
           include/musym/ReasoningPolicy.hpp
           include/musym/RelationKinds.hpp
           include/musym/SymEnv.hpp
           include/musym/SymInt.hpp
           include/musym/SymIntNode.hpp
           include/musym/SymPredicate.hpp
           include/musym/Tribool.hpp)
# Add the core's public headers to musym's interface and install them with musym, which exports the core symbols.
get_target_property(core_header_base_dirs musym_core HEADER_DIRS)
get_target_property(core_headers musym_core HEADER_SET)
target_sources(
    musym
    PUBLIC FILE_SET
           core_headers
           TYPE
           HEADERS
           BASE_DIRS
           ${core_header_base_dirs}
           FILES
           ${core_headers})

option(MUSYM_QUERY_RECORDER "Record musym queries when MUSYM_RECORD is set (lib/QueryRecorder.hpp)" OFF)
if(MUSYM_QUERY_RECORDER)
    target_sources(musym PRIVATE QueryRecorder.cpp)
endif()
target_compile_definitions(musym PRIVATE MUSYM_QUERY_RECORDER=$<BOOL:${MUSYM_QUERY_RECORDER}>)

target_compile_features(musym PUBLIC cxx_std_23)
# Private headers are in the source directory.
target_include_directories(musym PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# WHOLE_ARCHIVE (--whole-archive, -force_load) includes every object file in the core archive.
target_link_libraries(musym PUBLIC fmt::fmt PRIVATE isl::isl $<LINK_LIBRARY:WHOLE_ARCHIVE,musym_core>)
# Hide symbols from statically linked dependencies such as ISL so other libraries in the process cannot bind to
# libmusym's copies instead of their own. The export lists match 5musym anywhere in a mangled name. Requiring the prefix
# _ZN5musym would hide template instantiations for musym types and the std::hash operators for ScopeId and
# FactProvenance.
if(APPLE)
    set(_export_list ${CMAKE_CURRENT_SOURCE_DIR}/musym.exp)
    target_link_options(musym PRIVATE LINKER:-exported_symbols_list,${_export_list})
else()
    set(_export_list ${CMAKE_CURRENT_SOURCE_DIR}/musym.map)
    target_link_options(musym PRIVATE LINKER:--version-script=${_export_list})
    # Bind calls to exported functions within libmusym to bypass the procedure linkage table (PLT). Nothing interposes
    # these symbols. macOS needs no flag because its two-level namespace binds them this way by default.
    target_link_options(musym PRIVATE LINKER:-Bsymbolic-functions)
    target_compile_options(musym PRIVATE -fno-semantic-interposition)
endif()
# Relink when the list changes.
set_property(TARGET musym APPEND PROPERTY LINK_DEPENDS ${_export_list})
