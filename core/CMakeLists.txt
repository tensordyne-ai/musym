# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026 Tensordyne, Inc.

# Integer expressions normalized and interned during construction, with reasoning under explicit facts. musym embeds the
# whole archive and re-exports it; code outside musym links musym, not this target.
add_library(musym_core STATIC)
# include/musym/core/CheckedInt.hpp is library-internal, so it stays out of the header set that the package installs.
target_sources(
    musym_core
    PRIVATE Expr.cpp Parse.cpp Print.cpp Reasoner.cpp Relation.cpp Tribool.cpp
    PUBLIC FILE_SET
           HEADERS
           BASE_DIRS
           include
           FILES
           include/musym/core/Errors.hpp
           include/musym/core/Expr.hpp
           include/musym/core/Fold.hpp
           include/musym/core/Hashing.hpp
           include/musym/core/Kinds.hpp
           include/musym/core/NodeMap.hpp
           include/musym/core/Parse.hpp
           include/musym/core/Pinned.hpp
           include/musym/core/Print.hpp
           include/musym/core/Reasoner.hpp
           include/musym/core/Relation.hpp
           include/musym/core/Tribool.hpp)
target_compile_features(musym_core PUBLIC cxx_std_23)
# musym, a shared library, embeds this archive.
set_target_properties(musym_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
# Constructors and parsers report failures through return values, allowing builds with exceptions disabled.
target_compile_options(musym_core PRIVATE -fno-exceptions)
