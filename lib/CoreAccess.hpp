// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

// musym values as expressions of musym's core, and the operations on core expressions that the library's
// sources share. Only musym sources and tests include this header.

#include <memory>
#include <span>
#include <string_view>

#include "musym/Declarations.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"
#include "musym/core/Expr.hpp"
#include "musym/core/Relation.hpp"

namespace musym::detail
{

/// \brief The context of every musym value.
/// \details Never destroyed, so values in static storage stay valid whatever the order of static destruction.
core::Context& context();

/// \brief \p Value, which the core built for \p Operation.
/// \throws std::overflow_error when the construction failed (a null \p Value): a literal or coefficient outside the
///         int64 range, or a node deeper than \c core::MaxDepth.
core::Expr checked(core::Expr Value, std::string_view Operation);

/// \brief Friend access to the core representations of musym values.
struct Access
{
    /// \brief \p Value as a core expression; an inline literal is interned on each call.
    static core::Expr expr(SymInt const& Value);

    /// \brief The value of the non-null \p Value: inline when it is a literal.
    static SymInt symInt(core::Expr Value) noexcept;

    /// \brief \p Value as the core's relation.
    static core::RelationResult relation(SymPredicate const& Value) noexcept;

    /// \brief The predicate \p Value.
    /// \throws std::overflow_error when \p Value is a relation whose construction failed.
    static SymPredicate predicate(core::RelationResult const& Value);

    /// \brief The expression \p Value compares with 0, or null for a Boolean constant.
    static core::Expr operand(SymPredicate const& Value) noexcept;

    /// \brief An address that identifies the snapshot \p Facts for the lifetime of the process.
    static void const* identity(QueryFacts const& Facts) noexcept { return Facts.mData.get(); }

    /// \brief The free symbols of the canonical predicates, computed on first use and shared by equal snapshots.
    static std::shared_ptr<SymbolSet const> predicateSymbols(QueryFacts const& Facts);
};

/// \brief Adds the names of the symbols in \p Value to \p Symbols.
void collectSymbols(core::Expr Value, SymbolSet& Symbols);

/// \brief The names of the symbols in \p Value.
SymbolSet symbolsOf(core::Expr Value);

/// \brief Whether \p Kind is floor, ceiling, truncated or exact division, or modulo.
bool isDivision(core::Kinds Kind);

/// \brief Whether \p Value is undefined at every point: some subexpression divides by the literal 0, or divides a
///        literal exactly by a literal that leaves a remainder.
bool isUndefinedEverywhere(core::Expr Value);

/// \brief Whether some subexpression of \p Value divides by the literal 0.
bool dividesByZero(core::Expr Value);

/// \brief The canonical form of \p Value without facts, under the process default effort.
/// \details New min, max and abs nodes take this form, so equal operands give an equal result on every thread.
core::Expr canonicalWithoutFacts(core::Expr Value);

}    // namespace musym::detail
