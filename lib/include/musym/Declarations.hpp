// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>

namespace musym
{

namespace core
{

class Node;    // an interned expression node of musym's core (musym/core/Expr.hpp)

}    // namespace core

namespace detail
{

/// \brief Access to private representations, defined in the library's internal headers.
struct Access;

}    // namespace detail

class SymInt;              // integer-valued symbolic arithmetic sort (SymInt.hpp)
class SymPredicate;        // relational symbolic sort (SymPredicate.hpp)
class SymEnv;              // mutable predicate store (SymEnv.hpp)
class ScopeId;             // handle to one scope of a SymEnv (SymEnv.hpp)
class FactProvenance;      // token binding facts to their owning SymEnv (SymEnv.hpp)
class QueryFacts;          // immutable per-query fact snapshot (QueryFacts.hpp)
struct ReasoningPolicy;    // result-affecting reasoning choices (ReasoningPolicy.hpp)

/// \brief Maps a symbol name to its printed text, e.g. a table lookup or an anonymous name.
using SymbolRenderer = std::function<std::string(std::string const&)>;

/// \brief Maximum output size for \c toString on one symbolic value (256 MiB).
/// \details Output can grow exponentially with depth because each use of a shared subexpression prints in full.
///          These functions throw \c std::length_error if the text exceeds this limit.
///          Diagnostics truncate each expression or comparison side independently after 1 MiB.
inline constexpr std::size_t MaxTextLength = std::size_t { 1 } << 28U;

/// \brief The tightest provable sign of an expression.
/// \details \c Negative, \c Zero and \c Positive are exact. \c NonPositive and \c NonNegative state that one
/// side is excluded while zero remains possible, and \c Indeterminate that nothing could be proven.
enum class Signs : std::uint8_t
{
    Negative,
    NonPositive,
    Zero,
    NonNegative,
    Positive,
    Indeterminate,
};

/// \brief Sorted set of free-symbol names.
///        Iteration order is stable.
using SymbolSet = std::set<std::string>;

/// \brief Owning list of integer-valued symbolic expressions.
using SymIntList = std::vector<SymInt>;

/// \brief Owning list of relational symbolic expressions.
using SymPredicateList = std::vector<SymPredicate>;

}    // namespace musym
