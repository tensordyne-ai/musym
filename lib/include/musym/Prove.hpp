// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <compare>

#include "musym/Declarations.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/ReasoningPolicy.hpp"
#include "musym/SymEnv.hpp"
#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"
#include "musym/Tribool.hpp"

namespace musym
{

/// \brief Proves or disproves an integer predicate under \p Facts.
Tribool prove(SymPredicate const& Predicate, QueryFacts const& Facts, ReasoningPolicy const& Policy = currentReasoningPolicy());

/// \brief Proves or disproves an integer predicate under the facts visible from \p Scope.
Tribool prove(SymPredicate const& Predicate, ScopeId const& Scope, ReasoningPolicy const& Policy = currentReasoningPolicy());

/// \brief Tests whether \p Divisor divides \p Value under \p Scope. For a nonzero divisor B and value V, the test
/// `divFloor(V, B) * B == V` gives the same answer as `moduloSize(V, B) == 0`. Returns False for a zero divisor and
/// Indeterminate if divisibility is undecided.
Tribool divides(SymInt const& Divisor, SymInt const& Value, ScopeId const& Scope, ReasoningPolicy const& Policy = currentReasoningPolicy());

/// \brief The tightest provable sign of \p Value under \p Facts.
Signs signOf(SymInt const& Value, QueryFacts const& Facts, ReasoningPolicy const& Policy = currentReasoningPolicy());

/// \brief The tightest provable sign of \p Value under the facts visible from \p Scope.
Signs signOf(SymInt const& Value, ScopeId const& Scope, ReasoningPolicy const& Policy = currentReasoningPolicy());

/// \brief Checks whether some integer assignment satisfies all of \p Facts.
/// \details \c Efforts::Low and \c Efforts::Medium use the same checks.
/// \retval False The core detects a contradiction during fact preparation, or at \c Efforts::High ISL rules out an
///               integer solution using the facts it can translate.
/// \retval True The fact set is empty, or at \c Efforts::High an assignment sampled from the symbol ranges satisfies
///              every fact.
/// \retval Indeterminate Neither result could be established.
Tribool isSatisfiable(QueryFacts const& Facts, ReasoningPolicy const& Policy = currentReasoningPolicy());

/// \brief Checks whether some integer assignment satisfies all facts in \p Scope and its ancestors.
Tribool isSatisfiable(ScopeId const& Scope, ReasoningPolicy const& Policy = currentReasoningPolicy());

/// \brief Compares \p LHS with \p RHS under \p Facts by the proven sign of `LHS - RHS`.
///
/// Returns `less`, `equivalent` or `greater` when \p Facts prove `LHS < RHS`, `LHS == RHS` or `LHS > RHS`. Returns
/// `unordered` when none of the three is proven. This covers a difference proven only non-positive or non-negative,
/// and a difference of unknown sign.
///
/// The result is a provable order, not a comparator for sorting. Two values can each be `unordered` with a third
/// value while one of them is `less` than the other, so `unordered` is not an equivalence relation.
/// \throws std::overflow_error if `LHS - RHS` does.
std::partial_ordering
partialOrder(SymInt const& LHS, SymInt const& RHS, QueryFacts const& Facts, ReasoningPolicy const& Policy = currentReasoningPolicy());

/// \brief Compares \p LHS with \p RHS under the facts visible from \p Scope by the proven sign of `LHS - RHS`.
///
/// The result has the meaning that the \c QueryFacts overload documents.
/// \throws std::overflow_error if `LHS - RHS` does.
std::partial_ordering
partialOrder(SymInt const& LHS, SymInt const& RHS, ScopeId const& Scope, ReasoningPolicy const& Policy = currentReasoningPolicy());
}    // namespace musym
