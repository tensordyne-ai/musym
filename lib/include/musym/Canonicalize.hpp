// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include "musym/Declarations.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/ReasoningPolicy.hpp"
#include "musym/SymEnv.hpp"
#include "musym/SymInt.hpp"

namespace musym
{

/// \brief Canonicalizes an integer expression under \p Facts.
SymInt canonicalize(SymInt const& Expr, QueryFacts const& Facts, ReasoningPolicy const& Policy = currentReasoningPolicy());

/// \brief Canonicalizes an integer expression under the facts visible from \p Scope.
SymInt canonicalize(SymInt const& Expr, ScopeId const& Scope, ReasoningPolicy const& Policy = currentReasoningPolicy());

/// \brief Canonicalizes an integer expression using facts visible from \p Scope and caller-supplied \p Preconditions.
///
/// Use \p Preconditions for facts that are not registered in a scope.
SymInt canonicalize(
    SymInt const&           Expr,
    ScopeId const&          Scope,
    SymPredicateList const& Preconditions,
    ReasoningPolicy const&  Policy = currentReasoningPolicy()
);

/// \brief Empties the process-wide reasoning caches: the answer tables, the prepared reasoner and ISL oracle of each
///        fact set, and the snapshots memoized per scope.
/// \details It releases no interned expression and no interned fact set.
void clearReasoningCaches();

}    // namespace musym
