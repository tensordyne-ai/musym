// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include "musym/QueryFacts.hpp"
#include "musym/SymEnv.hpp"
#include "musym/core/Expr.hpp"

// Collects and caches the facts visible to a query.

namespace musym::detail
{

/// \brief \c SymEnv::snapshot of \p Scope for the free symbols of \p Value, cached until what \p Scope sees changes.
/// \param Value an expression, or the operand of a predicate.
QueryFacts scopeSnapshot(ScopeId const& Scope, core::Expr Value);

}    // namespace musym::detail
