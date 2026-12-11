// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include "musym/QueryFacts.hpp"
#include "musym/ReasoningPolicy.hpp"
#include "musym/SymEnv.hpp"
#include "musym/SymInt.hpp"
#include "musym/core/Expr.hpp"

namespace musym
{

using core::Interval;

/// \brief Computes a conservative range of \p Expr under \p Facts: an interval that contains every value \p Expr takes.
///
/// A bound is missing on a side where the reasoner cannot prove a finite one, including under contradictory facts.
Interval rangeOf(SymInt const& Expr, QueryFacts const& Facts, ReasoningPolicy const& Policy = currentReasoningPolicy());

/// \brief Computes a conservative range of \p Expr under the facts visible from \p Scope.
///
/// The result has the meaning that the \c QueryFacts overload documents.
Interval rangeOf(SymInt const& Expr, ScopeId const& Scope, ReasoningPolicy const& Policy = currentReasoningPolicy());

}    // namespace musym
