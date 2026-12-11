// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/RangeAnalysis.hpp"

#include "CoreAccess.hpp"
#include "QueryFactsInternal.hpp"
#include "Reasoning.hpp"

namespace musym
{

Interval rangeOf(SymInt const& Expr, QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    return detail::rangeOf(detail::Access::expr(Expr), Facts, Policy);
}

Interval rangeOf(SymInt const& Expr, ScopeId const& Scope, ReasoningPolicy const& Policy)
{
    // The range of a literal needs neither a scope snapshot nor a reasoner.
    if (Expr.isIntegerLiteral())
        return detail::rangeOf(detail::Access::expr(Expr), noFacts(), Policy);
    auto const Value = detail::Access::expr(Expr);
    return detail::rangeOf(Value, detail::scopeSnapshot(Scope, Value), Policy);
}

}    // namespace musym
