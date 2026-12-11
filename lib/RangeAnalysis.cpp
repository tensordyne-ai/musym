// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/RangeAnalysis.hpp"

#include "CoreAccess.hpp"
#include "Reasoning.hpp"

namespace musym
{

Interval rangeOf(SymInt const& Expr, QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    return detail::rangeOf(detail::Access::expr(Expr), Facts, Policy);
}

}    // namespace musym
