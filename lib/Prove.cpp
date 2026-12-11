// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/Prove.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "CoreAccess.hpp"
#include "QueryFactsInternal.hpp"
#include "Reasoning.hpp"

namespace musym
{

using detail::Access;

Tribool divides(SymInt const& Divisor, SymInt const& Value, ScopeId const& Scope, ReasoningPolicy const& Policy)
{
    if ((Divisor == 0).prove(Scope, Policy).isTrue())
        return false;
    // The product decides more than the remainder, such as that 2*n never divides 7, but it can leave the literal
    // range where the question does not: 2*floordiv(-INT64_MAX, 2) is INT64_MIN.
    try
    {
        return (divFloor(Value, Divisor) * Divisor == Value).prove(Scope, Policy);
    }
    catch (std::overflow_error const&)
    {
        return (moduloSize(Value, Divisor) == 0).prove(Scope, Policy);
    }
}

Tribool prove(SymPredicate const& Predicate, QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    return detail::prove(Access::relation(Predicate), Facts, Policy);
}

Tribool prove(SymPredicate const& Predicate, ScopeId const& Scope, ReasoningPolicy const& Policy)
{
    auto const Relation = Access::relation(Predicate);
    if (auto const* Truth = std::get_if<bool>(&Relation))
        return Tribool { *Truth };
    return detail::prove(Relation, detail::scopeSnapshot(Scope, Access::operand(Predicate)), Policy);
}

Tribool isSatisfiable(QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    return detail::isSatisfiable(Facts, Policy);
}

Tribool isSatisfiable(ScopeId const& Scope, ReasoningPolicy const& Policy)
{
    return detail::isSatisfiable(Scope.env().snapshot(Scope), Policy);
}

Signs signOf(SymInt const& Value, QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    return detail::signOf(Access::expr(Value), Facts, Policy);
}

Signs signOf(SymInt const& Value, ScopeId const& Scope, ReasoningPolicy const& Policy)
{
    // The sign of a literal needs neither a scope snapshot nor a reasoner.
    if (Value.isIntegerLiteral())
        return detail::signOf(Access::expr(Value), noFacts(), Policy);
    auto const Expr = Access::expr(Value);
    return detail::signOf(Expr, detail::scopeSnapshot(Scope, Expr), Policy);
}

namespace
{

// The order of two values whose difference `LHS - RHS` has the sign Difference.
std::partial_ordering orderOf(Signs const Difference)
{
    switch (Difference)
    {
    case Signs::Negative: return std::partial_ordering::less;
    case Signs::Zero: return std::partial_ordering::equivalent;
    case Signs::Positive: return std::partial_ordering::greater;
    case Signs::NonPositive:
    case Signs::NonNegative:
    case Signs::Indeterminate: break;
    }
    return std::partial_ordering::unordered;
}

}    // namespace

std::partial_ordering partialOrder(SymInt const& LHS, SymInt const& RHS, QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    if (structurallyEqual(LHS, RHS))
        return std::partial_ordering::equivalent;
    return orderOf(signOf(LHS - RHS, Facts, Policy));
}

std::partial_ordering partialOrder(SymInt const& LHS, SymInt const& RHS, ScopeId const& Scope, ReasoningPolicy const& Policy)
{
    if (structurallyEqual(LHS, RHS))
        return std::partial_ordering::equivalent;
    return orderOf(signOf(LHS - RHS, Scope, Policy));
}

Tribool SymPredicate::prove(ScopeId const& Scope, ReasoningPolicy const& Policy) const
{
    return musym::prove(*this, Scope, Policy);
}

Tribool SymPredicate::prove(QueryFacts const& Facts, ReasoningPolicy const& Policy) const
{
    return musym::prove(*this, Facts, Policy);
}

}    // namespace musym
