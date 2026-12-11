// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/core/Relation.hpp"

#include <numeric>
#include <utility>
#include <vector>

#include "Internal.hpp"

namespace musym::core
{

std::string_view operatorOf(Relations const Kind)
{
    switch (Kind)
    {
    case Relations::Equal: return "==";
    case Relations::NotEqual: return "!=";
    case Relations::LessEqual: return "<=";
    }
    std::unreachable();
}

bool isRelationTrue(Relations const Kind, std::int64_t const Value)
{
    switch (Kind)
    {
    case Relations::Equal: return Value == 0;
    case Relations::NotEqual: return Value != 0;
    case Relations::LessEqual: return Value <= 0;
    }
    std::unreachable();
}

RelationResult relation(Comparisons const Comparison, Expr const LHS, Expr const RHS)
{
    // A null difference stays null; the literal 1 needs a context.
    auto const plusOne = [](Expr const Difference) { return Difference ? add(Difference, constant(Difference->context(), 1)) : Expr {}; };
    switch (Comparison)
    {
    case Comparisons::Equal: return relation(Relations::Equal, sub(LHS, RHS));
    case Comparisons::NotEqual: return relation(Relations::NotEqual, sub(LHS, RHS));
    case Comparisons::LessEqual: return relation(Relations::LessEqual, sub(LHS, RHS));
    case Comparisons::Less: return relation(Relations::LessEqual, plusOne(sub(LHS, RHS)));    // a < b  <=>  a - b + 1 <= 0
    case Comparisons::GreaterEqual: return relation(Relations::LessEqual, sub(RHS, LHS));
    case Comparisons::Greater: return relation(Relations::LessEqual, plusOne(sub(RHS, LHS)));
    }
    std::unreachable();
}

RelationResult relation(Relations const Kind, Expr const Value)
{
    if (!Value)
        return Relation { Kind, Value };
    if (Value->kind() == Kinds::Const)
        return isRelationTrue(Kind, Value->value());

    // A value that is neither a literal nor a sum is `1·Value`, in normal form
    if (Value->kind() != Kinds::Add)
        return Relation { Kind, Value };

    auto const         Terms    = Value->terms();
    std::int64_t const Constant = Value->value();
    std::int64_t       Gcd      = 0;
    for (auto const& T : Terms)
        Gcd = std::gcd(Gcd, T.Coefficient);
    if (Kind != Relations::LessEqual)
    {
        // g·e + k = 0 has an integer solution only when g divides k.
        if (Constant % Gcd != 0)
            return Kind == Relations::NotEqual;
        if (Terms.front().Coefficient < 0)
            Gcd = -Gcd;
    }
    // Coprime coefficients, and a positive first one for == and !=: the value is in normal form.
    if (Gcd == 1)
        return Relation { Kind, Value };

    // Divide out g: g·e + k <= 0 is e - floor(-k/g) <= 0, and g·e + k == 0 is e + k/g == 0.
    std::vector<Term> Divided(Terms.begin(), Terms.end());
    for (auto& T : Divided)
        T.Coefficient /= Gcd;
    auto const Result =
        add(Value->context(), Divided, Kind == Relations::LessEqual ? -detail::floorDivide(-Constant, Gcd) : Constant / Gcd);
    // Dividing the coefficients or changing the sign can enable a sum rewrite, whose result needs the same normalization.
    if (!Result || Result == Value)
        return Relation { Kind, Result };
    return relation(Kind, Result);
}

}    // namespace musym::core
