// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/SymPredicate.hpp"

#include <cstdint>
#include <utility>
#include <variant>

#include <fmt/format.h>

#include "musym/SymInt.hpp"
#include "musym/core/Expr.hpp"
#include "musym/core/Parse.hpp"
#include "musym/core/Relation.hpp"

#include "CoreAccess.hpp"
#include "Hashing.hpp"
#include "Print.hpp"

namespace musym
{

using detail::Access;

SymPredicate SymPredicate::alwaysTrue()
{
    return SymPredicate { Kinds::True, nullptr };
}

SymPredicate SymPredicate::alwaysFalse()
{
    return SymPredicate { Kinds::False, nullptr };
}

std::expected<SymPredicate, ParseFailure> SymPredicate::parse(std::string const& Text)
{
    auto Parsed = core::parseRelation(detail::context(), Text);
    if (Parsed.has_value())
        return Access::predicate(*Parsed);
    if (core::parseExpr(detail::context(), Text).has_value())
        return std::unexpected(
            SortError { SortErrorKinds::ArithmeticInPredicateContext,
                        fmt::format("arithmetic expression '{}' cannot be a predicate", Text) }
        );
    auto const Kind =
        Parsed.error().Kind == core::ParseErrors::Syntax ? ParseErrorKinds::InvalidSyntax : ParseErrorKinds::InvalidExpression;
    return std::unexpected(ParseError { Kind, fmt::format("cannot parse '{}': {}", Text, Parsed.error().Detail) });
}

SymbolSet SymPredicate::freeSymbols() const
{
    if (mValue == nullptr)
        return {};
    return detail::symbolsOf(core::Expr { mValue });
}

std::string SymPredicate::toString() const
{
    return detail::print(*this);
}

std::string SymPredicate::toString(SymbolRenderer const& RenderSymbol) const
{
    return detail::print(*this, &RenderSymbol);
}

bool SymPredicate::isStatic() const
{
    return mValue == nullptr || !mValue->hasKindWithin(core::Kinds::Sym);
}

SymPredicate operator!(SymPredicate const& Value)
{
    using Kinds = SymPredicate::Kinds;
    switch (Value.mKind)
    {
    case Kinds::False: return SymPredicate::alwaysTrue();
    case Kinds::True: return SymPredicate::alwaysFalse();
    case Kinds::Equal: return SymPredicate { Kinds::NotEqual, Value.mValue };
    case Kinds::NotEqual: return SymPredicate { Kinds::Equal, Value.mValue };
    case Kinds::LessEqual:
        // Over the integers, `!(v <= 0)` is `v >= 1`
        return Access::predicate(
            core::relation(core::Comparisons::GreaterEqual, core::Expr { Value.mValue }, core::constant(detail::context(), 1))
        );
    }
    std::unreachable();
}

bool structurallyEqual(SymPredicate const& LHS, SymPredicate const& RHS)
{
    return LHS.mKind == RHS.mKind && LHS.mValue == RHS.mValue;
}

std::size_t SymPredicateHash::operator()(SymPredicate const& Value) const noexcept
{
    auto const Hash = Value.mValue != nullptr ? Value.mValue->hash() : 0;
    return detail::hashCombine(static_cast<std::size_t>(Value.mKind), Hash);
}

}    // namespace musym
