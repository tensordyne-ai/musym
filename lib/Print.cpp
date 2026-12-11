// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "Print.hpp"

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

#include <fmt/format.h>

#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"
#include "musym/core/Print.hpp"

#include "CoreAccess.hpp"

namespace musym::detail
{
namespace
{

std::length_error textTooLong()
{
    return std::length_error(fmt::format("the text of a symbolic value is longer than {} characters", MaxTextLength));
}

std::string requirePrintedText(std::optional<std::string> Text)
{
    if (!Text)
        throw textTooLong();
    return std::move(*Text);
}

}    // namespace

std::string print(core::Expr const Value, SymbolRenderer const* const RenderSymbol)
{
    return requirePrintedText(core::toBoundedString(Value, MaxTextLength, RenderSymbol));
}

RelationSides sidesOf(core::Expr const Value)
{
    RelationSides Sides;
    if (Value->kind() != core::Kinds::Add)
    {
        Sides.Left.push_back(core::Term { 1, Value });
        return Sides;
    }
    for (auto const& T : Value->terms())
        (T.Coefficient > 0 ? Sides.Left : Sides.Right)
            .push_back(core::Term { T.Coefficient > 0 ? T.Coefficient : -T.Coefficient, T.Operand });
    // A literal is in [-INT64_MAX, INT64_MAX], so its negation fits
    (Value->value() > 0 ? Sides.LeftConstant : Sides.RightConstant) = Value->value() > 0 ? Value->value() : -Value->value();
    return Sides;
}

namespace
{

/// \brief Uses \p printSum for each comparison side.
template<typename PrintSum>
std::string printPredicate(SymPredicate const& Value, PrintSum const& printSum)
{
    auto const Relation = Access::relation(Value);
    if (auto const* Truth = std::get_if<bool>(&Relation))
        return *Truth ? "True" : "False";

    auto const& [Kind, Operand] = std::get<core::Relation>(Relation);
    auto const Sides            = sidesOf(Operand);
    return fmt::format(
        "{} {} {}", printSum(Sides.Left, Sides.LeftConstant), core::operatorOf(Kind), printSum(Sides.Right, Sides.RightConstant)
    );
}

}    // namespace

std::string print(SymPredicate const& Value, SymbolRenderer const* const RenderSymbol)
{
    auto Text = printPredicate(
        Value,
        [&](std::vector<core::Term> const& Terms, std::int64_t const Constant)
        { return requirePrintedText(core::toBoundedString(Terms, Constant, MaxTextLength, RenderSymbol)); }
    );
    // MaxTextLength applies to the full predicate, including its operator.
    if (Text.size() > MaxTextLength)
        throw textTooLong();
    return Text;
}

std::string diagnosticText(SymInt const& Value)
{
    if (auto const Literal = Value.literalInt64())
        return std::to_string(*Literal);
    return core::toDiagnosticString(Access::expr(Value));
}

std::string diagnosticText(SymPredicate const& Value)
{
    return printPredicate(
        Value, [](std::vector<core::Term> const& Terms, std::int64_t const Constant) { return core::toDiagnosticString(Terms, Constant); }
    );
}

}    // namespace musym::detail
