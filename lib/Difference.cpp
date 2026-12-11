// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/Difference.hpp"

#include "Print.hpp"
#include "QueryFactsInternal.hpp"

namespace musym
{

std::expected<SymInt, DifferenceError> forwardDifference(
    SymInt const&          Expr,
    SymInt const&          Symbol,
    QueryFacts const&      Facts,
    std::uint32_t const    Step,
    std::uint32_t const    Order,
    ReasoningPolicy const& Policy
)
{
    // Ensure Symbol is a single free symbol, otherwise substitution may fail.
    // E.g. The step in '4*s' of '2*s' would find no occurrence to advance, reporting a difference of 0.
    if (!Symbol.isSymbol())
        return std::unexpected(
            DifferenceError { DifferenceErrorKinds::NotASymbol,
                              fmt::format("'{}' is not a single free symbol to difference in", detail::diagnosticText(Symbol)) }
        );

    if (Step == 0)
        return std::unexpected(
            DifferenceError { DifferenceErrorKinds::ZeroStep, "a step of zero leaves the symbol where it is, so no change can be stated" }
        );

    SymInt Difference = Expr;
    for (std::uint32_t i = 0; i < Order && !structurallyEqual(Difference, 0); ++i)
        Difference = substitute(Difference, { { Symbol, Symbol + Step } }) - Difference;

    return Difference.simplify(Facts, Policy);
}

std::expected<SymInt, DifferenceError> forwardDifference(
    SymInt const&          Expr,
    SymInt const&          Symbol,
    ScopeId const&         Scope,
    std::uint32_t const    Step,
    std::uint32_t const    Order,
    ReasoningPolicy const& Policy
)
{
    SymbolSet Symbols = Expr.freeSymbols();
    Symbols.merge(Symbol.freeSymbols());
    return forwardDifference(Expr, Symbol, Scope.env().snapshot(Scope, Symbols), Step, Order, Policy);
}

}    // namespace musym
