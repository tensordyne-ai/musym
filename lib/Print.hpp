// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

// Printing of musym predicates in the syntax of musym's core, which the core's parser reads back.

#include <cstdint>
#include <string>
#include <vector>

#include "musym/Declarations.hpp"
#include "musym/core/Expr.hpp"
#include "musym/core/Relation.hpp"

namespace musym::detail
{

/// \brief `Value op 0` as two sums with nonnegative coefficients: the summands of `Value` with a positive coefficient
///        on the left, the negated others on the right, e.g. `x + 1` and `y` for `x - y + 1`.
struct RelationSides
{
    std::vector<core::Term> Left;
    std::int64_t            LeftConstant = 0;
    std::vector<core::Term> Right;
    std::int64_t            RightConstant = 0;
};

/// \brief The sides of the relation `Value op 0` for the non-literal \p Value.
RelationSides sidesOf(core::Expr Value);

/// \brief Prints the expression in the same syntax as \c core::toString.
/// \throws std::length_error if the expression text exceeds \c MaxTextLength bytes.
std::string print(core::Expr Value, SymbolRenderer const* RenderSymbol = nullptr);

/// \brief Prints the expression as \c SymInt::toString does, with the truncation limit of \c core::toDiagnosticString.
std::string diagnosticText(SymInt const& Value);

/// \brief Prints the predicate as \c SymPredicate::toString does, with the truncation limit of
///        \c core::toDiagnosticString applied independently to each comparison side.
std::string diagnosticText(SymPredicate const& Value);

/// \brief Prints \p Value as a comparison of two sums with nonnegative coefficients, e.g. `x + 1 <= y` for
///        `x - y + 1 <= 0`, and a Boolean constant as `True` or `False`.
/// \details Each side holds the summands of the stored expression with one sign, so parsing the text gives \p Value back.
///          When \p RenderSymbol is given, each symbol prints through it, as in \c core::toString.
/// \throws std::length_error if the full predicate text exceeds \c MaxTextLength bytes.
std::string print(SymPredicate const& Value, SymbolRenderer const* RenderSymbol = nullptr);

}    // namespace musym::detail
