// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstdint>
#include <string>
#include <variant>

namespace musym
{

/// \brief Why a value could not be used as the requested symbolic sort.
enum class SortErrorKinds : std::uint8_t
{
    RelationalInIntegerContext,      ///< a comparison or Boolean expression appeared where a \c SymInt is required
    ArithmeticInPredicateContext,    ///< an arithmetic expression appeared where a \c SymPredicate is required
};

/// \brief Error from a checked sort conversion, with a diagnostic detail.
struct SortError
{
    SortErrorKinds Kind;
    std::string    Detail;
};

/// \brief Why text could not be parsed into an expression.
enum class ParseErrorKinds : std::uint8_t
{
    InvalidSyntax,        ///< the text is not a well-formed expression
    InvalidExpression,    ///< the text is well formed but names an expression that cannot be built, such as `1.5`
};

/// \brief Parse error with a diagnostic that identifies the input text.
struct ParseError
{
    ParseErrorKinds Kind;
    std::string     Detail;
};

/// \brief Why parsing text into a sort failed: the text did not parse, or it parsed to the other sort.
using ParseFailure = std::variant<ParseError, SortError>;

/// \brief Why exact integer evaluation could not produce a value.
enum class EvaluationErrorKinds : std::uint8_t
{
    NotStatic,     ///< the expression still contains free symbols
    NotInteger,    ///< an exact division of literals leaves a remainder
    Undefined,     ///< the value is undefined, such as a division by zero
};

struct EvaluationError
{
    EvaluationErrorKinds Kind;
    std::string          Detail;
};

/// \brief Why a forward difference could not be computed.
enum class DifferenceErrorKinds : std::uint8_t
{
    NotASymbol,    ///< the variable of the difference is not a single free symbol
    ZeroStep,      ///< a zero step compares the expression with itself
};

struct DifferenceError
{
    DifferenceErrorKinds Kind;
    std::string          Detail;
};

}    // namespace musym
