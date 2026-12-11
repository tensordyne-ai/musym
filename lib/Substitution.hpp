// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

// The replacement of subexpressions and the reporting of undefined results, shared by the library's sources that
// substitute. Only musym sources include this header.

#include <expected>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"
#include "musym/core/Expr.hpp"

namespace musym::detail
{

/// \brief Replacement expressions, each stored under the node it replaces.
using Rewrites = std::unordered_map<core::Node const*, core::Expr>;

/// \brief \p Value with each subexpression that is a key of \p Keys replaced by its value, simultaneously.
/// \details A key that is a multiple of one term, such as `2*x`, also replaces that summand of a larger sum.
/// \throws std::overflow_error when the core cannot build the result.
core::Expr rewritten(core::Expr Value, Rewrites Keys);

/// \brief A function that applies a substitution mapping to a core expression.
using MappingRewrite = core::Expr (*)(core::Expr, SymIntSubstitutionMap const&);

/// \brief Applies \p rewrite with \p Mapping to the operand of \p Value. Defined for \c SymInt and \c SymPredicate.
/// \return the rewritten value, or an \c Undefined \c EvaluationError for a zero divisor and a \c NotInteger one for
///         an exact division that leaves a remainder.
template<typename T>
std::expected<T, EvaluationError> rewrittenChecked(T const& Value, SymIntSubstitutionMap const& Mapping, MappingRewrite rewrite);

/// \brief The value of \p Result.
/// \throws std::domain_error with the error's detail when \p Result holds an error.
template<typename T>
T valueOrDomainError(std::expected<T, EvaluationError> Result)
{
    if (!Result.has_value())
        throw std::domain_error(Result.error().Detail);
    return std::move(*Result);
}

}    // namespace musym::detail
