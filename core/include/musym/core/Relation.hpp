// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstdint>
#include <string_view>
#include <variant>

#include "musym/core/Expr.hpp"

namespace musym::core
{

/// \brief Comparisons accepted by \c relation.
enum class Comparisons : std::uint8_t
{
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
};

/// \brief Normalized relation kinds: `Value == 0`, `Value != 0`, `Value <= 0`.
/// \details Strict and reversed comparisons become `<=` over integers (`a < b` is `a - b + 1 <= 0`). The coefficients
/// of `Value`'s terms are coprime (their greatest common divisor is 1); for `==` and `!=` the first term's coefficient
/// is positive. An exact division absorbs the sign, so such a relation can have two forms (see Expr.hpp).
enum class Relations : std::uint8_t
{
    Equal,
    NotEqual,
    LessEqual,
};

/// \brief The operator of \p Kind: `==`, `!=` or `<=`.
std::string_view operatorOf(Relations Kind);

/// \brief Whether `Value Kind 0` holds for the literal \p Value.
bool isRelationTrue(Relations Kind, std::int64_t Value);

struct Relation
{
    Relations Kind;
    Expr      Value;

    friend bool operator==(Relation const&, Relation const&) = default;
};

/// \brief A relation in normal form, or its truth value when construction decides it.
using RelationResult = std::variant<bool, Relation>;

/// \brief Normalizes the comparison of \p LHS and \p RHS using \p Comparison.
/// \return A Boolean if construction determines the truth value, otherwise a normalized \c Relation. If constructing
///         the normalized difference fails, returns a \c Relation with a null \c Value.
RelationResult relation(Comparisons Comparison, Expr LHS, Expr RHS);

/// \brief Normalizes `Value Kind 0`.
/// \return A Boolean if construction determines the truth value, otherwise a normalized \c Relation. If \p Value is null
///         or normalizing it fails, returns a \c Relation with a null \c Value.
RelationResult relation(Relations Kind, Expr Value);

}    // namespace musym::core
