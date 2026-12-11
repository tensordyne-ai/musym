// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <expected>
#include <string_view>

#include "musym/core/Errors.hpp"
#include "musym/core/Expr.hpp"
#include "musym/core/Relation.hpp"

namespace musym::core
{

/// \brief Parses an integer expression in the core printer's syntax or with rounding functions applied to divisions.
/// \details Both `floor((1/8)*x) + mod(y, 4)` and `floordiv(x, 8) + mod(y, 4)` are accepted. Division outside a
/// rounding function denotes exact division. Parsing \c toString output in the original context returns the same
/// node. Failures return a \c ParseError rather than a null expression.
std::expected<Expr, ParseError> parseExpr(Context& Ctx, std::string_view Text);

/// \brief Parses a relation such as `i <= -1 + floor((1/32)*batch)`.
std::expected<RelationResult, ParseError> parseRelation(Context& Ctx, std::string_view Text);

}    // namespace musym::core
