// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

// The point and line types of FactPoints, and lineAlong, for FactPoints.cpp and its test.

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include "FactPoints.hpp"

namespace musym::detail
{

/// \brief A value for each symbol in the facts, plus a default for symbols absent from the facts.
struct FactPoints::Point
{
    std::vector<SymbolInteger> Values;    // sorted by symbol
    std::int64_t               DefaultValue;

    /// \brief The value of \p Symbol here.
    std::int64_t valueOf(core::Node const* const Symbol) const
    {
        auto const It = std::ranges::lower_bound(Values, Symbol, {}, &SymbolInteger::first);
        return It != Values.end() && It->first == Symbol ? It->second : DefaultValue;
    }

    /// \brief Mutable value of \p Symbol, inserted with \c DefaultValue if absent.
    std::int64_t& at(core::Node const* const Symbol)
    {
        auto const It = std::ranges::lower_bound(Values, Symbol, {}, &SymbolInteger::first);
        return It != Values.end() && It->first == Symbol ? It->second : Values.insert(It, { Symbol, DefaultValue })->second;
    }
};

/// \brief An expression along a ray: `Start + k·Slope` at the point k steps from the start.
struct FactPoints::Line
{
    std::int64_t Start;
    std::int64_t Slope;
};

/// \brief Prove that \p Value equals `Start + k·Slope` at every point `At + k·Step`, k = 0, 1, 2, ... .
/// \details Return \c nullopt if the structural rules cannot establish a defined affine expression, or a computed start
/// or slope is outside the literal range [-INT64_MAX, INT64_MAX]. No sampling is used. A product allows at most one
/// varying factor; a quotient or remainder requires a constant positive divisor that divides the dividend's slope;
/// a minimum or maximum requires one argument selected at every point; an absolute value requires a constant sign.
std::optional<FactPoints::Line> lineAlong(core::Expr Value, FactPoints::Point const& At, FactPoints::Steps const& Step);

}    // namespace musym::detail
