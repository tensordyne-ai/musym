// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

// Sample points where all the facts are defined and true. ISL's domain includes these points, so opposite truth
// values at two samples rule out a definite proof from ISL.

#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "musym/core/Expr.hpp"
#include "musym/core/Relation.hpp"

namespace musym::detail
{

/// \brief The least and greatest sampled expression values, and whether any sampled value is 0.
struct SampledValues
{
    std::int64_t Least;
    std::int64_t Greatest;
    bool         TakesZero;
};

/// \brief The direction of a bound: toward negative or positive infinity.
enum class Directions
{
    Downward,
    Upward,
};

/// \brief A fact symbol and its range.
struct SymbolRange
{
    core::Node const* Symbol;
    core::Interval    Range;
};

/// \brief A fact set, its symbol ranges and equalities, and distinct points where the facts are defined and true.
/// \details ISL's domain contains every such point. Two distinct expression values rule out a constant; opposite
/// truth values rule out a definite proof answer; an attained bound cannot be tightened. Rays satisfying the facts
/// can establish that an expression is unbounded.
class FactPoints final
{
public:
    /// \brief A symbol and an integer: its value at a point, or its coefficient in a sum.
    using SymbolInteger = std::pair<core::Node const*, std::int64_t>;
    struct Point;
    /// \brief Per-symbol increments along a ray, stored as a point with default value 0.
    /// \details Ray construction stores only nonzero increments; absent symbols stay fixed.
    using Steps = Point;
    struct Line;
    struct Equality;

    /// \brief Exclusive limit on the ray step size and on each literal divisor folded into it.
    static constexpr auto StepSizeLimit = static_cast<std::int64_t>(1ULL << 20U);

    /// \brief Sample distinct points where \p Facts are defined and true, from the range of each fact symbol in
    ///        \p Symbols.
    /// \details For symbol ranges [l, u], try all symbols at l, at u, at min(l + 1, u), at max(u - 1, l), alternating
    /// between l and u in both orders, and at the value in [l, u] closest to 0. Solve violated equalities before
    /// checking each candidate. From the first accepted point, make two passes that try to increment each symbol within
    /// its bounds, solve equalities without changing that symbol, and accept the step only if the facts still hold.
    /// Retain the final point. For missing bounds, use a 2^30 offset from the known bound, or from 0 if both are
    /// missing, so that a relation against a literal of up to that size holds at one point and fails at another.
    /// Symbols absent from the facts use the same sampling rule with no bounds. A candidate that equals a kept point on
    /// every fact symbol is dropped, so when the facts fix every fact symbol, the symbols absent from them take one value.
    FactPoints(std::vector<core::RelationResult> Facts, std::vector<SymbolRange> Symbols);
    ~FactPoints();

    /// \brief Summarize the values of \p Value at the sampled points, skipping undefined or out-of-range evaluations.
    /// \details Return \c nullopt if no evaluation succeeds. Every sampled point satisfies the facts and belongs to
    /// ISL's domain.
    std::optional<SampledValues> sampledValues(core::Expr Value) const;

    /// \brief Whether sampling found a point that satisfies all the facts.
    bool hasSatisfyingPoint() const noexcept;

    /// \brief Whether a ray satisfying the facts proves \p Value unbounded in \p Direction.
    /// \details Start at the sampled point with the greatest (Upward) or least (Downward) defined value. Try moving one
    /// symbol of \p Value in either direction by a multiple of selected literal divisors from the facts and \p Value,
    /// kept below \c StepSizeLimit. For each violated sum relation, try adjusting a stationary symbol with coefficient 1
    /// or -1 to make its slope 0. Accept only rays where every fact stays defined and true and \p Value has a nonzero
    /// slope in \p Direction.
    bool isUnboundedAlongARay(core::Expr Value, Directions Direction) const;

    /// \brief Whether a nearby point satisfying the facts gives \p Value a result accepted by \p Wanted.
    /// \details At each sampled point where \p Value is defined, try shifting one of its symbols by that value or by 1,
    /// in either direction, or setting it to a range bound. Re-solve violated equalities without changing that symbol.
    /// Shifting by the expression's value can make it 0 when the symbol has coefficient 1 or -1.
    /// Accept only defined results at points where every fact is defined and true.
    bool isTakenNearAPoint(core::Expr Value, std::function<bool(std::int64_t)> const& Wanted) const;

private:
    std::vector<core::RelationResult> mFacts;
    std::vector<SymbolRange>          mSymbols;
    std::vector<Equality>             mEqualities;
    std::vector<Point>                mPoints;
    /// \brief Ray step: the least common multiple of selected literal divisors in the facts, below \c StepSizeLimit.
    std::int64_t mStepSize = 1;
};

}    // namespace musym::detail
