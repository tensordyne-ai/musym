// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <catch2/catch_all.hpp>

#include "musym/Canonicalize.hpp"
#include "musym/RangeAnalysis.hpp"
#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"

#include "CoreAccess.hpp"
#include "Inputs.hpp"
#include "Reasoning.hpp"

namespace musym::test
{
namespace
{

constexpr ReasoningPolicy LowPolicy { .Effort = Efforts::Low };
constexpr ReasoningPolicy MediumPolicy { .Effort = Efforts::Medium };

core::Interval interval(std::int64_t const Lower, std::int64_t const Upper)
{
    return core::Interval { .Lower = Lower, .Upper = Upper };
}

}    // namespace

TEST_CASE("A range is the same after clearReasoningCaches", "[musym][range-cache]")
{
    clearReasoningCaches();

    auto const X     = SymInt::symbol("x");
    auto const Facts = bounded("x", 0, 4);

    REQUIRE(rangeOf(X, Facts, MediumPolicy) == interval(0, 4));
    REQUIRE(detail::answerTableSizes().Ranges == 1);
    clearReasoningCaches();
    CHECK(detail::answerTableSizes().Ranges == 0);
    CHECK(rangeOf(X, Facts, MediumPolicy) == interval(0, 4));
}

TEST_CASE("Range answers hit on equivalent independently built facts", "[musym][range-cache]")
{
    clearReasoningCaches();

    auto const X     = SymInt::symbol("x");
    auto const Lower = X >= SymInt { 0 };
    auto const Upper = X <= SymInt { 4 };
    auto const Facts = makeQueryFacts({ Lower, Upper });

    auto const Reordered = makeQueryFacts({ Upper, Lower, Lower });
    CHECK(detail::Access::identity(Reordered) == detail::Access::identity(Facts));

    REQUIRE(rangeOf(X, Facts, MediumPolicy) == interval(0, 4));
    CHECK(rangeOf(X, Reordered, MediumPolicy) == interval(0, 4));
    CHECK(detail::answerTableSizes().Ranges == 1);
}

TEST_CASE("Range answers separate expressions and semantic facts", "[musym][range-cache]")
{
    clearReasoningCaches();

    auto const X = SymInt::symbol("x");

    REQUIRE(rangeOf(X, bounded("x", 0, 4), MediumPolicy) == interval(0, 4));
    CHECK(rangeOf(X + SymInt { 1 }, bounded("x", 0, 4), MediumPolicy) == interval(1, 5));
    CHECK(rangeOf(X, bounded("x", 0, 8), MediumPolicy) == interval(0, 8));
    CHECK(detail::answerTableSizes().Ranges == 3);
}

TEST_CASE("Range answers key on the effort", "[musym][range-cache]")
{
    clearReasoningCaches();

    // Only the Medium effort splits the min into its members.
    auto const Value = SymInt::parse("min(x, 8 - x)").value();
    auto const Facts = makeQueryFacts({ SymInt::symbol("x") >= SymInt { 0 } });

    CHECK(rangeOf(Value, Facts, LowPolicy) == core::Interval { .Lower = std::nullopt, .Upper = 8 });
    CHECK(rangeOf(Value, Facts, MediumPolicy) == core::Interval { .Lower = std::nullopt, .Upper = 4 });
    CHECK(rangeOf(Value, Facts, LowPolicy) == core::Interval { .Lower = std::nullopt, .Upper = 8 });
}

TEST_CASE("The unbounded range of a symbol without facts does not serve a constrained query", "[musym][range-cache]")
{
    clearReasoningCaches();

    auto const X = SymInt::symbol("x");

    CHECK(rangeOf(X, noFacts()) == core::Interval {});
    // Adding a bound for the same symbol changes the facts, so it is a different key.
    CHECK(rangeOf(X, bounded("x", 0, 4)) == interval(0, 4));
}

TEST_CASE("Range analysis repeats its unbounded range under contradictory facts", "[musym][range-cache]")
{
    clearReasoningCaches();

    auto const X     = SymInt::symbol("x");
    auto const Facts = bounded("x", 5, 1);

    CHECK(rangeOf(X, Facts) == core::Interval {});
    CHECK(rangeOf(X, Facts) == core::Interval {});
}

}    // namespace musym::test
