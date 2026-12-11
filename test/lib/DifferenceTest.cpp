// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/Difference.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>

#include <catch2/catch_all.hpp>

#include "musym/Prove.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/SymEnv.hpp"
#include "musym/SymPredicate.hpp"

#include "Inputs.hpp"

namespace musym::test
{
namespace
{

// Every check below states a value, not a form, so a differently canonicalized result still counts as the same answer.
void checkEquals(std::expected<SymInt, DifferenceError> const& Actual, SymInt const& Expected)
{
    REQUIRE(Actual.has_value());
    INFO("actual: " << Actual->toString() << ", expected: " << Expected.toString());
    CHECK((*Actual == Expected).prove(noFacts()).isTrue());
}

}    // namespace

TEST_CASE("The forward difference reports the change per unit of the symbol", "[musym][difference]")
{
    SymInt const s = SymInt::symbol("s");
    SymInt const n = SymInt::symbol("n");

    SECTION("a constant does not grow")
    {
        checkEquals(forwardDifference(SymInt { 5 }, s, noFacts()), SymInt { 0 });
        checkEquals(forwardDifference(n, s, noFacts()), SymInt { 0 });
    }

    SECTION("an affine expression grows by its coefficient")
    {
        checkEquals(forwardDifference(2 * s + 3, s, noFacts()), SymInt { 2 });
        checkEquals(forwardDifference(s - 7, s, noFacts()), SymInt { 1 });
        checkEquals(forwardDifference(-s, s, noFacts()), SymInt { -1 });
    }

    SECTION("a symbolic coefficient stays symbolic")
    {
        checkEquals(forwardDifference(n * s + 4, s, noFacts()), n);
    }

    SECTION("a quadratic grows by a change that itself grows")
    {
        // A derivative would answer '2*s' here; the difference of the values one unit apart is what this reports.
        checkEquals(forwardDifference(power(s, 2), s, noFacts()), 2 * s + 1);
    }
}

TEST_CASE("The step is how far the symbol advances", "[musym][difference]")
{
    SymInt const s = SymInt::symbol("s");
    SymInt const n = SymInt::symbol("n");

    SECTION("an affine expression scales its per-unit change by the step")
    {
        checkEquals(forwardDifference(2 * s + 3, s, noFacts(), /*Step=*/3), SymInt { 6 });
        checkEquals(forwardDifference(n * s, s, noFacts(), /*Step=*/4), 4 * n);
    }

    SECTION("anything else is differenced over the whole step")
    {
        // 'f(s + 3) - f(s)' for a square, which is not three times the per-unit '2*s + 1'.
        checkEquals(forwardDifference(power(s, 2), s, noFacts(), /*Step=*/3), 6 * s + 9);
    }

    SECTION("a step of one is the per-unit change")
    {
        checkEquals(forwardDifference(power(s, 2), s, noFacts(), /*Step=*/1), 2 * s + 1);
    }
}

TEST_CASE("The order is how often the difference is taken", "[musym][difference]")
{
    SymInt const s = SymInt::symbol("s");

    SECTION("order zero is the expression itself")
    {
        checkEquals(forwardDifference(power(s, 2) + 3, s, noFacts(), /*Step=*/1, /*Order=*/0), power(s, 2) + 3);
    }

    SECTION("each order strips one degree")
    {
        checkEquals(forwardDifference(power(s, 2), s, noFacts(), /*Step=*/1, /*Order=*/2), SymInt { 2 });
        checkEquals(forwardDifference(power(s, 2), s, noFacts(), /*Step=*/1, /*Order=*/3), SymInt { 0 });

        // The leading coefficient survives as its degree's factorial: 3! for a cubic.
        checkEquals(forwardDifference(power(s, 3), s, noFacts(), /*Step=*/1, /*Order=*/3), SymInt { 6 });
        checkEquals(forwardDifference(power(s, 3), s, noFacts(), /*Step=*/1, /*Order=*/4), SymInt { 0 });

        checkEquals(forwardDifference(power(s, 2), s, noFacts(), /*Step=*/1, /*Order=*/1'000'000), SymInt { 0 });
    }

    SECTION("an affine expression is flat from the second order on")
    {
        checkEquals(forwardDifference(2 * s + 3, s, noFacts(), /*Step=*/1, /*Order=*/2), SymInt { 0 });
    }
}

TEST_CASE("Differencing a floor reports the step it truly takes", "[musym][difference]")
{
    SymInt const s = SymInt::symbol("s");

    // A floor is flat almost everywhere, so a derivative would answer 0. The difference keeps the symbol instead,
    // which is what tells a caller that the growth is not one rate.
    auto const Delta = forwardDifference(divFloor(s, 2), s, noFacts());
    REQUIRE(Delta.has_value());
    INFO("delta: " << Delta->toString());
    CHECK(Delta->freeSymbols().contains("s"));
    CHECK_FALSE((*Delta == SymInt { 0 }).prove(noFacts()).isTrue());
}

TEST_CASE("Differencing needs a bare symbol to step", "[musym][difference]")
{
    SymInt const s = SymInt::symbol("s");

    // Substituting a compound expression only matches structurally, so a step could land nowhere and report an
    // absence of growth that is not there. Rejecting it keeps that answer out of the caller's hands.
    auto const Compound = forwardDifference(4 * s, 2 * s, noFacts());
    REQUIRE(!Compound.has_value());
    CHECK(Compound.error().Kind == DifferenceErrorKinds::NotASymbol);

    auto const Literal = forwardDifference(4 * s, SymInt { 2 }, noFacts());
    REQUIRE(!Literal.has_value());
    CHECK(Literal.error().Kind == DifferenceErrorKinds::NotASymbol);
}

TEST_CASE("A fact pinning the stepped symbol does not flatten the difference", "[musym][difference]")
{
    SymEnv       Env;
    SymInt const s = SymInt::symbol("s");
    Env.addPredicate(predicate("s == 3"));

    // With s fixed at 3, simplifying the square before differencing would give the constant 9 and a difference of
    // 0. Take the differences symbolically to obtain the second difference of 2.
    checkEquals(forwardDifference(power(s, 2), s, Env.rootScope(), /*Step=*/1, /*Order=*/2), SymInt { 2 });
}

TEST_CASE("Differencing needs a step that moves the symbol", "[musym][difference]")
{
    SymInt const s = SymInt::symbol("s");

    // With a zero step, even a quadratic would have zero difference. Reject the step so a caller cannot mistake
    // that result for evidence that the expression is affine.
    auto const Standstill = forwardDifference(power(s, 2), s, noFacts(), /*Step=*/0);
    REQUIRE(!Standstill.has_value());
    CHECK(Standstill.error().Kind == DifferenceErrorKinds::ZeroStep);
}

TEST_CASE("Differencing throws when the advanced expression needs a literal outside the int64 range", "[musym][difference]")
{
    SymInt const s = SymInt::symbol("s");
    // Advancing s by 2 adds the constant 2 * INT64_MAX
    CHECK_THROWS_AS(
        (void)forwardDifference(SymInt { std::numeric_limits<std::int64_t>::max() } * s, s, noFacts(), /*Step=*/2), std::overflow_error
    );
}

TEST_CASE("Differencing under an environment agrees with the sort alone", "[musym][difference]")
{
    SymEnv const Env;
    SymInt const s = SymInt::symbol("s");

    checkEquals(forwardDifference(2 * s + 3, s, Env.rootScope()), SymInt { 2 });
    checkEquals(forwardDifference(power(s, 2), s, Env.rootScope(), /*Step=*/1, /*Order=*/2), SymInt { 2 });
}

TEST_CASE("Forward difference does not throw when facts make a shifted divisor zero", "[musym][difference]")
{
    // The facts set x to -1, so the shifted term divides by x + 1 = 0.
    auto const X = SymInt::symbol("x");
    for (auto const Effort : { Efforts::Low, Efforts::Medium })
        CHECK_NOTHROW(
            std::ignore = forwardDifference(
                divCeil(SymInt { 8 }, X), X, makeQueryFacts({ predicate("x == -1") }), 1, 1, ReasoningPolicy { .Effort = Effort }
            )
        );
}

}    // namespace musym::test
