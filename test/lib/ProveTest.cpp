// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/Prove.hpp"

#include <array>
#include <cstdint>
#include <limits>

#include <catch2/catch_all.hpp>

#include "musym/Canonicalize.hpp"
#include "musym/RangeAnalysis.hpp"
#include "musym/SymEnv.hpp"

#include "Inputs.hpp"
#include "Reasoning.hpp"

namespace musym::test
{
namespace
{

constexpr std::array AllEfforts { Efforts::Low, Efforts::Medium };

/// \brief The Medium effort, independent of the process default.
constexpr ReasoningPolicy MediumPolicy { .Effort = Efforts::Medium };

}    // namespace

TEST_CASE("Equality proof handles arithmetic identities and preserves unknowns", "[musym][prove]")
{
    auto const Facts = noFacts();

    CHECK((integer("(x + y) + z") == integer("x + (y + z)")).prove(Facts).isTrue());
    CHECK((integer("x + 1") == integer("x + 2")).prove(Facts).isFalse());
    CHECK((integer("x + 1") == integer("y + 1")).prove(Facts).isIndeterminate());
}

TEST_CASE("Equality proof expands distributed expressions before declining", "[musym][prove]")
{
    auto const Facts    = noFacts();
    auto const Factored = integer("64*(a+b+c+d)");
    auto const Expanded = integer("64*a + 64*b + 64*c + 64*d");

    CHECK((Factored == Expanded).prove(Facts).isTrue());
    CHECK((Factored != Expanded).prove(Facts).isFalse());
}

TEST_CASE("Predicate proof distinguishes strict and non-strict comparisons", "[musym][prove]")
{
    auto const Facts = noFacts();

    CHECK(prove(predicate("x <= x"), Facts).isTrue());
    CHECK(prove(predicate("x < x"), Facts).isFalse());
    CHECK(prove(predicate("x < x + 3"), Facts).isTrue());
    CHECK(prove(predicate("x + 3 <= x"), Facts).isFalse());
}

TEST_CASE("Min/max member bounds decide relations against one operand", "[musym][prove]")
{
    auto const Facts = noFacts();

    // A member of the min bounds it from above, and the shared term cancels once substituted.
    CHECK(prove(predicate("a + min(10, x, 256 - a) <= 256"), Facts).isTrue());
    CHECK(prove(predicate("min(1536, 128 + t) <= 1536"), Facts).isTrue());
    CHECK(prove(predicate("min(x, y) <= y"), Facts).isTrue());
    CHECK(prove(predicate("2*min(x, y) <= 2*y"), Facts).isTrue());
    CHECK(prove(predicate("-min(x, y) >= -x"), Facts).isTrue());
    CHECK(prove(predicate("max(0, x) >= x"), Facts).isTrue());
    CHECK(prove(predicate("a + max(x, 256 - a) >= 256"), Facts).isTrue());

    // One member never proves a strict bound, and an unrelated symbol proves nothing.
    CHECK(prove(predicate("min(x, y) < y"), Facts).isIndeterminate());
    CHECK(prove(predicate("min(x, y) <= z"), Facts).isIndeterminate());
    CHECK(prove(predicate("min(x, y) + 1 <= y"), Facts).isIndeterminate());

    // Every member bounds the min from below, so a fact on each member decides it.
    auto const Positive = makeQueryFacts({ predicate("x > 0"), predicate("y > 0") });
    CHECK(prove(predicate("min(x, y) > 0"), Positive, MediumPolicy).isTrue());
    CHECK(prove(predicate("max(x, y) > 0"), Positive, MediumPolicy).isTrue());
    CHECK(prove(predicate("min(x, y) > 0"), makeQueryFacts({ predicate("x > 0") })).isIndeterminate());
}

TEST_CASE("Min/max member bounds prefer strict bounds", "[musym][prove]")
{
    // min(x, y) - 3 has members x - 3 and y - 3; one is at most 0, the other below 0, in either order of the members.
    // The strict one decides min(x, y) < 3.
    using Bounds = std::pair<char const*, char const*>;
    for (auto const& [XBound, YBound] : { Bounds { "x <= 3", "y <= 2" }, Bounds { "x <= 2", "y <= 3" } })
    {
        INFO(XBound << ", " << YBound);
        auto const Facts = makeQueryFacts({ predicate("x >= 0"), predicate("y >= 0"), predicate(XBound), predicate(YBound) });
        for (auto const Effort : AllEfforts)
        {
            INFO("effort " << static_cast<int>(Effort));
            CHECK(signOf(integer("min(x, y) - 3"), Facts, { .Effort = Effort }) == Signs::Negative);
        }
    }
}

TEST_CASE("Predicate proof handles sign classes conservatively", "[musym][prove]")
{
    CHECK(prove(predicate("3 > 0"), noFacts()).isTrue());
    CHECK(prove(predicate("-3 < 0"), noFacts()).isTrue());
    CHECK(prove(predicate("0 == 0"), noFacts()).isTrue());

    auto const NonpositiveFacts = makeQueryFacts({ predicate("x <= 0") });
    CHECK(prove(predicate("x <= 0"), NonpositiveFacts).isTrue());
    CHECK(prove(predicate("x < 0"), NonpositiveFacts).isIndeterminate());
    CHECK(prove(predicate("x <= 0"), noFacts()).isIndeterminate());
}

TEST_CASE("Predicate proof consumes facts supplied through QueryFacts", "[musym][prove]")
{
    auto const Facts = makeQueryFacts({ predicate("x <= 8") });

    CHECK(prove(predicate("x <= 8"), Facts).isTrue());
    CHECK(prove(predicate("x > 8"), Facts).isFalse());
    CHECK(prove(predicate("x < 8"), Facts).isIndeterminate());
}

TEST_CASE("Parsed predicate proof covers all comparison directions", "[musym][prove]")
{
    auto const Facts = noFacts();

    CHECK(prove(predicate("4 < 8"), Facts).isTrue());
    CHECK(prove(predicate("8 > 4"), Facts).isTrue());
    CHECK(prove(predicate("4 <= 4"), Facts).isTrue());
    CHECK(prove(predicate("4 >= 4"), Facts).isTrue());

    // The difference is a constant regardless of x, so the relation is decidable without any bounds on x.
    CHECK(prove(predicate("x < x + 3"), Facts).isTrue());
    CHECK(prove(predicate("x + 3 > x"), Facts).isTrue());
    // A zero difference is strict-false but non-strict-true.
    CHECK(prove(predicate("x < x"), Facts).isFalse());
    CHECK(prove(predicate("x >= x"), Facts).isTrue());

    CHECK(prove(predicate("x < 8"), Facts).isIndeterminate());
    CHECK(prove(predicate("x >= 8"), Facts).isIndeterminate());

    auto const UpperBound = makeQueryFacts({ predicate("x <= 8") });
    CHECK(prove(predicate("x <= 8"), UpperBound).isTrue());
    CHECK(prove(predicate("x > 8"), UpperBound).isFalse());
    CHECK(prove(predicate("x < 8"), UpperBound).isIndeterminate());
}

TEST_CASE("Typed integer predicate proof covers static, symbolic, and fact-based comparisons", "[musym][prove]")
{
    auto const Facts = noFacts();

    CHECK(prove(integer("4") <= integer("8"), Facts).isTrue());
    CHECK(prove(integer("8") <= integer("4"), Facts).isFalse());
    CHECK(prove(integer("4") <= integer("4"), Facts).isTrue());
    // The difference is a constant regardless of x, so the relation is decidable without any bounds on x.
    CHECK(prove(integer("x") <= integer("x + 3"), Facts).isTrue());
    CHECK(prove(integer("x + 3") <= integer("x"), Facts).isFalse());
    // Strict: equal operands are not less-than.
    CHECK(prove(integer("x") < integer("x"), Facts).isFalse());
    CHECK(prove(integer("x + 3") > integer("x"), Facts).isTrue());
    CHECK(prove(integer("x") >= integer("x"), Facts).isTrue());
    CHECK(prove(integer("x") <= integer("8"), Facts).isIndeterminate());

    auto const UpperBound = makeQueryFacts({ predicate("x <= 8") });
    CHECK(prove(integer("x") <= integer("8"), UpperBound).isTrue());
    CHECK(prove(integer("x") > integer("8"), UpperBound).isFalse());

    auto const LowerBound = makeQueryFacts({ predicate("x >= 16") });
    CHECK(prove(integer("x") <= integer("8"), LowerBound).isFalse());
    CHECK(prove(integer("8") < integer("x"), LowerBound).isTrue());
}

TEST_CASE("Proof treats every symbol as an integer", "[musym][prove]")
{
    // floor(n) == n holds for an integer n.
    auto const Floor = integer("floor(n)");
    auto const N     = SymInt::symbol("n");

    SECTION("a scope without facts")
    {
        SymEnv const Env;
        CHECK((Floor == N).prove(Env.rootScope()).isTrue());
        CHECK(prove(Floor >= N, Env.rootScope()).isTrue());
    }

    SECTION("explicit facts")
    {
        CHECK((Floor == N).prove(noFacts()).isTrue());
    }
}

TEST_CASE("Equality proof uses one top-level fact snapshot for both expressions", "[musym][prove]")
{
    auto const Facts = makeQueryFacts({ predicate("x == 0"), predicate("y == 0") });

    CHECK((SymInt::symbol("x") == SymInt::symbol("y")).prove(Facts).isTrue());
}

TEST_CASE("signOf decides literals exactly", "[musym][prove]")
{
    auto const Facts = noFacts();
    clearReasoningCaches();

    CHECK(signOf(integer("7"), Facts) == Signs::Positive);
    CHECK(signOf(integer("-7"), Facts) == Signs::Negative);
    CHECK(signOf(integer("0"), Facts) == Signs::Zero);
    CHECK(signOf(integer("3 - 3"), Facts) == Signs::Zero);
    CHECK(signOf(integer("2**4"), Facts) == Signs::Positive);
    CHECK(detail::answerTableSizes().Canonical == 0);

    SymEnv Env;
    Env.addPredicate(*SymPredicate::parse("n > 0"));
    CHECK(signOf(integer("7"), Env.rootScope()) == Signs::Positive);
    CHECK(signOf(integer("-7"), Env.rootScope()) == Signs::Negative);
    CHECK(signOf(integer("n - n"), Env.rootScope()) == Signs::Zero);
    CHECK(detail::answerTableSizes().Canonical == 0);
}

TEST_CASE("partialOrder orders two values by the proven sign of their difference", "[musym][prove]")
{
    SymEnv Env;
    Env.addPredicate(*SymPredicate::parse("n > 0"));

    CHECK(partialOrder(integer("3"), integer("7"), Env.rootScope()) == std::partial_ordering::less);
    CHECK(partialOrder(integer("7"), integer("3"), Env.rootScope()) == std::partial_ordering::greater);
    CHECK(partialOrder(integer("n + 1"), integer("1 + n"), Env.rootScope()) == std::partial_ordering::equivalent);
    CHECK(partialOrder(integer("n"), integer("0"), Env.rootScope()) == std::partial_ordering::greater);

    // n - 1 is only known not to be negative, and m is unbounded, so neither pair is ordered
    CHECK(partialOrder(integer("n"), integer("1"), Env.rootScope()) == std::partial_ordering::unordered);
    CHECK(partialOrder(integer("m"), integer("0"), Env.rootScope()) == std::partial_ordering::unordered);

    // The difference needs the coefficient 2^63, outside the int64 range
    CHECK_THROWS_AS(partialOrder(integer("9223372036854775807*n"), integer("-n"), Env.rootScope()), std::overflow_error);
}

TEST_CASE("partialOrder gives the same order under a fact set as under a scope", "[musym][prove]")
{
    auto const Facts = makeQueryFacts({ predicate("n > 0") });

    CHECK(partialOrder(integer("3"), integer("7"), Facts) == std::partial_ordering::less);
    CHECK(partialOrder(integer("n + 1"), integer("1 + n"), Facts) == std::partial_ordering::equivalent);
    CHECK(partialOrder(integer("n"), integer("0"), Facts) == std::partial_ordering::greater);
    CHECK(partialOrder(integer("n"), integer("1"), Facts) == std::partial_ordering::unordered);
    CHECK(partialOrder(integer("n"), integer("0"), noFacts()) == std::partial_ordering::unordered);
    CHECK_THROWS_AS(partialOrder(integer("9223372036854775807*n"), integer("-n"), Facts), std::overflow_error);
}

TEST_CASE("partialOrder is not a comparator for sorting", "[musym][prove]")
{
    auto const Facts = makeQueryFacts({ predicate("n > 0") });

    // m is unordered with 0 and with n, while 0 is less than n, so `unordered` is not an equivalence relation.
    CHECK(partialOrder(integer("m"), integer("0"), Facts) == std::partial_ordering::unordered);
    CHECK(partialOrder(integer("m"), integer("n"), Facts) == std::partial_ordering::unordered);
    CHECK(partialOrder(integer("0"), integer("n"), Facts) == std::partial_ordering::less);
}

TEST_CASE("signOf distinguishes a strict sign from one that only excludes a side", "[musym][prove]")
{
    // Integrality alone states no sign, so a bare symbol is undecided.
    CHECK(signOf(SymInt::symbol("x"), noFacts()) == Signs::Indeterminate);

    CHECK(signOf(SymInt::symbol("x"), makeQueryFacts({ predicate("x > 0") })) == Signs::Positive);
    CHECK(signOf(SymInt::symbol("x"), makeQueryFacts({ predicate("x < 0") })) == Signs::Negative);
    CHECK(signOf(SymInt::symbol("x"), makeQueryFacts({ predicate("x == 0") })) == Signs::Zero);

    // A bound that leaves zero possible is reported as such rather than promoted to a strict sign. This is
    // the distinction a caller needs when zero and non-zero take different code paths.
    CHECK(signOf(SymInt::symbol("x"), makeQueryFacts({ predicate("x >= 0") })) == Signs::NonNegative);
    CHECK(signOf(SymInt::symbol("x"), makeQueryFacts({ predicate("x <= 0") })) == Signs::NonPositive);
}

TEST_CASE("signOf decides a symbol its bounds pin to one value", "[musym][prove]")
{
    // Opposing inequalities leave a single value, which settles the sign as firmly as an equality does.
    auto const PinnedToZero = makeQueryFacts({ predicate("x >= 0"), predicate("x <= 0") });
    CHECK(signOf(SymInt::symbol("x"), PinnedToZero) == Signs::Zero);

    auto const PinnedToFour = makeQueryFacts({ predicate("x >= 4"), predicate("x <= 4") });
    CHECK(signOf(SymInt::symbol("x"), PinnedToFour) == Signs::Positive);
    CHECK(signOf(integer("x - 4"), PinnedToFour) == Signs::Zero);

    // A two-sided bound that does not collapse still only excludes a side.
    auto const Between = makeQueryFacts({ predicate("x >= 0"), predicate("x <= 4") });
    CHECK(signOf(SymInt::symbol("x"), Between) == Signs::NonNegative);

    // The expression's own interval can close on zero even when the symbol in it stays free.
    auto const SmallX = makeQueryFacts({ predicate("x >= 0"), predicate("x <= 7") });
    CHECK(signOf(integer("floordiv(x, 8)"), SmallX) == Signs::Zero);
}

TEST_CASE("prove settles an equality against a symbol its bounds pin", "[musym][prove]")
{
    auto const Pinned = makeQueryFacts({ predicate("x >= 4"), predicate("x <= 4") });

    CHECK((SymInt::symbol("x") == 4).prove(Pinned).isTrue());
    CHECK((SymInt::symbol("x") == 5).prove(Pinned).isFalse());
}

TEST_CASE("signOf reasons in the integer domain like equality proof", "[musym][prove]")
{
    auto const Facts = noFacts();

    // truncate() is the identity on an integer, so the difference is exactly zero.
    CHECK(prove(predicate("x - truncate(x) == 0"), Facts).isTrue());
    CHECK((integer("x - truncate(x)") == integer("0")).prove(Facts).isTrue());
    CHECK(signOf(integer("x - truncate(x)"), Facts) == Signs::Zero);
    CHECK(signOf(integer("truncate(x) - x"), Facts) == Signs::Zero);
}

TEST_CASE("signOf propagates through arithmetic", "[musym][prove]")
{
    auto const Positive = makeQueryFacts({ predicate("x > 0") });

    CHECK(signOf(integer("x + 1"), Positive) == Signs::Positive);
    CHECK(signOf(integer("x - x"), Positive) == Signs::Zero);

    // Negation and scaling keep a strict bound strict.
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        CHECK(signOf(integer("-x"), Positive, { .Effort = Effort }) == Signs::Negative);
        CHECK(signOf(integer("2*x"), Positive, { .Effort = Effort }) == Signs::Positive);
    }

    // abs is non-negative for any argument, including one with no stated bounds at all.
    CHECK(signOf(abs(SymInt::symbol("y")), noFacts()) == Signs::NonNegative);
    CHECK(signOf(abs(integer("y - 3")), noFacts()) == Signs::NonNegative);
}

TEST_CASE("signOf bounds products of symbols by interval arithmetic", "[musym][prove]")
{
    // Tile offsets and extents contain products of symbolic sizes.
    auto const Facts = makeQueryFacts({ predicate("N >= 1"), predicate("T >= 1"), predicate("c >= 0"), predicate("j >= 0") });
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        ReasoningPolicy const Policy { .Effort = Effort };
        CHECK(signOf(integer("j + N*c"), Facts, Policy) == Signs::NonNegative);
        CHECK(signOf(integer("N + N*c"), Facts, Policy) == Signs::Positive);
        CHECK(signOf(integer("-(N*T)"), Facts, Policy) == Signs::Negative);
        CHECK(prove(predicate("0 <= j + N*c"), Facts, Policy).isTrue());
        // A factor that takes both signs leaves the product's sign indeterminate.
        CHECK(signOf(integer("N*(j - 3)"), Facts, Policy) == Signs::Indeterminate);
    }
}

TEST_CASE("signOf bounds a floor division by a symbolic divisor", "[musym][prove]")
{
    auto const Facts = makeQueryFacts({ predicate("N >= 1"), predicate("T >= 1") });
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        CHECK(signOf(integer("floordiv(6*N, T)"), Facts, { .Effort = Effort }) == Signs::NonNegative);
    }
}

TEST_CASE("A remainder stays below its symbolic divisor in a sum with that divisor", "[musym][prove]")
{
    // Independent bounds give c - mod(x, c) a lower bound of 1 - max(c); paired bounds give 1.
    auto const Facts = makeQueryFacts({ predicate("1 <= c"), predicate("c <= 10"), predicate("0 <= x"), predicate("1 <= b") });
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        ReasoningPolicy const Policy { .Effort = Effort };
        CHECK(prove(predicate("mod(x + 8, c) < c"), Facts, Policy).isTrue());
        CHECK(prove(predicate("c == mod(x + 3*c, c)"), Facts, Policy).isFalse());
        CHECK(signOf(integer("2*c - 2*mod(x, c)"), Facts, Policy) == Signs::Positive);
        // An unbounded divisor still works: only its positivity matters.
        CHECK(prove(predicate("b <= mod(2 + b, b)"), Facts, Policy).isFalse());
    }
}

TEST_CASE("A symbol and its square use quadratic bounds", "[musym][prove]")
{
    // Bounded apart, x - x**2 for x in [1, 6] spans [-35, 5]; as a parabola it spans [-30, 0].
    auto const Facts = makeQueryFacts({ predicate("1 <= x"), predicate("x <= 6"), predicate("1 <= j"), predicate("j <= 4") });
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        ReasoningPolicy const Policy { .Effort = Effort };
        CHECK(signOf(integer("x - x**2"), Facts, Policy) == Signs::NonPositive);
        CHECK(signOf(integer("x + min(0, -x**2)"), Facts, Policy) == Signs::NonPositive);
        CHECK(signOf(integer("3 + x**2 - 4*x"), Facts, Policy) == Signs::Indeterminate);
        // Intersect quadratic and remainder bounds for the same symbol.
        CHECK(prove(predicate("mod(8, j) <= j + j**2"), Facts, Policy).isTrue());
        // Quadratic bounds give [0, 21] for j + j**2 + 1 - mod(8, j); remainder bounds tighten this to [3, 21].
        CHECK(prove(predicate("mod(8, j) < j + j**2 + 1"), Facts, Policy).isTrue());
    }
}

TEST_CASE("Bounds of an integer-valued expression round to integers", "[musym][prove][!mayfail]")
{
    // Over the reals j - j**2 peaks at j = 1/2 with 1/4; at integers it never exceeds 0.
    auto const Facts = makeQueryFacts({ predicate("0 <= j"), predicate("j <= 6") });
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        ReasoningPolicy const Policy { .Effort = Effort };
        // core weaker: Indeterminate at both efforts; the range of j - j**2 is [-30, 6]
        CHECK(signOf(integer("j - j**2"), Facts, Policy) == Signs::NonPositive);
        // core weaker: Indeterminate at both efforts
        CHECK(prove(predicate("j <= j**2"), Facts, Policy).isTrue());
    }
}

TEST_CASE("Rounding up to a symbolic multiple adds less than the multiple", "[musym][prove]")
{
    // T*ceildiv(N, T) - N is the padding of N rounded up to a multiple of a symbolic tile size T.
    auto const Facts =
        makeQueryFacts({ predicate("1 <= T"), predicate("T <= 8"), predicate("N >= 1"), predicate("1 <= j"), predicate("j <= 4") });
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        ReasoningPolicy const Policy { .Effort = Effort };
        CHECK(signOf(integer("T*ceildiv(N, T) - N"), Facts, Policy) == Signs::NonNegative);
        CHECK(signOf(integer("N - T*floordiv(N, T)"), Facts, Policy) == Signs::NonNegative);
        CHECK(prove(predicate("T*ceildiv(N, T) - N < T"), Facts, Policy).isTrue());
        CHECK(prove(predicate("3 <= T*ceildiv(5, T)"), Facts, Policy).isTrue());
    }
}

TEST_CASE("A ceiling division by a symbol is bounded by interval products", "[musym][prove]")
{
    auto const Facts =
        makeQueryFacts({ predicate("1 <= T"), predicate("T <= 8"), predicate("N >= 1"), predicate("1 <= j"), predicate("j <= 4") });
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        // Multiplying the factors' intervals stays available where it is tighter.
        CHECK(signOf(integer("j*ceildiv(1 - max(T, j), j)"), Facts, { .Effort = Effort }) == Signs::NonPositive);
    }

    // With c = 1, c*ceildiv(N, 8) is 1 and 8*c*ceildiv(N, 8) is 8.
    auto const Pinned = makeQueryFacts({ predicate("1 <= c"), predicate("c <= 1"), predicate("1 <= N"), predicate("N <= 4") });
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        CHECK(rangeOf(integer("8*c*ceildiv(N, 8)"), Pinned, { .Effort = Effort }).Upper.value() == 8);
    }
}

TEST_CASE("Terms sharing a symbolic factor are bounded as one product", "[musym][prove]")
{
    // Term by term x - b*x spans [-71, 11]; as x*(1 - b) it spans [-60, 0].
    auto const Facts = makeQueryFacts(
        { predicate("1 <= x"), predicate("x <= 12"), predicate("1 <= b"), predicate("b <= 6"), predicate("T >= 1"), predicate("j >= 1") }
    );
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        ReasoningPolicy const Policy { .Effort = Effort };
        CHECK(signOf(integer("x - b*x"), Facts, Policy) == Signs::NonPositive);
        CHECK(prove(predicate("5 == x + min(0, -b*x)"), Facts, Policy).isFalse());
        CHECK(prove(predicate("j + min(0, -T*j) <= T"), Facts, Policy).isTrue());
    }
}

TEST_CASE("A sum distributes over a min or max to cancel shared terms", "[musym][prove]")
{
    // -j + max(min(6, j), j + j**2) is max(min(6, j) - j, j**2): the second operand alone makes it positive.
    auto const Facts = makeQueryFacts({ predicate("1 <= j"), predicate("j <= 11"), predicate("0 <= b"), predicate("b <= 10") });
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        ReasoningPolicy const Policy { .Effort = Effort };
        CHECK(signOf(integer("-j + max(min(6, j), j + j**2)"), Facts, Policy) == Signs::Positive);
        CHECK(prove(predicate("max(0, b) - b <= 0"), Facts, Policy).isTrue());
    }
}

TEST_CASE("Interval bounds use symbol ranges inferred from all linear facts", "[musym][prove]")
{
    // x >= 1 follows from x >= 0 and mod(x, 2) == 1, which no single fact states; then j*(1 - x) <= 0.
    auto const Facts = makeQueryFacts(
        { predicate("1 <= j"), predicate("j <= 13"), predicate("0 <= x"), predicate("x <= 9"), predicate("1 == mod(x, 2)") }
    );
    CHECK(signOf(integer("j + min(0, -j*x)"), Facts, MediumPolicy) == Signs::NonPositive);
    CHECK(prove(predicate("j - j*x <= 0"), Facts, MediumPolicy).isTrue());
}

TEST_CASE("Nonlinear bound facts tighten symbol intervals", "[musym][prove]")
{
    // c < T*j <= 12 implies c <= 11 for proof and range analysis.
    auto const Facts = makeQueryFacts(
        { predicate("1 <= T"), predicate("T <= 3"), predicate("1 <= j"), predicate("j <= 4"), predicate("0 <= c"), predicate("c < T*j") }
    );
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        ReasoningPolicy const Policy { .Effort = Effort };
        CHECK(prove(predicate("c <= 12"), Facts, Policy).isTrue());
        CHECK(signOf(integer("13 - c"), Facts, Policy) == Signs::Positive);
        CHECK(rangeOf(integer("c"), Facts, Policy).Upper.value() == 11);
    }
}

TEST_CASE("signOf splits a repeated symbol at its lowest value", "[musym][prove][!mayfail]")
{
    // At c = 0, the first operand is zero. At c >= 1, N*(1 - c) <= 0. Independent bounds miss this.
    auto const Facts = makeQueryFacts({ predicate("0 <= c"), predicate("c <= 3"), predicate("1 <= N"), predicate("N <= 4") });
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        // core weaker: Indeterminate at both efforts; the range of min(c, N - N*c) is [-8, 3]
        CHECK(signOf(integer("min(c, N - N*c)"), Facts, { .Effort = Effort }) == Signs::NonPositive);
    }
}

TEST_CASE("signOf splits a repeated symbol at its lowest integer value", "[musym][prove]")
{
    // 2*c >= 1 makes 1 the lowest integer c. min(4*c - 2, 5*N - 4*N*c) is negative from c = 2 on, but positive at
    // c = 1, so a split that skips c = 1 would claim NonPositive.
    auto const Facts = makeQueryFacts({ predicate("1 <= 2*c"), predicate("c <= 3"), predicate("1 <= N"), predicate("N <= 4") });
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        CHECK(signOf(integer("min(4*c - 2, 5*N - 4*N*c)"), Facts, { .Effort = Effort }) == Signs::Indeterminate);
    }
}

TEST_CASE("signOf takes facts from a SymEnv", "[musym][prove]")
{
    SymEnv Env;

    // A symbol without facts has no sign.
    CHECK(signOf(SymInt::symbol("n"), Env.rootScope()) == Signs::Indeterminate);

    Env.addPredicate(*SymPredicate::parse("n > 0"));
    CHECK(signOf(SymInt::symbol("n"), Env.rootScope()) == Signs::Positive);
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        CHECK(signOf(integer("-2*n"), Env.rootScope(), { .Effort = Effort }) == Signs::Negative);
    }
}

TEST_CASE("A tautological ceiling-clamped bound is provable", "[musym][prove]")
{
    // Rounding min(128, s) up to a multiple of 4 stays within 128.
    auto const Bound = predicate("4*ceildiv(min(128, s), 4) <= 128");
    CHECK(prove(Bound, noFacts()).isTrue());
}

TEST_CASE("An equality fact with a product decides quotients of the symbol it defines at every effort", "[musym][prove]")
{
    // s elements in a rows of b. The second fact list says nothing about the sign of a.
    auto const Rows   = makeQueryFacts({ predicate("s == a*b"), predicate("2 <= a"), predicate("mod(b, 32) == 0"), predicate("b <= 128") });
    auto const NoSign = makeQueryFacts({ predicate("s == a*b") });
    for (auto const Effort : { Efforts::Low, Efforts::Medium, Efforts::High })
    {
        INFO("effort " << static_cast<int>(Effort));
        ReasoningPolicy const Policy { .Effort = Effort };
        for (auto const& Facts : { Rows, NoSign })
        {
            CHECK(prove(predicate("floordiv(s, a) == b"), Facts, Policy).isTrue());
            CHECK(prove(predicate("ceildiv(s, a) == b"), Facts, Policy).isTrue());
            CHECK(prove(predicate("mod(s, a) == 0"), Facts, Policy).isTrue());
            CHECK(prove(predicate("c*s == a*b*c"), Facts, Policy).isTrue());
            CHECK(prove(predicate("floordiv(s, a) != b"), Facts, Policy).isFalse());
            CHECK(signOf(integer("floordiv(s, a) - b"), Facts, Policy) == Signs::Zero);
            auto const Remainder = rangeOf(integer("mod(s, a)"), Facts, Policy);
            CHECK(Remainder.Lower == 0);
            CHECK(Remainder.Upper == 0);
            CHECK(structurallyEqual(canonicalize(integer("floordiv(s, a) - b"), Facts, Policy), SymInt { 0 }));
            // A quotient with more than one value keeps its form.
            CHECK(structurallyEqual(canonicalize(integer("floordiv(s, a)"), Facts, Policy), integer("floordiv(s, a)")));
            CHECK(prove(predicate("floordiv(s, c) == b"), Facts, Policy).isIndeterminate());
        }
        // floordiv(s + 1, a) is b + floordiv(1, a), and the last quotient is 0 only for a divisor above 1.
        CHECK(prove(predicate("floordiv(s + 1, a) == b"), Rows, Policy).isTrue());
        CHECK(prove(predicate("floordiv(s + 1, a) == b"), NoSign, Policy).isIndeterminate());
    }
}

TEST_CASE("divides settles whole multiples, symbolically too", "[musym][prove]")
{
    SECTION("concrete values, both directions")
    {
        CHECK(divides(SymInt { 128 }, SymInt { 512 }, noScope()).isTrue());
        CHECK(divides(SymInt { 128 }, SymInt { 500 }, noScope()).isFalse());
        CHECK(divides(SymInt { 1 }, SymInt { 7 }, noScope()).isTrue());
        // A zero divisor divides nothing, rather than dividing by zero.
        CHECK(divides(SymInt { 0 }, SymInt { 512 }, noScope()).isFalse());
        CHECK(divides(SymInt { 0 }, SymInt { 0 }, noScope()).isFalse());
        CHECK(divides(SymInt { 2 }, SymInt { -std::numeric_limits<std::int64_t>::max() }, noScope()).isFalse());
    }

    SECTION("a symbolic multiple is decided without any bound on the symbol")
    {
        // The scope states no facts: an unbounded symbol is enough, because the question is structural rather than
        // about magnitude.
        CHECK(divides(SymInt { 128 }, integer("128*n"), noScope()).isTrue());
        CHECK(divides(SymInt { 128 }, integer("256*n"), noScope()).isTrue());
        CHECK(divides(SymInt { 256 }, integer("256*n + 256"), noScope()).isTrue());

        // ...and a symbolic divisor, in both directions.
        CHECK(divides(integer("n"), integer("4*n"), noScope()).isTrue());
        CHECK(divides(integer("4*n"), integer("n"), noScope()).isIndeterminate());

        CHECK(divides(integer("2*n"), SymInt { 7 }, noScope()).isFalse());
    }

    SECTION("the modulo spelling decides exactly the same cases")
    {
        // moduloSize is V - B*divFloor(V, B), so the two are one expression rearranged: divides() is the
        // readable spelling, not a more decidable one.
        for (auto const* Value : { "256*n", "128*n + 64", "n" })
        {
            auto const V = integer(Value);
            auto const B = SymInt { 128 };
            INFO("does 128 divide " << Value << "?");
            CHECK(divides(B, V, noScope()) == (moduloSize(V, B) == SymInt { 0 }).prove(noScope()));
        }
    }

    SECTION("a sign does not turn an exact division into a remainder")
    {
        // divFloor rounds towards minus infinity, so floor and ceil part ways on a negative operand unless
        // the division comes out exact -- which is the only case this may answer true.
        CHECK(divides(SymInt { -128 }, SymInt { 512 }, noScope()).isTrue());
        CHECK(divides(SymInt { 128 }, SymInt { -512 }, noScope()).isTrue());
        CHECK(divides(SymInt { -128 }, SymInt { -512 }, noScope()).isTrue());
        CHECK(divides(SymInt { -128 }, SymInt { 500 }, noScope()).isFalse());
        CHECK(divides(SymInt { 128 }, SymInt { -500 }, noScope()).isFalse());
    }

    SECTION("zero is a whole multiple of every divisor that is not zero itself")
    {
        CHECK(divides(SymInt { 128 }, SymInt { 0 }, noScope()).isTrue());

        // A symbolic divisor settles it once it is known not to be zero, which is what a caller reading the
        // answer as 'the mode boundary falls here' depends on.
        SymEnv NonZero;
        NonZero.addPredicate(predicate("n >= 1"));
        CHECK(divides(integer("n"), SymInt { 0 }, NonZero.rootScope()).isTrue());
        CHECK(divides(integer("n"), integer("4*n"), NonZero.rootScope()).isTrue());
    }

    SECTION("an undecidable case is Indeterminate, not false")
    {
        // Whether n divides 128 depends on n, so neither answer is provable -- and a caller deciding legality
        // has to be able to tell that apart from a definite no.
        CHECK(divides(integer("n"), SymInt { 128 }, noScope()).isIndeterminate());
    }
}

TEST_CASE("Rounding up to whole iterations brackets the extent", "[musym][prove]")
{
    // A loop of ceil(n / 128) iterations of 128 rows covers an n-row destination and less than one iteration past it.
    // The written region is spelled from the last counter value: 128 * (Steps - 1) + 128.
    auto const N       = SymInt::symbol("n");
    auto const Steps   = divFloor(N + SymInt { 127 }, SymInt { 128 });
    auto const Covered = SymInt { 128 } * (Steps - SymInt { 1 }) + SymInt { 128 };

    SECTION("the coverage reaches the extent and stays within one iteration of it")
    {
        SymEnv Env;
        Env.addPredicate(N >= SymInt { 1 });
        Env.addPredicate(N <= SymInt { 512 });
        CHECK((Covered >= N).prove(Env.rootScope(), MediumPolicy).isTrue());
        CHECK((Covered < N + SymInt { 128 }).prove(Env.rootScope()).isTrue());
    }

    SECTION("a zero minimum keeps both bounds")
    {
        SymEnv Env;
        Env.addPredicate(N >= SymInt { 0 });
        Env.addPredicate(N <= SymInt { 512 });
        CHECK((Covered >= N).prove(Env.rootScope(), MediumPolicy).isTrue());
        CHECK((Covered < N + SymInt { 128 }).prove(Env.rootScope()).isTrue());
    }

    SECTION("whole iterations below the extent do not reach it")
    {
        SymEnv Env;
        Env.addPredicate(N >= SymInt { 1 });
        Env.addPredicate(N <= SymInt { 512 });
        auto const Below = SymInt { 128 } * divFloor(N, SymInt { 128 });
        CHECK_FALSE((Below >= N).prove(Env.rootScope()).isTrue());
    }
}

TEST_CASE("Proof disproves equalities using divisibility and parity", "[musym][prove]")
{
    // Each difference takes both signs but is nonzero at every integer point satisfying the facts.
    SymEnv Env;
    for (auto const* Fact : { "0 <= j", "j <= 11", "1 <= b", "b <= 10", "1 <= N", "N <= 12", "0 == mod(N, 4)" })
        Env.addPredicate(predicate(Fact));
    auto const Scope = Env.rootScope();

    CHECK(prove(predicate("8*j == 1"), Scope, MediumPolicy).isFalse());
    CHECK(prove(predicate("8*j != 1"), Scope, MediumPolicy).isTrue());
    CHECK(prove(predicate("N == 3"), Scope, MediumPolicy).isFalse());

    // An equality that holds at some points and fails at others remains indeterminate.
    CHECK(prove(predicate("8*j == 16"), Scope, MediumPolicy).isIndeterminate());
    CHECK(prove(predicate("N == 4"), Scope, MediumPolicy).isIndeterminate());
}

TEST_CASE("Proof disproves an equality between a symbol and its doubled remainder", "[musym][prove][!mayfail]")
{
    // mod(2*b, 4) is 0 or 2, and b == 2 makes it 0.
    SymEnv Env;
    for (auto const* Fact : { "0 <= j", "j <= 11", "1 <= b", "b <= 10", "1 <= N", "N <= 12", "0 == mod(N, 4)" })
        Env.addPredicate(predicate(Fact));

    // core weaker: Indeterminate
    CHECK(prove(predicate("b == mod(2*b, 4)"), Env.rootScope(), MediumPolicy).isFalse());
}

TEST_CASE("Proving a predicate with contradictory facts does not throw", "[musym][prove]")
{
    SymEnv Env;
    Env.addPredicate(predicate("0 <= b"));
    auto const ContradictoryScope = Env.createScope(Env.rootScope());
    Env.addPredicate(ContradictoryScope, predicate("b < -9"));
    auto const Facts = makeQueryFacts({ predicate("0 <= b"), predicate("b < -9") });
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        CHECK_NOTHROW(prove(predicate("6 != abs(b)"), ContradictoryScope, ReasoningPolicy { .Effort = Effort }));
        CHECK_NOTHROW(prove(predicate("6 != abs(b)"), Facts, ReasoningPolicy { .Effort = Effort }));
    }
}

}    // namespace musym::test
