// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/RangeAnalysis.hpp"

#include <array>
#include <optional>
#include <string_view>
#include <tuple>

#include <catch2/catch_all.hpp>

#include "musym/SymEnv.hpp"
#include "musym/SymPredicate.hpp"

#include "Inputs.hpp"

namespace musym::test
{
namespace
{

constexpr std::array AllEfforts { Efforts::Low, Efforts::Medium };

/// \brief The Medium effort, independent of the process default.
constexpr ReasoningPolicy MediumPolicy { .Effort = Efforts::Medium };

/// \brief One snapshot with an integer interval fact per symbol.
QueryFacts boundedAll(std::initializer_list<std::tuple<std::string, std::int64_t, std::int64_t>> Specs)
{
    SymPredicateList Predicates;
    Predicates.reserve(Specs.size() * 2);
    for (auto const& [Name, Lower, Upper] : Specs)
    {
        auto const Value = SymInt::symbol(Name);
        Predicates.push_back(Value >= SymInt { Lower });
        Predicates.push_back(Value <= SymInt { Upper });
    }
    return makeQueryFacts(std::move(Predicates));
}

/// \brief Conservative maximum of \p Expr under \p Facts, narrowed to int64. Fails the test on any error.
std::int64_t maxInt(std::string const& Expr, QueryFacts const& Facts, ReasoningPolicy const& Policy = {})
{
    auto const Result = rangeOf(integer(Expr), Facts, Policy).Upper;
    REQUIRE(Result.has_value());
    return *Result;
}

/// \brief Conservative minimum of \p Expr under \p Facts, narrowed to int64. Fails the test on any error.
std::int64_t minInt(std::string const& Expr, QueryFacts const& Facts)
{
    auto const Result = rangeOf(integer(Expr), Facts).Lower;
    REQUIRE(Result.has_value());
    return *Result;
}

}    // namespace

TEST_CASE("Range analysis computes exact and conservative integer maxima", "[musym][range]")
{
    auto const Facts = bounded("x", -3, 4);

    auto const Linear = rangeOf(integer("3*x + 2"), Facts).Upper;
    REQUIRE(Linear.has_value());
    CHECK(*Linear == 14);

    auto const Nonlinear = rangeOf(integer("x**2"), Facts).Upper;
    REQUIRE(Nonlinear.has_value());
    CHECK(*Nonlinear == 16);

    auto const Rounded = rangeOf(integer("floordiv(x + 1, 2)"), Facts).Upper;
    REQUIRE(Rounded.has_value());
    CHECK(*Rounded == 2);
}

TEST_CASE("Range analysis computes integer minima from the same interval", "[musym][range]")
{
    auto const Facts = bounded("x", -3, 4);

    auto const Linear = rangeOf(integer("3*x + 2"), Facts).Lower;
    REQUIRE(Linear.has_value());
    CHECK(*Linear == -7);

    auto const Negative = rangeOf(integer("-3*x + 2"), Facts).Lower;
    REQUIRE(Negative.has_value());
    CHECK(*Negative == -10);

    auto const Nonlinear = rangeOf(integer("x**2"), Facts).Lower;
    REQUIRE(Nonlinear.has_value());
    CHECK(*Nonlinear == 0);

    auto const Rounded = rangeOf(integer("floordiv(x + 1, 2)"), Facts).Lower;
    REQUIRE(Rounded.has_value());
    CHECK(*Rounded == -1);
}

TEST_CASE("rangeOf gives both bounds of a range in one query", "[musym][range]")
{
    auto const Facts = bounded("x", -3, 4);

    auto const Range = rangeOf(integer("3*x + 2"), Facts);
    CHECK(Range == Interval { .Lower = -7, .Upper = 14 });

    CHECK(rangeOf(SymInt { 5 }, noFacts()) == Interval { .Lower = 5, .Upper = 5 });
}

TEST_CASE("rangeOf under a scope sees the facts of the scope and its ancestors", "[musym][range]")
{
    auto const X = SymInt::symbol("x");
    SymEnv     Env;
    Env.addPredicate(X >= -3);
    auto const Scope = Env.createScope(Env.rootScope());
    Env.addPredicate(Scope, X <= 4);

    CHECK(rangeOf(3 * X + 2, Scope) == Interval { .Lower = -7, .Upper = 14 });
    CHECK(rangeOf(3 * X + 2, Scope) == rangeOf(3 * X + 2, Env.snapshot(Scope)));
    CHECK(rangeOf(3 * X + 2, Env.rootScope()) == Interval { .Lower = -7, .Upper = std::nullopt });
    CHECK(rangeOf(SymInt { 5 }, Scope) == Interval { .Lower = 5, .Upper = 5 });
}

TEST_CASE("rangeOf leaves out a bound that is not finite", "[musym][range]")
{
    auto const X = SymInt::symbol("x");

    CHECK(rangeOf(X, makeQueryFacts({ X >= SymInt { 0 } })) == Interval { .Lower = 0, .Upper = std::nullopt });
    CHECK(rangeOf(X, noFacts()) == Interval {});
}

TEST_CASE("Range analysis bounds mod", "[musym][range]")
{
    CHECK(maxInt("mod(x, 8)", bounded("x", 0, 100)) == 7);
    CHECK(minInt("mod(x, 8)", bounded("x", 0, 100)) == 0);
    CHECK(maxInt("mod(x, 8)", bounded("x", 0, 3)) == 3);

    CHECK(maxInt("mod(x, 8)", bounded("x", -100, -1)) == 7);
    CHECK(minInt("mod(x, 8)", bounded("x", -100, -1)) == 0);

    CHECK(maxInt("mod(x, y)", boundedAll({ { "x", 0, 100 }, { "y", 3, 5 } })) == 4);
}

TEST_CASE("Range analysis reports an unbounded symbol", "[musym][range]")
{
    // A symbol with no facts constrains nothing, so it is unbounded
    auto const Missing = rangeOf(SymInt::symbol("x"), makeQueryFacts({})).Upper;
    REQUIRE_FALSE(Missing.has_value());

    auto const X         = SymInt::symbol("x");
    auto const Unbounded = rangeOf(X, makeQueryFacts({ X >= SymInt { 0 } })).Upper;
    REQUIRE_FALSE(Unbounded.has_value());
}

TEST_CASE("Range analysis bounds linear and multi-symbol expressions", "[musym][range]")
{
    CHECK(maxInt("7", makeQueryFacts({})) == 7);

    CHECK(maxInt("a", bounded("a", 0, 10)) == 10);
    CHECK(maxInt("-a", bounded("a", 0, 10)) == 0);
    CHECK(maxInt("3*a + 2", bounded("a", -2, 4)) == 14);
    CHECK(maxInt("-3*a + 2", bounded("a", -2, 4)) == 8);

    CHECK(maxInt("2*a + 3*b - 5", boundedAll({ { "a", 0, 4 }, { "b", 1, 3 } })) == 12);
    CHECK(maxInt("a - b", boundedAll({ { "a", 0, 5 }, { "b", 2, 7 } })) == 3);
    CHECK(maxInt("-a - b", boundedAll({ { "a", 0, 5 }, { "b", 2, 7 } })) == -2);
}

TEST_CASE("Range analysis bounds nonlinear, min, and max expressions", "[musym][range]")
{
    CHECK(maxInt("a*b", boundedAll({ { "a", -2, 4 }, { "b", -3, 5 } })) == 20);
    CHECK(maxInt("max(0, b)", bounded("b", 0, 10)) == 10);
    CHECK(maxInt("max(0, b) + max(0, b)", bounded("b", 0, 10)) == 20);
    CHECK(maxInt("min(0, b)", bounded("b", 0, 10)) == 0);
    CHECK(maxInt("max(a, b)", boundedAll({ { "a", 1, 4 }, { "b", 3, 8 } })) == 8);
    CHECK(maxInt("min(a, b)", boundedAll({ { "a", 1, 4 }, { "b", 3, 8 } })) == 4);
    CHECK(maxInt("min(a, 5)", makeQueryFacts({ SymInt::symbol("a") >= SymInt { 0 } })) == 5);
    CHECK(minInt("max(a, 5)", makeQueryFacts({ SymInt::symbol("a") <= SymInt { 9 } })) == 5);

    // The rounding remainder lies in [0, 2), so with the product in [0, 20] the integer sum has the exact maximum 21.
    // Individual term bounds give 30.
    CHECK(maxInt("x - 2*floordiv(x, 2) + a*b", boundedAll({ { "x", 0, 10 }, { "a", 0, 4 }, { "b", 0, 5 } })) == 21);

    CHECK(maxInt("a**2", bounded("a", -3, 2)) == 9);
    CHECK(maxInt("a**3", bounded("a", -2, 3)) == 27);
    CHECK(maxInt("2*a**3", bounded("a", 0, 3)) == 54);
    CHECK(maxInt("(a + 1)**2", bounded("a", -2, 3)) == 16);
}

TEST_CASE("Range analysis folds abs about zero rather than transforming endpoints", "[musym][range]")
{
    // A literal argument folds before range analysis ever sees an abs node.
    CHECK(maxInt("abs(-7)", makeQueryFacts({})) == 7);
    CHECK(minInt("abs(-7)", makeQueryFacts({})) == 7);

    // Wholly non-negative and wholly non-positive intervals keep their width; the negative one reflects.
    CHECK(minInt("abs(a)", bounded("a", 2, 6)) == 2);
    CHECK(maxInt("abs(a)", bounded("a", 2, 6)) == 6);
    CHECK(minInt("abs(a)", bounded("a", -6, -2)) == 2);
    CHECK(maxInt("abs(a)", bounded("a", -6, -2)) == 6);

    // Straddling zero collapses the lower endpoint to 0 and takes the farther endpoint as the maximum.
    CHECK(minInt("abs(a)", bounded("a", -3, 4)) == 0);
    CHECK(maxInt("abs(a)", bounded("a", -3, 4)) == 4);
    CHECK(maxInt("abs(a)", bounded("a", -9, 4)) == 9);

    // An endpoint touching zero is not a straddle in the direction that stays on one side.
    CHECK(minInt("abs(a)", bounded("a", 0, 5)) == 0);
    CHECK(minInt("abs(a)", bounded("a", -5, 0)) == 0);

    // abs composes with the surrounding interval arithmetic rather than being treated as an atom.
    CHECK(maxInt("abs(a) + 1", bounded("a", -3, 4)) == 5);
    CHECK(maxInt("2*abs(a)", bounded("a", -3, 4)) == 8);
    CHECK(minInt("abs(a - 10)", bounded("a", 0, 4)) == 6);
}

TEST_CASE("Range analysis bounds abs from below even when its argument is unbounded", "[musym][range]")
{
    auto const A = SymInt::symbol("a");

    // |a| >= 0 holds for every a, so the lower endpoint survives an argument unbounded on both sides.
    auto const NoBounds = makeQueryFacts({});
    auto const Lower    = rangeOf(abs(A), NoBounds).Lower;
    REQUIRE(Lower.has_value());
    CHECK(*Lower == 0);

    // The upper endpoint needs both argument endpoints, so it stays unbounded.
    CHECK_FALSE(rangeOf(abs(A), NoBounds).Upper.has_value());

    // Bounded on one side only: a <= -4 gives |a| >= 4 while leaving the maximum unbounded.
    auto const AtMostNegFour = makeQueryFacts({ A <= SymInt { -4 } });
    auto const ReflectedLow  = rangeOf(abs(A), AtMostNegFour).Lower;
    REQUIRE(ReflectedLow.has_value());
    CHECK(*ReflectedLow == 4);
    CHECK_FALSE(rangeOf(abs(A), AtMostNegFour).Upper.has_value());
}

TEST_CASE("Range analysis bounds rounding expressions", "[musym][range]")
{
    CHECK(maxInt("floordiv(a + 1, 2)", bounded("a", 0, 9)) == 5);
    CHECK(maxInt("ceildiv(a, 3)", bounded("a", 0, 10)) == 4);

    CHECK(maxInt("floordiv(3*a + 1, 2)", bounded("a", -2, 4)) == 6);
    CHECK(maxInt("ceildiv(2*a - 1, 3)", bounded("a", -2, 5)) == 3);

    CHECK(maxInt("floordiv(a, 2)", bounded("a", -3, 3)) == 1);
    CHECK(maxInt("ceildiv(a, 2)", bounded("a", -3, 3)) == 2);

    CHECK(maxInt("2*a + 7", bounded("a", -3, -3)) == 1);
    CHECK(maxInt("max(a, 2)", bounded("a", 2, 2)) == 2);
    CHECK(maxInt("min(a, 2)", bounded("a", 2, 2)) == 2);
}

TEST_CASE("Range analysis bounds mixed multi-symbol expressions with nested operators", "[musym][range]")
{
    CHECK(
        maxInt(
            "max(2*a - b, min(c + 3, floordiv(d + 5, 2))) + ee",
            boundedAll({ { "a", 0, 1 }, { "b", 0, 1 }, { "c", 0, 1 }, { "d", 0, 1 }, { "ee", 0, 1 } })
        )
        == 4
    );
    CHECK(
        maxInt(
            "min(a*b + max(c, -d), ceildiv(f + 4, 3) + g)",
            boundedAll({ { "a", -1, 1 }, { "b", -1, 1 }, { "c", 0, 1 }, { "d", -1, 0 }, { "f", -1, 1 }, { "g", 0, 1 } })
        )
        == 2
    );
    CHECK(
        maxInt(
            "max(min(3*a + b*c, floordiv(d - ee + 5, 2)), h + i)",
            boundedAll({ { "a", 0, 1 }, { "b", 0, 1 }, { "c", 0, 1 }, { "d", 0, 1 }, { "ee", 0, 1 }, { "h", 0, 1 }, { "i", 0, 1 } })
        )
        == 3
    );
    CHECK(
        maxInt(
            "min(max(a - 2*b, c + d), floordiv(ee + 2*f + 9, 5)) + g",
            boundedAll({ { "a", 0, 1 }, { "b", 0, 1 }, { "c", 0, 1 }, { "d", 0, 1 }, { "ee", 0, 1 }, { "f", 0, 1 }, { "g", 0, 1 } })
        )
        == 3
    );
}

TEST_CASE("Range analysis cancels a repeated symbol through a max", "[musym][range]")
{
    // Distributing a sum over a max cancels the repeated symbol in each operand, so these two are tight.
    for (auto const Effort : AllEfforts)
    {
        INFO("effort " << static_cast<int>(Effort));
        ReasoningPolicy const Policy { .Effort = Effort };
        CHECK(maxInt("max(0, b) - b", bounded("b", 0, 10), Policy) == 0);
        CHECK(maxInt("max(0, b) - max(0, 2*b)", bounded("b", 0, 10), Policy) == 0);
    }
}

TEST_CASE("Range analysis finds exact maxima for correlated rounding remainders", "[musym][range]")
{
    CHECK(maxInt("ceildiv(a, 3) + ceildiv(8 - a, 3)", bounded("a", 0, 8)) == 4);
    CHECK(maxInt("256 + q - 128*floordiv(q, 128)", bounded("q", 1, 512)) == 383);

    // The maximum is 14, attained at k=1,l=10,m=8,n=5. Independent bounds give min at most 11 and `n - floor(n/2)`
    // at most 3.
    auto const Facts = boundedAll({ { "k", 1, 64 }, { "l", 0, 31 }, { "m", 2, 10 }, { "n", -5, 5 } });
    CHECK(maxInt("min(k + l, floordiv(m + 2*n + 15, 3)) + n - floordiv(n, 2)", Facts) == 14);
}

TEST_CASE("Range analysis transfers bounds across symbol equalities", "[musym][range]")
{
    auto const A     = SymInt::symbol("a");
    auto const B     = SymInt::symbol("b");
    auto const Facts = makeQueryFacts({ A == B, B == SymInt { 0 } });

    CHECK(maxInt("a", Facts) == 0);
}

TEST_CASE("Range analysis preserves cross-symbol predicates", "[musym][range]")
{
    auto Predicates = boundedAll({ { "x", 0, 8 }, { "y", 0, 8 } }).predicates();
    Predicates.push_back(SymInt::symbol("x") == SymInt::symbol("y"));
    auto const Facts = makeQueryFacts(std::move(Predicates));

    // The independent [0, 8] intervals give 8; the equality gives 0.
    CHECK(maxInt("x - y", Facts, MediumPolicy) == 0);
}

TEST_CASE("Range analysis bounds a min with one unbounded member", "[musym][range]")
{
    // min(x, 8 - x) has no lower bound for x >= 0; its maximum is 4, at x = 4.
    auto const Facts = makeQueryFacts({ SymInt::symbol("x") >= SymInt { 0 } });
    CHECK(maxInt("min(x, 8 - x)", Facts, MediumPolicy) == 4);
}

TEST_CASE("Range analysis bounds a nonlinear expression by interval arithmetic", "[musym][range]")
{
    // The interval product [0, 8] * [-4, 4] gives 32.
    CHECK(maxInt("x*(4 - x)", bounded("x", 0, 8)) == 32);
}

TEST_CASE("Conflicting facts decide no range, even of an unmentioned symbol", "[musym][range]")
{
    auto Predicates = bounded("x", 0, 8).predicates();
    Predicates.push_back(SymInt::symbol("y") >= SymInt { 5 });
    Predicates.push_back(SymInt::symbol("y") <= SymInt { 2 });
    auto const Facts = makeQueryFacts(std::move(Predicates));

    // The facts have no satisfying point. A scope snapshot collects only the facts connected to its query's symbols.
    auto const Maximum = rangeOf(SymInt::symbol("x"), Facts).Upper;
    REQUIRE_FALSE(Maximum.has_value());
}

TEST_CASE("Range analysis keeps correlated rounding terms tight", "[musym][range]")
{
    // For `x - c*round(x/c)`, `x` and its rounding term are correlated and bounded jointly.
    CHECK(maxInt("-x + 8*floordiv(x, 8)", bounded("x", 0, 100)) == 0);
    CHECK(maxInt("x - 8*ceildiv(x, 8)", bounded("x", 0, 100)) == 0);
    CHECK(maxInt("floordiv(x, 3) + floordiv(6 - x, 3)", bounded("x", 0, 6)) == 2);
}

TEST_CASE("Range analysis bounds divisions by a symbol", "[musym][range]")
{
    CHECK(maxInt("floordiv(a, b)", boundedAll({ { "a", 1, 10 }, { "b", 1, 10 } })) == 10);
    CHECK(maxInt("ceildiv(a, b)", boundedAll({ { "a", 1, 10 }, { "b", 1, 10 } })) == 10);

    CHECK(maxInt("ceildiv(1, k)", bounded("k", 1, 1024)) == 1);
    // ceildiv(1, k) is 1 here, so the first term vanishes.
    CHECK(maxInt("-min(0, (1 - ceildiv(1, k))*k) + k", bounded("k", 1, 1024)) == 1024);

    // The enclosing min and max bound a division by a divisor that may be zero.
    CHECK(maxInt("max(256, min(0, exactdiv(1, x)))", bounded("x", 0, 4)) == 256);
}

TEST_CASE("Range analysis bounds exact, negative and possibly zero divisors", "[musym][range]")
{
    CHECK(maxInt("exactdiv(a, b)", boundedAll({ { "a", 1, 10 }, { "b", 1, 10 } })) == 10);

    // floordiv(1, a) over [-4, -1] is -1.
    CHECK(maxInt("floordiv(1, a)", bounded("a", -4, -1)) == -1);

    // A division by zero is undefined, and ceildiv(1, q) is 1 at every other q.
    CHECK(
        maxInt("-(148864 + 512*min(0, (1 - ceildiv(1, query_len_session_0))*query_len_session_0))", bounded("query_len_session_0", 0, 256))
        == -148864
    );
}

TEST_CASE("Range analysis bounds a product with a reciprocal's rounding by its divisor", "[musym][range][!mayfail]")
{
    // The divisor k - 1 is -1 at k = 0, where the min is -2.
    // core weaker: the maximum is 256
    CHECK(maxInt("-min(0, (1 - ceildiv(1, k - 1))*(k - 1))", bounded("k", 0, 256)) == 2);

    // A divisor can depend on multiple symbols.
    // core weaker: the maximum is 3
    CHECK(maxInt("-min(0, (1 - ceildiv(1, x - y))*(x - y))", boundedAll({ { "x", 0, 1 }, { "y", 0, 1 } })) == 2);
}

TEST_CASE("Range analysis bounds truncate expressions", "[musym][range]")
{
    // `s` is a positive symbol in [1, 64].
    auto const Facts = makeQueryFacts(
        {
            SymInt::symbol("s") >= SymInt { 1 },
            SymInt::symbol("s") <= SymInt { 64 },
        }
    );
    CHECK(maxInt("8*truncdiv(s, 8)", Facts) == 64);
    CHECK(maxInt("truncdiv(-s, 8)", Facts) == 0);
}

TEST_CASE("Range analysis computes minima matching the negated maximum", "[musym][range]")
{
    CHECK(minInt("3*a + 2", bounded("a", -2, 4)) == -maxInt("-(3*a + 2)", bounded("a", -2, 4)));
    CHECK(
        minInt("a*b", boundedAll({ { "a", -2, 4 }, { "b", -3, 5 } })) == -maxInt("-(a*b)", boundedAll({ { "a", -2, 4 }, { "b", -3, 5 } }))
    );
    CHECK(minInt("max(a, b)", boundedAll({ { "a", 1, 4 }, { "b", 3, 8 } })) == 3);
    CHECK(minInt("min(a, b)", boundedAll({ { "a", 1, 4 }, { "b", 3, 8 } })) == 1);
    CHECK(minInt("floordiv(a + 1, 2)", bounded("a", 0, 9)) == 0);
    CHECK(minInt("a**2", bounded("a", -3, 2)) == 0);
}

TEST_CASE("Range analysis rejects unbounded and contradictory forms", "[musym][range]")
{
    // Missing facts for a free symbol.
    CHECK_FALSE(rangeOf(integer("a + 1"), bounded("b", 0, 1)).Upper.has_value());
    // Contradictory bounds (min > max) leave no admissible value.
    CHECK_FALSE(rangeOf(integer("a + 1"), bounded("a", 5, 2)).Upper.has_value());
}

TEST_CASE("Range analysis bounds an integer divisor that excludes zero", "[musym][range]")
{
    // 8 - mod(s, 8) lies in [1, 8], so the quotient is bounded without splitting s.
    CHECK(maxInt("floordiv(16, 8 - mod(s, 8))", bounded("s", 0, 5000)) == 16);
    CHECK(maxInt("floordiv(1, 1 - x + floordiv(x, 1))", bounded("x", 0, 10)) == 1);
}

TEST_CASE("Range analysis rejects results that overflow int64", "[musym][range]")
{
    auto const Huge = rangeOf(integer("a**20000"), bounded("a", 2, 2)).Upper;
    REQUIRE_FALSE(Huge.has_value());
}

TEST_CASE("A remainder by a symbolic positive divisor has a nonnegative minimum", "[musym][range]")
{
    // The expression is `Final + Loop * max(1 - Final, 0)` with
    //   A = 4*ceildiv(k, 4), S = min(128, A), Final = floordiv(mod(A, S), 4), Loop = exactdiv(S, 4).
    // The divisor S is symbolic but provably positive, so the remainder is in [0, S).
    std::string const A     = "4*ceildiv(k, 4)";
    std::string const S     = "min(128, " + A + ")";
    std::string const Final = "floordiv(mod(" + A + ", " + S + "), 4)";
    std::string const Loop  = "exactdiv(" + S + ", 4)";
    std::string const Count = Final + " + " + Loop + "*max(0, 1 - " + Final + ")";

    auto const Facts = bounded("k", 1, 8192);
    CHECK(minInt(Final, Facts) >= 0);
    CHECK(minInt(Loop, Facts) >= 0);
    CHECK(minInt(Loop + "*max(0, 1 - " + Final + ")", Facts) >= 0);
    CHECK(minInt(Count, Facts) >= 0);
}

TEST_CASE("Range analysis keeps the interval rules for roundings, remainders, min, max and products", "[musym][range]")
{
    // An unbounded end is std::nullopt.
    struct Row
    {
        char const*                 Facts;
        char const*                 Expr;
        std::optional<std::int64_t> Min;
        std::optional<std::int64_t> Max;
    };

    auto const Case = GENERATE(
        // Roundings and remainders keep their open endpoints: a remainder by 8 is in [0, 7], not [0, 8].
        Row { "S", "floordiv(s, 8)", 0, 72 },
        Row { "S", "ceildiv(-s, 8)", -72, 0 },
        Row { "S", "truncdiv(-s, 8)", -72, 0 },
        Row { "S", "mod(s, 8)", 0, 7 },
        Row { "S", "mod(t, 8)", 0, 7 },
        Row { "S", "mod(s, 1024)", 0, 576 },
        Row { "S", "mod(s, -8)", -7, 0 },
        Row { "S", "s - 8*floordiv(s, 8)", 0, 7 },
        Row { "S", "8*floordiv(s, 8) - s", -7, 0 },
        Row { "S", "8*ceildiv(s, 8) - s", 0, 7 },
        Row { "S", "s - 8*truncdiv(s, 8)", 0, 7 },
        Row { "S", "floordiv(s - 8*floordiv(s, 8), 2)", 0, 3 },
        Row { "S", "ceildiv(s - 8*floordiv(s, 8), 2)", 0, 4 },
        Row { "S", "truncdiv(8*floordiv(s, 8) - s, 2)", -3, 0 },
        Row { "S", "abs(s - 8*floordiv(s, 8) - 8)", 1, 8 },
        Row { "S", "abs(2*(s - 8*floordiv(s, 8)) - 8)", 0, 8 },
        Row { "S", "max(s - 8*floordiv(s, 8), 2)", 2, 7 },
        Row { "S", "min(s - 8*floordiv(s, 8), 8)", 0, 7 },
        Row { "S", "max(s - 8*floordiv(s, 8), 8)", 8, 8 },
        Row { "S", "floordiv(16, 8 - mod(s, 8))", 2, 16 },
        Row { "S", "256 + s - 128*floordiv(s, 128)", 256, 383 },
        // Min and max: one bounded operand bounds the side the other cannot leave open.
        Row { "R", "min(128, s)", 1, 128 },
        Row { "R", "max(128, s)", 128, 256 },
        Row { "R", "min(0, 4*floordiv(min(128, s), 4), 32*floordiv(min(128, s), 32))", 0, 0 },
        Row { "R", "min(128, r)", 0, 128 },
        Row { "R", "max(128, r)", 128, std::nullopt },
        Row { "R", "min(128, t)", std::nullopt, 128 },
        Row { "R", "max(128, t)", 128, std::nullopt },
        // Products: the hull of the ends' products; a factor pinned to zero pins the product.
        Row { "R", "s*(s - 128)", -32512, 32768 },
        Row { "R", "r*s", 0, std::nullopt },
        Row { "R", "(r - 1)*min(0, r)", 0, 0 },
        Row { "R", "max(0, s - 128)*min(1, max(0, s - 128))", 0, 128 },
        Row { "R", "s**2*(s - 128)", -8323072, 8388608 },
        // Divisors that keep their sign
        Row { "D", "mod(n, c) - c", -3, -1 },
        Row { "D", "ceildiv(1, p)", 1, 1 },
        Row { "D", "floordiv(4, p)", 0, 4 },
        Row { "D", "floordiv(1, q)", -1, -1 },
        Row { "D", "floordiv(1, u)", 0, 0 }
    );
    CAPTURE(Case.Facts, Case.Expr);
    auto const factsOf = [](std::string_view const Name)
    {
        if (Name == "S")
            return boundedAll({ { "s", 0, 576 } });
        if (Name == "R")
            return makeQueryFacts(
                { SymInt::symbol("s") >= SymInt { 1 }, SymInt::symbol("s") <= SymInt { 256 }, SymInt::symbol("r") >= SymInt { 0 } }
            );
        auto const N = SymInt::symbol("n");
        auto const C = SymInt::symbol("c");
        return makeQueryFacts(
            { N == SymInt { 3 },
              C >= SymInt { 2 },
              C <= SymInt { 3 },
              SymInt::symbol("p") >= SymInt { 1 },
              SymInt::symbol("p") <= SymInt { 8 },
              SymInt::symbol("q") >= SymInt { -8 },
              SymInt::symbol("q") <= SymInt { -2 },
              SymInt::symbol("u") >= SymInt { 2 } }
        );
    };
    auto const Facts      = factsOf(Case.Facts);
    auto const [Min, Max] = rangeOf(integer(Case.Expr), Facts);
    REQUIRE(Min.has_value() == Case.Min.has_value());
    REQUIRE(Max.has_value() == Case.Max.has_value());
    if (Case.Min)
        CHECK(*Min == *Case.Min);
    if (Case.Max)
        CHECK(*Max == *Case.Max);
}

}    // namespace musym::test
