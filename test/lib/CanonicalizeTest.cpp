// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/Canonicalize.hpp"

#include <string>
#include <utility>

#include <catch2/catch_all.hpp>

#include "musym/Prove.hpp"
#include "musym/SymEnv.hpp"
#include "musym/SymPredicate.hpp"
#include "musym/core/Expr.hpp"

#include "CoreAccess.hpp"
#include "Inputs.hpp"
#include "Reasoning.hpp"

namespace musym::test
{

namespace
{

std::string canonicalizeText(std::string const& Text, SymPredicateList Predicates = {})
{
    return canonicalize(integer(Text), makeQueryFacts(std::move(Predicates))).toString();
}

/// Whether \p Value has no value at \p Point, which maps every free symbol of \p Value.
bool isUndefinedAt(SymInt const& Value, SymIntSubstitutionMap const& Point)
{
    auto const Substituted = substituteChecked(Value, Point);
    if (!Substituted.has_value())
        return Substituted.error().Kind == EvaluationErrorKinds::Undefined;
    // substituteChecked returns a static value unchanged, even an undefined one such as `mod(8, 0)`.
    auto const Evaluated = Substituted->evaluateExact();
    return !Evaluated.has_value() && Evaluated.error().Kind == EvaluationErrorKinds::Undefined;
}

}    // namespace

TEST_CASE("Mod nodes stay separate from surrounding arithmetic", "[musym][canonicalize]")
{
    auto const X = SymInt::symbol("x");

    CHECK(moduloSize(SymInt { 7 }, SymInt { 4 }).toString() == "3");
    CHECK(moduloSize(SymInt { -1 }, SymInt { 4 }).toString() == "3");
    CHECK(moduloSize(SymInt { 0 }, X).toString() == "0");

    CHECK((moduloSize(X, SymInt { 4 }) + X).toString() == "x + mod(x, 4)");

    CHECK(substitute(moduloSize(X, SymInt { 4 }), { { X, SymInt { 7 } } }).toString() == "3");
}

TEST_CASE("Integer-valued summands leave a rounding argument", "[musym][canonicalize]")
{
    // The remainder x - 32*floordiv(x, 32) in the argument folds to mod(x, 32) instead.
    CHECK(canonicalizeText("floor(x/4 - 8*floor(x/32))") == "floordiv(mod(x, 32), 4)");
    CHECK(canonicalizeText("ceiling(x/4 + 3*y)") == "3*y + ceildiv(x, 4)");

    CHECK(canonicalizeText("floor(x/4 + 1/2)") == "floordiv(x + 2, 4)");
    CHECK(canonicalizeText("truncate(x/4 + y)") == "truncdiv(x + 4*y, 4)");
}

TEST_CASE("Floor and mod terms cancel", "[musym][canonicalize]")
{
    CHECK(canonicalizeText("32*floor(x/32) + mod(x, 32)") == "x");
    CHECK(canonicalizeText("4*floor(x/4) + mod(x, 4)") == "x");

    CHECK(canonicalizeText("mod(x, 8) + y") == "y + mod(x, 8)");
}

TEST_CASE("Nested floor and mod terms cancel", "[musym][canonicalize][!mayfail]")
{
    // core weaker: keeps 4*floordiv(mod(e, 32), 4) + mod(e, 4) instead of folding it to mod(e, 32).
    CHECK(canonicalizeText("32*floor(x/32) + 4*floor(mod(x, 32)/4) + mod(x, 4)") == "x");
    CHECK(canonicalizeText("32*floor(min(128, q)/32) + 4*floor(mod(min(128, q), 32)/4) + mod(min(128, q), 4)") == "min(128, q)");
    CHECK(
        canonicalizeText(
            "32*floor(min(128, session_idx_len_q)/32) + 4*floor(mod(min(128, session_idx_len_q), 32)/4) + mod(min(128, session_idx_len_q), 4)"
        )
        == "min(128, session_idx_len_q)"
    );
}

TEST_CASE("Floor remainders fold to mod", "[musym][canonicalize]")
{
    CHECK(canonicalizeText("x - 128*floor(x/128)") == "mod(x, 128)");
    CHECK(canonicalizeText("-x + 128*floor(x/128)") == "-mod(x, 128)");
    CHECK(canonicalizeText("2*x + 3 - 4*floor((2*x + 3)/4)") == "mod(2*x + 3, 4)");

    CHECK(canonicalizeText("x - 128*floor(x/64)") == "x - 128*floordiv(x, 64)");
    CHECK(canonicalizeText("x + y - 128*floor(x/128)") == "y + mod(x, 128)");
    CHECK(canonicalizeText("x/4 - 8*floor(x/32)") == "exactdiv(mod(x, 32), 4)");
}

TEST_CASE("Parsed mod folds after substitution", "[musym][canonicalize]")
{
    auto const                  X = SymInt::symbol("split_offset");
    SymIntSubstitutionMap const Bucket { { X, SymInt { 170 } } };

    auto const Substituted = substitute(integer("min(1, mod(split_offset, 128)) + mod(split_offset, 128)"), Bucket);
    CHECK(Substituted.isStatic());
    CHECK(Substituted.toString() == "43");

    CHECK(substitute(integer("mod(split_offset, 128)"), Bucket).toString() == "42");
    CHECK(structurallyEqual(substitute(predicate("0 == mod(split_offset, 128)"), Bucket), SymPredicate::alwaysFalse()));
}

TEST_CASE("Canonicalization simplifies a mod node from the facts", "[musym][canonicalize]")
{
    CHECK(canonicalizeText("mod(x, 1)") == "0");
    CHECK(canonicalizeText("mod(4*x, 4)") == "0");
    CHECK(canonicalizeText("mod(4*x + 1, 4)") == "1");
    CHECK(canonicalizeText("mod(4*x + y, 4)") == "mod(y, 4)");
    CHECK(canonicalizeText("mod(x*y, y)") == "0");

    CHECK(canonicalizeText("mod(x, 4)") == "mod(x, 4)");
    // The common factor 2 leaves the mod.
    CHECK(canonicalizeText("mod(2*x, 4)") == "2*mod(x, 2)");

    auto const X       = SymInt::symbol("x");
    auto const InRange = makeQueryFacts({ X >= SymInt { 0 }, X <= SymInt { 3 } });
    auto const Mod     = integer("mod(x, 8)");
    CHECK(canonicalize(Mod, InRange).toString() == "x");

    auto const AtDivisor = makeQueryFacts({ X >= SymInt { 0 }, X <= SymInt { 8 } });
    CHECK(canonicalize(Mod, AtDivisor).toString() == "mod(x, 8)");
}

TEST_CASE("The end of a whole folded axis of symbolic size is the axis size", "[musym][canonicalize]")
{
    // The inner end of a folded axis is max(1, 1 + mod(-1, n)); n >= 1 fixes floordiv(-1, n) to -1.
    SymPredicateList const Facts { predicate("1 <= num_input_tokens"), predicate("num_input_tokens <= 136") };
    CHECK(canonicalizeText("max(1, 1 + mod(-1, num_input_tokens))", Facts) == "num_input_tokens");
    // An axis that can be empty keeps the remainder; the max goes, since the remainder is undefined at 0.
    auto const MaybeEmpty = makeQueryFacts({ predicate("0 <= section"), predicate("section <= 256") });
    CHECK(structurallyEqual(canonicalize(integer("max(1, 1 + mod(-1, section))"), MaybeEmpty), integer("mod(-1, section) + 1")));
}

TEST_CASE("The required input of a folded axis with an aligned counter keeps one remainder", "[musym][canonicalize]")
{
    // The required input of a 1024-axis folded by 512, with a counter that is a multiple of 128.
    SymPredicateList const Facts { predicate("0 <= T1"), predicate("T1 <= 896"), predicate("0 == mod(T1, 128)") };
    auto const             Query = makeQueryFacts(Facts);
    CHECK(structurallyEqual(
        canonicalize(integer("min(mod(-1 + max(0, min(1024, 128 + T1)), 512), mod(max(0, min(1024, T1)), 512))"), Query),
        integer("mod(T1, 512)")
    ));
    CHECK(structurallyEqual(
        canonicalize(integer("max(1 + mod(-1 + max(0, min(1024, 128 + T1)), 512), 1 + mod(max(0, min(1024, T1)), 512))"), Query),
        integer("mod(T1, 512) + 128")
    ));
}

TEST_CASE("Canonicalization treats every symbol as an integer", "[musym][canonicalize]")
{
    auto const Floor = integer("floor(n)");

    SECTION("a scope without facts")
    {
        SymEnv const Env;
        CHECK(canonicalize(Floor, Env.rootScope()).toString() == "n");
    }

    SECTION("a scope with a bound")
    {
        SymEnv Env;
        Env.addPredicate(SymInt::symbol("n") >= SymInt { 0 });
        CHECK(canonicalize(Floor, Env.rootScope()).toString() == "n");
    }

    SECTION("explicit facts")
    {
        CHECK(canonicalize(Floor, makeQueryFacts({})).toString() == "n");
    }
}

TEST_CASE("Canonicalization consumes immutable query facts", "[musym][canonicalize]")
{
    auto const X     = SymInt::symbol("x");
    auto const Facts = makeQueryFacts({ X >= SymInt { 0 } });

    CHECK(canonicalize(abs(X) - X, Facts).toString() == "0");
}

TEST_CASE("Sign classification canonicalizes before reasoning", "[musym][canonicalize]")
{
    CHECK(signOf(integer("truncate(truncate(x) - x)"), noFacts()) == Signs::Zero);
}

TEST_CASE("Fact-aware reasoning decides relational expressions", "[musym][canonicalize]")
{
    CHECK(canonicalizeText("abs(x)", { predicate("x >= 0") }) == "x");
    CHECK(predicate("abs(x) == x").toString() == "x == abs(x)");
    CHECK(predicate("abs(x) == x").prove(noFacts()).isIndeterminate());
    CHECK(predicate("abs(x) == x").prove(makeQueryFacts({ predicate("x >= 0") })).isTrue());
}

TEST_CASE("Fact-aware canonicalization substitutes a symbol its bounds pin", "[musym][canonicalize]")
{
    // An equality states the pin outright.
    CHECK(canonicalizeText("x + 1", { predicate("x == 4") }) == "5");
    // Opposing inequalities state the same thing, only indirectly.
    CHECK(canonicalizeText("x + 1", { predicate("x >= 4"), predicate("x <= 4") }) == "5");
    // The substitution reaches every occurrence, including ones under a function.
    CHECK(canonicalizeText("abs(x) + x", { predicate("x >= -3"), predicate("x <= -3") }) == "0");

    // A range that does not collapse leaves the symbol in place.
    CHECK(canonicalizeText("x + 1", { predicate("x >= 4"), predicate("x <= 5") }) == "x + 1");
}

TEST_CASE("A rounding whose range holds one integer folds to it", "[musym][canonicalize]")
{
    SymPredicateList const Small { predicate("x >= 0"), predicate("x <= 7") };

    // x/8 stays inside [0, 1) and (x + 9)/8 inside (1, 2]: each rounds the same way throughout.
    CHECK(canonicalizeText("floor(x/8)", Small) == "0");
    CHECK(canonicalizeText("ceiling((x + 9)/8)", Small) == "2");
    // A range that spans a rounding step keeps the rounding.
    CHECK(canonicalizeText("floor(x/4)", Small) == "floordiv(x, 4)");
}

TEST_CASE("A division by a bounded symbol folds through its reciprocal's range", "[musym][canonicalize]")
{
    // The shape a dynamic dimension produces: a tiling loop over `n` iterations divided by its own trip count.
    SymPredicateList const Positive { predicate("n >= 1"), predicate("n <= 1024") };

    // 1/n lands in [1/1024, 1], so its ceiling is 1 for every n in range and its floor is not pinned at all.
    CHECK(canonicalizeText("ceiling(1/n)", Positive) == "1");
    CHECK(canonicalizeText("floor(1/n)", Positive) == "floordiv(1, n)");
    // (n - 1)/n is 1 - 1/n, so flooring it is zero across the range -- and so is rounding the start of a
    // tile down to a multiple of the trip count.
    CHECK(canonicalizeText("floor((n - 1)/n)", Positive) == "0");
    CHECK(canonicalizeText("2048*floor(min(0, n*(1 - ceiling(1/n))))", Positive) == "0");

    // 1/n diverges at zero, so a range around it pins nothing.
    SymPredicateList const Straddling { predicate("n >= -4"), predicate("n <= 4") };
    CHECK(canonicalizeText("ceiling(1/n)", Straddling) == "ceildiv(1, n)");
    // A positive divisor puts 1/n in (0, 1], so its ceiling is 1 without an upper bound on n.
    CHECK(canonicalizeText("ceiling(1/n)", { predicate("n >= 1") }) == "1");
}

TEST_CASE("A division by a negative bounded symbol folds through its reciprocal's range", "[musym][canonicalize]")
{
    // Negative divisors round the other way: 1/n covers [-1/2, -1/4] for n in [-4, -2].
    SymPredicateList const Negative { predicate("n >= -4"), predicate("n <= -2") };
    CHECK(canonicalizeText("ceiling(1/n)", Negative) == "0");
    CHECK(canonicalizeText("floor(1/n)", Negative) == "-1");
}

TEST_CASE("A ceiling of a positive value at most 1 folds from its sign and one bound", "[musym][canonicalize]")
{
    // 1/n lies in (0, 1] for every n >= 1, so its ceiling is 1 without an upper bound on n.
    CHECK(integer("ceiling(1/n)").simplify(makeQueryFacts({ predicate("n >= 1") })).toString() == "1");
}

TEST_CASE("Fact-aware canonicalization keeps the simpler of two equal min/max operands", "[musym][canonicalize]")
{
    // floor(x/8) is zero across the whole range, so the operands are interchangeable and pruning may drop
    // either one. The survivor must not depend on which side it sits on.
    SymPredicateList const Small { predicate("x >= 0"), predicate("x <= 7") };

    CHECK(canonicalizeText("min(0, floor(x/8))", Small) == "0");
    CHECK(canonicalizeText("min(floor(x/8), 0)", Small) == "0");
    CHECK(canonicalizeText("max(0, floor(x/8))", Small) == "0");
    CHECK(canonicalizeText("max(floor(x/8), 0)", Small) == "0");
}

TEST_CASE("An integer between strict bounds is pinned", "[musym][canonicalize]")
{
    CHECK(canonicalizeText("x + 1", { predicate("x > 3"), predicate("x < 5") }) == "5");
}

TEST_CASE("Relational bounds remove a proper fraction's floor", "[musym][canonicalize]")
{
    // 0 <= y < x puts y/x in [0, 1). Interval bounds cannot prove this because x and y are each unbounded above.
    SymPredicateList const Facts { predicate("y >= 0"), predicate("y < x") };

    CHECK(canonicalizeText("floor(y/x)", Facts) == "0");
    CHECK(canonicalizeText("floor(1 + y/x)", Facts) == "1");
    CHECK(canonicalizeText("floor((x + y)/x)", Facts) == "1");
}

TEST_CASE("A divisibility fact removes the rounding of a multiple", "[musym][canonicalize]")
{
    // A rounded quotient never becomes an exact division, but its multiple by the divisor is the dividend.
    CHECK(canonicalizeText("floor(x/4)", { predicate("mod(x, 4) == 0") }) == "floordiv(x, 4)");
    CHECK(canonicalizeText("4*floor(x/4)", { predicate("mod(x, 4) == 0") }) == "x");
}

TEST_CASE("Fact-aware canonicalization drops abs over a provably signed argument", "[musym][canonicalize]")
{
    SECTION("a bare symbol takes its sign from the facts")
    {
        CHECK(canonicalizeText("abs(x)", { predicate("x >= 0") }) == "x");
        CHECK(canonicalizeText("abs(x)", { predicate("x <= 0") }) == "-x");
        CHECK(canonicalizeText("abs(-2 * x)", { predicate("x >= 0") }) == "2*x");
    }

    SECTION("an offset argument takes its sign from interval bounds")
    {
        CHECK(canonicalizeText("abs(x - 5)", { predicate("x >= 5") }) == "x - 5");
        CHECK(canonicalizeText("abs(x - 5)", { predicate("x <= 3") }) == "-x + 5");
    }

    SECTION("the argument is normalized before its sign is queried")
    {
        // The min collapses to `x` first, which the facts then prove nonnegative.
        CHECK(canonicalizeText("abs(min(x, x + y))", { predicate("x >= 0"), predicate("y > 0") }) == "x");
    }

    SECTION("an argument of unknown sign keeps the abs")
    {
        CHECK(canonicalizeText("abs(x)") == "abs(x)");
        CHECK(canonicalizeText("abs(x - 5)", { predicate("x >= 0") }) == "abs(x - 5)");
    }
}

TEST_CASE("Fact-aware canonicalization removes dominated max operands", "[musym][canonicalize]")
{
    CHECK(canonicalizeText("max(x, y)", { predicate("x < 10"), predicate("y >= 10") }) == "y");
}

TEST_CASE("Fact-aware canonicalization removes dominated min operands", "[musym][canonicalize]")
{
    CHECK(canonicalizeText("min(x, x + y)", { predicate("y > 0") }) == "x");
}

TEST_CASE("Fact-aware canonicalization prunes min/max operands bounded through a nested min", "[musym][canonicalize]")
{
    // Bounds built from a length capped at 128 and rounded down to multiples of 4 and of 32
    SymPredicateList const Kv { predicate("kv_len >= 1"), predicate("kv_len <= 256") };

    CHECK(canonicalizeText("min(0, 4*floor(min(128, kv_len)/4), 32*floor(min(128, kv_len)/32))", Kv) == "0");
    CHECK(canonicalizeText("max(0, min(128, kv_len))", Kv) == "min(128, kv_len)");
    CHECK(canonicalizeText("128 - min(0, max(min(128, kv_len), min(0, 4*floor(min(128, kv_len)/4))))", Kv) == "128");
}

TEST_CASE("Cached sign answers do not cross fact snapshots", "[musym][canonicalize]")
{
    SECTION("a min/max with many operands reduces to one")
    {
        // Eight operands, so the pruner compares many pairs and repeats most of the comparisons.
        SymPredicateList const Positive { predicate("y > 0") };
        CHECK(canonicalizeText("min(x, x + y, x + 2*y, x + 3*y, x + 4*y, x + 5*y, x + 6*y, x + 7*y)", Positive) == "x");
        CHECK(canonicalizeText("max(x, x + y, x + 2*y, x + 3*y, x + 4*y, x + 5*y, x + 6*y, x + 7*y)", Positive) == "x + 7*y");
    }

    SECTION("the same expression follows the facts it is given")
    {
        CHECK(canonicalizeText("max(x, y)", { predicate("x < 10"), predicate("y >= 10") }) == "y");
        CHECK(canonicalizeText("max(x, y)", { predicate("x >= 10"), predicate("y < 10") }) == "x");
    }
}

TEST_CASE("Canonicalization applies min/max absorption", "[musym][canonicalize]")
{
    CHECK(canonicalizeText("max(a, min(a, b))") == "a");
    CHECK(canonicalizeText("min(a, max(a, b))") == "a");
}

TEST_CASE("Integer-domain rounding functions collapse integer-valued arguments", "[musym][canonicalize]")
{
    std::string const Remainder = "n - 128*floor((1/128)*n)";
    CHECK(canonicalizeText("floor(" + Remainder + ")") == "mod(n, 128)");
    CHECK(canonicalizeText("ceiling(" + Remainder + ")") == "mod(n, 128)");
    CHECK(canonicalizeText("truncate(" + Remainder + ")") == "mod(n, 128)");
}

TEST_CASE("Integer-domain rounding functions collapse a min/max argument", "[musym][canonicalize]")
{
    std::string const Expected = "min(128, n)";
    CHECK(canonicalizeText("floor(" + Expected + ")") == Expected);
    CHECK(canonicalizeText("ceiling(" + Expected + ")") == Expected);
    CHECK(canonicalizeText("truncate(" + Expected + ")") == Expected);

    std::string const Nested = "min(128, max(0, m + n))";
    CHECK(canonicalizeText("ceiling(" + Nested + ")") == Nested);
}

TEST_CASE("Canonicalization simplifies affine floor forms", "[musym][canonicalize]")
{
    CHECK(canonicalizeText("floor((32768 + 512 * slice_start) / 16)") == "32*slice_start + 2048");
    CHECK(canonicalizeText("floor((-256 * base + 256 * (base + offset_1 + offset_2)) / 16)") == "16*offset_1 + 16*offset_2");
    CHECK(
        canonicalizeText("floor(16 * (section_0 + max(0, -section_0 + min(0, section_0 + section_1))))")
        == "16*section_0 + 16*max(0, -section_0 + min(0, section_0 + section_1))"
    );
}

TEST_CASE("A fractional offset moves outside a floor or ceiling", "[musym][canonicalize]")
{
    // A loop counter is integral but undeclared, so a fractional constant in the same sum used to trap it.
    CHECK(canonicalizeText("floor(depth + 2/7)") == "depth");
    CHECK(canonicalizeText("floor(depth + 9/7)") == "depth + 1");
    CHECK(canonicalizeText("ceiling(7/8 - depth)") == "-depth + 1");
    CHECK(canonicalizeText("floor(2*depth + 1/8)") == "2*depth");

    // Truncate is excluded: it rounds toward zero, so a shift changes which way the remainder rounds.
    CHECK(canonicalizeText("truncate(depth + 2/7)") == "truncdiv(7*depth + 2, 7)");
}

TEST_CASE("A tile iterator stride over a loop counter folds to its constant", "[musym][canonicalize]")
{
    // The stride is constant across the loop over `depth`, but only once the fractional offsets leave their
    // floors -- until then the counter stays in the expression and the stride is not a literal.
    CHECK(
        canonicalizeText("ceiling(2*floor(448*floor(2/7 + depth) + 64*min(9 - 7*floor(9/7 + depth), 2 - 7*floor(2/7 + depth))))") == "256"
    );
    CHECK(
        canonicalizeText("ceiling(2*floor(256*floor(1/8 + depth) + 32*min(1 - 8*floor(1/8 + depth), -7 + 8*ceiling(7/8 - depth))))") == "64"
    );
}

TEST_CASE("An exactly-divisible divFloor loses its floor", "[musym][canonicalize]")
{
    // Construction already removes the floor of an exact multiple.
    auto const N = SymInt::symbol("n");

    CHECK(divFloor(N * 128, 128).toString() == "n");
    CHECK(canonicalize(divFloor(N * 128, 128), makeQueryFacts({})).toString() == "n");
    CHECK(max(divFloor(N * 128, 128), 0).toString() == "max(0, n)");
}

TEST_CASE("Equality facts collapse symbolic sums to concrete bounds", "[musym][canonicalize]")
{
    auto const Equality = predicate("a + b + c + d == 256");
    CHECK(canonicalizeText("a + b + c + d", { Equality }) == "256");
    CHECK(canonicalizeText("a + b + c + d + 10", { Equality }) == "266");
}

TEST_CASE("Equality facts preserve uncovered symbols in symbolic sums", "[musym][canonicalize][!mayfail]")
{
    // core weaker: keeps a + b + extra under a + b == 64.
    CHECK(canonicalizeText("a + b + extra", { predicate("a + b == 64") }) == "extra + 64");
}

TEST_CASE("Multiple equality facts chain across a symbolic sum", "[musym][canonicalize]")
{
    CHECK(canonicalizeText("a + b + c", { predicate("a == 5"), predicate("b + c == 5") }) == "10");
}

TEST_CASE("Canonicalization collapses exact truncate fractional-part identities", "[musym][canonicalize]")
{
    CHECK(canonicalizeText("truncate(truncate(x) - x)") == "0");
    CHECK(canonicalizeText("truncate(x - truncate(x))") == "0");
    CHECK(canonicalizeText("truncate(floor(x) - x)") == "0");
    CHECK(canonicalizeText("truncate(ceiling(x) - x)") == "0");
    CHECK(canonicalizeText("truncate(x - ceiling(x))") == "0");
}

TEST_CASE("Canonicalization collapses a scaled truncate fractional-part identity", "[musym][canonicalize][!mayfail]")
{
    // core weaker: keeps truncdiv(-x + 8*truncdiv(x, 8), 8).
    CHECK(canonicalizeText("truncate((-1/8)*x + truncate((1/8)*x))") == "0");
}

TEST_CASE("Canonicalization bounds truncate remainder guards without facts", "[musym][canonicalize][!mayfail]")
{
    // core weaker: expands the product of the remainder and its guard and keeps the min.
    CHECK(canonicalizeText("min(1024, 128 + (-x + 8*truncate((1/8)*x))*max(0, 129 - max(0, 1024 + x - 8*truncate((1/8)*x))))") == "128");
}

TEST_CASE("Integer canonicalization bounds truncate remainder products", "[musym][canonicalize][!mayfail]")
{
    // core weaker: expands the product of the remainder and its guard and keeps the min.
    CHECK(canonicalizeText("min(1024, 1024 + (-x + 8*truncate((1/8)*x))*max(0, 1 - x + 8*truncate((1/8)*x))) - 896") == "128");
}

TEST_CASE("A product of symbolic factors still lets the terms around it fold", "[musym][canonicalize]")
{
    // A total clamped at zero times a trip count of at most one is non-negative by the interval rules alone.
    SymPredicateList const Lengths { predicate("s >= 1"), predicate("s <= 640") };
    std::string const      Clamped =
        "min(128, max(-128 + 128*floor(s/128), 128 + max(0, 128*(-1 + floor(s/128)))*min(1, max(0, -128 + 128*floor(s/128)))))";
    CHECK(canonicalizeText(Clamped, Lengths) == "128");
}

TEST_CASE("Caller-supplied preconditions constrain scoped canonicalization", "[musym][canonicalize][scope]")
{
    SymEnv const Env;
    auto const   Scope = Env.rootScope();
    auto const   N     = SymInt::symbol("n");

    auto const             Floor = integer("floor(n)");
    SymPredicateList const AtLeastTwo { N >= SymInt { 2 } };

    SECTION("the preconditions constrain canonicalization")
    {
        auto const Clamped = max(N, SymInt { 2 });
        CHECK(Clamped.simplify(Scope).toString() == "max(2, n)");
        CHECK(Clamped.simplify(Scope, AtLeastTwo).toString() == "n");
    }

    SECTION("an empty precondition list is equivalent to the scoped query")
    {
        // Spelled out because a bare `{}` is ambiguous against the policy overload.
        CHECK(structurallyEqual(Floor.simplify(Scope, SymPredicateList {}), Floor.simplify(Scope)));
    }
}

TEST_CASE("Integer canonicalization collapses logical partition count expressions", "[musym][canonicalize][!mayfail]")
{
    // core weaker: expands the product of the remainder and its guard and keeps the min and the ceiling.
    CHECK(canonicalizeText("ceiling((1/16)*min(128, 128 + (-x + 4*truncate((1/4)*x))*max(0, 1 - x + 4*truncate((1/4)*x))))") == "8");
}

TEST_CASE("Integer canonicalization collapses reduction-size guard expressions", "[musym][canonicalize][!mayfail]")
{
    // core weaker: expands the product of the remainder and its guard and keeps the min.
    CHECK(canonicalizeText("min(128, 128 + (-x + 4*truncate((1/4)*x))*max(0, 1 - x + 4*truncate((1/4)*x)))") == "128");
}

TEST_CASE("min/max factor a shared additive term: min(a + k, b + k) == k + min(a, b)", "[musym][canonicalize]")
{
    CHECK(canonicalizeText("min(c + s, c + 128) - (c + min(s, 128))") == "0");
    CHECK(canonicalizeText("max(c + s, c + 128) - (c + max(s, 128))") == "0");

    // Two shared terms, reordered differently in each operand: both "a" and "b" factor out regardless of position.
    CHECK(canonicalizeText("max(a + 128 + b, b + a + x) - (a + b + max(128, x))") == "0");

    // A difference of scaled floors over the shared term `c` is an integer, so it equals its own floor.
    std::string const Axis = "floor((-1/4)*c + (1/4)*min(c + s, c + 128)) - 8*floor((-1/32)*c + (1/32)*min(c + s, c + 128))";
    CHECK(canonicalizeText("(" + Axis + ") - floor(" + Axis + ")") == "0");
}

TEST_CASE("min/max factoring cancels the shared term structurally, without expanding a compact residual operand", "[musym][canonicalize]")
{
    // A residual operand with compact distributive structure (a power of a sum) must survive factoring
    // unexpanded: only the shared term "c" is cancelled, "(a + b)**5" is never multiplied out. Construction expands
    // powers up to 4, so the exponent is 5.
    std::string const Result = canonicalizeText("min(c + (a + b)**5, c + 128)");
    CHECK(Result.find("(a + b)**5") != std::string::npos);
    CHECK(Result.find("a**5") == std::string::npos);
}

TEST_CASE("Equality facts between symbolic expressions simplify", "[musym][canonicalize][!shouldfail]")
{
    // TODO: the facts state x + y - z == 0, but the simplifier cannot use an equality between symbolic expressions as
    // a rewrite. Facts currently provide bounds, signs, integrality, or literal symbol values.
    // z >= 1 excludes undefined 0/0 when z == 0.
    auto const Facts = makeQueryFacts({ predicate("x + y == z"), predicate("z >= 1") });
    CHECK(integer("(x + y)/z").simplify(Facts).toString() == "1");
}

TEST_CASE("Canonicalization is a fixed point", "[musym][canonicalize]")
{
    // Canonicalizes `Text` twice with caches cleared between calls. This prevents the second call from reusing the
    // first result and checks that the two results are structurally equal.
    auto const FixedPoint = [](std::string const& Text, QueryFacts const& Facts)
    {
        auto const Expr = integer(Text);
        clearReasoningCaches();
        auto const Once = canonicalize(Expr, Facts);
        clearReasoningCaches();
        auto const Twice = canonicalize(Once, Facts);
        CHECK(structurallyEqual(Once, Twice));
        return Once.toString();
    };
    auto const EmptyFacts = makeQueryFacts({});

    SECTION("a quotient whose numerator holds its divisor")
    {
        auto const Relational = makeQueryFacts({ predicate("y >= 0"), predicate("y < x") });
        CHECK(FixedPoint("floor((x + y)/x)", Relational) == "1");
        CHECK(FixedPoint("floor((y + x)/x)", Relational) == "1");
        CHECK(FixedPoint("floor(1 + y/x)", Relational) == "1");
        CHECK(FixedPoint("2 + floor((x + y)/x)", Relational) == "3");
        CHECK(FixedPoint("min(x, 1 + floor((x + y)/x))", Relational) == "min(2, x)");
    }

    SECTION("a rounding whose expanded argument is integral")
    {
        auto const Bounded = makeQueryFacts({ predicate("slice_start >= 0"), predicate("slice_start <= 896") });
        CHECK(FixedPoint("floor(32*(2 + slice_start))", Bounded) == "32*slice_start + 64");
        CHECK(FixedPoint("floor(2*(32 + 16*slice_start))", Bounded) == "32*slice_start + 64");
        CHECK(FixedPoint("floor(16*floor(4 + 2*slice_start))", EmptyFacts) == "32*slice_start + 64");
    }

    SECTION("nested rounding, modulo, and min/max")
    {
        CHECK(FixedPoint("floor(128*floor(x))", EmptyFacts) == "128*x");
        CHECK(FixedPoint("80 + 128*floor(min(n, 8*floor((1/8)*n)))", EmptyFacts) == "1024*floordiv(n, 8) + 80");
        // Checks stability only; the form of this result is not pinned.
        FixedPoint("floor((1/128)*(n - mod(n, 128)))", EmptyFacts);
        CHECK(FixedPoint("mod(128*floor((1/128)*n) + mod(n, 128), 128)", EmptyFacts) == "mod(n, 128)");
        CHECK(FixedPoint("max(x, min(x, y)) + floor(x + y)", EmptyFacts) == "2*x + y");
    }

    SECTION("a result that loses symbols")
    {
        auto const Pinned = makeQueryFacts({ predicate("y >= 3"), predicate("y <= 3") });
        CHECK(FixedPoint("floor((x + y)/y) + min(y, 7)", Pinned) == "floordiv(x, 3) + 4");
    }
}

TEST_CASE("The fixed point is reached in one traversal and reproduced from either form", "[musym][canonicalize]")
{
    auto const Facts     = makeQueryFacts({ predicate("y >= 0"), predicate("y < x") });
    auto const Raw       = integer("y + min(x, 1 + floor((x + y)/x))");
    auto const Canonical = [&](SymInt const& Expr) { return canonicalize(Expr, Facts); };

    clearReasoningCaches();
    auto const Once = Canonical(Raw);
    CHECK(Once.toString() == "y + min(2, x)");
    auto const Size = detail::answerTableSizes().Canonical;
    CHECK(Size > 0);

    // The first query caches the original. Repeating it adds nothing, and the fixed point produces itself.
    CHECK(structurallyEqual(Canonical(Raw), Once));
    CHECK(detail::answerTableSizes().Canonical == Size);
    CHECK(structurallyEqual(Canonical(Once), Once));

    // Caching the fixed point first gives the original the same result.
    clearReasoningCaches();
    Canonical(Once);
    CHECK(structurallyEqual(Canonical(Raw), Once));
}

TEST_CASE("Canonicalization leaves an expression the facts make undefined as written", "[musym][canonicalize]")
{
    // The facts set a to zero, making 8/a undefined. Its canonical form would divide by the literal 0, a static value
    // without a value, so the expression stays as written.
    auto const Text = GENERATE(
        values<char const*>({
            "ceiling(8/a) + c",
            "8/a + c",
            "max(8/a, c)",
            "abs(8/a) + c",
            "mod(8, a) + c",
            "mod(c, a)",
            "mod(8, a)",
            "max(mod(8, a), c)",
            "mod(8, a) + ceiling(c/4)",
        })
    );
    auto const                  Expr  = integer(Text);
    auto const                  Facts = makeQueryFacts({ predicate("a == 0"), predicate("0 <= c") });
    SymIntSubstitutionMap const Point { { SymInt::symbol("a"), SymInt { 0 } }, { SymInt::symbol("c"), SymInt { 0 } } };
    for (auto const Effort : { Efforts::Low, Efforts::Medium })
    {
        INFO(Text);
        auto const Simplified = Expr.simplify(Facts, ReasoningPolicy { .Effort = Effort });
        CHECK(structurallyEqual(Simplified, Expr));
        CHECK(isUndefinedAt(Simplified, Point));
    }
}

TEST_CASE("Canonicalization leaves an expression the bounds make undefined as written", "[musym][canonicalize]")
{
    // The bounds make floor(j/6) zero without fixing j's value, so each divisor below is zero, and each expression
    // stays as written.
    auto const Text = GENERATE(
        values<char const*>({
            "floor(8/floor(j/6))",
            "8/floor(j/6) + c",
            "max(8/floor(j/6), c)",
            "ceiling((-j + floor(-2/floor(j/6)))/2048)",
            "mod(c, floor(j/6))",
            "mod(c, floor(j/6)) + c",
            "max(mod(8, 4*floor(j/6)), c)",
        })
    );
    auto const                  Expr  = integer(Text);
    auto const                  Facts = makeQueryFacts({ predicate("1 <= j"), predicate("j <= 2"), predicate("0 <= c") });
    SymIntSubstitutionMap const Point { { SymInt::symbol("j"), SymInt { 1 } }, { SymInt::symbol("c"), SymInt { 0 } } };
    for (auto const Effort : { Efforts::Low, Efforts::Medium })
    {
        INFO(Text);
        auto const Simplified = Expr.simplify(Facts, ReasoningPolicy { .Effort = Effort });
        CHECK(structurallyEqual(Simplified, Expr));
        CHECK(isUndefinedAt(Simplified, Point));
    }
}

TEST_CASE("Canonicalization finishes for nested divisions with shared operands", "[musym][canonicalize][shared-division-operands]")
{
    // Both divisions reuse both previous expressions. After 40 iterations, about 160 nodes yield 2^40 paths to symbols.
    auto&      Context   = detail::context();
    core::Expr FloorExpr = core::symbol(Context, "a");
    core::Expr TruncExpr = core::symbol(Context, "b");
    for (int i = 0; i < 40; ++i)
    {
        auto const NextFloor = core::floorDiv(core::add(FloorExpr, TruncExpr), core::constant(Context, 2));
        TruncExpr            = core::truncDiv(core::sub(FloorExpr, TruncExpr), core::constant(Context, 3));
        FloorExpr            = NextFloor;
    }
    auto const Value = detail::Access::symInt(FloorExpr);
    for (auto const Effort : { Efforts::Low, Efforts::Medium, Efforts::High })
        CHECK_FALSE(canonicalize(Value, makeQueryFacts({}), ReasoningPolicy { .Effort = Effort }).isStatic());
}

TEST_CASE("Construction cancels a divisor against its own multiple, also where the divisor is zero", "[musym][canonicalize]")
{
    // Construction may assume every divisor is nonzero (the core's Expr contract), so this product is 8 before any
    // facts are seen, although floor(j/6) is zero for j in [1, 2].
    CHECK(integer("floor(j/6)*(8/floor(j/6))").toString() == "8");
}

TEST_CASE("Canonicalization simplifies a defined expression under bounds that zero a subterm", "[musym][canonicalize]")
{
    // The same bounds make floor(j/6) zero, but no divisor here becomes zero, so each expression simplifies.
    auto const [Text, ExpectedText] = GENERATE(
        table<char const*, char const*>({
            { "8*floor(j/6) + c", "c" },
            { "8/(floor(j/6) + 1) + c", "8 + c" },
            { "max(floor(j/6), c)", "c" },
            { "mod(c, floor(j/6) + 1) + c", "c" },
            { "max(8/(floor(j/6) + 1), c) + floor(j/6)", "max(8, c)" },
        })
    );
    auto const Expr     = integer(Text);
    auto const Expected = integer(ExpectedText);
    auto const Facts    = makeQueryFacts({ predicate("1 <= j"), predicate("j <= 2"), predicate("0 <= c") });
    for (auto const Effort : { Efforts::Low, Efforts::Medium })
    {
        INFO(Text);
        CHECK(structurallyEqual(Expr.simplify(Facts, ReasoningPolicy { .Effort = Effort }), Expected));
    }
}

TEST_CASE("Canonicalization uses the input divisor to simplify a quotient or remainder", "[musym][canonicalize]")
{
    // Under p <= 4*a, the divisor simplifies to -4*a + min(t, 4*a + 4). The upper bound on c uses the input divisor.
    auto const withFacts = [](std::string const& Upper)
    {
        return makeQueryFacts(
            { predicate("0 <= a"),
              predicate("0 <= p"),
              predicate("p <= 4*a"),
              predicate("4*a + 1 <= t"),
              predicate("0 <= c"),
              predicate("c <= " + Upper) }
        );
    };
    auto const Below    = withFacts("min(t, 4*a + 4) - max(p, 4*a) - 1");
    auto const AtMost   = withFacts("min(t, 4*a + 4) - max(p, 4*a)");
    auto const Quotient = integer("floor(c/(min(t, 4*a + 4) - max(p, 4*a)))");
    for (auto const Effort : { Efforts::Low, Efforts::Medium, Efforts::High })
    {
        CAPTURE(Effort);
        ReasoningPolicy const Policy { .Effort = Effort };
        CHECK(Quotient.simplify(Below, Policy).toString() == "0");
        CHECK(integer("mod(c, min(t, 4*a + 4) - max(p, 4*a))").simplify(Below, Policy).toString() == "c");
        CHECK(canonicalize(integer("mod(c, min(t, 4*a + 4) - max(p, 4*a)) + 1"), Below, Policy).toString() == "c + 1");
        // c can equal the divisor, which gives quotient 1.
        CHECK(Quotient.simplify(AtMost, Policy).toString() == "floordiv(c, -4*a + min(t, 4*a + 4))");
    }
}

TEST_CASE("Canonicalization uses bounds on operands from the same division", "[musym][canonicalize]")
{
    // The operands simplify to 2*x and 2*d, and construction cancels the factor 2. The last fact gives x < 2*d.
    // With x = d = 1 and e = y = 0, the facts hold and the quotient is 1.
    auto const Facts = makeQueryFacts(
        { predicate("1 <= d"), predicate("e <= d"), predicate("y <= x"), predicate("0 <= x"), predicate("x <= d + max(d, e) - 1") }
    );
    for (auto const Effort : { Efforts::Low, Efforts::Medium, Efforts::High })
    {
        CAPTURE(Effort);
        ReasoningPolicy const Policy { .Effort = Effort };
        CHECK(integer("floor((x + max(x, y))/(d + max(d, e)))").simplify(Facts, Policy).toString() == "floordiv(x, d)");
        CHECK(integer("mod(x + max(x, y), d + max(d, e))").simplify(Facts, Policy).toString() == "2*mod(x, d)");
    }
}

}    // namespace musym::test
