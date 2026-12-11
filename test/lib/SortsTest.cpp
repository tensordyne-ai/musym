// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <concepts>
#include <cstdint>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <valarray>
#include <variant>
#include <vector>

#include <catch2/catch_all.hpp>
#include <fmt/format.h>

#include "musym/Canonicalize.hpp"
#include "musym/Prove.hpp"
#include "musym/SymEnv.hpp"
#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"
#include "musym/Tribool.hpp"
#include "musym/core/Expr.hpp"
#include "musym/core/Parse.hpp"

#include "CoreAccess.hpp"

namespace musym::test
{

namespace
{

constexpr auto Int64Max = std::numeric_limits<std::int64_t>::max();

SymInt parsed(std::string const& Text)
{
    return SymInt::parse(Text).value();
}

}    // namespace

TEST_CASE("Non-boolean integral values implicitly enter the integer sort", "[musym][sorts]")
{
    SymInt const FromSigned   = -7;
    SymInt const FromUnsigned = std::uint8_t { 7 };
    SymInt       Assigned;
    Assigned = std::size_t { 9 };

    CHECK(structurallyEqual(FromSigned, SymInt { -7 }));
    CHECK(structurallyEqual(FromUnsigned, SymInt { 7 }));
    CHECK(structurallyEqual(Assigned, SymInt { 9 }));
}

TEST_CASE("structurallyEqual with an integer literal matches the SymInt overload", "[musym][sorts]")
{
    auto const X = SymInt::symbol("x");

    CHECK(structurallyEqual(SymInt { 0 }, 0));
    CHECK(structurallyEqual(0, SymInt { 0 }));
    CHECK(structurallyEqual(SymInt { 0 }, 0U));
    CHECK(structurallyEqual(0U, SymInt { 0 }));

    for (std::int64_t const Value : { std::int64_t { -7 }, std::int64_t { 0 }, std::int64_t { 1 }, static_cast<std::int64_t>(1ULL << 40U) })
    {
        CHECK(structurallyEqual(SymInt { Value }, Value));
        CHECK_FALSE(structurallyEqual(SymInt { Value }, Value + 1));
        CHECK_FALSE(structurallyEqual(X, Value));
        // A non-literal expression is not structurally equal to any integer literal.
        CHECK_FALSE(structurallyEqual(divFloor(X, SymInt { 4 }), Value));
        CHECK(structurallyEqual(Value, SymInt { Value }));
        CHECK_FALSE(structurallyEqual(Value + 1, SymInt { Value }));
        CHECK_FALSE(structurallyEqual(Value, X));
        CHECK_FALSE(structurallyEqual(Value, divFloor(X, SymInt { 4 })));
    }
}

TEST_CASE("structurallyEqual with uint64_t values compares the full range", "[musym][sorts]")
{
    auto const X   = SymInt::symbol("x");
    auto const Max = std::numeric_limits<std::uint64_t>::max();

    // -1 has the bit pattern of UINT64_MAX but is a different integer.
    CHECK_FALSE(structurallyEqual(SymInt { -1 }, Max));
    CHECK_FALSE(structurallyEqual(Max, SymInt { -1 }));
    CHECK_FALSE(structurallyEqual(SymInt { 0 }, Max));
    CHECK_FALSE(structurallyEqual(Max, SymInt { 0 }));
    CHECK_FALSE(structurallyEqual(X, Max));
    CHECK_FALSE(structurallyEqual(Max, X));
    CHECK(structurallyEqual(SymInt { Int64Max }, static_cast<std::uint64_t>(Int64Max)));
    CHECK_FALSE(structurallyEqual(SymInt { Int64Max }, std::uint64_t { 1 } << 63U));
    CHECK(structurallyEqual(SymInt { 42 }, std::uint64_t { 42 }));
    CHECK(structurallyEqual(std::uint64_t { 42 }, SymInt { 42 }));
}

// Structural identity has the same spelling for both sorts: SymInt's operator== builds a predicate,
// while SymPredicate deliberately has no operator==.
static_assert(std::is_same_v<decltype(structurallyEqual(SymInt { 0 }, SymInt { 0 })), bool>);
static_assert(std::is_same_v<decltype(structurallyEqual(SymPredicate::alwaysTrue(), SymPredicate::alwaysTrue())), bool>);
static_assert(!std::equality_comparable<SymPredicate>);

// A floating-point value does not convert to SymInt, so it cannot lose its fraction in arithmetic or a comparison.
template<typename T>
concept ComparesWithSymInt = requires(SymInt Value, T Other) { Value < Other; };
template<typename T>
concept AddsToSymInt = requires(SymInt Value, T Other) { Value + Other; };
static_assert(!std::is_constructible_v<SymInt, double> && !std::is_convertible_v<double, SymInt>);
static_assert(!std::is_constructible_v<SymInt, float> && !std::is_constructible_v<SymInt, long double>);
static_assert(ComparesWithSymInt<int> && !ComparesWithSymInt<double>);
static_assert(AddsToSymInt<std::int64_t> && !AddsToSymInt<float>);

template<typename T>
concept PowerAcceptsExponent = requires(SymInt Value, T Exponent) { power(Value, Exponent); };
template<typename T>
concept DivExactAcceptsDivisor = requires(SymInt Value, T Divisor) { divExact(Value, Divisor); };
static_assert(PowerAcceptsExponent<int> && !PowerAcceptsExponent<double> && !PowerAcceptsExponent<long double>);
static_assert(DivExactAcceptsDivisor<std::int64_t> && !DivExactAcceptsDivisor<double> && !DivExactAcceptsDivisor<float>);

TEST_CASE("SymInt arithmetic is closed and canonicalizes", "[musym][sorts]")
{
    auto const X = SymInt::symbol("x");
    auto const Y = SymInt::symbol("y");

    CHECK((X + X).toString() == "2*x");
    CHECK((X - X).toString() == "0");
    // Construction distributes a literal factor over a sum.
    CHECK((SymInt { 2 } * (X + Y)).toString() == "2*x + 2*y");
    CHECK((-X).toString() == "-x");
    CHECK(structurallyEqual(X + Y, Y + X));
    CHECK_FALSE(structurallyEqual(X, Y));
}

TEST_CASE("SymInt integer algebra preserves the integer sort", "[musym][sorts]")
{
    auto const X    = SymInt::symbol("x");
    auto const Four = SymInt { 4 };

    CHECK(structurallyEqual(X + 2, SymInt { 2 } + X));
    CHECK(structurallyEqual(2 - X, SymInt { 2 } - X));
    CHECK(structurallyEqual(3 * X, X * SymInt { 3 }));
    CHECK(structurallyEqual(divFloor(X, Four), parsed("floor(x/4)")));
    CHECK(structurallyEqual(divFloor(X, Four), parsed("floordiv(x, 4)")));
    CHECK(structurallyEqual(divCeil(X, Four), parsed("ceiling(x/4)")));
    CHECK(structurallyEqual(divCeil(X, Four), parsed("ceildiv(x, 4)")));
    CHECK(structurallyEqual(divTruncate(X, Four), parsed("truncate(x/4)")));
    CHECK(structurallyEqual(divTruncate(X, Four), parsed("truncdiv(x, 4)")));
    CHECK(structurallyEqual(modulo(X, Four), X - Four * divTruncate(X, Four)));
    CHECK(structurallyEqual(moduloSize(X, Four), parsed("mod(x, 4)")));
    CHECK(structurallyEqual(moduloSize(X, Four), parsed("Mod(x, 4)")));
    // A floor remainder written out in one sum is the mod node.
    CHECK(structurallyEqual(X - Four * divFloor(X, Four), moduloSize(X, Four)));
    CHECK(structurallyEqual(roundUp(X, Four), Four * divCeil(X, Four)));
    CHECK(structurallyEqual(min(X, SymInt { 3 }), parsed("min(x, 3)")));
    CHECK(structurallyEqual(min(X, SymInt { 3 }), parsed("Min(x, 3)")));
    CHECK(structurallyEqual(max(X, SymInt { 3 }), parsed("max(x, 3)")));
    CHECK(structurallyEqual(max(X, SymInt { 3 }), parsed("Max(x, 3)")));
    CHECK(structurallyEqual(power(X, 2), X * X));
    CHECK(structurallyEqual(power(X, 2), parsed("x**2")));
}

TEST_CASE("SymInt substitution and exact evaluation preserve integer semantics", "[musym][sorts]")
{
    auto const X = SymInt::symbol("x");
    auto const Y = SymInt::symbol("y");

    SymIntSubstitutionMap const Substitutions { { X, SymInt { 4 } }, { Y, SymInt { 5 } } };
    CHECK(substitute(X + Y, Substitutions).evaluateExact().value() == 9);

    CHECK((SymInt { 2 } * SymInt { 3 }).evaluateExact().value() == 6);
    auto const NonStatic = X.evaluateExact();
    REQUIRE_FALSE(NonStatic.has_value());
    CHECK(NonStatic.error().Kind == EvaluationErrorKinds::NotStatic);

    // `1/2` is the exact division exactdiv(1, 2), which leaves a remainder.
    auto const NonInteger = parsed("1/2").evaluateExact();
    REQUIRE_FALSE(NonInteger.has_value());
    CHECK(NonInteger.error().Kind == EvaluationErrorKinds::NotInteger);
}

TEST_CASE("SymEnv convenience overloads build one-shot query snapshots", "[musym][sorts]")
{
    auto const X = SymInt::symbol("x");
    SymEnv     Env;
    Env.addPredicate(X == SymInt { 4 });

    CHECK(canonicalize(X + 1, Env.rootScope()).evaluateExact().value() == 5);
    CHECK((X == 4).prove(Env.rootScope()).isTrue());
    CHECK(prove(X < SymInt { 5 }, Env.rootScope()).isTrue());
}

TEST_CASE("SymInt static and free-symbol queries", "[musym][sorts]")
{
    CHECK(SymInt { 7 }.isStatic());
    CHECK(SymInt::symbol("x").freeSymbols() == SymbolSet { "x" });
    // Construction cancels the free symbol, so the value is static.
    auto const Zero = SymInt::symbol("x") - SymInt::symbol("x");
    CHECK(Zero.isStatic());
    CHECK(Zero.freeSymbols().empty());
}

TEST_CASE("Comparisons cross SymInt into the predicate sort", "[musym][sorts]")
{
    auto const X = SymInt::symbol("x");
    auto const N = SymInt::symbol("n");

    // A strict comparison of integers prints as the equivalent `<=`.
    CHECK((X < SymInt { 1 }).toString() == "x <= 0");
    CHECK((X < N).toString() == "x + 1 <= n");
    CHECK((X >= SymInt { 0 }).toString() == "0 <= x");
    CHECK((X == N).toString() == "n == x");
    CHECK((X != SymInt { 2 }).toString() == "x != 2");
}

TEST_CASE("SymPredicate negation is closed", "[musym][sorts]")
{
    auto const A = SymInt::symbol("a") < SymInt { 1 };
    auto const B = SymInt::symbol("b") > SymInt { 0 };

    CHECK(structurallyEqual(!SymPredicate::alwaysFalse(), SymPredicate::alwaysTrue()));
    CHECK(structurallyEqual(!SymPredicate::alwaysTrue(), SymPredicate::alwaysFalse()));
    CHECK(structurallyEqual(!A, SymInt::symbol("a") >= SymInt { 1 }));
    CHECK(structurallyEqual(!!A, A));
    CHECK(structurallyEqual(!(SymInt::symbol("a") == 1), SymInt::symbol("a") != 1));
    CHECK_FALSE(structurallyEqual(A, B));
}

TEST_CASE("comparisonOf decomposes a single comparison of integers", "[musym][sorts]")
{
    auto const X = SymInt::symbol("x");
    auto const Y = SymInt::symbol("y");

    auto const checkComparison = [](SymPredicate const& Predicate, RelationKinds Kind, SymInt const& LHS)
    {
        auto const Decomposed = comparisonOf(Predicate);
        REQUIRE(Decomposed.has_value());
        CHECK(Decomposed->Kind == Kind);
        CHECK(structurallyEqual(Decomposed->LHS, LHS));
        CHECK(structurallyEqual(Decomposed->RHS, 0));
    };
    // A comparison comes back as one expression against 0; a strict comparison becomes `<=` over the integers.
    checkComparison(X < Y, RelationKinds::LessEqual, X - Y + 1);
    checkComparison(X <= Y, RelationKinds::LessEqual, X - Y);
    checkComparison(X > Y, RelationKinds::LessEqual, Y - X + 1);
    checkComparison(X >= Y, RelationKinds::LessEqual, Y - X);
    checkComparison(X == Y, RelationKinds::Equal, X - Y);
    checkComparison(X != Y, RelationKinds::NotEqual, X - Y);
    // `==` and `!=` lead with a positive coefficient, whatever the operand order.
    checkComparison(SymInt(3) == X, RelationKinds::Equal, X - 3);
    checkComparison(Y != X, RelationKinds::NotEqual, X - Y);
    // Coefficients are divided by their greatest common divisor.
    checkComparison(2 * X <= 4 * Y + 6, RelationKinds::LessEqual, X - 2 * Y - 3);

    CHECK_FALSE(comparisonOf(SymPredicate::alwaysTrue()).has_value());
    // `2*x == 3` has no integer solution, so construction decides it.
    CHECK_FALSE(comparisonOf(2 * X == 3).has_value());
    CHECK(structurallyEqual(2 * X == 3, SymPredicate::alwaysFalse()));
}

TEST_CASE("parse reads mod as the floor remainder", "[musym][sorts]")
{
    auto const X        = SymInt::symbol("x");
    auto const Expected = moduloSize(X, SymInt { 128 }) == SymInt { 0 };

    auto const Parsed = SymPredicate::parse("0 == mod(x, 128)");
    REQUIRE(Parsed.has_value());
    CHECK(structurallyEqual(*Parsed, Expected));
    CHECK(structurallyEqual(*SymPredicate::parse("Mod(x, 128) == 0"), Expected));
}

TEST_CASE("A printed predicate parses back to itself", "[musym][sorts]")
{
    auto const X = SymInt::symbol("x");
    auto const N = SymInt::symbol("n");

    std::vector<SymPredicate> const Predicates {
        X < N, X >= 0, X == N + 1, X != 2, divFloor(X, 8) <= N, SymPredicate::alwaysTrue(), SymPredicate::alwaysFalse(),
    };
    for (SymPredicate const& Predicate : Predicates)
    {
        CAPTURE(Predicate.toString());
        auto const Parsed = SymPredicate::parse(Predicate.toString());
        REQUIRE(Parsed.has_value());
        CHECK(structurallyEqual(*Parsed, Predicate));
    }
}

TEST_CASE("Text that does not parse is reported as a ParseError", "[musym][sorts]")
{
    auto const parseErrorOf = [](auto const& Parsed) -> ParseError
    {
        REQUIRE_FALSE(Parsed.has_value());
        REQUIRE(std::holds_alternative<ParseError>(Parsed.error()));
        return std::get<ParseError>(Parsed.error());
    };

    auto const Syntax = parseErrorOf(SymInt::parse("x <"));
    CHECK(Syntax.Kind == ParseErrorKinds::InvalidSyntax);
    CHECK_THAT(Syntax.Detail, Catch::Matchers::ContainsSubstring("cannot parse 'x <'"));
    CHECK(parseErrorOf(SymPredicate::parse("(x")).Kind == ParseErrorKinds::InvalidSyntax);
    // A predicate is a relation or a Boolean constant; a domain declaration is neither.
    CHECK(parseErrorOf(SymPredicate::parse("Contains(x, Integers)")).Kind == ParseErrorKinds::InvalidExpression);

    // Well-formed text that names no integer expression: a decimal literal, or a literal beyond INT64_MAX.
    CHECK(parseErrorOf(SymInt::parse("1.5")).Kind == ParseErrorKinds::InvalidExpression);
    CHECK(parseErrorOf(SymInt::parse("9223372036854775808")).Kind == ParseErrorKinds::InvalidExpression);
    CHECK(parseErrorOf(SymPredicate::parse("x < 1.5")).Kind == ParseErrorKinds::InvalidExpression);
}

TEST_CASE("Relational expressions cannot silently enter the integer sort", "[musym][sorts]")
{
    // Checked construction rejects relational input...
    auto const Rejected = SymInt::parse("x < 1");
    REQUIRE_FALSE(Rejected.has_value());
    REQUIRE(std::holds_alternative<SortError>(Rejected.error()));
    CHECK(std::get<SortError>(Rejected.error()).Kind == SortErrorKinds::RelationalInIntegerContext);

    // ...while arithmetic input is accepted.
    auto const Accepted = SymInt::parse("x + 1");
    REQUIRE(Accepted.has_value());
    CHECK(Accepted->toString() == "x + 1");
}

TEST_CASE("Arithmetic expressions cannot silently enter the predicate sort", "[musym][sorts]")
{
    auto const Rejected = SymPredicate::parse("x + 1");
    REQUIRE_FALSE(Rejected.has_value());
    REQUIRE(std::holds_alternative<SortError>(Rejected.error()));
    CHECK(std::get<SortError>(Rejected.error()).Kind == SortErrorKinds::ArithmeticInPredicateContext);

    auto const Accepted = SymPredicate::parse("x < 1");
    REQUIRE(Accepted.has_value());
    CHECK(Accepted->toString() == "x <= 0");
}

TEST_CASE("A SymInt holds the core expression it wraps", "[musym][sorts]")
{
    auto const Original = core::parseExpr(detail::context(), "3*x + floordiv(y, 2) - 7");
    REQUIRE(Original.has_value());
    auto const Wrapped = detail::Access::symInt(*Original);
    CHECK(detail::Access::expr(Wrapped) == *Original);
    CHECK(Wrapped.toString() == "3*x + floordiv(y, 2) - 7");
}

TEST_CASE("SymInt is std::hash-able and fmt-formattable", "[musym][sorts]")
{
    auto const X = SymInt::symbol("x");
    CHECK(std::hash<SymInt> {}(X) == SymIntHash {}(X));
    CHECK(fmt::format("{}", X) == X.toString());
}

TEST_CASE("Mixed-operand integer operations agree with the symbolic form", "[musym][sorts]")
{
    auto const Seven = SymInt { 7 };
    auto const Two   = SymInt { 2 };

    CHECK(divFloor(Seven, 2).evaluateExact().value() == 3);
    CHECK(divCeil(Seven, 2).evaluateExact().value() == 4);
    CHECK(divTruncate(Seven, 2).evaluateExact().value() == 3);
    CHECK(modulo(Seven, 2).evaluateExact().value() == 1);
    CHECK(moduloSize(Seven, 2).evaluateExact().value() == 1);
    CHECK(roundUp(Seven, 2).evaluateExact().value() == 8);
    CHECK(min(Seven, 2).evaluateExact().value() == 2);
    CHECK(max(Seven, 2).evaluateExact().value() == 7);

    // The plain operand may be on either side.
    CHECK(divFloor(7, Two).evaluateExact().value() == 3);
    CHECK(divCeil(7, Two).evaluateExact().value() == 4);
    CHECK(roundUp(7, Two).evaluateExact().value() == 8);
    CHECK(min(7, Two).evaluateExact().value() == 2);
    CHECK(max(7, Two).evaluateExact().value() == 7);

    // Mixed and all-symbolic forms use the same rounding convention.
    auto const X = SymInt::symbol("x");
    CHECK(structurallyEqual(divFloor(X, 4), divFloor(X, SymInt { 4 })));
    CHECK(structurallyEqual(moduloSize(X, 4), moduloSize(X, SymInt { 4 })));
    CHECK(structurallyEqual(modulo(4, X), modulo(SymInt { 4 }, X)));
}

TEST_CASE("A default-constructed SymInt is the additive identity", "[musym][sorts]")
{
    SymInt const Zero;
    CHECK(Zero.isStatic());
    CHECK(Zero.evaluateExact().value() == 0);
    CHECK(structurallyEqual(Zero, SymInt { 0 }));

    // A caller that stores shapes in value-initialized containers of SymInt relies on this.
    std::valarray<SymInt> const Dimensions(3);
    CHECK(structurallyEqual(Dimensions[2], SymInt { 0 }));
}

TEST_CASE("SymInt compound assignment stays in the integer sort", "[musym][sorts]")
{
    auto const X = SymInt::symbol("x");

    SymInt Accumulated { 1 };
    Accumulated += X;
    CHECK(structurallyEqual(Accumulated, SymInt { 1 } + X));

    Accumulated -= X;
    CHECK(structurallyEqual(Accumulated, SymInt { 1 }));

    SymInt Product { 3 };
    Product *= SymInt { 4 };
    CHECK(Product.evaluateExact().value() == 12);

    // Chaining works because the operators return a reference to the assigned value.
    SymInt Chained { 2 };
    (Chained += SymInt { 3 }) *= SymInt { 5 };
    CHECK(Chained.evaluateExact().value() == 25);
}

TEST_CASE("Tribool construction and observers", "[musym][tribool]")
{
    Tribool const True { true };
    Tribool const False { false };
    Tribool const Unknown { Indeterminate };

    CHECK(True.isTrue());
    CHECK_FALSE(True.isFalse());
    CHECK_FALSE(True.isIndeterminate());
    CHECK(False.isFalse());
    CHECK_FALSE(False.isTrue());
    CHECK_FALSE(False.isIndeterminate());
    CHECK(Unknown.isIndeterminate());
    CHECK_FALSE(Unknown.isTrue());
    CHECK_FALSE(Unknown.isFalse());

    CHECK(True.valueOr(false));
    CHECK_FALSE(False.valueOr(true));
    CHECK(Unknown.valueOr(true));
    CHECK_FALSE(Unknown.valueOr(false));
}

TEST_CASE("Tribool follows strong Kleene logic", "[musym][tribool]")
{
    Tribool const True { true };
    Tribool const False { false };
    Tribool const Unknown { Indeterminate };

    CHECK((!True).isFalse());
    CHECK((!False).isTrue());
    CHECK((!Unknown).isIndeterminate());
    // False dominates conjunction.
    CHECK((True && True).isTrue());
    CHECK((True && False).isFalse());
    CHECK((False && Unknown).isFalse());
    // An unknown operand leaves conjunction indeterminate unless false dominates.
    CHECK((True && Unknown).isIndeterminate());
    CHECK((Unknown && Unknown).isIndeterminate());
    // True dominates disjunction.
    CHECK((True || False).isTrue());
    CHECK((True || Unknown).isTrue());
    CHECK((False || False).isFalse());
    CHECK((False || Unknown).isIndeterminate());
    CHECK((Unknown || Unknown).isIndeterminate());
}

TEST_CASE("Tribool equality compares states", "[musym][tribool]")
{
    Tribool const True { true };
    Tribool const False { false };
    Tribool const Unknown { Indeterminate };

    // == is a definite bool state comparison (not three-valued); two indeterminates compare equal.
    CHECK(True == True);
    CHECK(False == False);
    CHECK(Unknown == Unknown);
    // Distinct states compare unequal; != is the synthesized bool form of ==.
    CHECK(True != False);
    CHECK(True != Unknown);
    CHECK(Unknown != False);
    CHECK_FALSE(True == False);
    CHECK_FALSE(True == Unknown);
    CHECK_FALSE(Unknown == False);
}

TEST_CASE("Tribool streams its state", "[musym][tribool]")
{
    std::ostringstream Stream;
    Stream << Tribool { true } << ' ' << Tribool { false } << ' ' << Tribool { Indeterminate };
    CHECK(Stream.str() == "True False Indeterminate");
    // toString consistency.
    CHECK(Tribool { true }.toString() == "True");
    CHECK(Tribool { false }.toString() == "False");
    CHECK(Tribool { Indeterminate }.toString() == "Indeterminate");
}

}    // namespace musym::test
