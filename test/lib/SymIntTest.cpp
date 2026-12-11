// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/SymInt.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_all.hpp>
#include <fmt/format.h>

#include "musym/Canonicalize.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/SymPredicate.hpp"
#include "musym/core/Expr.hpp"
#include "musym/core/Print.hpp"

#include "CoreAccess.hpp"
#include "Print.hpp"

// SymInt stores every literal inline and every other value as a node of musym's core. These tests verify that
// the forms never overlap, that inline arithmetic agrees with the core, and that a result outside
// [-INT64_MAX, INT64_MAX] throws std::overflow_error.

namespace musym::test
{

namespace
{

constexpr auto Int64Max = std::numeric_limits<std::int64_t>::max();
/// The smallest literal; the core does not represent INT64_MIN.
constexpr auto Lowest = -Int64Max;

std::int64_t valueOf(SymInt const& Value)
{
    return Value.evaluateExact().value();
}

core::Expr literalNode(std::int64_t const Value)
{
    return core::constant(detail::context(), Value);
}

/// \brief Checks the result of \p Operation on inline operands against \p Expected, the core's construction of the same
///        operation: an equal value, or std::overflow_error where the construction fails.
template<typename Operation>
void checkAgainstCore(Operation const& Run, core::Expr const Expected)
{
    if (!Expected)
    {
        CHECK_THROWS_AS(Run(), std::overflow_error);
        return;
    }
    CHECK(structurallyEqual(Run(), detail::Access::symInt(Expected)));
}

/// \brief The coefficients of \p Value in \p Symbol as `slope, offset` fractions, or `none`.
std::string affineCoefficientsText(SymInt const& Value, SymInt const& Symbol)
{
    auto const Coefficients = affineCoefficients(Value, Symbol);
    if (!Coefficients.has_value())
        return "none";
    auto const rationalText = [](ExactRational const& Rational) { return fmt::format("{}/{}", Rational.Numerator, Rational.Denominator); };
    return rationalText(Coefficients->Slope) + ", " + rationalText(Coefficients->Offset);
}

// Each division uses the previous one twice, so the full text exceeds 2^60 bytes.
SymInt sharedDivisions()
{
    SymInt const y      = SymInt::symbol("y");
    SymInt       Shared = SymInt::symbol("x");
    for (int i = 0; i < 60; ++i)
        Shared = divFloor(Shared, Shared + y);
    return Shared;
}

}    // namespace

TEST_CASE("Every construction path stores a literal inline", "[musym][symint]")
{
    auto const X = SymInt::symbol("x");
    auto const Y = SymInt::symbol("y");

    for (std::int64_t const Value :
         { std::int64_t { 0 }, std::int64_t { 1 }, std::int64_t { -1 }, std::int64_t { 65537 }, Int64Max, Lowest })
    {
        CAPTURE(Value);
        auto const Reference = SymInt { Value };

        std::vector<SymInt> const SameValue {
            detail::Access::symInt(literalNode(Value)),
            SymInt::parse(std::to_string(Value)).value(),
            (X + Value) - X,
            substitute(X, SymIntSubstitutionMap { { X, Reference } }),
            // The core sums in 128 bits, so 2*INT64_MAX - INT64_MAX cancels back into range.
            substitute(2 * X - Y, SymIntSubstitutionMap { { X, Reference }, { Y, Reference } }),
            canonicalize(min(SymIntList { X + Value, X + Value }) - X, noFacts()),
        };

        for (auto const& Candidate : SameValue)
        {
            CHECK(Candidate.isIntegerLiteral());
            CHECK(Candidate.isStatic());
            CHECK(Candidate.literalInt64() == Value);
            CHECK(structurallyEqual(Candidate, Reference));
            CHECK(structurallyEqual(Candidate, Value));
            CHECK(SymIntHash {}(Candidate) == SymIntHash {}(Reference));
            CHECK(Candidate.toString() == Reference.toString());
        }
    }
}

TEST_CASE("An inline literal hashes to its two's-complement bit pattern", "[musym][symint]")
{
    // Emitters use hash-ordered SymInt containers, so changing literal hashes would reorder their output.
    for (std::int64_t const Value : { std::int64_t { 0 }, std::int64_t { 7 }, std::int64_t { -7 }, Int64Max, Lowest })
    {
        CAPTURE(Value);
        CHECK(SymIntHash {}(SymInt { Value }) == static_cast<std::size_t>(Value));
    }
}

TEST_CASE("Equal structures are one interned node and hash alike", "[musym][symint]")
{
    auto const X = SymInt::symbol("x");
    auto const Y = SymInt::symbol("y");

    auto const Built  = 2 * Y + X + 1;
    auto const Parsed = SymInt::parse("1 + y*2 + x").value();
    CHECK(detail::Access::expr(Built) == detail::Access::expr(Parsed));
    CHECK(structurallyEqual(Built, Parsed));
    CHECK(SymIntHash {}(Built) == SymIntHash {}(Parsed));
    CHECK_FALSE(structurallyEqual(X + 1, X + 2));
    CHECK_FALSE(structurallyEqual(X, Y));
}

TEST_CASE("A result outside [-INT64_MAX, INT64_MAX] throws std::overflow_error", "[musym][symint]")
{
    auto const Max    = SymInt { Int64Max };
    auto const Bottom = SymInt { Lowest };
    auto const X      = SymInt::symbol("x");

    SECTION("Inline operands")
    {
        CHECK_THROWS_AS(Max + 1, std::overflow_error);
        CHECK_THROWS_AS(1 + Max, std::overflow_error);
        CHECK_THROWS_AS(Max - -1, std::overflow_error);
        // INT64_MIN fits int64_t but not the core's literal range.
        CHECK_THROWS_AS(Bottom - 1, std::overflow_error);
        CHECK_THROWS_AS(Bottom + -1, std::overflow_error);
        CHECK_THROWS_AS(Max * 2, std::overflow_error);
        CHECK_THROWS_AS(Max * -2, std::overflow_error);
        CHECK_THROWS_AS(Bottom * Bottom, std::overflow_error);
        CHECK_THROWS_AS(SymInt { -2 } * Bottom, std::overflow_error);
    }

    SECTION("Symbolic operands")
    {
        auto const Shifted = X + Int64Max;
        CHECK_THROWS_AS(Shifted + 1, std::overflow_error);
        CHECK_THROWS_AS(1 + Shifted, std::overflow_error);
        CHECK_THROWS_AS((X - Int64Max) - 1, std::overflow_error);
        CHECK_THROWS_AS(Int64Max * X + X, std::overflow_error);
        CHECK_THROWS_AS(2 * (Int64Max * X), std::overflow_error);
        CHECK_THROWS_AS(X + SymInt { std::numeric_limits<std::int64_t>::min() }, std::overflow_error);
    }

    SECTION("Powers")
    {
        CHECK_THROWS_AS(power(SymInt { 2 }, 63), std::overflow_error);
        CHECK_THROWS_AS(power(SymInt { -2 }, 63), std::overflow_error);
        CHECK_THROWS_AS(power(SymInt { 2 }, 64), std::overflow_error);
        CHECK_THROWS_AS(power(SymInt { -2 }, 64), std::overflow_error);
        CHECK_THROWS_AS(power(SymInt { 3 }, 41), std::overflow_error);
        CHECK_THROWS_AS(power(SymInt { -3 }, 41), std::overflow_error);
        CHECK_THROWS_AS(power(SymInt { 10 }, 40), std::overflow_error);
        CHECK_THROWS_AS(power(2 * X, 63), std::overflow_error);
        CHECK_THROWS_AS(power(X, std::numeric_limits<std::uint64_t>::max()), std::overflow_error);
    }

    SECTION("A throwing compound assignment leaves its operand unchanged")
    {
        SymInt Accumulated = Max;
        CHECK_THROWS_AS(Accumulated += 1, std::overflow_error);
        CHECK(Accumulated.literalInt64() == Int64Max);
        CHECK_THROWS_AS(Accumulated *= 2, std::overflow_error);
        CHECK(Accumulated.literalInt64() == Int64Max);
        Accumulated -= 1;
        CHECK(Accumulated.literalInt64() == Int64Max - 1);
        Accumulated *= 0;
        CHECK(Accumulated.literalInt64() == 0);
    }
}

TEST_CASE("An unsigned value above INT64_MAX throws std::overflow_error", "[musym][symint]")
{
    CHECK_THROWS_AS(SymInt { std::uint64_t { 1 } << 63U }, std::overflow_error);
    CHECK_THROWS_AS(SymInt { std::numeric_limits<std::uint64_t>::max() }, std::overflow_error);
}

TEST_CASE("Inline arithmetic that fits stays inline at the extremes", "[musym][symint]")
{
    auto const Max    = SymInt { Int64Max };
    auto const Bottom = SymInt { Lowest };

    CHECK((Max + Bottom).literalInt64() == 0);
    CHECK((Max - Max).literalInt64() == 0);
    CHECK((Bottom + 0).literalInt64() == Lowest);
    CHECK((Max * -1).literalInt64() == Lowest);
    CHECK((Max * 1).literalInt64() == Int64Max);
    CHECK((-Max).literalInt64() == Lowest);
    CHECK((-Bottom).literalInt64() == Int64Max);
    CHECK(abs(Bottom).literalInt64() == Int64Max);
    CHECK(divFloor(Bottom, 1).literalInt64() == Lowest);
    CHECK(divFloor(Bottom, -1).literalInt64() == Int64Max);
    CHECK(divCeil(Max, -1).literalInt64() == Lowest);
    CHECK(divTruncate(Bottom, 2).literalInt64() == Lowest / 2);
    CHECK(moduloSize(Bottom, -1).literalInt64() == 0);
    CHECK(modulo(Bottom, -1).literalInt64() == 0);
    CHECK(roundUp(Bottom, -1).literalInt64() == Lowest);
    CHECK(power(SymInt { 2 }, 62).literalInt64() == static_cast<std::int64_t>(1ULL << 62U));
    CHECK(power(SymInt { -2 }, 62).literalInt64() == static_cast<std::int64_t>(1ULL << 62U));
    CHECK(power(SymInt { -1 }, std::numeric_limits<std::uint64_t>::max()).literalInt64() == -1);
    CHECK(power(SymInt { 1 }, std::numeric_limits<std::uint64_t>::max()).literalInt64() == 1);
    CHECK(power(SymInt { 0 }, std::numeric_limits<std::uint64_t>::max()).literalInt64() == 0);
    CHECK(power(SymInt { 0 }, 0).literalInt64() == 1);
    CHECK(power(SymInt { 7 }, 0).literalInt64() == 1);
    CHECK(min(Bottom, Max).literalInt64() == Lowest);
    CHECK(max(Bottom, Max).literalInt64() == Int64Max);
    CHECK(min(SymIntList { Max, SymInt { 3 }, Bottom }).literalInt64() == Lowest);
    CHECK(max(SymIntList { Max, SymInt { 3 }, Bottom }).literalInt64() == Int64Max);
}

TEST_CASE("Inline division and remainders follow the core's rounding conventions", "[musym][symint]")
{
    // Each operation on two inline operands must match the core's result for every sign combination.
    for (std::int64_t A = -9; A <= 9; ++A)
        for (std::int64_t B = -9; B <= 9; ++B)
        {
            if (B == 0)
                continue;
            CAPTURE(A, B);
            auto const NodeA = literalNode(A);
            auto const NodeB = literalNode(B);

            checkAgainstCore([&] { return divFloor(A, SymInt { B }); }, core::floorDiv(NodeA, NodeB));
            checkAgainstCore([&] { return divCeil(A, SymInt { B }); }, core::ceilDiv(NodeA, NodeB));
            checkAgainstCore([&] { return divTruncate(A, SymInt { B }); }, core::truncDiv(NodeA, NodeB));
            checkAgainstCore([&] { return moduloSize(A, SymInt { B }); }, core::mod(NodeA, NodeB));
            CHECK(valueOf(modulo(A, SymInt { B })) == A % B);
            CHECK(valueOf(roundUp(A, SymInt { B })) == B * valueOf(divCeil(A, SymInt { B })));
            CHECK(valueOf(min(A, SymInt { B })) == std::min(A, B));
            CHECK(valueOf(max(A, SymInt { B })) == std::max(A, B));
        }

    // Spot checks that document the conventions in plain numbers.
    CHECK(valueOf(divFloor(-7, SymInt { 2 })) == -4);
    CHECK(valueOf(divCeil(-7, SymInt { 2 })) == -3);
    CHECK(valueOf(divTruncate(-7, SymInt { 2 })) == -3);
    CHECK(valueOf(divFloor(7, SymInt { -2 })) == -4);
    CHECK(valueOf(divCeil(7, SymInt { -2 })) == -3);
    CHECK(valueOf(moduloSize(-7, SymInt { 2 })) == 1);
    CHECK(valueOf(moduloSize(7, SymInt { -2 })) == -1);
    CHECK(valueOf(moduloSize(-7, SymInt { -2 })) == -1);
    CHECK(valueOf(modulo(-7, SymInt { 2 })) == -1);
}

TEST_CASE("Inline arithmetic agrees with the core at the ends of the literal range", "[musym][symint]")
{
    // Pair boundary values to exercise overflow checks and sign corrections.
    std::vector<std::int64_t> const BoundaryValues { Lowest, Lowest + 1, -2, -1, 0, 1, 2, Int64Max - 1, Int64Max };

    for (std::int64_t const A : BoundaryValues)
        for (std::int64_t const B : BoundaryValues)
        {
            CAPTURE(A, B);
            auto const NodeA = literalNode(A);
            auto const NodeB = literalNode(B);

            checkAgainstCore([&] { return SymInt { A } + B; }, core::add(NodeA, NodeB));
            checkAgainstCore([&] { return SymInt { A } - B; }, core::sub(NodeA, NodeB));
            checkAgainstCore([&] { return SymInt { A } * B; }, core::mul(NodeA, NodeB));
            CHECK(structurallyEqual(min(SymInt { A }, B), SymInt { std::min(A, B) }));
            CHECK(structurallyEqual(max(SymInt { A }, B), SymInt { std::max(A, B) }));
            if (B == 0)
                continue;

            checkAgainstCore([&] { return divFloor(A, SymInt { B }); }, core::floorDiv(NodeA, NodeB));
            checkAgainstCore([&] { return divCeil(A, SymInt { B }); }, core::ceilDiv(NodeA, NodeB));
            checkAgainstCore([&] { return divTruncate(A, SymInt { B }); }, core::truncDiv(NodeA, NodeB));
            checkAgainstCore([&] { return moduloSize(A, SymInt { B }); }, core::mod(NodeA, NodeB));
            checkAgainstCore([&] { return modulo(A, SymInt { B }); }, core::sub(NodeA, core::mul(NodeB, core::truncDiv(NodeA, NodeB))));
            checkAgainstCore([&] { return roundUp(A, SymInt { B }); }, core::mul(NodeB, core::ceilDiv(NodeA, NodeB)));
        }

    // Test unary operations and powers with the same boundary values.
    for (std::int64_t const A : BoundaryValues)
    {
        CAPTURE(A);
        auto const NodeA = literalNode(A);
        checkAgainstCore([&] { return -SymInt { A }; }, core::neg(NodeA));
        checkAgainstCore([&] { return abs(SymInt { A }); }, core::abs(NodeA));
        for (std::uint64_t const Exponent : { 0U, 1U, 2U, 3U, 31U, 32U, 62U, 63U, 64U, 65U })
        {
            CAPTURE(Exponent);
            checkAgainstCore([&] { return power(SymInt { A }, Exponent); }, core::pow(NodeA, static_cast<std::int64_t>(Exponent)));
        }
    }
}

TEST_CASE("Division by a literal zero throws std::domain_error", "[musym][symint]")
{
    auto const One  = SymInt { 1 };
    auto const Zero = SymInt { 0 };
    auto const X    = SymInt::symbol("x");

    CHECK_THROWS_AS(divFloor(One, Zero), std::domain_error);
    CHECK_THROWS_AS(divCeil(One, Zero), std::domain_error);
    CHECK_THROWS_AS(divTruncate(One, Zero), std::domain_error);
    CHECK_THROWS_AS(modulo(One, Zero), std::domain_error);
    CHECK_THROWS_AS(moduloSize(One, Zero), std::domain_error);
    CHECK_THROWS_AS(roundUp(One, Zero), std::domain_error);
    CHECK_THROWS_AS(divFloor(X, Zero), std::domain_error);
    CHECK_THROWS_AS(moduloSize(X, 0), std::domain_error);

    // Parsing keeps a zero divisor in the node it names.
    CHECK(SymInt::parse("mod(1, 0)").value().toString() == "mod(1, 0)");
}

TEST_CASE("Undefined substitution or evaluation reports Undefined", "[musym][symint]")
{
    auto const X       = SymInt::symbol("x");
    auto const AtZero  = SymIntSubstitutionMap { { X, SymInt { 0 } } };
    auto const Floored = substituteChecked(divFloor(SymInt { 64 }, X), AtZero);
    REQUIRE_FALSE(Floored.has_value());
    CHECK(Floored.error().Kind == EvaluationErrorKinds::Undefined);
    auto const Compared = substituteChecked(divFloor(SymInt { 64 }, X) < 3, AtZero);
    REQUIRE_FALSE(Compared.has_value());
    CHECK(Compared.error().Kind == EvaluationErrorKinds::Undefined);

    auto const Quotient = substituteChecked(SymInt::parse("64/x").value(), AtZero);
    REQUIRE_FALSE(Quotient.has_value());
    CHECK(Quotient.error().Kind == EvaluationErrorKinds::Undefined);
    auto const Remainder = substituteChecked(SymInt::parse("mod(1, x)").value(), AtZero);
    REQUIRE_FALSE(Remainder.has_value());
    CHECK(Remainder.error().Kind == EvaluationErrorKinds::Undefined);

    // An exact division of literals with a remainder is not an integer; one without is its quotient.
    auto const Half = divExact(X, 2).value();
    auto const Odd  = substituteChecked(Half, SymIntSubstitutionMap { { X, SymInt { 3 } } });
    REQUIRE_FALSE(Odd.has_value());
    CHECK(Odd.error().Kind == EvaluationErrorKinds::NotInteger);
    CHECK(structurallyEqual(substituteChecked(Half, SymIntSubstitutionMap { { X, SymInt { 4 } } }).value(), 2));

    // A static value that is not a literal has no value.
    auto const Static = SymInt::parse("mod(1, 0)").value();
    CHECK(Static.isStatic());
    CHECK(Static.evaluateExact().error().Kind == EvaluationErrorKinds::Undefined);
    CHECK(SymInt::parse("1/2").value().evaluateExact().error().Kind == EvaluationErrorKinds::NotInteger);

    CHECK(structurallyEqual(substituteChecked(X + 1, AtZero).value(), 1));
    // substitute throws std::domain_error for the same failure.
    CHECK_THROWS_AS(substitute(divFloor(SymInt { 64 }, X), AtZero), std::domain_error);
    CHECK_THROWS_AS(substitute(divFloor(SymInt { 64 }, X) < 3, AtZero), std::domain_error);
}

TEST_CASE("isIntegerValued is false only for a value holding an exact division", "[musym][symint]")
{
    auto const X = SymInt::symbol("x");
    CHECK(SymInt { 7 }.isIntegerValued());
    CHECK(moduloSize(X, SymInt { 3 }).isIntegerValued());
    CHECK(divFloor(X, SymInt { 3 }).isIntegerValued());
    // A zero divisor makes a value undefined, not fractional.
    CHECK(SymInt::parse("mod(1, 0)").value().isIntegerValued());
    CHECK(SymInt::parse("mod(x, 0)").value().isIntegerValued());
    CHECK_FALSE(moduloSize(SymInt::parse("(1/2)*x").value(), X).isIntegerValued());
    CHECK_FALSE((divExact(X, 2).value() + 1).isIntegerValued());
}

TEST_CASE("divExact checks static operands and keeps a symbolic quotient exact", "[musym][symint]")
{
    auto const X = SymInt::symbol("x");
    CHECK(structurallyEqual(divExact(SymInt { 12 }, 4).value(), 3));
    CHECK(structurallyEqual(divExact(SymInt { -12 }, 4).value(), -3));
    CHECK(structurallyEqual(divExact(SymInt { Int64Max - 1 }, 2).value(), (Int64Max - 1) / 2));
    CHECK(structurallyEqual(divExact(SymInt { Lowest }, -1).value(), Int64Max));

    auto const NonDivisible = divExact(SymInt { 7 }, 2);
    REQUIRE_FALSE(NonDivisible.has_value());
    CHECK(NonDivisible.error().Kind == EvaluationErrorKinds::NotInteger);
    auto const ByZero = divExact(SymInt { 7 }, 0);
    REQUIRE_FALSE(ByZero.has_value());
    CHECK(ByZero.error().Kind == EvaluationErrorKinds::Undefined);
    CHECK_FALSE(divExact(X, 0).has_value());
    // INT64_MIN is outside the range of a literal, for a divisor as for every other operand.
    CHECK_THROWS_AS((void)divExact(X, std::numeric_limits<std::int64_t>::min()), std::overflow_error);
    CHECK_THROWS_AS((void)divExact(SymInt { 4 }, std::numeric_limits<std::int64_t>::min()), std::overflow_error);

    // A static dividend that is not an integer literal is evaluated, not passed through.
    CHECK_FALSE(divExact(SymInt::parse("7/2").value(), 2).has_value());
    CHECK_FALSE(divExact(SymInt::parse("mod(1, 0)").value(), 2).has_value());

    auto const Half = divExact(X, 2).value();
    CHECK(Half.toString() == "exactdiv(x, 2)");
    CHECK_FALSE(Half.isIntegerValued());
    CHECK(structurallyEqual(SymInt::parse(Half.toString()).value(), Half));
    CHECK(structurallyEqual(divExact(2 * X, 2).value(), X));
}

TEST_CASE("affineCoefficients reads exact rational coefficients", "[musym][symint]")
{
    auto const S = SymInt::symbol("s");
    auto const T = SymInt::symbol("t");
    CHECK(affineCoefficientsText(divExact(S, 2).value() + 3, S) == "1/2, 3/1");
    CHECK(affineCoefficientsText(S, S) == "1/1, 0/1");
    CHECK(affineCoefficientsText(SymInt { 5 }, S) == "0/1, 5/1");
    CHECK(affineCoefficientsText(-3 * S - 1, S) == "-3/1, -1/1");
    CHECK(affineCoefficientsText(SymInt::parse("(1/2)*(s + 4)").value(), S) == "1/2, 2/1");
    // An exact division's slope and offset are reduced to lowest terms.
    CHECK(affineCoefficientsText(divExact(3 * S + 1, 6).value(), S) == "1/2, 1/6");
    CHECK(affineCoefficientsText(divExact(-S, 4).value(), S) == "-1/4, 0/1");
    CHECK(affineCoefficientsText(divExact(divExact(S, 2).value() + 1, 3).value(), S) == "1/6, 1/3");

    CHECK(affineCoefficientsText(divFloor(S, 2), S) == "none");
    CHECK(affineCoefficientsText(moduloSize(S, 4), S) == "none");
    CHECK(affineCoefficientsText(S * S, S) == "none");
    CHECK(affineCoefficientsText(S + T, S) == "none");
    CHECK(affineCoefficientsText(T, S) == "none");
    CHECK(affineCoefficientsText(S, S + 1) == "none");
}

TEST_CASE("Comparisons of two inline literals are decided predicates", "[musym][symint]")
{
    auto const Three = SymInt { 3 };
    auto const Four  = SymInt { 4 };

    CHECK(structurallyEqual(Three < Four, SymPredicate::alwaysTrue()));
    CHECK(structurallyEqual(Three <= Three, SymPredicate::alwaysTrue()));
    CHECK(structurallyEqual(Three > Four, SymPredicate::alwaysFalse()));
    CHECK(structurallyEqual(Three >= Four, SymPredicate::alwaysFalse()));
    CHECK(structurallyEqual(Three == Three, SymPredicate::alwaysTrue()));
    CHECK(structurallyEqual(Three != Three, SymPredicate::alwaysFalse()));

    // The core folds the same comparison to the same constant.
    auto const X = SymInt::symbol("x");
    CHECK(structurallyEqual(substitute(X < Four, SymIntSubstitutionMap { { X, Three } }), Three < Four));
    CHECK((X < Four).toString() == "x <= 3");
}

TEST_CASE("Renaming equals substitution by the same symbols", "[musym][symint]")
{
    auto const X = SymInt::symbol("x");
    auto const Y = SymInt::symbol("y");
    auto const Z = SymInt::symbol("z");
    auto const V = SymInt::symbol("v");
    auto const W = SymInt::symbol("w");

    // A swap, plus an entry for a symbol none of the expressions contain.
    SymbolRenaming const        Renaming { { "x", "y" }, { "y", "x" }, { "w", "v" } };
    SymIntSubstitutionMap const Mapping { { X, Y }, { Y, X }, { W, V } };

    for (SymInt const& Expr : { X + 2 * Y, X * Z - 1, Z, SymInt { 3 }, divFloor(X, Y + 1) })
        CHECK(structurallyEqual(rename(Expr, Renaming), substitute(Expr, Mapping)));
    CHECK(structurallyEqual(rename(X - Y, Renaming), Y - X));

    SymPredicate const Predicate = X < Y + Z;
    CHECK(structurallyEqual(rename(Predicate, Renaming), substitute(Predicate, Mapping)));
    CHECK(structurallyEqual(rename(Z < 4, Renaming), Z < 4));
    CHECK_THROWS_AS(rename(X, SymbolRenaming { { "x", "1" } }), std::invalid_argument);
}

TEST_CASE("Substitution that makes a divisor zero throws std::domain_error", "[musym][symint]")
{
    auto const X = SymInt::symbol("x");
    auto const Y = SymInt::symbol("y");

    // Substituting x for y makes x - y zero, leaving floordiv(64, 0).
    SymInt const Expr = divFloor(SymInt { 64 }, X - Y);
    CHECK_THROWS_AS(substitute(Expr, { { Y, X } }), std::domain_error);
    CHECK_THROWS_AS(substitute(Expr < 4, { { Y, X } }), std::domain_error);
}

TEST_CASE("Renaming that makes a divisor zero throws std::domain_error", "[musym][symint]")
{
    auto const X = SymInt::symbol("x");
    auto const Y = SymInt::symbol("y");

    SymInt const Expr = divFloor(SymInt { 64 }, X - Y);
    CHECK_THROWS_AS(rename(Expr, { { "y", "x" } }), std::domain_error);
    CHECK_THROWS_AS(rename(Expr < 4, { { "y", "x" } }), std::domain_error);
}

TEST_CASE("SymInt::toString throws when output exceeds MaxTextLength", "[musym][symint]")
{
    CHECK_THROWS_AS(sharedDivisions().toString(), std::length_error);
}

TEST_CASE("Diagnostics truncate oversized expressions and comparison sides", "[musym][symint]")
{
    SymInt const y      = SymInt::symbol("y");
    SymInt const Shared = sharedDivisions();
    auto const   Result = Shared.evaluateExact();
    REQUIRE_FALSE(Result.has_value());
    CHECK(Result.error().Kind == EvaluationErrorKinds::NotStatic);
    CHECK(Result.error().Detail.contains("<truncated>"));
    CHECK(Result.error().Detail.size() < 2 * core::MaxPrintedLength);
    CHECK(detail::diagnosticText(Shared <= y).contains("<truncated>"));

    CHECK(detail::diagnosticText(y + 1) == (y + 1).toString());
    CHECK(Shared.toDiagnosticString().contains("<truncated>"));
    CHECK(Shared.toDiagnosticString().size() < 2 * core::MaxPrintedLength);
    CHECK((y + 1).toDiagnosticString() == (y + 1).toString());
    CHECK(detail::diagnosticText(y <= SymInt { 1 }) == (y <= SymInt { 1 }).toString());
}

TEST_CASE("Inline literals report no symbols and print as decimal integers", "[musym][symint]")
{
    auto const Value = SymInt { -42 };
    CHECK(Value.freeSymbols().empty());
    CHECK_FALSE(Value.isSymbol());
    CHECK(Value.toString() == "-42");
    CHECK(SymInt { Lowest }.toString() == "-9223372036854775807");
    CHECK(Value.evaluateExact().value() == -42);
    CHECK(SymInt::symbol("x").isSymbol());
    CHECK_FALSE((SymInt::symbol("x") + 1).isSymbol());
}

TEST_CASE("A literal converts to the same core node on every call", "[musym][symint]")
{
    auto const Value = SymInt { 12 };
    auto const First = detail::Access::expr(Value);

    CHECK(First == detail::Access::expr(Value));
    CHECK(First == literalNode(12));
    CHECK(core::literal(First) == 12);
    CHECK(detail::Access::symInt(First).literalInt64() == 12);

    // A symbolic value returns the node it holds.
    auto const X = SymInt::symbol("x");
    CHECK(detail::Access::expr(X) == detail::Access::expr(SymInt::symbol("x")));

    CHECK_THROWS_AS(detail::Access::expr(SymInt { std::numeric_limits<std::int64_t>::min() }), std::overflow_error);
}

TEST_CASE("SymInt is two words wide", "[musym][symint]")
{
    // One inline value plus one nullable node pointer.
    STATIC_CHECK(sizeof(SymInt) == 2 * sizeof(void*));
}

TEST_CASE("Truncating division keeps an integer offset inside the truncation", "[musym][symint]")
{
    // truncate(n + x) is n + truncate(x) only when x and n + x share a sign.
    auto const A = SymInt::symbol("a");
    CHECK(structurallyEqual(substitute(divTruncate(A - SymInt { 6 }, SymInt { 6 }), { { A, SymInt { 2 } } }), SymInt { 0 }));
    CHECK(structurallyEqual(substitute(modulo(A + SymInt { 6 }, SymInt { 3 }), { { A, SymInt { -4 } } }), SymInt { 2 }));
}

TEST_CASE("Ceiling of an integer offset canonicalizes the rest of the sum", "[musym][symint]")
{
    auto const C       = SymInt::symbol("c");
    auto const Offset  = SymInt { 512 } + divTruncate(C, SymInt { 7 });
    auto const Rounded = divCeil(Offset, SymInt { 1 });
    CHECK(structurallyEqual(Rounded, Offset));

    auto const Parsed = SymInt::parse(Rounded.toString());
    REQUIRE(Parsed.has_value());
    CHECK(Parsed->toString() == Rounded.toString());
}

TEST_CASE("Substituting a power key leaves the other powers of its base alone", "[musym][symint]")
{
    // Under {j**2: w}, the divisor j stays j: it is not a power of w.
    auto const J        = SymInt::symbol("j");
    auto const B        = SymInt::symbol("b");
    auto const W        = SymInt::symbol("w");
    auto const Replaced = substitute(divFloor(B + power(J, 2), J), { { power(J, 2), W } });
    auto const Value    = substitute(Replaced, { { J, SymInt { -3 } }, { B, SymInt { 1 } }, { W, SymInt { 9 } } });
    INFO("replaced: " << Replaced.toString());
    CHECK(structurallyEqual(Value, SymInt { -4 }));
}

TEST_CASE("A composite key replaces an identical subexpression and a summand equal to a key with one term", "[musym][symint]")
{
    auto const A = SymInt::symbol("a");
    auto const B = SymInt::symbol("b");
    auto const C = SymInt::symbol("c");
    auto const W = SymInt::symbol("w");

    SymIntSubstitutionMap const Sum { { A + B, SymInt { 7 } } };
    CHECK(structurallyEqual(substitute(A + B, Sum), SymInt { 7 }));
    CHECK(structurallyEqual(substitute(divFloor(A + B, C), Sum), divFloor(SymInt { 7 }, C)));
    // A multiple of the key and a larger sum that holds its terms are different subexpressions.
    CHECK(structurallyEqual(substitute(2 * A + 2 * B, Sum), 2 * A + 2 * B));
    CHECK(structurallyEqual(substitute(A + B + C, Sum), A + B + C));

    SymIntSubstitutionMap const Doubled { { 2 * A, W } };
    CHECK(structurallyEqual(substitute(2 * A + C, Doubled), W + C));
    CHECK(structurallyEqual(substitute(4 * A + C, Doubled), 4 * A + C));
    CHECK(structurallyEqual(substitute(A + C, Doubled), A + C));
}

}    // namespace musym::test
