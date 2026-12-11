// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/core/Expr.hpp"

#include <cstdint>
#include <expected>
#include <latch>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <variant>
#include <vector>

#include <catch2/catch_all.hpp>

#include "musym/core/Fold.hpp"
#include "musym/core/Parse.hpp"
#include "musym/core/Print.hpp"
#include "musym/core/Relation.hpp"

using namespace musym::core;

namespace
{

/// \brief The context of the expressions in this file; it lives until the process exits.
Context& ctx()
{
    static Context Instance;
    return Instance;
}

Expr x()
{
    return symbol(ctx(), "x");
}

Expr y()
{
    return symbol(ctx(), "y");
}

Expr c(std::int64_t const Value)
{
    return constant(ctx(), Value);
}

Expr parsed(char const* Text)
{
    auto const Result = parseExpr(ctx(), Text);
    REQUIRE(Result.has_value());
    return *Result;
}

template<typename T>
ParseErrors errorKind(std::expected<T, ParseError> const& Result)
{
    REQUIRE_FALSE(Result.has_value());
    return Result.error().Kind;
}

bool parsesBack(Expr const Value)
{
    auto const Parsed = parseExpr(ctx(), toString(Value));
    return Parsed.has_value() && *Parsed == Value;
}

}    // namespace

TEST_CASE("Equal sums are one node, ordered by symbol name")
{
    CHECK(add(x(), y()) == add(y(), x()));
    CHECK(toString(add(y(), x())) == "x + y");
    CHECK(mul(c(2), add(x(), c(1))) == add(scale(2, x()), c(2)));
    CHECK(sub(x(), x()) == c(0));
    CHECK(mul(scale(3, x()), scale(2, y())) == scale(6, mul(x(), y())));
    CHECK(pow(x(), 0) == c(1));
}

TEST_CASE("Identical expression structures have equal hashes across contexts")
{
    Context    Other;
    auto const Value = parsed("floordiv(x + 3, 8) + min(y, 4)");
    CHECK(std::hash<Expr> {}(clone(Value, Other)) == std::hash<Expr> {}(Value));
    CHECK(std::hash<Expr> {}(Expr {}) == 0);
}

TEST_CASE("A product expands while its terms stay within budget")
{
    // Degree 5 in three symbols: at most 56 terms once like terms merge.
    auto const Z          = symbol(ctx(), "z");
    auto const Cubed      = add(add(scale(3, x()), scale(3, y())), sub(neg(Z), c(6)));
    Term const Factors[]  = { { 1, x() }, { 1, add(x(), c(8)) }, { 1, add(add(scale(2, x()), scale(2, y())), c(-3)) }, { 3, Cubed } };
    auto const Polynomial = mul(ctx(), Factors);
    REQUIRE(Polynomial->kind() == Kinds::Add);
    CHECK(Polynomial->terms().size() <= 64);
    // Expanding 60 · 2000 summand pairs would exceed the work limit, so the product stays unexpanded.
    auto const sum = [](char const* Prefix, int const Count)
    {
        std::vector<Term> Terms;
        for (int i = 0; i < Count; ++i)
            Terms.push_back(Term { 1, symbol(ctx(), Prefix + std::to_string(i)) });
        return add(ctx(), Terms, 1);
    };
    CHECK(mul(sum("a", 60), sum("b", 2000))->kind() == Kinds::Mul);
}

TEST_CASE("A product's expansion decision excludes its outer numeric coefficient")
{
    auto const Count       = GENERATE(7, 8);
    auto const Coefficient = GENERATE(std::int64_t { -2 }, std::int64_t { -1 }, std::int64_t { 1 }, std::int64_t { 2 });
    CAPTURE(Count, Coefficient);
    std::vector<Term> First, Second;
    for (int i = 0; i < Count; ++i)
        First.push_back(Term { 1, symbol(ctx(), "a" + std::to_string(i)) });
    First.push_back(Term { 1, exactDiv(symbol(ctx(), "t"), c(2)) });
    for (int i = 0; i < 9; ++i)
        Second.push_back(Term { 1, symbol(ctx(), "b" + std::to_string(i)) });
    auto const A       = add(ctx(), First);
    auto const B       = add(ctx(), Second);
    auto const Product = mul(A, B);
    REQUIRE(Product);
    CHECK(Product->kind() == (Count == 7 ? Kinds::Add : Kinds::Mul));
    Term const Factors[] = { { 1, c(Coefficient) }, { 1, A }, { 1, B } };
    auto const Scaled    = mul(ctx(), Factors);
    REQUIRE(Scaled);
    CHECK(Scaled == scale(Coefficient, Product));
    CHECK(parsesBack(Scaled));
    // A kept product is stored inside the scaled term; it must rebuild on its own too.
    auto const Inner = Scaled->kind() == Kinds::Add && Scaled->terms().size() == 1 ? Scaled->terms().front().Operand : Scaled;
    if (Inner->kind() == Kinds::Mul)
        CHECK(mul(ctx(), Inner->terms()) == Inner);
    CHECK(parsesBack(Inner));
}

TEST_CASE("A failed product expansion keeps the original sums")
{
    auto const Max     = std::numeric_limits<std::int64_t>::max();
    auto const A       = add(scale(Max, symbol(ctx(), "a")), symbol(ctx(), "b"));
    auto const B       = add(scale(2, symbol(ctx(), "c")), symbol(ctx(), "d"));
    auto const Product = mul(A, B);
    REQUIRE(Product);
    CHECK(Product->kind() == Kinds::Mul);
    CHECK(mul(ctx(), Product->terms()) == Product);
    CHECK(parsesBack(Product));
    // A successful expansion still fails if applying its outer coefficient leaves int64.
    auto const Small = mul(add(x(), y()), add(x(), c(2)));
    REQUIRE(Small);
    CHECK_FALSE(mul(c(Max), Small));
}

TEST_CASE("An overflowing trial does not prevent a scaled product from keeping its sums")
{
    auto const*       Prefix = GENERATE("a", "x");
    auto const        Max    = std::numeric_limits<std::int64_t>::max();
    auto const        A      = add(scale(Max, symbol(ctx(), std::string(Prefix) + "0")), symbol(ctx(), std::string(Prefix) + "1"));
    std::vector<Term> Terms;
    for (int i = 0; i < 65; ++i)
        Terms.push_back(Term { 1, symbol(ctx(), "m" + std::to_string(i)) });
    auto const B       = add(ctx(), Terms);
    auto const Product = mul(A, B);
    REQUIRE(Product);
    CHECK(mul(Product, c(2)) == scale(2, Product));
    Term const Factors[] = { { 1, c(2) }, { 1, A }, { 1, B } };
    CHECK(mul(ctx(), Factors) == scale(2, Product));
    auto const Grouped = mul(A, mul(B, c(2)));
    REQUIRE(Grouped);
    CHECK(Grouped->kind() == Kinds::Mul);
    CHECK(mul(ctx(), Grouped->terms()) == Grouped);
    CHECK(parsesBack(Grouped));
}

TEST_CASE("Expanding a product reuses the kept products in its summands")
{
    // Each level puts the previous level's kept power into the summands of the next expansion. Expanding every nested
    // kept power again takes time exponential in the number of levels.
    auto const B      = symbol(ctx(), "b");
    auto const step   = [&](Expr const E) { return add(add(scale(4, mul(x(), pow(add(E, c(1)), 4))), B), c(1)); };
    auto const First  = step(y());
    auto const Second = step(First);
    CHECK(First == parsed("b + 4*x + 16*x*y + 24*x*y**2 + 16*x*y**3 + 4*x*y**4 + 1"));
    CHECK(Second == parsed("b + 4*x*(b + 4*x + 16*x*y + 24*x*y**2 + 16*x*y**3 + 4*x*y**4 + 2)**4 + 1"));
    auto E = Second;
    for (int i = 3; i < 12; ++i)
        E = step(E);
    REQUIRE(E);
    auto const Power = pow(add(E, c(1)), 4);
    REQUIRE(Power);
    CHECK(Power->kind() == Kinds::Mul);
    CHECK(mul(ctx(), Power->terms()) == Power);
}

TEST_CASE("A summand product has the form of the same product built on its own")
{
    // The square of the kept product moves (y - 2222223)**8 out of the expansion, so (x + y)**2 expands.
    auto const Kept = mul(add(x(), y()), pow(sub(y(), c(2222223)), 4));
    REQUIRE(Kept);
    REQUIRE(Kept->kind() == Kinds::Mul);
    auto const KeptSquared = mul(Kept, Kept);
    REQUIRE(KeptSquared);
    CHECK(KeptSquared->kind() == Kinds::Add);
    Term const Summands[] = { { 1, KeptSquared }, { 2, mul(x(), Kept) }, { 1, pow(x(), 2) } };
    auto const Square     = pow(add(Kept, x()), 2);
    CHECK(Square == add(ctx(), Summands));
    CHECK(parsesBack(Square));
}

TEST_CASE("Floor division extracts exact multiples and divides out the gcd")
{
    CHECK(floorDiv(add(scale(8, x()), c(3)), c(8)) == x());
    CHECK(floorDiv(add(scale(8, x()), y()), c(8)) == add(x(), floorDiv(y(), c(8))));
    CHECK(floorDiv(add(scale(2, x()), c(2)), c(4)) == floorDiv(add(x(), c(1)), c(2)));
    CHECK(floorDiv(floorDiv(x(), c(4)), c(8)) == floorDiv(x(), c(32)));
    CHECK(floorDiv(x(), c(-8)) == floorDiv(neg(x()), c(8)));
    CHECK(floorDiv(c(-7), c(2)) == c(-4));
    CHECK(ceilDiv(add(scale(8, x()), c(3)), c(8)) == add(x(), c(1)));
    CHECK(ceilDiv(c(-7), c(2)) == c(-3));
    CHECK(truncDiv(c(-7), c(2)) == c(-3));
}

TEST_CASE("Remainders drop multiples of the divisor")
{
    auto const I = symbol(ctx(), "i");
    auto const J = symbol(ctx(), "j");
    CHECK(mod(add(scale(128, I), J), c(128)) == mod(J, c(128)));
    CHECK(mod(mod(x(), c(256)), c(128)) == mod(x(), c(128)));
    CHECK(mod(mod(x(), c(4)), c(8)) == mod(x(), c(4)));
    CHECK(mod(scale(2, x()), c(4)) == scale(2, mod(x(), c(2))));
    CHECK(mod(x(), c(-4)) == neg(mod(neg(x()), c(4))));
    CHECK(mod(c(-7), c(2)) == c(1));
    CHECK(mod(c(7), c(-2)) == c(-1));
}

TEST_CASE("Dividend bounds determine quotients and remainders after removing multiples of the divisor")
{
    auto const Bit = mod(x(), c(2));
    CHECK(floorDiv(add(scale(4, y()), mod(x(), c(4))), c(4)) == y());
    CHECK(ceilDiv(add(add(scale(4, y()), Bit), c(1)), c(4)) == add(y(), c(1)));
    CHECK(mod(add(Bit, c(5)), c(4)) == add(Bit, c(1)));
    CHECK(mod(add(add(scale(4, y()), Bit), c(1)), c(4)) == add(Bit, c(1)));
    CHECK(mod(add(add(scale(8, y()), scale(2, Bit)), c(2)), c(8)) == add(scale(2, Bit), c(2)));
    // 1 + 2w lies in [3, 5]: its floor quotient by 3 is 1, so its remainder is 2w - 2.
    Expr const Inner[] = { c(2), y() };
    Expr const Outer[] = { c(1), min(Inner) };
    auto const W       = max(Outer);
    auto const A       = add(scale(2, W), c(1));
    CHECK(floorDiv(A, c(3)) == c(1));
    CHECK(mod(A, c(3)) == add(scale(2, W), c(-2)));
}

TEST_CASE("Division by zero keeps its node")
{
    CHECK(floorDiv(c(5), c(0))->kind() == Kinds::FloorDiv);
    CHECK(mod(x(), c(0))->kind() == Kinds::Mod);
    // A symbolic divisor may be assumed nonzero: floor(0/x) is 0.
    CHECK(floorDiv(c(0), x()) == c(0));
}

TEST_CASE("Min and max keep the extreme of arguments that differ by a literal")
{
    Expr const MinArgs[] = { add(x(), c(3)), add(x(), c(1)) };
    CHECK(min(MinArgs) == add(x(), c(1)));
    Expr const MaxArgs[]  = { x(), add(x(), c(2)), c(5), c(7) };
    Expr const Expected[] = { add(x(), c(2)), c(7) };
    CHECK(max(MaxArgs) == max(Expected));
    Expr const Inner[]  = { x(), y() };
    Expr const Nested[] = { min(Inner), c(4) };
    Expr const Flat[]   = { c(4), y(), x() };
    CHECK(min(Nested) == min(Flat));
    CHECK(abs(neg(x())) == abs(x()));
    CHECK(abs(c(-3)) == c(3));
}

TEST_CASE("Min and max normalize their arguments again after dropping some")
{
    // max(y, x) is redundant in a min that also contains y. Removing it exposes y as a common summand.
    auto const Z      = symbol(ctx(), "z");
    Expr const Args[] = { y(), add(sub(y(), Z), c(5)), max(std::vector { y(), x() }) };
    Expr const Rest[] = { c(0), sub(c(5), Z) };
    CHECK(min(Args) == add(y(), min(Rest)));
}

TEST_CASE("Relations become coprime e == 0, e != 0 or e <= 0")
{
    CHECK(relation(Comparisons::Less, x(), y()) == RelationResult { Relation { Relations::LessEqual, add(sub(x(), y()), c(1)) } });
    CHECK(
        relation(Comparisons::LessEqual, add(scale(2, x()), c(3)), c(0))
        == RelationResult { Relation { Relations::LessEqual, add(x(), c(2)) } }
    );
    CHECK(relation(Comparisons::Equal, scale(2, x()), c(3)) == RelationResult { false });
    CHECK(relation(Comparisons::NotEqual, scale(2, x()), c(3)) == RelationResult { true });
    CHECK(relation(Comparisons::Equal, neg(x()), c(0)) == RelationResult { Relation { Relations::Equal, x() } });
    CHECK(relation(Comparisons::GreaterEqual, c(3), c(4)) == RelationResult { false });
}

TEST_CASE("Printing a relation whose difference overflows keeps the operator")
{
    auto const [Comparison, Expected] = GENERATE(
        table<Comparisons, char const*>(
            { { Comparisons::Equal, "<null> == 0" }, { Comparisons::NotEqual, "<null> != 0" }, { Comparisons::LessEqual, "<null> <= 0" } }
        )
    );
    auto const Result = relation(Comparison, scale(std::numeric_limits<std::int64_t>::max(), x()), neg(x()));
    REQUIRE(std::holds_alternative<Relation>(Result));
    auto const& Value = std::get<Relation>(Result);
    REQUIRE_FALSE(Value.Value);
    CHECK(toString(Value) == Expected);
    CHECK(toString(Result) == Expected);
}

TEST_CASE("A normal form outside the int64 range is a null expression, and parsing reports it")
{
    CHECK_FALSE(scale(std::numeric_limits<std::int64_t>::max(), c(2)));
    CHECK(errorKind(parseExpr(ctx(), "99999999999999999999")) == ParseErrors::Overflow);
    CHECK(errorKind(parseExpr(ctx(), "9223372036854775807*x + 9223372036854775807*x")) == ParseErrors::Overflow);
}

TEST_CASE("A null operand or an invalid argument gives a null expression")
{
    Expr const Null;
    CHECK_FALSE(Null);
    CHECK_FALSE(add(x(), Null));
    CHECK_FALSE(mul(Null, x()));
    CHECK_FALSE(floorDiv(x(), Null));
    CHECK_FALSE(mod(Null, c(4)));
    CHECK_FALSE(exactDiv(Null, c(4)));
    CHECK_FALSE(abs(Null));
    Expr const WithNull[] = { x(), Null };
    CHECK_FALSE(min(WithNull));
    CHECK_FALSE(max(std::span<Expr const> {}));
    CHECK_FALSE(pow(x(), -1));
    auto const R = relation(Comparisons::LessEqual, Null, x());
    REQUIRE(std::holds_alternative<Relation>(R));
    CHECK_FALSE(std::get<Relation>(R).Value);
}

TEST_CASE("The int64 range is symmetric: INT64_MIN overflows")
{
    auto const Max = std::numeric_limits<std::int64_t>::max();
    CHECK_FALSE(c(std::numeric_limits<std::int64_t>::min()));
    CHECK_FALSE(sub(c(-Max), c(1)));
    CHECK(errorKind(parseExpr(ctx(), "x - 9223372036854775807 - 1")) == ParseErrors::Overflow);
    CHECK(errorKind(parseRelation(ctx(), "y - 9223372036854775807*x - x <= 0")) == ParseErrors::Overflow);
    CHECK(toString(sub(x(), c(Max))) == "x - 9223372036854775807");
    // floor(c/d)·d leaves int64 here, but the remainder fits: -(2^63 - 1) + 2·(3·2^61) = 2^62 + 1.
    CHECK(parsed("mod(x - 9223372036854775807, 6917529027641081856)") == mod(add(x(), c(4611686018427387905)), c(6917529027641081856)));
}

TEST_CASE("Summands that cancel near the int64 limits give one result in any order")
{
    auto const Max     = std::numeric_limits<std::int64_t>::max();
    Term const First[] = { Term { Max, x() }, Term { 1, x() }, Term { -1, x() } };
    Term const Other[] = { Term { Max, x() }, Term { -1, x() }, Term { 1, x() } };
    CHECK(add(ctx(), First) == scale(Max, x()));
    CHECK(add(ctx(), Other) == scale(Max, x()));
    Term const Literals[] = { Term { 1, c(Max) }, Term { 1, c(1) }, Term { -1, c(2) } };
    CHECK(add(ctx(), Literals) == c(Max - 1));
    // A zero factor gives 0 before the other literals multiply.
    Term const Factors[] = { Term { 1, c(Max) }, Term { 1, c(2) }, Term { 1, c(0) } };
    CHECK(mul(ctx(), Factors) == c(0));
    // Across calls, the first sum overflows on its own.
    CHECK_FALSE(add(add(scale(Max, x()), x()), neg(x())));
}

TEST_CASE("Powers take steps logarithmic in the exponent")
{
    CHECK(parsed("x**9223372036854775807") == pow(x(), std::numeric_limits<std::int64_t>::max()));
    CHECK(parsed("1**9223372036854775807") == c(1));
    CHECK(parsed("(-1)**9223372036854775807") == c(-1));
    CHECK(errorKind(parseExpr(ctx(), "(2*x)**4000000000")) == ParseErrors::Overflow);
    CHECK(errorKind(parseExpr(ctx(), "(x/2)**4000000000")) == ParseErrors::Overflow);
}

TEST_CASE("The parser reports overflow in exponents")
{
    auto const* Text = GENERATE(
        "x**(9223372036854775807+1)",
        "x**2**63",
        "2**(4611686018427387904*2)",
        "x**(-9223372036854775807-1)",
        "x**floor(9223372036854775807+1)"
    );
    CAPTURE(Text);
    auto const checkOverflow = [](auto const& Result)
    {
        REQUIRE_FALSE(Result.has_value());
        CHECK(Result.error().Kind == ParseErrors::Overflow);
    };
    checkOverflow(parseExpr(ctx(), Text));
    auto const Comparison = std::string(Text) + " <= 0";
    checkOverflow(parseRelation(ctx(), Comparison));
}

TEST_CASE("Bounds of powers handle large exponents")
{
    auto const NonNegative = parsed("abs(x)**9223372036854775807")->bounds();
    CHECK(NonNegative.Lower.has_value());
    CHECK(NonNegative.Lower == 0);
    CHECK_FALSE(NonNegative.Upper.has_value());

    auto const Binary = parsed("mod(x, 2)**9223372036854775807")->bounds();
    CHECK(Binary.Lower.has_value());
    CHECK(Binary.Lower == 0);
    CHECK(Binary.Upper.has_value());
    CHECK(Binary.Upper == 1);

    auto const Negative = parsed("(-mod(x, 2))**9223372036854775807")->bounds();
    CHECK(Negative.Lower.has_value());
    CHECK(Negative.Lower == -1);
    CHECK(Negative.Upper.has_value());
    CHECK(Negative.Upper == 0);

    auto const Overflowing = parsed("mod(x, 3)**63")->bounds();
    CHECK(Overflowing.Lower.has_value());
    CHECK(Overflowing.Lower == 0);
    CHECK_FALSE(Overflowing.Upper.has_value());
}

TEST_CASE("Min and max of no arguments are syntax errors")
{
    CHECK(errorKind(parseExpr(ctx(), "min()")) == ParseErrors::Syntax);
    CHECK(errorKind(parseRelation(ctx(), "x <= max()")) == ParseErrors::Syntax);
}

TEST_CASE("The parser reports syntax errors for malformed expressions")
{
    auto const Text = GENERATE(
        "",
        "   ",
        "(x + 1",
        "x + 1)",
        "min(x, y",
        "x y",
        "x + 1 2",
        "x +",
        "* x",
        "x * * y",
        "min(x,)",
        "mod(x)",
        "floordiv(x, 2, 3)",
        "abs(x, y)"
    );
    CAPTURE(Text);
    CHECK(errorKind(parseExpr(ctx(), Text)) == ParseErrors::Syntax);
}

TEST_CASE("An expression must not contain a comparison, and a relation must contain exactly one")
{
    CHECK(errorKind(parseExpr(ctx(), "x <= 1")) == ParseErrors::Syntax);
    CHECK(errorKind(parseExpr(ctx(), "x != 0")) == ParseErrors::Syntax);
    CHECK(errorKind(parseRelation(ctx(), "x")) == ParseErrors::Syntax);
    CHECK(errorKind(parseRelation(ctx(), "x <= y <= z")) == ParseErrors::Syntax);
    CHECK(errorKind(parseRelation(ctx(), "x = y")) == ParseErrors::Syntax);
    CHECK(errorKind(parseRelation(ctx(), "x <=")) == ParseErrors::Syntax);
}

TEST_CASE("The parser reads musym's printed syntax")
{
    CHECK(parsed("floor((1/8)*x)") == floorDiv(x(), c(8)));
    CHECK(parsed("32*ceiling((1/32)*batch) - batch") == sub(scale(32, ceilDiv(symbol(ctx(), "batch"), c(32))), symbol(ctx(), "batch")));
    CHECK(parsed("x - 4*truncate((1/4)*x)") == sub(x(), scale(4, truncDiv(x(), c(4)))));
    CHECK(parsed("floor((1/s0)*(s0*s1))") == floorDiv(mul(symbol(ctx(), "s0"), symbol(ctx(), "s1")), symbol(ctx(), "s0")));
    CHECK(parsed("floor((1/6)*a + c)") == floorDiv(add(symbol(ctx(), "a"), scale(6, symbol(ctx(), "c"))), c(6)));
    CHECK(parsed("-x**2") == neg(pow(x(), 2)));
    CHECK(parsed("max(x, 2) + min(y, 3) + abs(x)") != c(0));
    CHECK(parsed("(1/2)*x") == exactDiv(x(), c(2)));
    CHECK(parsed("x/y") == exactDiv(x(), y()));
    CHECK(errorKind(parseExpr(ctx(), "1.5")) == ParseErrors::NonIntegerLiteral);
    CHECK(errorKind(parseExpr(ctx(), "sin(x)")) == ParseErrors::UnknownFunction);
    CHECK(parsed("ceiling(7/mod(x, 1))") == ceilDiv(c(7), c(0)));
    CHECK(parsed("7/mod(x, 1)") == exactDiv(c(7), c(0)));
    CHECK(parseRelation(ctx(), "True") == RelationResult { true });
    CHECK(parseRelation(ctx(), " True\n") == RelationResult { true });
    CHECK(parseRelation(ctx(), "\tFalse ") == RelationResult { false });

    auto const Fact = parseRelation(ctx(), "0 <= (1/32)*T");
    REQUIRE(Fact.has_value());
    CHECK(*Fact == RelationResult { Relation { Relations::LessEqual, neg(symbol(ctx(), "T")) } });
    CHECK(errorKind(parseRelation(ctx(), "Contains(x, Integers)")) == ParseErrors::UnknownFunction);
}

TEST_CASE("Printed expressions parse back to themselves")
{
    CHECK(parsesBack(add(floorDiv(add(x(), c(3)), c(8)), mod(y(), c(4)))));
    CHECK(parsesBack(add(ceilDiv(x(), c(4)), truncDiv(y(), x()))));
    CHECK(parsesBack(sub(c(1), mul(add(x(), c(1)), add(y(), c(2))))));
    // A product past the expansion budget keeps its sums; parsing builds it in one call, as printed.
    std::vector<Term> Factors;
    for (int i = 0; i < 8; ++i)
        Factors.push_back(Term { 1, add(symbol(ctx(), "a" + std::to_string(i)), symbol(ctx(), "b" + std::to_string(i))) });
    CHECK(parsesBack(mul(ctx(), Factors)));
    Factors.back().Coefficient = 3;
    CHECK(parsesBack(mul(ctx(), Factors)));
}

TEST_CASE("A symbol renderer prints each symbol's name")
{
    SymbolRenderer const Render = [](std::string const& Name) { return "S." + Name; };
    CHECK(toString(floorDiv(add(x(), c(3)), c(8)), &Render) == "floordiv(S.x + 3, 8)");
    CHECK(toString(sub(x(), scale(2, y())), &Render) == "S.x - 2*S.y");
    CHECK(toString(c(7), &Render) == "7");
}

TEST_CASE("A sum of terms prints the terms in the given order and the constant last")
{
    Term const Terms[] = { Term { -2, y() }, Term { 1, x() } };
    CHECK(toString(Terms, 3) == "-2*y + x + 3");
    CHECK(toString(Terms, -3) == "-2*y + x - 3");
    CHECK(toString(std::span<Term const> {}, 0) == "0");
    CHECK(toString(std::span<Term const> {}, -5) == "-5");
    constexpr auto Min       = std::numeric_limits<std::int64_t>::min();
    Term const     Extreme[] = { Term { Min, x() } };
    CHECK(toString(Extreme, Min) == "-9223372036854775808*x - 9223372036854775808");
    SymbolRenderer const Render = [](std::string const& Name) { return "S." + Name; };
    CHECK(toString(Terms, 0, &Render) == "-2*S.y + S.x");
}

TEST_CASE("Symbol names are identifiers")
{
    CHECK(symbol(ctx(), "_x1")->name() == "_x1");
    CHECK_FALSE(symbol(ctx(), "a b"));
    CHECK_FALSE(symbol(ctx(), "1x"));
    CHECK_FALSE(symbol(ctx(), ""));
}

TEST_CASE("Products distribute over sums")
{
    auto const S0 = symbol(ctx(), "s0");
    auto const S1 = symbol(ctx(), "s1");
    CHECK(sub(mul(S0, add(S1, c(1))), mul(S0, S1)) == S0);
    CHECK(pow(add(x(), c(1)), 2) == add(add(pow(x(), 2), scale(2, x())), c(1)));
}

TEST_CASE("A remainder plus the divisor times its floor quotient is the dividend", "[core]")
{
    auto const X = symbol(ctx(), "x"), Y = symbol(ctx(), "y");
    CHECK(parsed("128*floor((1/128)*x) + mod(x, 128)") == X);
    CHECK(parsed("1 + y + 128*floor((1/128)*x) + mod(x, 128)") == add(add(X, Y), c(1)));
    CHECK(parsed("2*mod(x + y, 8) + 16*floor((1/8)*(x + y))") == scale(2, add(X, Y)));
    CHECK(parsed("mod(x, 8) + 16*floor((1/8)*x)") == add(mod(X, c(8)), scale(16, floorDiv(X, c(8)))));
}

TEST_CASE("Rule matching that overflows int64 keeps the sum")
{
    // The quotient would need the coefficient 4·2^62, so the remainder and the quotient stay apart.
    auto const C = c(static_cast<std::int64_t>(std::uint64_t { 1 } << 62U));
    CHECK(toString(add(scale(4, mod(x(), C)), floorDiv(x(), C))) == "floordiv(x, 4611686018427387904) + 4*mod(x, 4611686018427387904)");
    // The remainder form would need the constant -INT64_MAX - 1.
    Term const Terms[] = { Term { 1, x() }, Term { -2, floorDiv(add(x(), c(1)), c(2)) } };
    CHECK(toString(add(ctx(), Terms, -std::numeric_limits<std::int64_t>::max())) == "x - 2*floordiv(x + 1, 2) - 9223372036854775807");
}

TEST_CASE("A remainder rewrite that overflows preserves the representable remainder")
{
    auto const Max                 = std::numeric_limits<std::int64_t>::max();
    auto const One                 = symbol(ctx(), "u");
    auto const Two                 = symbol(ctx(), "v");
    auto const [Dividend, Divisor] = GENERATE_COPY(
        table<Expr, std::int64_t>({ { add(ctx(), std::vector<Term> { { 3, x() }, { -Max, One } }, 2), 3 },
                                    { add(ctx(), std::vector<Term> { { Max, One }, { Max / 2, Two } }, -Max), 5 } })
    );
    REQUIRE(Dividend);
    auto const Result = mod(Dividend, c(Divisor));
    REQUIRE(Result);
    CHECK(parsesBack(Result));
    auto const Bounds = Result->bounds();
    REQUIRE(Bounds.Lower.has_value());
    REQUIRE(Bounds.Upper.has_value());
    CHECK(*Bounds.Lower <= 1);
    CHECK(*Bounds.Upper >= 1);
}

TEST_CASE("Remainder recombination skips overflow after merging the complete candidate")
{
    auto const        Sign     = GENERATE(std::int64_t { 1 }, std::int64_t { -1 });
    auto const        Max      = std::numeric_limits<std::int64_t>::max();
    auto const        K        = Sign * (Max / 4);
    auto const        Dividend = add(scale(5, x()), c(1));
    std::vector<Term> Terms { { K, mod(Dividend, c(4)) }, { 4 * K, floorDiv(Dividend, c(4)) } };
    auto const        Kept = add(ctx(), Terms);
    REQUIRE(Kept);
    CHECK(Kept->kind() == Kinds::Add);
    CHECK(Kept->terms().size() == 2);
    CHECK(parsesBack(Kept));
    Terms.push_back(Term { -K, x() });
    CHECK(add(ctx(), Terms) == add(scale(4 * K, x()), c(K)));

    auto const        OffsetDividend = add(x(), c(1));
    std::vector<Term> OffsetTerms { { Sign, mod(OffsetDividend, c(2)) }, { 2 * Sign, floorDiv(OffsetDividend, c(2)) } };
    auto const        OffsetKept = add(ctx(), OffsetTerms, Sign * Max);
    REQUIRE(OffsetKept);
    CHECK(OffsetKept->kind() == Kinds::Add);
    CHECK(OffsetKept->terms().size() == 2);
    CHECK(parsesBack(OffsetKept));
    CHECK(add(ctx(), OffsetTerms, Sign * (Max - 1)) == add(scale(Sign, x()), c(Sign * Max)));
}

TEST_CASE("The remainder rule skips a remainder whose merged coefficient overflows")
{
    auto const        Sign     = GENERATE(std::int64_t { 1 }, std::int64_t { -1 });
    auto const        Max      = std::numeric_limits<std::int64_t>::max();
    auto const        Dividend = add(x(), c(1));
    std::vector<Term> Terms { { Sign, x() }, { -2 * Sign, floorDiv(Dividend, c(2)) }, { Sign * Max, mod(Dividend, c(2)) } };
    auto const        Kept = add(ctx(), Terms);
    REQUIRE(Kept);
    CHECK(Kept->terms().size() == 3);
    CHECK(parsesBack(Kept));
    Terms.back().Coefficient = Sign * (Max - 1);
    CHECK(add(ctx(), Terms) == add(scale(Sign * Max, mod(Dividend, c(2))), c(-Sign)));
}

TEST_CASE("Changing a dividend constant normalizes newly enabled remainder rewrites")
{
    auto const Operation = GENERATE(&floorDiv, &ceilDiv, &mod, &exactDiv);
    auto const Max       = std::numeric_limits<std::int64_t>::max();
    auto const A         = add(ctx(), std::vector<Term> { { -1, x() }, { 1, y() }, { 3, floorDiv(add(x(), c(2)), c(3)) } }, Max);
    auto const B         = add(ctx(), std::vector<Term> { { 1, x() }, { -2, floorDiv(add(x(), c(1)), c(2)) } }, -Max);
    for (auto const Dividend : { A, B })
    {
        REQUIRE(Dividend);
        CHECK(parsesBack(Dividend));
        for (auto const Divisor : { c(2), c(7) })
        {
            auto const Result = Operation(Dividend, Divisor);
            REQUIRE(Result);
            CAPTURE(toString(Result));
            CHECK(parsesBack(Result));
        }
    }
}

TEST_CASE("Min and max keep terms with their constant near the int64 limit")
{
    auto const Max = std::numeric_limits<std::int64_t>::max();
    auto const A   = add(ctx(), std::vector<Term> { { -1, x() }, { 1, y() }, { 3, floorDiv(add(x(), c(2)), c(3)) } }, Max);
    REQUIRE(A);
    auto const Z       = symbol(ctx(), "z");
    auto const Smaller = sub(A, c(1));
    REQUIRE(Smaller);
    for (auto const Operation : { &min, &max })
    {
        auto const Result = Operation(std::vector { A, Z });
        REQUIRE(Result);
        CHECK(parsesBack(Result));
    }
    CHECK(min(std::vector { A, Smaller, Z }) == min(std::vector { Smaller, Z }));
    CHECK(max(std::vector { A, Smaller, Z }) == max(std::vector { A, Z }));
}

TEST_CASE("Normalizing a relation repeats after a remainder rewrite changes its sign")
{
    auto const Comparison = GENERATE(Comparisons::Equal, Comparisons::NotEqual, Comparisons::LessEqual);
    auto const Max        = std::numeric_limits<std::int64_t>::max();
    auto const Value      = add(ctx(), std::vector<Term> { { 2, x() }, { -2, y() }, { -6, floorDiv(add(x(), c(2)), c(3)) } }, -Max + 1);
    REQUIRE(Value);
    auto const Result = relation(Comparison, Value, c(0));
    REQUIRE(std::holds_alternative<Relation>(Result));
    auto const& R = std::get<Relation>(Result);
    REQUIRE(R.Value);
    if (Comparison != Comparisons::LessEqual)
        CHECK(R.Value->terms().front().Coefficient > 0);
    CHECK(relation(Comparison, R.Value, c(0)) == Result);
    auto const Parsed = parseRelation(ctx(), toString(Result));
    REQUIRE(Parsed.has_value());
    CHECK(*Parsed == Result);
}

TEST_CASE("A remainder alone builds no quotient node")
{
    Context           Own;
    std::vector<Expr> Symbols;
    for (int i = 0; i < 100; ++i)
        Symbols.push_back(symbol(Own, "s" + std::to_string(i)));
    auto const Seven  = constant(Own, 7);
    auto const Before = Own.stats().Nodes;
    for (auto const S : Symbols)
        (void)mod(S, Seven);
    CHECK(Own.stats().Nodes - Before == Symbols.size());
}

TEST_CASE("A context owns its nodes, and a symbol is its name within a context")
{
    Context A, B;
    CHECK(A.stats().Nodes == 0);
    auto const XA = symbol(A, "x");
    auto const XB = symbol(B, "x");
    CHECK(A.stats().Nodes == 1);
    CHECK(&XA->context() == &A);
    CHECK(symbol(A, "x") == XA);
    CHECK(XA != XB);
}

TEST_CASE("An n-ary sum or product of no operands is a literal of its context")
{
    Context Own;
    CHECK(add(Own, {}, 5) == constant(Own, 5));
    CHECK(add(Own, {}) == constant(Own, 0));
    CHECK(mul(Own, {}) == constant(Own, 1));
}

TEST_CASE("Cloning copies an expression into another context and back to the same node")
{
    Context    Other;
    auto const E = parsed("floordiv(3*x + min(y, x - 4), 8) + mod(abs(x*y), 5) + exactdiv(y, 2)");
    auto const C = clone(E, Other);
    REQUIRE(C);
    CHECK(&C->context() == &Other);
    CHECK(toString(C) == toString(E));
    CHECK(clone(C, ctx()) == E);
    CHECK(clone(E, Other) == C);
    CHECK(clone(E, ctx()) == E);
    CHECK_FALSE(clone(Expr {}, Other));
}

TEST_CASE("Threads build the same nodes in one context")
{
    auto const build = [](Context& Ctx)
    {
        std::vector<Expr> Out;
        for (int i = 0; i < 2000; ++i)
        {
            auto const X = symbol(Ctx, "x" + std::to_string(i % 97));
            auto const Y = symbol(Ctx, "y" + std::to_string(i % 89));
            Out.push_back(floorDiv(add(scale(3, X), Y), constant(Ctx, 1 + i % 7)));
            // Test literals on both sides of each slot boundary. A sum stores only their values.
            Out.push_back(constant(Ctx, 1023 + i % 4));
            Out.push_back(constant(Ctx, -66 + i % 4));
        }
        return Out;
    };
    Context                        Shared;
    std::vector<std::vector<Expr>> Results(8);
    std::vector<std::thread>       Threads;
    // Start together so threads contend to intern the same literals.
    std::latch Start { static_cast<std::ptrdiff_t>(Results.size()) };
    for (std::size_t t = 0; t < Results.size(); ++t)
        Threads.emplace_back(
            [&, t]
            {
                Start.arrive_and_wait();
                Results[t] = build(Shared);
            }
        );
    for (auto& T : Threads)
        T.join();
    for (auto const& R : Results)
        CHECK(R == Results.front());
    // Later lookups through slots and shards find the same nodes.
    for (std::size_t i = 0; i < 4; ++i)
    {
        CHECK(constant(Shared, 1023 + static_cast<std::int64_t>(i)) == Results.front()[3 * i + 1]);
        CHECK(constant(Shared, -66 + static_cast<std::int64_t>(i)) == Results.front()[3 * i + 2]);
    }
    Context Alone;
    (void)build(Alone);
    CHECK(Shared.stats().Nodes == Alone.stats().Nodes);
}

TEST_CASE("A sum minus the divisor times its floor quotient is the remainder")
{
    auto const M = symbol(ctx(), "M");
    CHECK(sub(M, scale(16, floorDiv(M, c(16)))) == mod(M, c(16)));
    auto const E = add(x(), scale(3, y()));
    CHECK(add(scale(2, E), scale(-16, floorDiv(E, c(8)))) == scale(2, mod(E, c(8))));
    auto const B = symbol(ctx(), "b");
    // -(5 + b) - 2·floor(-(5 + b)/2) = mod(1 - b, 2), with the constant of the dividend accounted for.
    CHECK(sub(neg(add(B, c(5))), scale(2, floorDiv(neg(add(B, c(5))), c(2)))) == mod(sub(c(1), B), c(2)));
}

TEST_CASE("A symbolic divisor is assumed nonzero")
{
    auto const S0 = symbol(ctx(), "s0");
    auto const S1 = symbol(ctx(), "s1");
    CHECK(floorDiv(mul(S0, S1), S0) == S1);
    CHECK(mod(mul(S0, S1), S0) == c(0));
    CHECK(floorDiv(add(mul(S0, S1), scale(2, S0)), S0) == add(S1, c(2)));
    CHECK(floorDiv(add(mul(S0, S1), c(1)), S0) == add(S1, floorDiv(c(1), S0)));
    CHECK(mod(add(mul(S0, S1), c(-1)), S0) == mod(c(-1), S0));
    // A literal multiple of a sum divisor.
    CHECK(floorDiv(add(S0, c(1)), add(S0, c(1))) == c(1));
    CHECK(ceilDiv(add(scale(2, S0), c(2)), add(S0, c(1))) == c(2));
    CHECK(mod(add(scale(-3, S0), c(-3)), add(S0, c(1))) == c(0));
    CHECK(floorDiv(add(scale(2, S0), c(1)), add(S0, c(1)))->kind() == Kinds::FloorDiv);
    // A divisor with a literal coefficient.
    CHECK(floorDiv(scale(4, mul(S0, S1)), scale(2, S0)) == scale(2, S1));
    CHECK(floorDiv(scale(4, mul(S0, S1)), scale(2, S0)) == exactDiv(scale(4, mul(S0, S1)), scale(2, S0)));
    CHECK(mod(scale(6, mul(S0, S1)), scale(3, S0)) == c(0));
    CHECK(mod(scale(6, mul(S0, S1)), neg(S0)) == c(0));
    CHECK(truncDiv(scale(6, mul(S0, S1)), scale(-3, S0)) == scale(-2, S1));
    CHECK(floorDiv(add(scale(4, mul(S0, S1)), c(1)), scale(2, S0)) == add(scale(2, S1), floorDiv(c(1), scale(2, S0))));
    CHECK(floorDiv(scale(3, mul(S0, S1)), scale(2, S0))->kind() == Kinds::FloorDiv);
    // Multiples of one monomial divide to the rounded ratio of their coefficients.
    CHECK(ceilDiv(S0, scale(2, S0)) == c(1));
    CHECK(floorDiv(S0, scale(2, S0)) == c(0));
    CHECK(truncDiv(neg(S0), scale(2, S0)) == c(0));
    CHECK(floorDiv(scale(3, mul(S0, S1)), scale(-2, mul(S0, S1))) == c(-2));
    CHECK(mod(scale(3, S0), scale(2, S0)) == S0);
    CHECK(mod(scale(-3, mul(S0, S1)), scale(2, mul(S0, S1))) == mul(S0, S1));
    // A factor of every coefficient and constant cancels.
    CHECK(floorDiv(c(448), scale(7, S0)) == floorDiv(c(64), S0));
    CHECK(ceilDiv(add(scale(4, S1), c(6)), scale(2, S0)) == ceilDiv(add(scale(2, S1), c(3)), S0));
    CHECK(truncDiv(c(-9), scale(3, S0)) == truncDiv(c(-3), S0));
    CHECK(mod(add(scale(6, S1), c(4)), add(scale(2, S0), c(2))) == scale(2, mod(add(scale(3, S1), c(2)), add(S0, c(1)))));
    CHECK(floorDiv(add(scale(4, S1), c(6)), scale(3, S0))->args()[1] == scale(3, S0));
    // A zero dividend.
    CHECK(floorDiv(c(0), add(S0, c(1))) == c(0));
    CHECK(mod(c(0), add(S0, c(1))) == c(0));
    // A monomial multiple of a sum divisor.
    CHECK(floorDiv(add(mul(S0, S1), S1), add(S0, c(1))) == S1);
    CHECK(mod(add(scale(2, mul(S0, S1)), scale(2, S1)), add(S0, c(1))) == c(0));
    CHECK(mul(exactDiv(x(), add(S0, c(1))), add(S0, c(1))) == x());
    CHECK(floorDiv(add(mul(S0, S1), S0), add(S0, c(1)))->kind() == Kinds::FloorDiv);
    // Reject a candidate quotient if multiplying it by a divisor coefficient overflows int64.
    auto const Wide = add(scale(static_cast<std::int64_t>(std::uint64_t { 1 } << 62U), S0), S1);
    CHECK(floorDiv(Wide, add(S0, scale(4, S1)))->kind() == Kinds::FloorDiv);
}

TEST_CASE("Structural bounds decide divisions and min/max arguments")
{
    auto const K = symbol(ctx(), "k");
    CHECK(floorDiv(mod(K, c(8)), c(8)) == c(0));
    CHECK(mod(mod(K, c(6)), c(9)) == mod(K, c(6)));
    Expr const MaxArgs[] = { c(9), mod(K, c(6)) };
    CHECK(max(MaxArgs) == c(9));
    Expr const MinArgs[] = { c(-9), K, abs(x()) };
    Expr const MinKept[] = { c(-9), K };
    CHECK(min(MinArgs) == min(MinKept));
    Expr const Inner[]    = { c(0), K };
    Expr const Absorbed[] = { K, max(Inner) };
    CHECK(min(Absorbed) == K);
    Expr const Common[]   = { x(), add(x(), mul(x(), y())) };
    Expr const Factored[] = { c(0), mul(x(), y()) };
    CHECK(min(Common) == add(x(), min(Factored)));
    CHECK_FALSE(x()->bounds().Lower.has_value());
    CHECK(pow(x(), 2)->bounds().Lower.has_value());
    CHECK(pow(x(), 2)->bounds().Lower == 0);
}

TEST_CASE("A literal coefficient of an exact division moves into the numerator, for any divisor")
{
    CHECK(scale(2, exactDiv(y(), x())) == exactDiv(scale(2, y()), x()));
    CHECK(scale(2, exactDiv(y(), x())) == mul(c(2), exactDiv(y(), x())));
    CHECK(add(exactDiv(y(), x()), exactDiv(c(1), x())) == exactDiv(add(y(), c(1)), x()));
    CHECK(parsesBack(add(floorDiv(add(x(), c(3)), c(8)), exactDiv(y(), c(2)))));
    CHECK(parsesBack(scale(-2, exactDiv(y(), x()))));
}

TEST_CASE("Rewriting exact division preserves its values and may extend its domain")
{
    auto const S  = symbol(ctx(), "s");
    auto const S0 = symbol(ctx(), "s0");
    auto const S1 = symbol(ctx(), "s1");
    // splits·(axis/splits) = axis: what even splits of a symbolic axis rely on.
    CHECK(scale(4, exactDiv(S, c(4))) == S);
    CHECK(mul(c(4), exactDiv(S, c(4))) == S);
    CHECK(add(exactDiv(x(), c(2)), exactDiv(x(), c(2))) == x());
    CHECK(scale(3, exactDiv(x(), c(6))) == exactDiv(x(), c(2)));
    CHECK(neg(exactDiv(x(), c(2))) == exactDiv(neg(x()), c(2)));
    CHECK(exactDiv(add(scale(4, x()), y()), c(2)) == add(scale(2, x()), exactDiv(y(), c(2))));
    CHECK(exactDiv(scale(4, x()), c(6)) == exactDiv(scale(2, x()), c(3)));
    CHECK(exactDiv(exactDiv(x(), c(2)), c(3)) == exactDiv(x(), c(6)));
    CHECK(exactDiv(c(6), c(2)) == c(3));
    CHECK(exactDiv(c(7), c(2)) == add(c(3), exactDiv(c(1), c(2))));
    CHECK(exactDiv(mul(S0, S1), S0) == S1);
    CHECK(mul(exactDiv(x(), S0), S0) == x());
    CHECK(floorDiv(exactDiv(x(), c(2)), c(4)) == floorDiv(x(), c(8)));
    CHECK(mul(exactDiv(x(), c(2)), y()) == exactDiv(mul(x(), y()), c(2)));
    CHECK_FALSE(exactDiv(x(), c(4))->bounds().Lower.has_value());
    CHECK(exactDiv(mod(x(), c(9)), c(4))->bounds().Upper == 2);
    CHECK(parsed("2*i/3") == exactDiv(scale(2, symbol(ctx(), "i")), c(3)));
    CHECK(parsed("4 + j/32") == add(exactDiv(symbol(ctx(), "j"), c(32)), c(4)));
}

TEST_CASE("A divisor with an empty interval leaves the quotient unbounded")
{
    // (mod(y, 4) + 1)/8 has the empty interval [1, 0].
    auto const Quotient = parsed("floor(1/min(5, (Mod(y, 4) + 1)/8))");
    CHECK(Quotient->kind() == Kinds::FloorDiv);
    CHECK_FALSE(Quotient->bounds().Lower.has_value());
    CHECK_FALSE(Quotient->bounds().Upper.has_value());
}

TEST_CASE("A node knows the kinds in its tree")
{
    auto const Value = add(abs(x()), mod(min(std::vector<Expr> { x(), y() }), constant(ctx(), 3)));
    for (auto const K : { Kinds::Add, Kinds::Abs, Kinds::Sym, Kinds::Mod, Kinds::Min, Kinds::Const })
        CHECK(Value->hasKindWithin(K));
    for (auto const K : { Kinds::Max, Kinds::CeilDiv, Kinds::FloorDiv, Kinds::Mul })
        CHECK_FALSE(Value->hasKindWithin(K));
    CHECK_FALSE(x()->hasKindWithin(Kinds::Const));
}

TEST_CASE("A node deeper than MaxDepth is a null expression")
{
    auto Chain = x();
    CHECK(Chain->depth() == 1);
    while (Chain->depth() < MaxDepth)
        Chain = floorDiv(Chain, y());
    CHECK(Chain->depth() == MaxDepth);
    CHECK_FALSE(floorDiv(Chain, y()));
    CHECK_FALSE(add(Chain, y()));
    CHECK_FALSE(scale(2, Chain));
    Context Other;
    CHECK(clone(clone(Chain, Other), ctx()) == Chain);
    CHECK(compare(Chain, floorDiv(Chain->args()[0], y())) == 0);
}

TEST_CASE("The parser rejects text nested deeper than MaxDepth")
{
    auto const nested = [](std::size_t const Levels) { return std::string(Levels, '(') + "x" + std::string(Levels, ')'); };
    CHECK(parsed(nested(MaxDepth - 1).c_str()) == x());
    auto const Deep = parseExpr(ctx(), nested(MaxDepth));
    REQUIRE_FALSE(Deep.has_value());
    CHECK(Deep.error().Kind == ParseErrors::Overflow);
    // Signs take no nesting level.
    CHECK(parsed((std::string(100000, '-') + "x").c_str()) == x());
    CHECK(parsed((std::string(100001, '-') + "x").c_str()) == neg(x()));
}

namespace
{

// Each level uses the previous level twice. Printed length doubles while node count grows linearly.
Expr sharedMinChain(int const Levels)
{
    auto Shared = x();
    for (int Level = 0; Level < Levels; ++Level)
        Shared = min(std::vector { add(Shared, y()), sub(y(), Shared) });
    return Shared;
}

}    // namespace

TEST_CASE("Diagnostic printing truncates shared expressions after 1 MiB")
{
    auto const Shared = sharedMinChain(40);
    REQUIRE(Shared);
    constexpr std::string_view Marker = "<truncated>";
    auto const                 Text   = toDiagnosticString(Shared);
    CHECK(Text.size() == MaxPrintedLength + Marker.size());
    CHECK(Text.ends_with(Marker));
    CHECK_FALSE(parseExpr(ctx(), Text).has_value());
    CHECK(toDiagnosticString(add(x(), y())) == toString(add(x(), y())));
}

TEST_CASE("toString prints expressions larger than 1 MiB in full")
{
    // 17 levels print about 1.3 MiB. Parsing that text is slow in Debug builds.
    auto const Shared = sharedMinChain(17);
    REQUIRE(Shared);
    auto const Text = toString(Shared);
    CHECK(Text.size() > MaxPrintedLength);
    CHECK_FALSE(Text.contains("<truncated>"));
    Term const Terms[] = { Term { 2, Shared } };
    CHECK(toString(Terms, 0).contains(Text));
}

TEST_CASE("A node of depth MaxDepth with a negative literal parses back from its printed form")
{
    for (auto Chain : { c(-5), floorDiv(c(-5), x()) })
    {
        while (Chain->depth() < MaxDepth)
            Chain = floorDiv(Chain, y());
        CHECK(parsed(toString(Chain).c_str()) == Chain);
    }
}

TEST_CASE("A sum of many remainders and their floor quotients recombines every pair")
{
    std::vector<Term> Terms, Dividends;
    for (int i = 0; i < 200; ++i)
    {
        auto const P = symbol(ctx(), "p" + std::to_string(i));
        Terms.push_back(Term { 1, mod(P, c(2)) });
        Terms.push_back(Term { 2, floorDiv(P, c(2)) });
        Dividends.push_back(Term { 1, P });
    }
    CHECK(add(ctx(), Terms) == add(ctx(), Dividends));
}

TEST_CASE("A dividend minus its remainder is a multiple of the remainder divisor")
{
    auto const DivisorMultiple = sub(x(), mod(x(), c(128)));
    CHECK(mod(add(DivisorMultiple, c(127)), c(128)) == c(127));
    CHECK(floorDiv(add(DivisorMultiple, c(127)), c(128)) == floorDiv(x(), c(128)));
    CHECK(ceilDiv(DivisorMultiple, c(128)) == floorDiv(x(), c(128)));
    CHECK(mod(add(sub(scale(3, x()), scale(3, mod(x(), c(256)))), c(5)), c(128)) == c(5));
    CHECK(floorDiv(add(x(), mod(x(), c(128))), c(128))->kind() == Kinds::FloorDiv);
}

TEST_CASE("Bounded printing returns nullopt for text over the limit")
{
    auto const Value = add(floorDiv(x(), c(8)), y());
    auto const Text  = toString(Value);
    CHECK(toBoundedString(Value, Text.size()) == Text);
    CHECK(toBoundedString(Value, Text.size() - 1) == std::nullopt);

    Term const Terms[] = { Term { 2, x() }, Term { -1, y() } };
    auto const Sum     = toString(Terms, 3);
    CHECK(toBoundedString(Terms, 3, Sum.size()) == Sum);
    CHECK(toBoundedString(Terms, 3, Sum.size() - 1) == std::nullopt);
    CHECK(toDiagnosticString(Terms, 3) == Sum);

    // Each division uses the previous one twice, so the full text exceeds 2^60 bytes.
    auto Shared = x();
    for (int i = 0; i < 60; ++i)
        Shared = floorDiv(Shared, add(Shared, y()));
    REQUIRE(Shared);
    CHECK(toBoundedString(Shared, 1024) == std::nullopt);
}

TEST_CASE("An interval's join is the hull of the bounds and drops a bound that either side lacks")
{
    CHECK(Interval { 0, 5 }.join(Interval { std::nullopt, 3 }) == Interval { std::nullopt, 5 });
    CHECK(Interval { 0, 5 }.join(Interval { 2, std::nullopt }) == Interval { 0, std::nullopt });
    // An empty interval still contributes its bounds
    CHECK(Interval { 5, 3 }.join(Interval { 0, 1 }) == Interval { 0, 3 });
}

TEST_CASE("An interval's single value is an engaged optional only when both bounds are equal")
{
    CHECK(Interval { 0, 0 }.singleValue() == 0);
    CHECK_FALSE(Interval {}.singleValue() == 0);
    CHECK_FALSE(Interval { 0, std::nullopt }.singleValue().has_value());
    CHECK_FALSE(Interval { 4, 3 }.singleValue().has_value());
}

TEST_CASE("evaluate returns nullopt for undefined nodes, missing symbols, or overflow")
{
    auto const at = [](Expr const E, std::int64_t const X, std::int64_t const Y = 0)
    { return evaluate(E, [&](Expr const S) -> OptInt { return S == x() ? X : Y; }); };
    CHECK(at(parsed("3*x + mod(x, 4) - floordiv(x, 4)"), 7) == 23);
    CHECK(at(parsed("ceildiv(x, 4) + truncdiv(-x, 2)"), 5) == 0);
    CHECK(at(parsed("max(x, y) - min(x, y) + abs(x - y)"), 2, 9) == 14);
    CHECK(at(parsed("exactdiv(x, 4)"), 8) == 2);
    CHECK(at(parsed("exactdiv(x, 4)"), 6) == std::nullopt);
    CHECK(at(parsed("floordiv(x, y)"), 6, 0) == std::nullopt);
    CHECK(at(parsed("x*x*x"), static_cast<std::int64_t>(1ULL << 22U)) == std::nullopt);
    // At x = 1, y = 0, rebuilding merges the sole exact division into the floor division, giving floordiv(1, 8) = 0.
    // Direct evaluation preserves exactdiv(1, 4), which is undefined.
    CHECK(at(parsed("floordiv(exactdiv(x, 4) + y, 2)"), 1, 0) == std::nullopt);
    CHECK(at(parsed("floordiv(exactdiv(x, 4) + y, 2)"), 4, 0) == 0);
    CHECK(evaluate(parsed("x + y"), [](Expr const S) -> OptInt { return S == x() ? OptInt { 1 } : std::nullopt; }) == std::nullopt);
}

TEST_CASE("foldPostOrder combines a node's operands first, in operand order")
{
    auto const formatTree = [](Expr const E, std::span<std::string const> const Operands) -> std::optional<std::string>
    {
        if (E->kind() == Kinds::Sym)
            return std::string { E->name() };
        if (E->kind() == Kinds::Const)
            return std::to_string(E->value());
        std::string Result = "(";
        for (auto const& Operand : Operands)
            Result += (Result.size() > 1 ? " " : "") + Operand;
        return Result + ")";
    };
    CHECK(foldPostOrder<std::string>(parsed("floordiv(x + 2*y, 3)"), formatTree) == "((x y) 3)");
    CHECK(foldPostOrder<std::string>(x(), formatTree) == "x");
}

TEST_CASE("foldPostOrder combines each operation once and each leaf once per occurrence")
{
    std::unordered_set<Node const*> Operations;
    int                             OperationCalls = 0;
    int                             SymbolCalls    = 0;
    auto const                      count          = [&](Expr const E, std::span<std::monostate const>) -> std::optional<std::monostate>
    {
        if (E->kind() == Kinds::Sym)
            ++SymbolCalls;
        else if (E->kind() != Kinds::Const)
        {
            ++OperationCalls;
            Operations.insert(E.get());
        }
        return std::monostate {};
    };

    SECTION("a symbol is combined at each occurrence")
    {
        foldPostOrder<std::monostate>(parsed("x + floordiv(x, 2)"), count);
        CHECK(SymbolCalls == 2);
    }

    SECTION("a shared operation is combined once")
    {
        // Each level holds the previous one twice, so the paths double with every level.
        Expr Shared = x();
        for (int i = 0; i < 6; ++i)
            Shared = add(floorDiv(Shared, c(2)), mod(Shared, c(3)));
        REQUIRE(Shared);
        REQUIRE(Shared->depth() > MaxDepthWithoutSharedCompoundNodes);
        foldPostOrder<std::monostate>(Shared, count);
        CHECK(OperationCalls == static_cast<int>(Operations.size()));
    }
}

TEST_CASE("foldPostOrder ends at the first node whose result is nullopt")
{
    bool       Ended   = false;
    auto const stopAtY = [&](Expr const E, std::span<std::monostate const>) -> std::optional<std::monostate>
    {
        CHECK_FALSE(Ended);
        Ended = E == y();
        return Ended ? std::nullopt : std::optional { std::monostate {} };
    };
    CHECK_FALSE(foldPostOrder<std::monostate>(parsed("floordiv(x + y, 2) + x"), stopAtY).has_value());
    CHECK(Ended);
}
