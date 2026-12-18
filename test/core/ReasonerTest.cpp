// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/core/Reasoner.hpp"

#include <algorithm>
#include <limits>
#include <optional>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include <catch2/catch_all.hpp>

#include "musym/core/Parse.hpp"
#include "musym/core/Print.hpp"

using namespace musym::core;

namespace
{

/// \brief The context of the expressions in this file; it lives until the process exits.
Context& ctx()
{
    static Context Instance;
    return Instance;
}

std::vector<RelationResult> facts(std::vector<char const*> const& Texts)
{
    std::vector<RelationResult> Result;
    for (auto const* Text : Texts)
    {
        auto const R = parseRelation(ctx(), Text);
        REQUIRE(R.has_value());
        Result.push_back(*R);
    }
    return Result;
}

Expr parsed(char const* Text)
{
    auto const Result = parseExpr(ctx(), Text);
    REQUIRE(Result.has_value());
    return *Result;
}

Tribool prove(Reasoner const& R, char const* Text, Efforts const E = Efforts::Medium)
{
    auto const Relation = parseRelation(ctx(), Text);
    REQUIRE(Relation.has_value());
    return R.prove(*Relation, E);
}

using Range = std::pair<OptInt, OptInt>;

Range range(Reasoner const& R, char const* Text, Efforts const E = Efforts::Medium)
{
    auto const B = R.range(parsed(Text), E);
    return { B.Lower, B.Upper };
}

}    // namespace

TEST_CASE("A loop bound under a floor division bounds the induction variable", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "0 <= i", "i <= -1 + floor((1/32)*N)", "1 <= N", "N <= 1048576" }));
    CHECK(prove(R, "32*i < N") == true);
    CHECK(prove(R, "32*i + 32 <= N") == true);
    CHECK(prove(R, "32*i + 33 <= N") == Indeterminate);
    CHECK(range(R, "i") == Range { 0, 32767 });
    CHECK(range(R, "floor((1/32)*N)") == Range { 1, 32768 });
}

TEST_CASE("A bound under a min holds for every argument", "[core][reasoner]")
{
    Reasoner const R(
        ctx(),
        facts(
            { "0 <= i",
              "i <= -1 + ceiling((1/128)*hidden)",
              "0 <= j",
              "j <= -1 + min(128, hidden - 128*i)",
              "1 <= hidden",
              "hidden <= 1048576" }
        )
    );
    CHECK(prove(R, "128*i + j < hidden") == true);
    CHECK(prove(R, "j <= 127") == true);
    CHECK(range(R, "j") == Range { 0, 127 });
    CHECK(range(R, "mod(128*i + j, 128)") == Range { 0, 127 });
}

TEST_CASE("Min and max remove redundant arguments under the facts", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "0 <= i", "i <= -1 + floor((1/64)*M)", "1 <= M", "M <= 1048576" }));
    CHECK(R.simplify(parsed("min(M, 64 + 64*i) - 64*i")) == constant(ctx(), 64));
    CHECK(R.simplify(parsed("max(0, min(M, 64 + 64*i) - 64*i)")) == constant(ctx(), 64));
    CHECK(R.simplify(parsed("min(M, i)")) == symbol(ctx(), "i"));
    CHECK(R.simplify(parsed("min(i, i + M - M)")) == symbol(ctx(), "i"));
    CHECK(R.simplify(parsed("max(M, 64*i)")) == symbol(ctx(), "M"));
}

TEST_CASE("Questions whose rewrites leave int64 get weaker answers", "[core][reasoner]")
{
    Reasoner const None(ctx(), facts({}));
    CHECK(range(None, "min(9223372036854775807, n - 1)") == Range { std::nullopt, 9223372036854775807 });
    CHECK(None.simplify(parsed("min(9223372036854775807, n - 1)")) == parsed("min(9223372036854775807, n - 1)"));
    CHECK(prove(None, "min(9223372036854775807, n - 1) <= 0") == Indeterminate);
    Reasoner const Far(ctx(), facts({ "-4611686018427387904 <= n", "n <= -4611686018427387903" }));
    CHECK(range(Far, "mod(2*n + 2, 3)") == Range { 0, 2 });
    // A fact with a null value is dropped.
    auto WithNull = facts({ "0 <= m", "m <= 1" });
    WithNull.push_back(Relation { Relations::LessEqual, Expr {} });
    Reasoner const NullFact(ctx(), WithNull);
    CHECK(range(NullFact, "m") == Range { 0, 1 });
    // A sum whose rebuild from simplified operands leaves int64 is not rewritten, and keeps its bounds.
    Reasoner const Rebuild(ctx(), facts({ "x == 1", "y == 1", "mod(z, 4) == 0", "0 <= z", "z <= 100" }));
    auto const     Sum = "4611686018427387904*x + 4611686018427387904*y + 4*floor(z/4)";
    CHECK(Rebuild.simplify(parsed(Sum)) == parsed(Sum));
    CHECK(range(Rebuild, Sum) == Range { 9223372036854775805, std::nullopt });
    // A question whose difference overflows has a null value and is not decided.
    auto const     X        = symbol(ctx(), "x");
    auto const     Overflow = relation(Comparisons::LessEqual, scale(std::numeric_limits<std::int64_t>::max(), X), neg(X));
    Reasoner const Positive(ctx(), facts({ "0 <= x" }));
    REQUIRE(!std::get<Relation>(Overflow).Value);
    CHECK(Positive.prove(Overflow) == Indeterminate);
    CHECK(Positive.prove(Overflow, Efforts::Low) == Indeterminate);
}

TEST_CASE("A reasoner on a new context answers as one on a destroyed context did", "[core][reasoner]")
{
    std::vector<Range> Answers;
    for (int Round = 0; Round < 2; ++Round)
    {
        Context                     Own;
        std::vector<RelationResult> Facts { parseRelation(Own, "0 <= i").value(), parseRelation(Own, "i <= 7").value() };
        Reasoner const              R(Own, Facts);
        auto const                  B = R.range(parseExpr(Own, "8*i + 3").value());
        Answers.push_back(Range { B.Lower, B.Upper });
    }
    CHECK(Answers[0] == Range { 3, 59 });
    CHECK(Answers[1] == Answers[0]);
}

TEST_CASE("Min and max keep an argument of every cycle of equal arguments", "[core][reasoner]")
{
    // The facts make every xi equal; isLessEqual proves xi <= xj only up to two steps ahead around the cycle. Medium adds
    // nothing here: its case splits need a min or max in xi - xj.
    Reasoner const R(ctx(), facts({ "x0 <= x1", "x1 <= x2", "x2 <= x3", "x3 <= x4", "x4 <= x5", "x5 <= x0" }));
    CHECK(R.simplify(parsed("min(x0, x2, x4, d)")) == parsed("min(d, x4)"));
    CHECK(R.simplify(parsed("max(x0, x2, x4, d)")) == parsed("max(d, x4)"));
    CHECK(prove(R, "min(x0, x2, x4, d) == d") == Indeterminate);
}

TEST_CASE("Remainders and roundings keep their full range unless the facts narrow them", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "0 <= i", "i <= -1 + floor((1/16)*M)", "1 <= M", "M <= 1048576" }));
    CHECK(range(R, "mod(M, 16)") == Range { 0, 15 });
    CHECK(range(R, "M - 16*floor((1/16)*M)") == Range { 0, 15 });
    CHECK(range(R, "16*ceiling((1/16)*M) - M") == Range { 0, 15 });
    CHECK(prove(R, "M <= 16*ceiling((1/16)*M)") == true);
    CHECK(prove(R, "0 == mod(M, 16)") == Indeterminate);
    CHECK(range(R, "M - mod(M, 2)") == Range { 16, 1048576 });
}

TEST_CASE("A zero remainder rounds the dividend's bounds to multiples", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "0 == mod(seq, 256)", "1 <= seq", "seq <= 1048576" }));
    CHECK(range(R, "seq") == Range { 256, 1048576 });
    CHECK(prove(R, "256 <= seq") == true);
    CHECK(prove(R, "seq == 0") == false);
    CHECK(prove(R, "0 == mod(29696 + seq/8, 2)") == true);
}

TEST_CASE("A relation splits on a min or max that intervals cannot decide", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "0 <= T" }));
    CHECK(prove(R, "mod(T, 16) < 1 + mod(-1 + min(16, 1 + T), 16)") == true);
    CHECK(prove(R, "mod(T, 16) < 1 + mod(-1 + min(16, 1 + T), 16)", Efforts::Low) == Indeterminate);
    CHECK(prove(R, "mod(T, 16) < mod(-1 + min(16, 1 + T), 16)") == Indeterminate);
}

TEST_CASE("Threads asking one reasoner get the answers one thread gets", "[core][reasoner]")
{
    auto const        Facts = facts({ "0 <= i", "i <= -1 + floor((1/64)*M)", "1 <= M", "M <= 1048576", "0 <= T" });
    std::vector<Expr> Values;
    for (auto const* Text : { "min(M, 64 + 64*i) - 64*i",
                              "max(0, min(M, 64 + 64*i) - 64*i)",
                              "mod(T, 16) - mod(-1 + min(16, 1 + T), 16)",
                              "floor((1/64)*M) - i",
                              "min(T, M) + i" })
        Values.push_back(parsed(Text));
    // Every question about every value, starting at value First; answers are indexed by value.
    auto const ask = [&](Reasoner const& R, std::size_t const First)
    {
        std::vector<std::string> Answers(Values.size());
        for (std::size_t k = 0; k < Values.size(); ++k)
        {
            auto const I     = (First + k) % Values.size();
            auto const B     = R.range(Values[I]);
            auto const Proof = R.prove(relation(Comparisons::LessEqual, Values[I], constant(ctx(), 0)));
            Answers[I]       = toString(R.simplify(Values[I])) + " | " + toString(R.canonical(Values[I])) + " | "
                               + (B.Lower ? std::to_string(*B.Lower) : "-") + "," + (B.Upper ? std::to_string(*B.Upper) : "-") + " | "
                               + std::to_string(static_cast<int>(R.sign(Values[I]))) + " | "
                               + (Proof.isIndeterminate() ? "?"
                                  : Proof.isTrue()        ? "T"
                                                          : "F");
        }
        return Answers;
    };
    Reasoner const Alone(ctx(), Facts);
    auto const     Expected = ask(Alone, 0);
    CHECK(Expected[2].ends_with("| T"));    // proved by a split on the min

    Reasoner const                        Shared(ctx(), Facts);
    std::vector<std::vector<std::string>> Results(8);
    std::vector<std::thread>              Threads;
    for (std::size_t t = 0; t < Results.size(); ++t)
        Threads.emplace_back([&, t] { Results[t] = ask(Shared, t); });
    for (auto& T : Threads)
        T.join();
    for (auto const& R : Results)
        CHECK(R == Expected);
}

TEST_CASE("A result rebuilt from simplified operands is simplified again", "[core][reasoner]")
{
    // The remainder drops its division (8j + k stays within one period); rebuilding the floor gives j + floor(k/8),
    // whose new floor is 0.
    Reasoner const R(ctx(), facts({ "0 <= i", "0 <= j", "j <= 1", "0 <= k", "k <= 7" }));
    auto const     Simplified = R.simplify(parsed("floor((1/8)*mod(16*i + 8*j + k, 16))"));
    CHECK(Simplified == symbol(ctx(), "j"));
    CHECK(R.simplify(Simplified) == Simplified);
}

TEST_CASE("A dividend below a symbolic divisor has quotient 0", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "0 <= c", "c <= -1 + seq", "0 <= r", "1 <= seq", "seq <= 65536" }));
    CHECK(prove(R, "floor((1/seq)*(seq*r + c)) == r") == true);
    CHECK(R.simplify(parsed("mod(c, seq)")) == symbol(ctx(), "c"));
    CHECK(R.simplify(parsed("mod(c + 1, seq)")) == parsed("mod(c + 1, seq)"));
}

namespace
{

/// \brief Add `0 <= a`, `0 <= p`, `p <= 4*a` and `4*a + 1 <= t` to \p Texts. The divisor
///        `d = min(t, 4*a + 4) - max(p, 4*a)` is then positive and simplifies to `-4*a + min(t, 4*a + 4)`.
std::vector<RelationResult> divisorFacts(std::vector<char const*> Texts)
{
    for (auto const* Text : { "0 <= a", "0 <= p", "p <= 4*a", "4*a + 1 <= t" })
        Texts.push_back(Text);
    return facts(Texts);
}

}    // namespace

TEST_CASE("Facts about the input divisor can simplify a quotient or remainder", "[core][reasoner]")
{
    auto const Effort = GENERATE(Efforts::Low, Efforts::Medium);
    CAPTURE(Effort);
    auto const Quotient            = parsed("floordiv(c, min(t, 4*a + 4) - max(p, 4*a))");
    auto const Remainder           = parsed("mod(c, min(t, 4*a + 4) - max(p, 4*a))");
    auto const SimplifiedQuotient  = parsed("floordiv(c, -4*a + min(t, 4*a + 4))");
    auto const SimplifiedRemainder = parsed("mod(c, -4*a + min(t, 4*a + 4))");

    SECTION("a fact gives c <= d - 1")
    {
        Reasoner const R(ctx(), divisorFacts({ "0 <= c", "c <= min(t, 4*a + 4) - max(p, 4*a) - 1" }));
        CHECK(R.simplify(parsed("min(t, 4*a + 4) - max(p, 4*a)"), Effort) == parsed("-4*a + min(t, 4*a + 4)"));
        CHECK(R.simplify(Quotient, Effort) == constant(ctx(), 0));
        CHECK(R.simplify(Remainder, Effort) == symbol(ctx(), "c"));
        CHECK(R.canonical(parsed("4*floordiv(c, min(t, 4*a + 4) - max(p, 4*a)) + 1"), Effort) == constant(ctx(), 1));
        // Starting with the simplified divisor loses the max term used in the bound on c.
        CHECK(R.simplify(SimplifiedQuotient, Effort) == SimplifiedQuotient);
    }

    SECTION("two facts give c <= d - 1")
    {
        // c <= d - 1 follows from the fact on c + e and from 0 <= e.
        Reasoner const R(ctx(), divisorFacts({ "0 <= c", "0 <= e", "c + e <= min(t, 4*a + 4) - max(p, 4*a) - 1" }));
        CHECK(R.simplify(Quotient, Effort) == constant(ctx(), 0));
        CHECK(R.simplify(Remainder, Effort) == symbol(ctx(), "c"));
    }

    SECTION("the division remains when the bounds leave open c < 0 or c >= d")
    {
        // The dividend can equal the divisor, which gives quotient 1.
        Reasoner const AtDivisor(ctx(), divisorFacts({ "0 <= c", "c <= min(t, 4*a + 4) - max(p, 4*a)" }));
        CHECK(AtDivisor.simplify(Quotient, Effort) == SimplifiedQuotient);
        CHECK(AtDivisor.simplify(Remainder, Effort) == SimplifiedRemainder);
        // The dividend can be -1, which gives quotient -1.
        Reasoner const Negative(
            ctx(), divisorFacts({ "-1 <= c", "c <= min(t, 4*a + 4) - max(p, 4*a) - 1", "1 <= min(t, 4*a + 4) - max(p, 4*a)" })
        );
        CHECK(Negative.simplify(Quotient, Effort) == SimplifiedQuotient);
        CHECK(Negative.simplify(Remainder, Effort) == SimplifiedRemainder);
        // Dropping 4*a + 1 <= t allows a negative divisor. For t = 0 and a = 1, d = -4.
        Reasoner const AnySign(ctx(), facts({ "0 <= a", "0 <= p", "p <= 4*a", "0 <= c", "c <= 3" }));
        CHECK(AnySign.simplify(Quotient, Effort) == SimplifiedQuotient);
        CHECK(AnySign.simplify(Remainder, Effort) == SimplifiedRemainder);
    }
}

TEST_CASE("A bound can compare the simplified dividend with the input divisor", "[core][reasoner]")
{
    // At Medium the dividend simplifies to c. The upper bound on c uses the input divisor.
    Reasoner const R(ctx(), divisorFacts({ "0 <= c", "c <= min(t, 4*a + 4) - max(p, 4*a) - 1" }));
    CHECK(R.simplify(parsed("min(c + 1, min(t, 4*a + 4) - max(p, 4*a)) - 1"), Efforts::Medium) == symbol(ctx(), "c"));
    CHECK(
        R.simplify(parsed("mod(min(c + 1, min(t, 4*a + 4) - max(p, 4*a)) - 1, min(t, 4*a + 4) - max(p, 4*a))"), Efforts::Medium)
        == symbol(ctx(), "c")
    );
}

TEST_CASE("Division bounds use operands from the same division", "[core][reasoner]")
{
    // Construction rewrites the divisions after their operands simplify. The last fact in each example bounds
    // a term from the rewritten expression by the input divisor. Using that as the dividend bound can give a wrong result.
    auto const Effort = GENERATE(Efforts::Low, Efforts::Medium);
    CAPTURE(Effort);
    auto const simplified = [&](std::vector<char const*> const& Facts, char const* Text)
    {
        Reasoner const R(ctx(), facts(Facts));
        return R.simplify(parsed(Text), Effort);
    };
    // Cancelling the common factor in floordiv(2*x, 2*d) gives floordiv(x, d). For x = d = 1, the quotient is 1.
    CHECK(
        simplified({ "1 <= d", "e <= d", "y <= x", "0 <= x", "x <= d + max(d, e) - 1" }, "floordiv(x + max(x, y), d + max(d, e))")
        == parsed("floordiv(x, d)")
    );
    CHECK(
        simplified({ "1 <= d", "e <= d", "y <= x", "0 <= x", "x <= d + max(d, e) - 1" }, "mod(x + max(x, y), d + max(d, e))")
        == parsed("2*mod(x, d)")
    );
    // Dividing d*floordiv(a, b) by d gives the exact quotient floordiv(a, b). For a = 5, b = 1 and d = 6, it is 5.
    CHECK(
        simplified({ "e <= d", "f <= d", "0 <= a", "1 <= b", "a + 1 <= max(d, f)" }, "floordiv(floordiv(a, b)*max(d, e), max(d, f))")
        == parsed("floordiv(a, b)")
    );
    // The term 2*m*floordiv(a, b) contributes floordiv(a, b) to the quotient. With m >= 1, floordiv(m, 2*m) is 0.
    CHECK(
        simplified(
            { "n <= m", "k <= m", "1 <= m", "0 <= a", "1 <= b", "a + 1 <= 2*max(m, k)" },
            "floordiv(2*m*floordiv(a, b) + max(m, n), 2*max(m, k))"
        )
        == parsed("floordiv(a, b)")
    );
    // Factoring out the common monomial reduces mod(4*mod(x, y), 3*mod(x, y)) to mod(x, y). For x = 5 and y = 3, it is 2.
    CHECK(
        simplified(
            { "z <= y", "w <= y", "1 <= y", "0 <= x", "x + 1 <= 3*mod(x, max(y, w))" }, "mod(4*mod(x, max(y, z)), 3*mod(x, max(y, w)))"
        )
        == parsed("mod(x, y)")
    );
}

TEST_CASE("Bounds on the input operands give a zero quotient and the simplified input dividend as remainder", "[core][reasoner]")
{
    // The facts bound d*w + max(c, f) using max(d, e). After the operands simplify, construction separates the
    // multiple d*w. It rewrites mod(d*w + c, d) to mod(c, d) and floordiv(d*w + c, d) to w + floordiv(c, d).
    auto const     Effort = GENERATE(Efforts::Low, Efforts::Medium);
    Reasoner const R(ctx(), facts({ "f <= c", "e <= d", "1 <= d", "0 <= d*w + max(c, f)", "d*w + max(c, f) + 1 <= max(d, e)" }));
    CAPTURE(Effort);
    CHECK(R.simplify(parsed("mod(d*w + max(c, f), max(d, e))"), Effort) == parsed("c + d*w"));
    CHECK(R.simplify(parsed("floordiv(d*w + max(c, f), max(d, e))"), Effort) == constant(ctx(), 0));
}

TEST_CASE("Each operand of a division chain is simplified once when the re-simplification limit cuts it short", "[core][reasoner]")
{
    // Each re-simplification of 16*floordiv(..., 2) halves the coefficient. Four in a row exceed the limit, so the
    // cache skips the result and every division above it. Simplifying each operand twice doubles the work at each
    // division: 22 divisions take about 10 s in a Release build, and 40 take about 2^18 times longer. The test
    // therefore finishes only if each operand is simplified once.
    Reasoner const R(
        ctx(), facts({ "mod(x, 1024) == 0", "mod(y0, 1024) == 0", "mod(y1, 1024) == 0", "mod(y2, 1024) == 0", "mod(y3, 1024) == 0" })
    );
    std::string Input    = "16*floordiv(floordiv(floordiv(floordiv(x + y3, 2) + y2, 2) + y1, 2) + y0, 2)";
    std::string Expected = "x + 8*y0 + 4*y1 + 2*y2 + y3";
    for (int i = 1; i <= 40; ++i)
    {
        Input    = "floordiv(" + Input + ", d" + std::to_string(i) + ")";
        Expected = "floordiv(" + Expected + ", d" + std::to_string(i) + ")";
    }
    CHECK(R.simplify(parsed(Input.c_str()), Efforts::Low) == parsed(Expected.c_str()));
}

TEST_CASE("A fixed floor quotient q rewrites mod(a, d) as a - d*q", "[core][reasoner]")
{
    auto const Effort = GENERATE(Efforts::Low, Efforts::Medium);
    CAPTURE(Effort);
    SECTION("a positive divisor")
    {
        Reasoner const R(ctx(), facts({ "1 <= n", "n <= 256" }));
        CHECK(R.simplify(parsed("mod(-1, n)"), Effort) == parsed("n - 1"));
        // The end of a whole folded axis
        CHECK(R.canonical(parsed("max(1, 1 + mod(-1, n))"), Effort) == symbol(ctx(), "n"));
        CHECK(prove(R, "mod(-1, n) + 1 == n", Effort) == true);
        // floordiv(5, n) takes several values
        CHECK(R.simplify(parsed("mod(5, n)"), Effort) == parsed("mod(5, n)"));
        Reasoner const Unbounded(ctx(), facts({ "1 <= n" }));
        CHECK(Unbounded.canonical(parsed("max(1, 1 + mod(-1, n))"), Effort) == symbol(ctx(), "n"));
        Reasoner const Narrow(ctx(), facts({ "3 <= n", "n <= 4" }));
        CHECK(Narrow.simplify(parsed("mod(5, n)"), Effort) == parsed("5 - n"));
    }
    SECTION("a negative divisor")
    {
        Reasoner const R(ctx(), facts({ "-5 <= N", "N <= -4", "-4 <= c", "c <= -2" }));
        CHECK(R.simplify(parsed("mod(-2, N)"), Effort) == constant(ctx(), -2));
        CHECK(R.simplify(parsed("mod(3, 8*c)"), Effort) == parsed("8*c + 3"));
    }
    SECTION("a divisor that can be 0 keeps the remainder")
    {
        Reasoner const R(ctx(), facts({ "0 <= s", "s <= 128" }));
        CHECK(R.simplify(parsed("mod(-1, s)"), Effort) == parsed("mod(-1, s)"));
        CHECK(R.canonical(parsed("min(0, mod(-1, s))"), Effort) == constant(ctx(), 0));
    }
}

TEST_CASE("A remainder extracts a constant smaller than the common modulus", "[core][reasoner]")
{
    auto const Effort = GENERATE(Efforts::Low, Efforts::Medium);
    CAPTURE(Effort);
    SECTION("a counter divisible by 128")
    {
        // The required input of a 1024-axis folded by 512, with t a multiple of 128
        Reasoner const R(ctx(), facts({ "0 <= t", "t <= 896", "0 == mod(t, 128)" }));
        CHECK(R.simplify(parsed("mod(t + 127, 512)"), Effort) == parsed("mod(t, 512) + 127"));
        CHECK(R.canonical(parsed("min(mod(t, 512), mod(t + 127, 512))"), Effort) == parsed("mod(t, 512)"));
        CHECK(R.canonical(parsed("max(mod(t, 512) + 1, mod(t + 127, 512) + 1)"), Effort) == parsed("mod(t, 512) + 128"));
        // 128 is not below the modulus 128
        CHECK(R.simplify(parsed("mod(t + 128, 512)"), Effort) == parsed("mod(t + 128, 512)"));
    }
    SECTION("no common modulus")
    {
        Reasoner const R(ctx(), facts({ "0 <= t", "t <= 896" }));
        CHECK(R.simplify(parsed("mod(t + 127, 512)"), Effort) == parsed("mod(t + 127, 512)"));
        // b + 1 is even, but b is not: removing 1 would leave mod(b + 5, 6) + 1
        Reasoner const Odd(ctx(), facts({ "3 == mod(b, 4)" }));
        CHECK(Odd.simplify(parsed("mod(b + 1, 6)"), Effort) == parsed("mod(b + 1, 6)"));
    }
    SECTION("a disequality over the remainder bounds the rewritten form")
    {
        Reasoner const R(ctx(), facts({ "0 <= x", "x <= 100", "0 == mod(x, 2)", "mod(x + 1, 8) != 7" }));
        CHECK(range(R, "mod(x + 1, 8)", Effort) == Range { 1, 5 });
        CHECK(prove(R, "mod(x + 1, 8) <= 5", Effort) == true);
    }
}

TEST_CASE("Construction decides a relation without integer solutions", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "0 <= x", "x <= 8", "0 <= T", "T <= 128", "0 == mod(T, 64)" }));
    // 6·y + 10 is never 0, and 2·y is never 1.
    for (auto const Effort : { Efforts::Low, Efforts::Medium })
    {
        CAPTURE(Effort);
        CHECK(prove(R, "6*y + 10 != 0", Effort) == true);
        CHECK(prove(R, "2*y == 1", Effort) == false);
    }
    CHECK(range(R, "mod(T, 16)") == Range { 0, 0 });
    CHECK(prove(R, "128 < -T + min(168, 128 + T)") == false);
}

TEST_CASE("A max bounded below bounds its only argument that can reach the bound", "[core][reasoner]")
{
    Reasoner const R(
        ctx(), facts({ "0 <= counter", "1 <= attended", "attended <= 136", "counter <= -1 + floor(min(1, max(0, -128 + attended)))" })
    );
    CHECK(range(R, "attended") == Range { 129, 136 });
    CHECK(range(R, "floor(1/attended)") == Range { 0, 0 });
}

TEST_CASE("Simplification under the facts keeps rounded quotients integer divisions", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "0 == mod(M, 64)", "1 <= M", "M <= 1048576", "0 <= k", "k <= 31", "0 <= j", "j <= 7", "0 <= x" }));
    CHECK(R.simplify(parsed("64*ceiling((1/64)*M)")) == symbol(ctx(), "M"));
    CHECK(R.simplify(parsed("ceiling((1/64)*M) - floor((1/64)*M)")) == constant(ctx(), 0));
    CHECK(R.simplify(parsed("floor((1/64)*M)")) == parsed("floor((1/64)*M)"));
    CHECK(R.simplify(parsed("floor((1/32)*mod(256*i + 32*j + k, 256))")) == symbol(ctx(), "j"));
    CHECK(R.simplify(parsed("x - 4*truncate((1/4)*x)")) == parsed("mod(x, 4)"));
    CHECK(R.simplify(parsed("max(0, min(2, 1 + T), min(2, T))")) == parsed("max(0, min(2, 1 + T))"));
}

TEST_CASE("Congruences pass through divisions, min and max", "[core][reasoner]")
{
    Reasoner const R(
        ctx(), facts({ "0 == mod(i, 128)", "0 <= i", "i <= 384", "0 == mod(T, 64)", "0 <= T", "T <= 384", "1 <= n", "n <= 128" })
    );
    CHECK(prove(R, "0 == mod(558440 + floor((1/8)*i), 2)") == true);
    CHECK(prove(R, "0 == mod(1 + ceiling((1/32)*i), 4)") == false);
    CHECK(R.simplify(parsed("max(1 + mod(T, 2), 1 + mod(1 + min(410, 64 + T), 2))")) == constant(ctx(), 2));
    CHECK(prove(R, "1 + mod(-1, n) <= n") == true);
    CHECK(range(R, "128 + n - min(225, 128 + n)") == Range { 0, 31 });
}

TEST_CASE("A remainder preserves its dividend's residue modulo the common divisor", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "1 <= S", "S <= 4096", "0 == mod(S, 8)" }));
    CHECK(range(R, "mod(-S, 128)") == Range { 0, 120 });
    CHECK(range(R, "128*ceiling((1/128)*S) - S") == Range { 0, 120 });
    CHECK(prove(R, "0 == mod(mod(S, 128) + 4, 4)") == true);
}

TEST_CASE("An equality with a unit coefficient gives that term's residue modulo the other coefficients", "[core][reasoner]")
{
    CHECK(prove(Reasoner(ctx(), facts({ "n == 2*u" })), "0 == mod(n, 2)") == true);
    CHECK(prove(Reasoner(ctx(), facts({ "n == 6*u + 4*v + 3" })), "1 == mod(n, 2)") == true);
    CHECK(prove(Reasoner(ctx(), facts({ "n == 6*u - 3" })), "0 == mod(n, 3)") == true);
    // A coefficient that is not a unit leaves the term without a residue: 2*n == 4*u allows any n of either parity
    CHECK(prove(Reasoner(ctx(), facts({ "2*n == 4*u + 2*v" })), "0 == mod(n, 2)").isIndeterminate());
}

TEST_CASE("A quotient by a symbolic divisor is bounded wherever the divisor is nonzero", "[core][reasoner]")
{
    CHECK(range(Reasoner(ctx(), facts({ "1 <= N", "1 <= T" })), "floordiv(6*N, T)") == Range { 0, std::nullopt });
    CHECK(range(Reasoner(ctx(), facts({ "1 <= a", "a <= 10", "1 <= b", "b <= 10" })), "exactdiv(a, b)") == Range { 1, 10 });
    Reasoner const Negative(ctx(), facts({ "-4 <= a", "a <= -1" }));
    CHECK(range(Negative, "floordiv(1, a)") == Range { -1, -1 });
    CHECK(range(Negative, "ceildiv(1, a)") == Range { -1, 0 });
    // Exclude q = 0, where division is undefined.
    CHECK(range(Reasoner(ctx(), facts({ "0 <= q", "q <= 256" })), "ceildiv(1, q)") == Range { 1, 1 });
    CHECK(range(Reasoner(ctx(), facts({ "0 <= a", "a <= 10" })), "floordiv(a, d)") == Range { -10, 10 });
    // A remainder by a = 0 has no value either
    CHECK(range(Reasoner(ctx(), facts({ "0 <= a", "a <= 5" })), "mod(10, a)") == Range { 0, 4 });
    CHECK(range(Reasoner(ctx(), facts({ "0 <= a", "a <= 5" })), "mod(3, a)") == Range { 0, 3 });
    // A remainder takes the divisor's sign, so a divisor of either sign bounds it on both sides
    CHECK(range(Reasoner(ctx(), facts({ "-5 <= a", "a <= 5" })), "mod(10, a)") == Range { -4, 4 });
    CHECK(range(Reasoner(ctx(), facts({ "a <= 5" })), "mod(10, a)") == Range { std::nullopt, 4 });
}

TEST_CASE("A product of a symbolic divisor and its quotient is bounded by the quotient's definition", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "1 <= T", "T <= 8", "1 <= N" }));
    CHECK(range(R, "T*ceildiv(N, T) - N") == Range { 0, 7 });
    CHECK(range(R, "N - T*floordiv(N, T)") == Range { 0, 7 });
    CHECK(prove(R, "3 <= T*ceildiv(5, T)") == true);
    // T = 0 is left out, since the quotient has no value there
    CHECK(range(Reasoner(ctx(), facts({ "0 <= T", "T <= 8", "1 <= N" })), "N - T*floordiv(N, T)") == Range { 0, 7 });
}

TEST_CASE("An equality with a product defines its symbol inside a quotient, remainder or product", "[core][reasoner]")
{
    // The facts say nothing about the sign of a, and the quotient has no value at a = 0.
    Reasoner const R(ctx(), facts({ "s == a*b" }));
    for (auto const E : { Efforts::Low, Efforts::Medium })
    {
        CAPTURE(E);
        CHECK(prove(R, "floordiv(s, a) == b", E) == true);
        CHECK(prove(R, "ceildiv(s, a) == b", E) == true);
        CHECK(prove(R, "truncdiv(s, a) == b", E) == true);
        CHECK(prove(R, "exactdiv(s, a) == b", E) == true);
        CHECK(prove(R, "mod(s, a) == 0", E) == true);
        CHECK(prove(R, "floordiv(s, b) == a", E) == true);
        CHECK(prove(R, "floordiv(s + a, a) == b + 1", E) == true);
        CHECK(prove(R, "floordiv(2*s, 2*a) == b", E) == true);
        CHECK(prove(R, "floordiv(c*s, a) == b*c", E) == true);
        CHECK(prove(R, "floordiv(a*b*c, s) == c", E) == true);
        CHECK(prove(R, "c*s == a*b*c", E) == true);
        CHECK(prove(R, "s**2 == a**2*b**2", E) == true);
        CHECK(prove(R, "floordiv(s, a) <= b", E) == true);
        CHECK(prove(R, "floordiv(s, a) == b + 1", E) == false);
        CHECK(prove(R, "floordiv(s, a) != b", E) == false);
        CHECK(range(R, "floordiv(s, a) - b", E) == Range { 0, 0 });
        CHECK(range(R, "mod(s, a)", E) == Range { 0, 0 });
        CHECK(R.sign(parsed("b - ceildiv(s, a)"), E) == Signs::Zero);
        CHECK(R.canonical(parsed("floordiv(s, a) - b"), E) == constant(ctx(), 0));
        CHECK(R.canonical(parsed("mod(s, a)"), E) == constant(ctx(), 0));
        CHECK(R.canonical(parsed("min(b, floordiv(s, a))"), E) == symbol(ctx(), "b"));
        // The definition bounds these expressions, but each still has multiple possible values and keeps its canonical form.
        CHECK(R.canonical(parsed("floordiv(s, a)"), E) == parsed("floordiv(s, a)"));
        CHECK(R.canonical(parsed("c*s"), E) == parsed("c*s"));
        // Nothing relates s to c.
        CHECK(prove(R, "floordiv(s, c) == b", E) == Indeterminate);
    }
    // These additional constraints preserve the proof. The symbol can appear on either side with either sign.
    CHECK(
        prove(Reasoner(ctx(), facts({ "a*b == s", "2 <= a", "0 == mod(b, 32)", "b <= 128" })), "floordiv(s, a) == b", Efforts::Low) == true
    );
    CHECK(prove(Reasoner(ctx(), facts({ "a*b - s == 0", "a <= -1" })), "floordiv(s, a) == b", Efforts::Low) == true);
    CHECK(prove(Reasoner(ctx(), facts({ "s + c == a*b" })), "floordiv(s + c, a) == b", Efforts::Low) == true);
    CHECK(prove(Reasoner(ctx(), facts({ "s == a*b + a*c" })), "floordiv(s, a) == b + c", Efforts::Low) == true);
}

TEST_CASE("A quotient inherits bounds from both the original expression and its definition form", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "s == a*b", "b >= 3", "floordiv(s, a) <= 7" }));
    CHECK(range(R, "floordiv(s, a)", Efforts::Low) == Range { 3, 7 });
}

TEST_CASE("A definition decides only what holds wherever the quotient has a value", "[core][reasoner]")
{
    // s + 1 == a*b: floordiv(s, a) - b is floordiv(-1, a), which is -1 for a >= 2, 0 for a <= -2 and 1 at a = -1.
    CHECK(prove(Reasoner(ctx(), facts({ "s + 1 == a*b" })), "floordiv(s, a) == b") == Indeterminate);
    CHECK(prove(Reasoner(ctx(), facts({ "s + 1 == a*b", "2 <= a" })), "floordiv(s, a) == b") == false);
    CHECK(prove(Reasoner(ctx(), facts({ "s + 1 == a*b", "2 <= a" })), "floordiv(s, a) == b - 1") == true);
    CHECK(prove(Reasoner(ctx(), facts({ "s + 1 == a*b", "a <= -2" })), "floordiv(s, a) == b") == true);
    CHECK(range(Reasoner(ctx(), facts({ "s + 1 == a*b", "a <= -1" })), "floordiv(s, a) - b") == Range { 0, 1 });
    // A divisor that may be zero: the relation holds at every other value of a.
    Reasoner const MaybeZero(ctx(), facts({ "s == a*b", "-3 <= a", "a <= 3" }));
    CHECK(prove(MaybeZero, "floordiv(s, a) == b") == true);
    CHECK(prove(MaybeZero, "a != 0") == Indeterminate);
    // With a = 0 the facts leave s = 0 and say nothing about b.
    Reasoner const Zero(ctx(), facts({ "s == a*b", "a == 0" }));
    CHECK(prove(Zero, "s == 0") == true);
    CHECK(prove(Zero, "b == 0") == Indeterminate);
    CHECK(range(Zero, "b") == Range { std::nullopt, std::nullopt });
    // An inequality, or a coefficient other than 1 or -1, defines nothing.
    CHECK(prove(Reasoner(ctx(), facts({ "s <= a*b" })), "floordiv(s, a) == b") == Indeterminate);
    CHECK(prove(Reasoner(ctx(), facts({ "2*s == a*b" })), "floordiv(a*b, s) == 2") == Indeterminate);
    // An equality without a product defines nothing: its symbol stays hidden inside the quotient.
    CHECK(prove(Reasoner(ctx(), facts({ "s == a + 1" })), "floordiv(s, c) == floordiv(a + 1, c)") == Indeterminate);
}

TEST_CASE("Definitions compose through chained equalities, and a cyclic one defines nothing", "[core][reasoner]")
{
    Reasoner const Chained(ctx(), facts({ "a == b*c", "b == d*e" }));
    CHECK(prove(Chained, "floordiv(a, d) == c*e", Efforts::Low) == true);
    CHECK(prove(Chained, "floordiv(a, c*d) == e", Efforts::Low) == true);
    CHECK(prove(Chained, "mod(a, b) == 0", Efforts::Low) == true);
    CHECK(prove(Chained, "floordiv(a, e) == b", Efforts::Low) == Indeterminate);
    // Substituting a == b*c into b == a*d gives b == b*c*d, with b on both sides.
    Reasoner const Cyclic(ctx(), facts({ "a == b*c", "b == a*d" }));
    CHECK(prove(Cyclic, "floordiv(a, c) == b") == true);
    CHECK(prove(Cyclic, "c*d == 1") == Indeterminate);    // a = b = 0 holds with any c and d
    CHECK(prove(Cyclic, "a == 0") == Indeterminate);      // a = b = c = d = 1 holds too
    // Two equalities for one symbol: the first in structural order defines it, and the other becomes a*b == c*d.
    Reasoner const Twice(ctx(), facts({ "s == c*d", "s == a*b" }));
    CHECK(prove(Twice, "floordiv(s, a) == b") == true);
    CHECK(prove(Twice, "floordiv(s, c) == d") == Indeterminate);
    CHECK(prove(Twice, "a*b == c*d") == true);
    // Facts that contradict each other decide nothing.
    Reasoner const Contradictory(ctx(), facts({ "s == a*b", "s == a*b + 1" }));
    CHECK(Contradictory.isContradictory());
    CHECK(prove(Contradictory, "floordiv(s, a) == b") == Indeterminate);
}

TEST_CASE("A definition form that leaves int64 is not used", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "s == 9223372036854775807*a*b" }));
    CHECK(prove(R, "floordiv(s, a) == 9223372036854775807*b") == true);
    // Substituting for s in 2*s would overflow the int64 coefficient.
    CHECK(prove(R, "floordiv(2*s, a) == 2*floordiv(s, a)") == Indeterminate);
    CHECK(range(R, "floordiv(2*s, a) - b") == Range { std::nullopt, std::nullopt });
    CHECK(R.canonical(parsed("floordiv(2*s, a)")) == parsed("floordiv(2*s, a)"));
}

TEST_CASE("Definitions do not depend on the order of the facts, and only the first 16 are made", "[core][reasoner]")
{
    std::vector<char const*> Texts { "s == a*b", "s == c*d", "t == e*s", "2 <= a" };
    std::vector<std::string> First;
    std::ranges::sort(Texts, [](char const* A, char const* B) { return std::string(A) < std::string(B); });
    do
    {
        Reasoner const           R(ctx(), facts(Texts));
        std::vector<std::string> Answers;
        for (auto const E : { Efforts::Low, Efforts::Medium })
        {
            for (auto const* Question : { "floordiv(s, a) == b", "floordiv(s, c) == d", "floordiv(t, a*e) == b", "mod(t, s) == 0" })
                Answers.emplace_back(prove(R, Question, E).toString());
            auto const [Lower, Upper] = range(R, "floordiv(t, a) - b*e", E);
            Answers.push_back(std::to_string(Lower.value_or(-1)) + ".." + std::to_string(Upper.value_or(-1)));
            Answers.push_back(toString(R.canonical(parsed("floordiv(t, e) - s + mod(s, b)"), E)));
        }
        if (First.empty())
            First = Answers;
        CHECK(Answers == First);
    } while (std::ranges::next_permutation(Texts, [](char const* A, char const* B) { return std::string(A) < std::string(B); }).found);
    CHECK(First[0] == "True");
    CHECK(First[2] == "True");

    // Each of the 20 equalities uses distinct symbols, starting with p00 == q00*r00.
    std::vector<std::string> Equalities;
    std::vector<std::string> Questions;
    for (int i = 0; i < 20; ++i)
    {
        auto const N = std::string(i < 10 ? "0" : "") + std::to_string(i);
        Equalities.push_back("p" + N + " == q" + N + "*r" + N);
        Questions.push_back("floordiv(p" + N + ", q" + N + ") == r" + N);
    }
    std::vector<char const*> Pointers;
    for (auto const& E : Equalities)
        Pointers.push_back(E.c_str());
    Reasoner const Many(ctx(), facts(Pointers));
    CHECK(std::ranges::count_if(Questions, [&](std::string const& Q) { return prove(Many, Q.c_str()) == true; }) == 16);
}

TEST_CASE("Threads asking one reasoner about a defined symbol get the answers one thread gets", "[core][reasoner]")
{
    auto const Facts = facts({ "s == a*b", "t == c*s", "1 <= a", "a <= 64", "0 <= b", "b <= 4096" });
    // Parse before starting the threads so only the main thread runs Catch2 assertions.
    auto const Questions = facts(
        { "floordiv(s, a) == b", "mod(t, a) == 0", "floordiv(t, c*a) <= b", "floordiv(s + 1, a) == b", "c*s == t", "floordiv(s, b) == a" }
    );
    auto const ask = [&](Reasoner const& R, std::size_t const First)
    {
        std::vector<std::string> Answers(Questions.size());
        for (std::size_t k = 0; k < Questions.size(); ++k)
        {
            auto const I = (First + k) % Questions.size();
            Answers[I]   = std::string(R.prove(Questions[I], Efforts::Low).toString()) + " "
                           + std::string(R.prove(Questions[I], Efforts::Medium).toString());
        }
        return Answers;
    };
    Reasoner const Alone(ctx(), Facts);
    auto const     Expected = ask(Alone, 0);
    CHECK(Expected[0] == "True True");

    Reasoner const                        Shared(ctx(), Facts);
    std::vector<std::vector<std::string>> Results(8);
    std::vector<std::thread>              Threads;
    for (std::size_t t = 0; t < Results.size(); ++t)
        Threads.emplace_back([&, t] { Results[t] = ask(Shared, t); });
    for (auto& T : Threads)
        T.join();
    for (auto const& R : Results)
        CHECK(R == Expected);
}

TEST_CASE("Bounds on a floor quotient bound its positive divisor", "[core][reasoner]")
{
    auto const Effort   = GENERATE(Efforts::Low, Efforts::Medium);
    auto const rangeOfN = [&](std::vector<char const*> const& Texts) { return range(Reasoner(ctx(), facts(Texts)), "n", Effort); };
    CAPTURE(Effort);
    SECTION("1 <= floor(1/n) fixes n at 1, and floor(1/n) <= 0 gives n >= 2")
    {
        CHECK(rangeOfN({ "1 <= floor(n**(-1))", "1 <= n" }) == Range { 1, 1 });
        CHECK(rangeOfN({ "floor(n**(-1)) <= 0", "1 <= n" }) == Range { 2, std::nullopt });
        Reasoner const R(ctx(), facts({ "0 <= i", "i <= n - 1", "1 <= floor(n**(-1))", "1 <= n" }));
        CHECK(R.canonical(parsed("i"), Effort) == constant(ctx(), 0));
    }
    SECTION("loop bounds that select one of two branches by 1 // num_input_tokens")
    {
        auto const withCounterBound = [](char const* Bound)
        { return facts({ "0 <= _counter", Bound, "1 <= num_input_tokens", "num_input_tokens <= 128" }); };
        Reasoner const One(ctx(), withCounterBound("_counter <= -1 + floor(num_input_tokens**(-1))"));
        CHECK(range(One, "num_input_tokens", Effort) == Range { 1, 1 });
        CHECK(range(One, "_counter", Effort) == Range { 0, 0 });
        Reasoner const Many(ctx(), withCounterBound("_counter <= floor(-floor(num_input_tokens**(-1)))"));
        CHECK(range(Many, "num_input_tokens", Effort) == Range { 2, 128 });
        CHECK(range(Many, "_counter", Effort) == Range { 0, 0 });
    }
    SECTION("a symbolic dividend, a divisor with a constant, and negative quotients")
    {
        CHECK(rangeOfN({ "1 <= floor(m/n)", "0 <= m", "m <= 10", "1 <= n" }) == Range { 1, 10 });
        CHECK(rangeOfN({ "1 <= floor(5/(n + 1))", "0 <= n" }) == Range { 0, 4 });
        CHECK(rangeOfN({ "floor(-3/n) <= -2", "1 <= n" }) == Range { 1, 2 });
        CHECK(rangeOfN({ "-1 <= floor(-3/n)", "1 <= n" }) == Range { 3, std::nullopt });
    }
    SECTION("a divisor not proved positive keeps its bounds")
    {
        // floor(4/n) <= 0 holds at n = -1 and n = 5.
        CHECK(rangeOfN({ "floor(4/n) <= 0", "-1 <= n", "n <= 5" }) == Range { -1, 5 });
        // floor(-4/n) >= 1 holds for n in [-4, -1].
        CHECK(rangeOfN({ "1 <= floor(-4/n)", "-5 <= n", "n <= -1" }) == Range { -5, -1 });
        CHECK(rangeOfN({ "floor(4/n) <= 0", "0 <= n", "n <= 5" }) == Range { 0, 5 });
    }
    SECTION("quotient bounds that bound no divisor")
    {
        CHECK(rangeOfN({ "0 <= floor(m/n)", "0 <= m", "m <= 10", "1 <= n" }) == Range { 1, std::nullopt });
        CHECK(rangeOfN({ "floor(m/n) <= -1", "-10 <= m", "m <= -1", "1 <= n" }) == Range { 1, std::nullopt });
        CHECK(rangeOfN({ "1 <= floor(m/n)", "0 <= m", "1 <= n" }) == Range { 1, std::nullopt });
    }
}

TEST_CASE("Bounds on a floor quotient give a positive divisor the values a literal dividend allows", "[core][reasoner]")
{
    // For d > 0, lo <= floor(e/d) <= hi holds exactly when lo·d <= e < (hi + 1)·d.
    auto const N = symbol(ctx(), "n");
    for (std::int64_t E = -6; E <= 6; ++E)
        for (std::int64_t Lo = -3; Lo <= 3; ++Lo)
            for (std::int64_t Hi = Lo; Hi <= 3; ++Hi)
            {
                auto const                        Q = floorDiv(constant(ctx(), E), N);
                std::vector<RelationResult> const Facts {
                    relation(Comparisons::LessEqual, constant(ctx(), Lo), Q),
                    relation(Comparisons::LessEqual, Q, constant(ctx(), Hi)),
                    relation(Comparisons::LessEqual, constant(ctx(), 1), N),
                    relation(Comparisons::LessEqual, N, constant(ctx(), 20)),
                };
                Range Expected;
                for (std::int64_t D = 1; D <= 20; ++D)
                    if (auto const Floor = (E - (E % D + D) % D) / D; Lo <= Floor && Floor <= Hi)
                        Expected = Range { Expected.first.value_or(D), D };
                if (!Expected.first)
                    continue;
                CAPTURE(E, Lo, Hi);
                Reasoner const R(ctx(), Facts);
                CHECK(range(R, "n", Efforts::Low) == Expected);
                CHECK(range(R, "n") == Expected);
            }
}

TEST_CASE("Congruences of one symbol combine, so a further fact never weakens an answer", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "0 == mod(x, 8)", "0 == mod(x, 12)", "1 <= x", "x <= 100" }));
    CHECK(prove(R, "0 == mod(x, 24)") == true);
    CHECK(R.simplify(parsed("8*floor((1/8)*x)")) == symbol(ctx(), "x"));
    CHECK(range(R, "8*floor((1/8)*(3 + x)) - x") == Range { 0, 0 });
    CHECK(range(R, "x") == Range { 24, 96 });
    Reasoner const Shifted(ctx(), facts({ "2 == mod(x, 4)", "4 == mod(x, 6)", "0 <= x", "x <= 100" }));
    CHECK(range(Shifted, "x") == Range { 10, 94 });
    CHECK(prove(Shifted, "10 == mod(x, 12)") == true);
    CHECK(Reasoner(ctx(), facts({ "1 == mod(x, 4)", "0 == mod(x, 6)" })).isContradictory());
    // Adding an even-remainder fact must preserve the divisibility by 8 inherited from x.
    Reasoner const DivisibleByEight(ctx(), facts({ "0 <= x", "x <= 4096", "0 == mod(x, 8)" }));
    Reasoner const WithEvenRemainder(ctx(), facts({ "0 <= x", "x <= 4096", "0 == mod(x, 8)", "mod(x, 1024) == 2*u" }));
    for (auto const* TestReasoner : { &DivisibleByEight, &WithEvenRemainder })
    {
        CHECK(range(*TestReasoner, "mod(3 + mod(x, 1024), 8)") == Range { 3, 3 });
        CHECK(TestReasoner->simplify(parsed("mod(5 + mod(x, 1024), 16)")) == parsed("5 + mod(x, 16)"));
        CHECK(range(*TestReasoner, "mod(5 + mod(x, 1024), 16)") == Range { 5, 13 });
    }
}

TEST_CASE("Floor quotient bounds narrow dividends and Medium simplify case splits find constant values", "[core][reasoner]")
{
    Reasoner const K(
        ctx(),
        facts(
            { "128 <= j",
              "j <= 128 + 128*(-1 + floor((1/128)*(-1 + max(128, -128 + 128*floor((1/128)*(127 + kv))))))",
              "1 <= kv",
              "kv <= 384" }
        )
    );
    CHECK(range(K, "kv") == Range { 257, 384 });
    CHECK(
        K.canonical(parsed("-128 + min(256, max(128, -128 + 128*ceiling((1/128)*kv)) + 128*min(1, max(0, -128 + kv)))"))
        == constant(ctx(), 128)
    );
    Reasoner const P(ctx(), facts({ "0 <= counter", "1 <= p", "counter <= -1 + floor(min(1, max(0, -128 + p)))", "p <= 640" }));
    auto const     Pad =
        parsed("1 + floor((1/2)*max(0, -2*(-128 + max(0, p - max(128, -128 + 128*floor((1/128)*(127 + p))))))) + mod(127 + p, 128)");
    CHECK(P.canonical(Pad, Efforts::Low) == constant(ctx(), 128));
    CHECK(P.simplify(Pad) == constant(ctx(), 128));
}

TEST_CASE("At Medium, min and max remove arguments proved redundant by case splits", "[core][reasoner]")
{
    Reasoner const None(ctx(), facts({}));
    auto const     Width = parsed("min(128, -min(256, T) + min(256, T + 128))");
    CHECK(None.simplify(Width, Efforts::Low) == Width);
    CHECK(None.simplify(Width) == parsed("-min(256, T) + min(256, T + 128)"));
    Reasoner const R(ctx(), facts({ "0 <= T" }));
    auto const     Last = parsed("min(mod(T, 80), mod(min(80, T + 1) + 79, 80))");
    CHECK(R.simplify(Last, Efforts::Low) != parsed("mod(T, 80)"));
    CHECK(R.simplify(Last) == parsed("mod(T, 80)"));
}

TEST_CASE("At Low, a fact on a sum with a min gives the sum's value and range", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "c + min(128, -min(256, T) + min(256, T + 128)) == 5" }));
    auto const     Value = parsed("c + min(128, -min(256, T) + min(256, T + 128))");
    CHECK(R.simplify(Value, Efforts::Low) == parsed("5"));
    CHECK(range(R, "c + min(128, -min(256, T) + min(256, T + 128))", Efforts::Low) == Range { 5, 5 });
    CHECK(range(R, "c + min(128, -min(256, T) + min(256, T + 128))") == Range { 5, 5 });
}

// The Medium case split drops the argument 128, and the rewritten value loses the bound the fact gives: the case
// Reasoner.hpp documents where a Low rewrite is stronger. When this case passes, remove the tag, the Medium-only
// exception in Reasoner.hpp and the exemption in PropertyTest.cpp. Keep the caveat about bound loss at either effort.
TEST_CASE("At Medium, a fact on a sum with a min gives the sum's value after a split drops an argument", "[core][reasoner][!shouldfail]")
{
    Reasoner const R(ctx(), facts({ "c + min(128, -min(256, T) + min(256, T + 128)) == 5" }));
    CHECK(R.simplify(parsed("c + min(128, -min(256, T) + min(256, T + 128))")) == parsed("5"));
}

TEST_CASE("Fourier-Motzkin projection chains facts and definitions", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "len == end - start", "0 <= ctx", "1 <= len", "ctx <= 144", "len <= 136", "ctx + len <= 144" }));
    CHECK(range(R, "len + mod(ctx, 128)") == Range { 1, 144 });
    CHECK(range(R, "2*len + 2*mod(ctx, 128)") == Range { 2, 288 });
    // x <= y <= z <= w, chained: one combination step is not enough.
    Reasoner const C(ctx(), facts({ "x <= y", "y <= z", "z <= w", "0 <= x" }));
    CHECK(prove(C, "x <= w") == true);
    CHECK(prove(C, "x <= w", Efforts::Low) == Indeterminate);
    CHECK(prove(C, "w < x") == false);
}

TEST_CASE("Projection writes a remainder by a literal as its dividend minus a multiple of the quotient", "[core][reasoner]")
{
    // mod(3 + 3a, 4) + a - 3 is 4a - 4*floor((3 + 3a)/4), and a - floor((3 + 3a)/4) lies in [-3/4, 3/4], so it is 0.
    Reasoner const R(ctx(), facts({ "0 <= a", "a <= 3" }));
    CHECK(prove(R, "mod(3 + 3*a, 4) == 3 - a") == true);
    CHECK(prove(R, "mod(3 + 3*a, 4) == 3 - a", Efforts::Low) == Indeterminate);
    CHECK(range(R, "mod(3 + 3*a, 4) + a") == Range { 3, 3 });
    // The quotient rounds down for a negative dividend: mod(3 + 3a, 4) is -1 - a for -4 <= a <= -1.
    Reasoner const Negative(ctx(), facts({ "-4 <= a", "a <= -1" }));
    CHECK(prove(Negative, "mod(3 + 3*a, 4) == -1 - a") == true);
    CHECK(range(Negative, "mod(3 + 3*a, 4) + a") == Range { -1, -1 });
    // One of b and b + 1 is odd, with no bound on b: mod(b, 2) + mod(b + 1, 2) is 2b + 1 - 2*floor(b/2) - 2*floor((b + 1)/2),
    // an odd value in [0, 2].
    Reasoner const B(ctx(), facts({}));
    CHECK(prove(B, "mod(b, 2) + mod(b + 1, 2) == 1") == true);
    // The terms of one operand merge: n - mod(513n, 512) is 512*floor(513n/512) - 512n.
    Reasoner const N(ctx(), facts({ "1 <= n", "n <= 11" }));
    CHECK(prove(N, "n == mod(513*n, 512)") == true);
    // The facts that name a rewritten remainder still apply.
    Reasoner const C(ctx(), facts({ "2 <= mod(n, 16)", "mod(n, 16) <= 3", "x <= y", "y <= z", "z <= w" }));
    CHECK(prove(C, "2*mod(n, 16) + x <= w + 6") == true);
    CHECK(prove(C, "x + 4 <= w + 2*mod(n, 16)") == true);
    // A remainder by a symbol is not rewritten.
    Reasoner const S(ctx(), facts({ "0 <= a", "a <= 3", "1 <= d", "d <= 4" }));
    CHECK(range(S, "mod(3 + 3*a, d)") == Range { 0, 3 });
}

TEST_CASE("Relations split on a min or max in the facts and on the value of a floor", "[core][reasoner]")
{
    Reasoner const J(
        ctx(),
        facts(
            { "0 == mod(-128 + j, 128)",
              "1 <= kv",
              "128 <= j",
              "kv <= 512",
              "j <= 128 + 128*(-1 + floor((1/128)*(-1 + max(128, -128 + 128*floor((1/128)*(127 + kv))))))" }
        )
    );
    CHECK(prove(J, "128 + j - (-256 + 128*floor((1/128)*(127 + kv))) <= 128") == true);
    Reasoner const K(ctx(), facts({ "1 <= kv", "kv <= 512" }));
    CHECK(
        prove(
            K,
            "max(-128 + max(128, -128 + 128*ceiling((1/128)*kv)) + 128*min(1, max(0, -128 + kv)), -128 + 128*ceiling((1/128)*kv))"
            " < min(max(128, -128 + 128*ceiling((1/128)*kv)) + 128*min(1, max(0, -128 + kv)), 128*ceiling((1/128)*kv))"
        )
        == true
    );
}

TEST_CASE("Case splits skip a case proved infeasible by projection", "[core][reasoner]")
{
    // In the case b <= a, the facts imply a <= p <= q < b <= a. Projection detects this contradiction.
    Reasoner const R(ctx(), facts({ "a <= p", "p <= q", "q + 1 <= b" }));
    CHECK(prove(R, "min(a, b) == a") == true);
    CHECK(prove(R, "min(a, b) == a", Efforts::Low) == Indeterminate);
    CHECK(range(R, "min(a, b) - a") == Range { 0, 0 });
}

TEST_CASE("Canonicalization returns a literal when projection finds a single value", "[core][reasoner]")
{
    // Only projection combines `ctx <= 144` and `ctx + 2*len <= 280` into `len + ctx <= 212`, which gives i = 0.
    Reasoner const R(
        ctx(),
        facts(
            { "0 <= ctx", "0 <= i", "1 <= len", "ctx <= 144", "len <= 136", "ctx + 2*len <= 280", "i <= -1 + ceiling((1/256)*(len + ctx))" }
        )
    );
    CHECK(R.simplify(parsed("18432 + 4*(i + floor((1/256)*ctx))")) != constant(ctx(), 18432));
    CHECK(R.canonical(parsed("18432 + 4*(i + floor((1/256)*ctx))")) == constant(ctx(), 18432));
    CHECK(R.canonical(parsed("18432 + 4*(i + floor((1/256)*ctx))"), Efforts::Low) != constant(ctx(), 18432));
}

TEST_CASE("A bounded max or min over several symbols becomes a linear fact", "[core][reasoner]")
{
    // The fact for d forces seq_len = 1.
    // The counter fact forces context_length + seq_len >= 129.
    Reasoner const R(
        ctx(),
        facts(
            { "0 <= context_length",
              "0 <= counter",
              "0 <= d",
              "1 <= seq_len",
              "context_length <= 512",
              "seq_len <= 512",
              "counter <= -1 + floor(min(1, max(0, -128 + context_length + seq_len)))",
              "d <= floor(-min(1, -1 + seq_len))" }
        )
    );
    CHECK(range(R, "seq_len") == Range { 1, 1 });
    CHECK(range(R, "context_length") == Range { 128, 512 });
    CHECK(R.canonical(parsed("128*min(1, max(0, -127 + context_length))")) == constant(ctx(), 128));
}

TEST_CASE("A reasoner proves a fact whose atoms simplification rewrites", "[core][reasoner]")
{
    // A question is simplified before it is bounded; the fact bounds the atom that simplification rewrites away.
    auto const Effort = GENERATE(Efforts::Low, Efforts::Medium);
    CAPTURE(Effort);
    SECTION("a floor quotient fixed by bounds inside a product")
    {
        // s in [9, 10] fixes floordiv(s, 3) at 3; the fact holds only at s = 10.
        Reasoner const R(ctx(), facts({ "9 <= s", "s <= 10", "floordiv(s, 3)*(s - 6) > s" }));
        CHECK(prove(R, "floordiv(s, 3)*(s - 6) > s", Effort) == true);
    }

    SECTION("a max whose argument is selected by bounds inside a product")
    {
        // ceildiv(t, 12) is 1 and max(-1, u) is u, so the question becomes u >= 5.
        Reasoner const R(ctx(), facts({ "4 <= t", "t <= 9", "2 <= u", "u <= 10", "max(-1, u)*ceildiv(t, 12) >= 5" }));
        CHECK(prove(R, "max(-1, u)*ceildiv(t, 12) >= 5", Effort) == true);
    }

    SECTION("a ceiling division that the value form writes as a floor")
    {
        // The value form is 6*floordiv(x + 2, 3) + 2 != 0, which construction decides; x is unbounded.
        Reasoner const R(ctx(), facts({ "2*ceildiv(x, 3) + 4*floordiv(x + 2, 3) + 2 != 0" }));
        CHECK(prove(R, "2*ceildiv(x, 3) + 4*floordiv(x + 2, 3) + 2 != 0", Effort) == true);
    }
}

TEST_CASE("Preparation substitutes fixed symbols and remainders determined by bounds in facts", "[core][reasoner]")
{
    SECTION("a fixed symbol inside a floor quotient")
    {
        // The bounds on d fix seq_len at 1. The counter bound then applies to floordiv(c + 1, 128).
        Reasoner const R(
            ctx(),
            facts(
                { "0 <= c",
                  "0 <= counter",
                  "0 <= d",
                  "1 <= seq_len",
                  "c <= 512",
                  "seq_len <= 128",
                  "c + seq_len <= 512",
                  "counter <= -1 + floor(min(1, 128*floor((1/128)*(c + seq_len))))",
                  "d <= floor(-min(1, -1 + seq_len))" }
            )
        );
        auto const Value = parsed("8*min(1, 128*floor((1/128)*(c + 1)))");
        CHECK(R.canonical(Value) == constant(ctx(), 8));
        CHECK(R.canonical(Value, Efforts::Low) == constant(ctx(), 8));
    }

    SECTION("a scaled min with wide Low bounds containing few multiples")
    {
        // Constructors express these facts using remainders. The Low bounds [-1008, 8] contain 128 multiples of 8,
        // within the projection limit.
        Reasoner const R(
            ctx(),
            facts(
                { "0 <= c",
                  "0 <= counter",
                  "0 <= d",
                  "1 <= seq_len",
                  "c <= 512",
                  "seq_len <= 128",
                  "c + seq_len <= 512",
                  "counter + 1 <= min(1, c + seq_len - mod(c + seq_len, 128))",
                  "d + min(1, seq_len - 1) <= 0" }
            )
        );
        CHECK(R.canonical(parsed("8*min(1, c - mod(c + 1, 128) + 1)")) == constant(ctx(), 8));
    }

    SECTION("a remainder with a dividend in [0, divisor)")
    {
        // The counter fact forces mod(kv - q, 128) >= 1, and kv - q in [0, 127] makes the remainder kv - q.
        Reasoner const R(
            ctx(), facts({ "0 <= counter", "0 <= kv - q", "1 <= q", "kv <= 128", "counter <= -1 + floor(min(1, mod(kv - q, 128)))" })
        );
        for (auto const Effort : { Efforts::Low, Efforts::Medium })
        {
            CAPTURE(Effort);
            CHECK(R.canonical(parsed("256*min(1, kv - q)"), Effort) == constant(ctx(), 256));
            CHECK(R.canonical(parsed("4*max(0, 1 + q - kv) + 2"), Effort) == constant(ctx(), 2));
            // q - kv can be -2 or -4, so neither max argument is always selected.
            CHECK(R.canonical(parsed("max(-3, q - kv)"), Effort) == R.simplify(parsed("max(-3, q - kv)"), Effort));
        }
    }

    SECTION("a fixed symbol in a floor quotient proves an inequality")
    {
        Reasoner const R(ctx(), facts({ "0 <= c", "0 <= i", "1 <= seq_len", "seq_len <= 1", "c <= floor((1/128)*(i + seq_len))" }));
        CHECK(prove(R, "c <= floor((1/128)*(i + 1))", Efforts::Low) == true);
    }

    SECTION("a symbolic remainder with a fixed floor quotient")
    {
        // Queries rewrite mod(-1, n) as n - 1, so the fact must also bound n - 1.
        Reasoner const R(ctx(), facts({ "1 <= n", "n <= 256", "0 <= i", "i <= mod(-1, n)" }));
        for (auto const Effort : { Efforts::Low, Efforts::Medium })
        {
            CAPTURE(Effort);
            CHECK(prove(R, "i <= mod(-1, n)", Effort) == true);
            CHECK(prove(R, "i + 1 <= n", Effort) == true);
        }
    }

    SECTION("a fixed symbol inside a product")
    {
        // The question y >= 11 shares no atom with x*y >= 11; preparation adds the restated fact y >= 11.
        Reasoner const R(ctx(), facts({ "x == 1", "x*y >= 11" }));
        for (auto const Effort : { Efforts::Low, Efforts::Medium })
        {
            CAPTURE(Effort);
            CHECK(prove(R, "y >= 11", Effort) == true);
        }
    }

    SECTION("a symbol fixed at 0 inside a product")
    {
        // x*y >= 11 restated under x == 0 is 0 >= 11.
        CHECK(Reasoner(ctx(), facts({ "x == 0", "x*y >= 11" })).isContradictory());
        // x*y != 0 restated under x == 0 is 0 != 0.
        CHECK(Reasoner(ctx(), facts({ "x == 0", "x*y != 0" })).isContradictory());
    }

    SECTION("a fixed symbol inside a product in a disequality")
    {
        // Preparation restates x*y != 3 as y != 3.
        Reasoner const R(ctx(), facts({ "x == 1", "x*y != 3" }));
        for (auto const Effort : { Efforts::Low, Efforts::Medium })
        {
            CAPTURE(Effort);
            CHECK(prove(R, "y != 3", Effort) == true);
        }
    }

    SECTION("an inequality and a disequality that restate to the same value")
    {
        // Both facts restate their value x*y - 3 as y - 3; each keeps its own relation.
        Reasoner const R(ctx(), facts({ "x == 1", "x*y <= 3", "x*y != 3" }));
        for (auto const Effort : { Efforts::Low, Efforts::Medium })
        {
            CAPTURE(Effort);
            CHECK(prove(R, "y <= 2", Effort) == true);
        }
    }

    SECTION("a symbol inside a product fixed by a restated remainder")
    {
        // The remainder fact restates as c + 1 == 2, so a second round restates c*y >= 11 as y >= 11.
        Reasoner const R(ctx(), facts({ "s == 1", "mod(c + s, 4) == 2", "0 <= c", "c <= 2", "c*y >= 11" }));
        for (auto const Effort : { Efforts::Low, Efforts::Medium })
        {
            CAPTURE(Effort);
            CHECK(prove(R, "y >= 11", Effort) == true);
        }
    }

    SECTION("a symbol inside a product fixed by a restated product")
    {
        // x*y == 2 restates as y == 2, so a second round restates y*z >= 6 as z >= 3.
        Reasoner const R(ctx(), facts({ "x == 1", "x*y == 2", "y*z >= 6" }));
        for (auto const Effort : { Efforts::Low, Efforts::Medium })
        {
            CAPTURE(Effort);
            CHECK(prove(R, "z >= 3", Effort) == true);
        }
    }
}

TEST_CASE("A contradiction that only Medium finds leaves the Low answer", "[core][reasoner]")
{
    // No point satisfies these facts; preparation does not find it, and Medium's projection does.
    Reasoner const R(
        ctx(),
        facts(
            { "-5 <= x",
              "x <= 5",
              "-5 <= y",
              "y <= 5",
              "-5 <= z",
              "z <= 5",
              "mod(6 + 3*y, -5) == -1",
              "3 + 8*x*y + 3*max(y, 4) - 4*abs(x) == max(x, 4)" }
        )
    );
    REQUIRE_FALSE(R.isContradictory());
    auto const Y = parsed("y");
    CHECK(R.range(Y, Efforts::Low) == Interval { -5, 5 });
    CHECK(R.range(Y, Efforts::Medium) == R.range(Y, Efforts::Low));
    CHECK(R.sign(Y, Efforts::Medium) == R.sign(Y, Efforts::Low));
    CHECK(R.canonical(Y, Efforts::Medium) == R.canonical(Y, Efforts::Low));
}

TEST_CASE("Medium preserves a Low answer decided by a disequality fact", "[core][reasoner]")
{
    auto const WithCongruence = GENERATE(false, true);
    auto const MediumFirst    = GENERATE(false, true);
    CAPTURE(WithCongruence, MediumFirst);
    auto Facts = facts({ "0 <= x + y", "x + y <= w + q", "w + q <= u + s", "u + s <= 0", "x + y != 0" });
    if (WithCongruence)
    {
        auto const Congruence = parseRelation(ctx(), "mod(x, 3) == 1");
        REQUIRE(Congruence.has_value());
        Facts.push_back(*Congruence);
    }
    Reasoner const R(ctx(), Facts);
    REQUIRE_FALSE(R.isContradictory());
    for (auto const E : MediumFirst ? std::vector { Efforts::Medium, Efforts::Low } : std::vector { Efforts::Low, Efforts::Medium })
    {
        CHECK(prove(R, "x + y == 0", E) == false);
        CHECK(prove(R, "x + y != 0", E) == true);
    }
}

TEST_CASE("Contradictory facts decide nothing", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "0 <= i", "i <= -1" }));
    CHECK(R.isContradictory());
    CHECK(prove(R, "mod(i, 128) <= 128") == Indeterminate);
    CHECK(R.prove(RelationResult { true }) == Indeterminate);
    CHECK(range(R, "mod(i, 128)") == Range { std::nullopt, std::nullopt });
    CHECK(R.sign(parsed("mod(i, 128)")) == Signs::Indeterminate);
    auto const Value = parsed("min(i, 5) + 0*i");
    CHECK(R.simplify(Value) == Value);
    CHECK(R.canonical(Value) == Value);
    // Code that never runs: the relational facts contradict while each symbol's own bounds hold.
    Reasoner const D(
        ctx(), facts({ "0 == mod(i, 128)", "0 <= counter", "counter <= -1 + floor(min(1, mod(i, 128)))", "1 <= seq_len", "seq_len <= 512" })
    );
    CHECK(D.isContradictory());
    CHECK(prove(D, "0 < 127 + seq_len - mod(127 + seq_len, 128)") == Indeterminate);
}

TEST_CASE("A disequality moves an end of the interval and decides equalities", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "0 <= x", "x <= 7", "x != 0", "y != x + 2" }));
    CHECK(range(R, "x") == Range { 1, 7 });
    CHECK(prove(R, "x != 0") == true);
    CHECK(prove(R, "x == 0") == false);
    CHECK(prove(R, "y == x + 2") == false);
    CHECK(prove(R, "x <= 5") == Indeterminate);
    CHECK(R.sign(parsed("x")) == Signs::Positive);
}

TEST_CASE("Answers do not depend on the order of the facts", "[core][reasoner]")
{
    std::vector<char const*> Texts { "0 <= i", "i <= -1 + floor((1/8)*n)", "0 <= j", "j <= -1 + min(8, n - 8*i)", "1 <= n", "n <= 4096" };
    std::vector<Range>       First;
    std::ranges::sort(Texts, [](char const* A, char const* B) { return std::string(A) < std::string(B); });
    do
    {
        Reasoner const     R(ctx(), facts(Texts));
        std::vector<Range> Answers { range(R, "i"), range(R, "j"), range(R, "8*i + j"), range(R, "n - 8*i") };
        if (First.empty())
            First = Answers;
        CHECK(Answers == First);
    } while (std::ranges::next_permutation(Texts, [](char const* A, char const* B) { return std::string(A) < std::string(B); }).found);
}

TEST_CASE("A long fact list given twice answers as given once", "[core][reasoner]")
{
    // 100 facts give about 300 `<=` facts with the derived ones, past the lists a duplicate check scans linearly.
    std::vector<std::string> Texts { "0 <= x0", "x0 <= 5" };
    for (int i = 0; i < 98; ++i)
        Texts.push_back("x" + std::to_string(i + 1) + " <= x" + std::to_string(i) + " + min(x" + std::to_string(i + 2) + ", 0)");
    std::vector<char const*> Pointers;
    for (auto const& T : Texts)
        Pointers.push_back(T.c_str());
    auto const Once  = facts(Pointers);
    auto       Twice = Once;
    Twice.insert(Twice.end(), Once.begin(), Once.end());
    Reasoner const One(ctx(), Once);
    Reasoner const Two(ctx(), Twice);
    for (auto const* Text : { "x1", "x50", "x97 - x98", "min(x98, 0)" })
        CHECK(range(One, Text) == range(Two, Text));
    CHECK(range(One, "x1").second == 5);
}

TEST_CASE("A fact that another fact derives past its budget still derives its own facts", "[core][reasoner]")
{
    // The first fact derives `x + max(a, b) <= 0` among 17 facts, more than its budget, and stops before that fact's
    // own derivations `x + a <= 0` and `x + b <= 0`.
    std::string Min = "min(-max(a, b)";
    for (int i = 1; i <= 16; ++i)
        Min += ", mod(s" + std::to_string(i) + ", 7)";
    Min += ")";
    std::string const Budgeted = "x - " + Min + " <= 0";
    for (auto const& Texts :
         { std::vector { Budgeted.c_str(), "x + max(a, b) <= 0" }, std::vector { "x + max(a, b) <= 0", Budgeted.c_str() } })
    {
        Reasoner const R(ctx(), facts(Texts));
        CHECK(range(R, "x + a") == Range { std::nullopt, 0 });
        CHECK(range(R, "x + b") == Range { std::nullopt, 0 });
    }
}

TEST_CASE("A divisor with an empty interval under the facts leaves the quotient unbounded", "[core][reasoner]")
{
    // x/2 has the empty interval [1, 0] where x == 1.
    Reasoner const R(ctx(), facts({ "x == 1", "0 <= z", "z <= 10" }));
    CHECK(range(R, "floor(z/min(4, x/2))") == Range { std::nullopt, std::nullopt });
}

TEST_CASE("A factor that every summand shares comes out in one step, whatever its exponent", "[core][reasoner]")
{
    Reasoner const R(ctx(), facts({ "0 <= x", "x <= 1", "0 <= s", "s <= 1" }));
    CHECK(range(R, "x**1000000 - s*x**1000000") == Range { 0, 1 });
}

TEST_CASE("Questions about an expression with shared subexpressions visit each node once", "[core][reasoner]")
{
    // 40 levels of x_{k+1} = floordiv(x_k, 2) + mod(x_k, 3) have 2^40 paths; a walk along every path does not finish.
    auto const X     = symbol(ctx(), "x");
    auto       Chain = add(add(X, ceilDiv(X, constant(ctx(), 4))), min(std::vector<Expr> { X, constant(ctx(), 7) }));
    for (int i = 0; i < 40; ++i)
        Chain = add(floorDiv(Chain, constant(ctx(), 2)), mod(Chain, constant(ctx(), 3)));
    REQUIRE(Chain);
    auto Facts = facts({ "0 <= x" });
    Facts.push_back(relation(Comparisons::LessEqual, Chain, constant(ctx(), 100)));
    Reasoner const R(ctx(), Facts);
    for (auto const E : { Efforts::Low, Efforts::Medium })
    {
        CHECK(R.range(Chain, E).Lower == 0);
        CHECK(R.prove(relation(Comparisons::LessEqual, Chain, constant(ctx(), 100)), E) == true);
        CHECK(R.simplify(Chain, E) == Chain);
    }
}

TEST_CASE("Questions about an expression of depth MaxDepth get answers", "[core][reasoner]")
{
    // Each level divides by the unbounded y, which no rule merges and no fact bounds.
    auto const Y     = symbol(ctx(), "y");
    auto       Chain = add(symbol(ctx(), "x"), constant(ctx(), 1));
    while (Chain->depth() < MaxDepth - 1)
        Chain = floorDiv(Chain, Y);
    Reasoner const R(ctx(), facts({ "0 <= x", "x <= 4" }));
    for (auto const E : { Efforts::Low, Efforts::Medium })
    {
        // Every floor by a nonzero divisor keeps |x + 1| <= 5
        CHECK(R.range(Chain, E) == Interval { -5, 5 });
        CHECK(R.sign(Chain, E) == Signs::Indeterminate);
        CHECK(R.canonical(Chain, E) == Chain);
    }
}
