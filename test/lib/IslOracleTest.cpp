// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <array>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <catch2/catch_all.hpp>

#include "musym/Canonicalize.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/core/Parse.hpp"

#include "CoreAccess.hpp"
#include "FuzzModel.hpp"
#include "IslBridge.hpp"

namespace musym::detail::isl_bridge::test
{

namespace
{

constexpr std::int64_t Int64Max = std::numeric_limits<std::int64_t>::max();

core::Expr parse(std::string const& Text)
{
    auto const Value = core::parseExpr(context(), Text);
    REQUIRE(Value.has_value());
    return *Value;
}

core::RelationResult relation(std::string const& Text)
{
    auto const Value = core::parseRelation(context(), Text);
    REQUIRE(Value.has_value());
    return *Value;
}

core::Expr symbol(std::string const& Name)
{
    auto const Value = core::symbol(context(), Name);
    REQUIRE(Value);
    return Value;
}

core::Interval interval(std::int64_t Lo, std::int64_t Hi)
{
    return { .Lower = Lo, .Upper = Hi };
}

/// \brief A domain without facts over the named symbols.
///
/// The symbol set is what makes a symbol a dimension at all: an oracle built without naming a symbol cannot represent
/// an expression that mentions it.
DomainFacts symbols(std::initializer_list<std::string> Names)
{
    DomainFacts Facts;
    for (auto const& Name : Names)
        Facts.Symbols.insert(Name);
    return Facts;
}

/// \brief Adds the facts `Lo <= Name` and `Name <= Hi`; an absent bound adds no fact.
void addBounds(DomainFacts& Facts, std::string const& Name, core::OptInt const Lo, core::OptInt const Hi)
{
    auto const Symbol = symbol(Name);
    if (Lo)
        Facts.Relations.push_back(core::relation(core::Comparisons::GreaterEqual, Symbol, core::constant(context(), *Lo)));
    if (Hi)
        Facts.Relations.push_back(core::relation(core::Comparisons::LessEqual, Symbol, core::constant(context(), *Hi)));
}

DomainFacts boundedFacts(std::string const& Name, std::int64_t Lo, std::int64_t Hi)
{
    auto Facts = symbols({ Name });
    addBounds(Facts, Name, Lo, Hi);
    return Facts;
}

/// \brief \p Count nested absolute values, each one `abs(e + 1)`: two nodes deeper per level.
core::Expr nestedAbs(std::size_t Count)
{
    core::Expr Result = symbol("x");
    for (std::size_t i = 0; i < Count; ++i)
        Result = core::abs(core::add(Result, core::constant(context(), 1)));
    REQUIRE(Result);
    return Result;
}

/// \brief The value of \p Value at `x = X, y = Y`; \c nullopt where it is undefined.
std::optional<std::int64_t> evaluate(core::Expr const Value, std::int64_t X, std::int64_t Y)
{
    return musym::test::fuzz::substitutedValue(Access::symInt(Value), { X, Y }, { "x", "y" });
}

class ExpressionGenerator final
{
public:
    explicit ExpressionGenerator(std::uint64_t Seed) : mState { Seed } {}

    std::string expression(std::size_t Depth)
    {
        static constexpr std::array Atoms { "x", "y", "-3", "-1", "0", "1", "2", "3" };
        if (Depth == 0)
            return Atoms[choose(Atoms.size())];

        auto const Child = [&] { return expression(Depth - 1); };
        // Sequence the two recursive calls: their order inside one expression is compiler-dependent,
        // which would make the corpus differ between toolchains for the same seed.
        auto const Children = [&]
        {
            auto First  = Child();
            auto Second = Child();
            return std::pair { std::move(First), std::move(Second) };
        };
        auto const Division = [&](char const* Name)
        {
            static constexpr std::array Divisors { "2", "3", "4" };
            auto const                  Dividend = Child();
            return std::string { Name } + "(" + Dividend + ", " + Divisors[choose(Divisors.size())] + ")";
        };
        switch (choose(11))
        {
        case 0:
        {
            auto const [L, R] = Children();
            return "(" + L + " + " + R + ")";
        }
        case 1:
        {
            auto const [L, R] = Children();
            return "(" + L + " - " + R + ")";
        }
        case 2:
        {
            static constexpr std::array Scales { "-3", "-2", "-1", "1", "2", "3" };
            return "(" + std::string { Scales[choose(Scales.size())] } + "*(" + Child() + "))";
        }
        case 3: return Division("exactdiv");
        case 4: return Division("floordiv");
        case 5: return Division("ceildiv");
        case 6: return Division("truncdiv");
        case 7: return "abs(" + Child() + ")";
        case 8:
        {
            auto const [L, R] = Children();
            return "min(" + L + ", " + R + ")";
        }
        case 9:
        {
            auto const [L, R] = Children();
            return "max(" + L + ", " + R + ")";
        }
        case 10: return Division("mod");
        default: break;
        }
        return {};
    }

private:
    std::size_t choose(std::size_t Count)
    {
        mState = mState * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::size_t>((mState >> 32U) % Count);
    }

    std::uint64_t mState;
};

static constexpr std::uint64_t ExpressionSeed           = 0x5eed'15'1ULL;
static constexpr std::size_t   GeneratedExpressionCount = 96;
static constexpr std::size_t   MaxGeneratedDepth        = 3;

std::vector<std::string> generatedExpressions()
{
    std::vector<std::string> Expressions {
        "x + y",
        "x - 2*y",
        "floordiv(x, 2)",
        "ceildiv(y, 2)",
        "truncdiv(x, 2)",
        "truncdiv(truncdiv(x, 2), 2)",
        "x - 2*truncdiv(x, 2)",
        "exactdiv(x, 2) - y",
        "abs(x - y)",
        "min(x, y)",
        "max(x, -y)",
        "max(0, min(2, x + y))",
    };
    ExpressionGenerator Generator { ExpressionSeed };
    for (std::size_t i = 0; i < GeneratedExpressionCount; ++i)
        Expressions.push_back(Generator.expression(1 + i % MaxGeneratedDepth));
    return Expressions;
}

/// \brief x and y in [-3, 3].
DomainFacts smallBox()
{
    auto Facts = symbols({ "x", "y" });
    addBounds(Facts, "x", -3, 3);
    addBounds(Facts, "y", -3, 3);
    return Facts;
}

QueryFacts smallBoxFacts()
{
    auto const X = SymInt::symbol("x");
    auto const Y = SymInt::symbol("y");
    return makeQueryFacts({ X >= SymInt { -3 }, X <= SymInt { 3 }, Y >= SymInt { -3 }, Y <= SymInt { 3 } });
}

}    // namespace

TEST_CASE("The ISL oracle bounds a modulo remainder exactly", "[musym][isl-oracle]")
{
    Oracle const Isl { boundedFacts("s", 0, 576) };
    REQUIRE(Isl.hasSupportedSpace());

    auto const Remainder = Isl.rangeOf(parse("s - 8*floordiv(s, 8)"));
    REQUIRE(Remainder.has_value());
    CHECK(*Remainder == interval(0, 7));
}

TEST_CASE("The ISL oracle bounds mod", "[musym][isl-oracle]")
{
    auto Facts = boundedFacts("s", 0, 576);
    Facts.Symbols.insert("t");
    Oracle const Isl { std::move(Facts) };
    REQUIRE(Isl.hasSupportedSpace());

    auto const Remainder = Isl.rangeOf(parse("mod(s, 8)"));
    REQUIRE(Remainder.has_value());
    CHECK(*Remainder == interval(0, 7));

    // A symbolic divisor is not quasi-affine, so the query returns no result.
    CHECK_FALSE(Isl.rangeOf(parse("mod(s, t)")).has_value());
    CHECK(Isl.lastOutcome() == QueryOutcomes::Unsupported);
}

TEST_CASE("The ISL oracle keeps range extrema within the int64 range", "[musym][isl-oracle]")
{
    auto const LargeRange = Oracle { boundedFacts("x", -1, Int64Max) }.rangeOf(parse("x"));
    REQUIRE(LargeRange.has_value());
    CHECK(*LargeRange == interval(-1, Int64Max));

    // 2*x reaches 2*INT64_MAX, which no core literal represents, so that side is unbounded.
    auto const Doubled = Oracle { boundedFacts("x", -1, Int64Max) }.rangeOf(parse("2*x"));
    REQUIRE(Doubled.has_value());
    CHECK(Doubled->Lower == -2);
    CHECK_FALSE(Doubled->Upper.has_value());
}

TEST_CASE("The ISL oracle preserves int64 coefficients", "[musym][isl-oracle]")
{
    Oracle const       Isl { boundedFacts("x", 1, 2) };
    std::int64_t const Large = std::int64_t { 2'305'843'009'213'693'952 };    // 2^61

    auto const LargePositive = Isl.rangeOf(core::scale(Large, symbol("x")));
    REQUIRE(LargePositive.has_value());
    CHECK(*LargePositive == interval(Large, 2 * Large));

    auto const LargeNegative = Isl.rangeOf(core::scale(-Large, symbol("x")));
    REQUIRE(LargeNegative.has_value());
    CHECK(*LargeNegative == interval(-2 * Large, -Large));

    auto const LargeDivisor = Isl.rangeOf(core::ceilDiv(symbol("x"), core::constant(context(), Large)));
    REQUIRE(LargeDivisor.has_value());
    CHECK(*LargeDivisor == interval(1, 1));
}

TEST_CASE("The ISL oracle accepts arbitrary source symbol names", "[musym][isl-oracle]")
{
    // Source names map to positional dimensions and are never passed to ISL syntax.
    for (std::string const Name : { "min", "max", "floor", "exists", "and", "or", "mod", "true", "false", "d0", "d1" })
    {
        INFO("name = " << Name);
        auto const Range = Oracle { boundedFacts(Name, 3, 3) }.rangeOf(symbol(Name));
        REQUIRE(Range.has_value());
        CHECK(*Range == interval(3, 3));
    }
}

TEST_CASE("ISL ranges and proofs agree with exhaustive small integer domains", "[musym][isl-oracle][property]")
{
    Oracle const Isl { smallBox() };

    auto const Expressions = generatedExpressions();
    INFO("generator seed = " << ExpressionSeed);
    for (std::string const& Text : Expressions)
    {
        INFO("expression = " << Text);
        auto const Expr  = parse(Text);
        auto const Range = Isl.rangeOf(Expr);
        if (!Range.has_value())
        {
            // Incompleteness is permitted, but a declined property-test case must be an intentional
            // expression-coverage boundary rather than a quota or backend failure.
            CHECK(Isl.lastOutcome() == QueryOutcomes::Unsupported);
            continue;
        }
        for (std::int64_t x = -3; x <= 3; ++x)
            for (std::int64_t y = -3; y <= 3; ++y)
                if (auto const Value = evaluate(Expr, x, y))
                {
                    CHECK((!Range->Lower.has_value() || *Value >= *Range->Lower));
                    CHECK((!Range->Upper.has_value() || *Value <= *Range->Upper));
                }
    }

    for (std::size_t i = 1; i < Expressions.size(); ++i)
    {
        std::string const& LhsText = Expressions[i - 1];
        std::string const& RhsText = Expressions[i];
        INFO("relation = " << LhsText << " <= " << RhsText);
        auto const Lhs    = parse(LhsText);
        auto const Rhs    = parse(RhsText);
        auto const Answer = Isl.provesLessEqual(Lhs, Rhs);
        bool       Always = true;
        bool       Never  = true;
        for (std::int64_t x = -3; x <= 3; ++x)
            for (std::int64_t y = -3; y <= 3; ++y)
            {
                auto const L     = evaluate(Lhs, x, y);
                auto const R     = evaluate(Rhs, x, y);
                bool const Holds = L && R && *L <= *R;
                Always           = Always && Holds;
                Never            = Never && L && R && !Holds;
            }
        if (Answer == Tribool { true })
            CHECK(Always);
        else if (Answer == Tribool { false })
            CHECK(Never);
    }
}

TEST_CASE("Canonicalization preserves generated small integer expressions", "[musym][canonicalize][property]")
{
    auto const Expressions = generatedExpressions();
    auto const Facts       = smallBoxFacts();

    INFO("generator seed = " << ExpressionSeed);
    for (std::string const& Text : Expressions)
    {
        INFO("expression = " << Text);
        auto const Original  = parse(Text);
        auto const Canonical = Access::expr(canonicalize(Access::symInt(Original), Facts));

        // A canonical form may be defined at more points than the original, never at fewer.
        for (std::int64_t x = -3; x <= 3; ++x)
            for (std::int64_t y = -3; y <= 3; ++y)
                if (auto const Value = evaluate(Original, x, y))
                    CHECK(evaluate(Canonical, x, y) == Value);
    }
}

TEST_CASE("Adding facts never broadens generated ISL ranges", "[musym][isl-oracle][property]")
{
    auto WideFacts   = smallBox();
    auto NarrowFacts = WideFacts;
    for (auto const* Text : { "x >= -1", "x <= 2", "y >= 0", "y <= 2" })
        NarrowFacts.Relations.push_back(relation(Text));

    Oracle const Wide { std::move(WideFacts) };
    Oracle const Narrow { std::move(NarrowFacts) };

    INFO("generator seed = " << ExpressionSeed);
    for (std::string const& Text : generatedExpressions())
    {
        INFO("expression = " << Text);
        auto const Expr        = parse(Text);
        auto const WideRange   = Wide.rangeOf(Expr);
        auto const NarrowRange = Narrow.rangeOf(Expr);
        REQUIRE(WideRange.has_value());
        REQUIRE(NarrowRange.has_value());
        // An expression defined nowhere on the narrow domain has no extrema there.
        if (!NarrowRange->Lower.has_value() && !NarrowRange->Upper.has_value())
            continue;
        REQUIRE(WideRange->Lower.has_value());
        REQUIRE(WideRange->Upper.has_value());
        REQUIRE(NarrowRange->Lower.has_value());
        REQUIRE(NarrowRange->Upper.has_value());
        CHECK(*NarrowRange->Lower >= *WideRange->Lower);
        CHECK(*NarrowRange->Upper <= *WideRange->Upper);
    }
}

TEST_CASE("Unsupported ISL expressions fall back without changing semantics", "[musym][canonicalize][property]")
{
    std::vector<std::string> const Expressions {
        "x*y", "(x + 1)*(y - 2)", "x*y + floordiv(x, 2)", "max(x*y, x - y)", "truncdiv(x*y, 2)", "floordiv(x, y)",
    };

    Oracle const Probe { smallBox() };
    auto const   Facts = smallBoxFacts();
    for (std::string const& Text : Expressions)
    {
        INFO("expression = " << Text);
        auto const Original = parse(Text);
        CHECK_FALSE(Probe.rangeOf(Original).has_value());
        CHECK(Probe.lastOutcome() == QueryOutcomes::Unsupported);

        auto const Canonical = Access::expr(canonicalize(Access::symInt(Original), Facts));
        for (std::int64_t x = -3; x <= 3; ++x)
            for (std::int64_t y = -3; y <= 3; ++y)
                if (auto const Value = evaluate(Original, x, y))
                    CHECK(evaluate(Canonical, x, y) == Value);
    }
}

TEST_CASE("Contradictory domains cannot prove generated expressions", "[musym][isl-oracle][property]")
{
    auto Facts = symbols({ "x", "y" });
    addBounds(Facts, "x", 1, -1);
    addBounds(Facts, "y", -3, 3);
    Oracle const Contradictory { std::move(Facts) };

    INFO("generator seed = " << ExpressionSeed);
    for (std::string const& Text : generatedExpressions())
    {
        INFO("expression = " << Text);
        auto const Expr = parse(Text);

        CHECK_FALSE(Contradictory.rangeOf(Expr).has_value());
        CHECK(Contradictory.lastOutcome() == QueryOutcomes::ContradictoryDomain);
        CHECK(Contradictory.signOf(Expr) == Signs::Indeterminate);
        CHECK(Contradictory.lastOutcome() == QueryOutcomes::ContradictoryDomain);
        CHECK_FALSE(Contradictory.isZeroOnDomain(Expr));
        CHECK(Contradictory.lastOutcome() == QueryOutcomes::ContradictoryDomain);
        CHECK(Contradictory.provesLessEqual(Expr, Expr).isIndeterminate());
        CHECK(Contradictory.lastOutcome() == QueryOutcomes::ContradictoryDomain);
    }
}

TEST_CASE("The ISL oracle proves a remainder guard is zero", "[musym][isl-oracle]")
{
    Oracle const Isl { boundedFacts("s", 0, 576) };

    // mod(s, 8) is in [0,7], so subtracting 8 yields [-8,-1].
    CHECK(Isl.signOf(parse("mod(s, 8) - 8")) == Signs::Negative);
    // Hence max(0, ...) is zero.
    CHECK(Isl.isZeroOnDomain(parse("max(0, mod(s, 8) - 8)")));
    // min(0, remainder) is zero because the remainder is nonnegative.
    CHECK(Isl.isZeroOnDomain(parse("min(0, mod(s, 8))")));
}

TEST_CASE("The ISL oracle proves integer rounding-error identities are zero", "[musym][isl-oracle]")
{
    // Each pair of roundings agrees at every integer point, so the difference is exactly 0.
    Oracle const Isl { symbols({ "x" }) };
    for (auto const& Text :
         { "ceildiv(x, 4) + floordiv(-x, 4)", "floordiv(x, 4) - exactdiv(x - mod(x, 4), 4)", "truncdiv(abs(x), 4) - floordiv(abs(x), 4)" })
    {
        INFO("expr = " << Text);
        auto const Range = Isl.rangeOf(parse(Text));
        REQUIRE(Range.has_value());
        CHECK(*Range == interval(0, 0));
        CHECK(Isl.isZeroOnDomain(parse(Text)));
    }
}

TEST_CASE("The ISL oracle translates truncate as a two-piece pw_aff over signed integers", "[musym][isl-oracle]")
{
    // Over signed integers, truncate yields a remainder in [-3,3], unlike floor's [0,3].
    Oracle const Isl { symbols({ "x" }) };

    auto const Remainder = Isl.rangeOf(parse("x - 4*truncdiv(x, 4)"));
    REQUIRE(Remainder.has_value());
    CHECK(*Remainder == interval(-3, 3));
}

TEST_CASE("The ISL oracle rounds a strictly negative truncate toward zero", "[musym][isl-oracle]")
{
    // For negative arguments, truncate equals ceil; its maximum is therefore closest to zero.
    // For s in [1,7], -s/8 is in (-1,0), so truncate is zero.
    auto const Fractional = Oracle { boundedFacts("s", 1, 7) }.rangeOf(parse("truncdiv(-s, 8)"));
    REQUIRE(Fractional.has_value());
    CHECK(*Fractional == interval(0, 0));
    CHECK(Oracle { boundedFacts("s", 1, 7) }.signOf(parse("truncdiv(-s, 8)")) == Signs::Zero);

    // The upper bound for s in [1,64] is zero at s = 1; floor would yield -1.
    auto const Spanning = Oracle { boundedFacts("s", 1, 64) }.rangeOf(parse("truncdiv(-s, 8)"));
    REQUIRE(Spanning.has_value());
    CHECK(*Spanning == interval(-8, 0));

    // A mixed-sign domain exercises both pieces at once.
    auto const Mixed = Oracle { boundedFacts("s", -8, 8) }.rangeOf(parse("truncdiv(s, 8)"));
    REQUIRE(Mixed.has_value());
    CHECK(*Mixed == interval(-1, 1));
}

TEST_CASE("The ISL oracle decides strict comparisons exactly", "[musym][isl-oracle]")
{
    Oracle const Isl { boundedFacts("s", 1, 7) };

    // ceildiv(s, 8) is 1 on [1, 7]: strictly positive.
    CHECK(Isl.signOf(parse("ceildiv(s, 8)")) == Signs::Positive);
    CHECK(Isl.signOf(parse("-ceildiv(s, 8)")) == Signs::Negative);

    // Likewise 0 <= ceildiv(s, 8) is provable and ceildiv(s, 8) <= 0 is refutable, which needs {ceildiv(s, 8) > 0}.
    CHECK(Isl.provesLessEqual(parse("0"), parse("ceildiv(s, 8)")) == Tribool { true });
    CHECK(Isl.provesLessEqual(parse("ceildiv(s, 8)"), parse("0")) == Tribool { false });
}

TEST_CASE("An ISL domain from a strict predicate keeps every point it should", "[musym][isl-oracle]")
{
    // A domain built by reading `floordiv(s, 2) < 1` as `s <= 0` would drop s == 1, and the oracle would then
    // "prove" s == 0 over facts that admit s == 1.
    auto Facts = boundedFacts("s", 0, 8);
    Facts.Relations.push_back(relation("floordiv(s, 2) < 1"));
    Oracle const Isl { std::move(Facts) };

    CHECK_FALSE(Isl.isZeroOnDomain(parse("s")));
    auto const Range = Isl.rangeOf(parse("s"));
    REQUIRE(Range.has_value());
    CHECK(*Range == interval(0, 1));
}

TEST_CASE("An ISL domain keeps only the points where an exact division in a fact divides", "[musym][isl-oracle]")
{
    auto Facts = boundedFacts("s", 0, 8);
    Facts.Relations.push_back(relation("exactdiv(s, 4) <= 1"));
    Oracle const Isl { std::move(Facts) };

    auto const Range = Isl.rangeOf(parse("s"));
    REQUIRE(Range.has_value());
    CHECK(*Range == interval(0, 4));
    CHECK(Isl.isZeroOnDomain(parse("mod(s, 4)")));
    // Without a fact that makes it divide, a query's exact division is undefined at some points.
    CHECK_FALSE(Oracle { boundedFacts("s", 0, 8) }.isZeroOnDomain(parse("exactdiv(s, 4) - floordiv(s, 4)")));
    CHECK(Oracle { boundedFacts("s", 0, 8) }.signOf(parse("exactdiv(s, 2)")) == Signs::Indeterminate);
}

TEST_CASE("An ISL domain excludes the points where a `!=` fact's value is zero", "[musym][isl-oracle]")
{
    auto Facts = boundedFacts("s", 0, 8);
    Facts.Relations.push_back(relation("mod(s, 4) != 0"));
    Facts.Relations.push_back(relation("s != 1"));
    Oracle const Isl { std::move(Facts) };

    auto const Range = Isl.rangeOf(parse("s"));
    REQUIRE(Range.has_value());
    CHECK(*Range == interval(2, 7));
    CHECK(Isl.isNonzeroOnDomain(parse("mod(s, 4)")));

    // A fact holds only where its value is defined, so a `!=` fact on an exact division also drops the odd points.
    auto Divisible = boundedFacts("s", 0, 8);
    Divisible.Relations.push_back(relation("exactdiv(s, 2) != 1"));
    Oracle const Even { std::move(Divisible) };
    CHECK(Even.isZeroOnDomain(parse("mod(s, 2)")));
    CHECK(Even.isNonzeroOnDomain(parse("s - 2")));

    auto Contradictory = boundedFacts("s", 0, 0);
    Contradictory.Relations.push_back(relation("s != 0"));
    Oracle const Empty { std::move(Contradictory) };
    CHECK(Empty.provesLessEqual(parse("s"), parse("s")).isIndeterminate());
    CHECK(Empty.lastOutcome() == QueryOutcomes::ContradictoryDomain);
}

TEST_CASE("The ISL oracle bounds a nested min/max expression", "[musym][isl-oracle]")
{
    Oracle const Isl { boundedFacts("section_0", 0, 128) };

    auto const Bounds = Isl.rangeOf(parse("max(0, -1 + min(4294967295, 128 - section_0))"));
    REQUIRE(Bounds.has_value());
    CHECK(*Bounds == interval(0, 127));
}

TEST_CASE("The ISL oracle decides relational dominance from predicates", "[musym][isl-oracle]")
{
    auto Facts = symbols({ "x", "y" });
    Facts.Relations.push_back(relation("x < 10"));
    Facts.Relations.push_back(relation("y >= 10"));
    Oracle const Isl { std::move(Facts) };

    // x <= 9 < 10 <= y, so x <= y is provable and y <= x is refutable.
    CHECK(Isl.provesLessEqual(parse("x"), parse("y")) == Tribool { true });
    CHECK(Isl.provesLessEqual(parse("y"), parse("x")) == Tribool { false });
    // Neither direction is decided when the predicates leave the order open.
    CHECK(Oracle { symbols({ "x", "y" }) }.provesLessEqual(parse("x"), parse("y")).isIndeterminate());
}

TEST_CASE("The ISL oracle evaluates a symbolic sum under an equality predicate", "[musym][isl-oracle]")
{
    auto Facts = symbols({ "a", "b", "c", "d" });
    Facts.Relations.push_back(relation("a + b + c + d == 256"));

    auto const Bounds = Oracle { std::move(Facts) }.rangeOf(parse("a + b + c + d"));
    REQUIRE(Bounds.has_value());
    CHECK(*Bounds == interval(256, 256));
}

TEST_CASE("The ISL oracle does not represent symbols outside its space", "[musym][isl-oracle]")
{
    // "f" is not one of the domain's symbols, so it is not a dimension and nothing mentioning it is representable.
    Oracle const Isl { symbols({ "x" }) };

    CHECK_FALSE(Isl.rangeOf(parse("floordiv(f, 2)")).has_value());
    CHECK(Isl.lastOutcome() == QueryOutcomes::Unsupported);
    CHECK(Isl.signOf(parse("f")) == Signs::Indeterminate);
    // The difference is zero at every integer f, but the oracle cannot see that without a dimension for f.
    CHECK_FALSE(Isl.isZeroOnDomain(parse("ceildiv(f, 4) + floordiv(-f, 4)")));
    // One non-representable symbol makes an otherwise affine expression unsupported.
    CHECK(Isl.signOf(parse("x + f")) == Signs::Indeterminate);
}

TEST_CASE("The ISL oracle bounds nonnegative truncate like floor", "[musym][isl-oracle]")
{
    // On a nonnegative domain, truncate equals floor and the remainder is in [0,7].
    Oracle const Isl { boundedFacts("p", 0, 576) };

    CHECK(Isl.signOf(parse("truncdiv(p, 8)")) == Signs::NonNegative);

    auto const Remainder = Isl.rangeOf(parse("p - 8*truncdiv(p, 8)"));
    REQUIRE(Remainder.has_value());
    CHECK(*Remainder == interval(0, 7));
}

TEST_CASE("An ISL oracle uses conservative results for contradictory facts", "[musym][isl-oracle]")
{
    // An empty domain makes every statement vacuously true, which would let contradictory facts "prove"
    // anything at all. Every query returns its conservative fallback instead.
    //
    // hasSupportedSpace() stays true here: emptiness is only discovered while building the constraint set,
    // which is deferred until the first query. It only reports that ISL can build the required space.
    Oracle const Isl { boundedFacts("x", 10, 0) };
    CHECK_FALSE(Isl.isZeroOnDomain(parse("x")));
    CHECK(Isl.lastOutcome() == QueryOutcomes::ContradictoryDomain);
    CHECK(Isl.signOf(parse("x")) == Signs::Indeterminate);
    CHECK(Isl.provesLessEqual(parse("x"), parse("x")).isIndeterminate());
    CHECK_FALSE(Isl.rangeOf(parse("x")).has_value());
    CHECK_FALSE(Isl.isNonzeroOnDomain(parse("x")));
    CHECK(Isl.lastOutcome() == QueryOutcomes::ContradictoryDomain);
    // A cached domain failure takes precedence even when the expression cannot be translated.
    CHECK_FALSE(Isl.rangeOf(parse("x*x")).has_value());
    CHECK(Isl.lastOutcome() == QueryOutcomes::ContradictoryDomain);
}

TEST_CASE("A false Boolean predicate makes the ISL domain contradictory", "[musym][isl-oracle]")
{
    auto Facts = symbols({ "x" });
    Facts.Relations.emplace_back(false);

    Oracle const Isl { std::move(Facts) };
    CHECK(Isl.provesLessEqual(parse("x"), parse("x")).isIndeterminate());
    CHECK(Isl.lastOutcome() == QueryOutcomes::ContradictoryDomain);
}

TEST_CASE("An ISL oracle skips domain construction for unsupported expressions", "[musym][isl-oracle]")
{
    // The facts are contradictory, so a query that built the domain would report ContradictoryDomain
    auto Facts = symbols({ "x", "y" });
    Facts.Relations.emplace_back(false);
    Oracle const Isl { std::move(Facts) };
    for (auto const* Text : { "x*y", "floordiv(x, y)" })
    {
        INFO("value = " << Text);
        CHECK_FALSE(Isl.rangeOf(parse(Text)).has_value());
        CHECK(Isl.lastOutcome() == QueryOutcomes::Unsupported);
    }
    CHECK_FALSE(Isl.rangeOf(parse("x")).has_value());
    CHECK(Isl.lastOutcome() == QueryOutcomes::ContradictoryDomain);
}

TEST_CASE("The ISL oracle categorizes answered, undecided, and unsupported queries", "[musym][isl-oracle]")
{
    Oracle const Isl { symbols({ "x", "y" }) };

    CHECK(Isl.signOf(parse("x")) == Signs::Indeterminate);
    CHECK(Isl.lastOutcome() == QueryOutcomes::Undecided);

    CHECK_FALSE(Isl.rangeOf(parse("x*y")).has_value());
    CHECK(Isl.lastOutcome() == QueryOutcomes::Unsupported);

    CHECK(Isl.isZeroOnDomain(parse("0")));
    CHECK(Isl.lastOutcome() == QueryOutcomes::Answered);
}

TEST_CASE("The ISL oracle bounds dimensions and predicates", "[musym][isl-oracle]")
{
    QueryLimits DimensionLimits;
    DimensionLimits.MaxDimensions = 1;
    Oracle const DimensionLimited { symbols({ "x", "y" }), DimensionLimits };
    CHECK_FALSE(DimensionLimited.hasSupportedSpace());
    CHECK_FALSE(DimensionLimited.rangeOf(parse("x")).has_value());
    CHECK(DimensionLimited.lastOutcome() == QueryOutcomes::QuotaExhausted);

    auto TooManyPredicates = symbols({ "x" });
    TooManyPredicates.Relations.push_back(relation("x >= 0"));
    QueryLimits PredicateLimits;
    PredicateLimits.MaxPredicates = 0;
    Oracle const PredicateLimited { std::move(TooManyPredicates), PredicateLimits };
    CHECK_FALSE(PredicateLimited.hasSupportedSpace());
    CHECK_FALSE(PredicateLimited.rangeOf(parse("x")).has_value());
    CHECK(PredicateLimited.lastOutcome() == QueryOutcomes::QuotaExhausted);

    // The constant true constrains nothing.
    auto IgnoredPredicates = symbols({ "x" });
    IgnoredPredicates.Relations.emplace_back(true);
    Oracle const IgnoredPredicateOracle { std::move(IgnoredPredicates), PredicateLimits };
    CHECK(IgnoredPredicateOracle.hasSupportedSpace());
}

TEST_CASE("The ISL oracle enforces the piece limit", "[musym][isl-oracle]")
{
    QueryLimits PieceLimits;
    PieceLimits.MaxPieces = 1;
    Oracle const PieceLimited { boundedFacts("x", 0, 8), PieceLimits };
    CHECK_FALSE(PieceLimited.rangeOf(parse("max(x, 8 - x)")).has_value());
    CHECK(PieceLimited.lastOutcome() == QueryOutcomes::QuotaExhausted);
    CHECK_FALSE(PieceLimited.rangeOf(parse("truncdiv(x, 2)")).has_value());
    CHECK(PieceLimited.lastOutcome() == QueryOutcomes::QuotaExhausted);
}

TEST_CASE("The ISL oracle reports a division by a symbol as unsupported whatever its dividend's size", "[musym][isl-oracle]")
{
    // The dividend max(x, y) exceeds each limit below, but no limit makes a symbolic divisor translatable.
    QueryLimits PieceLimits;
    PieceLimits.MaxPieces = 1;
    QueryLimits DepthLimits;
    DepthLimits.MaxExpressionDepth = 1;
    for (auto const& Limits : { PieceLimits, DepthLimits })
    {
        Oracle const Limited { symbols({ "x", "y" }), Limits };
        CHECK_FALSE(Limited.rangeOf(parse("floordiv(max(x, y), y)")).has_value());
        CHECK(Limited.lastOutcome() == QueryOutcomes::Unsupported);
    }
}

TEST_CASE("The ISL oracle bounds operations and resets the quota between queries", "[musym][isl-oracle]")
{
    QueryLimits TinyBudget;
    TinyBudget.MaxOperations = 1;
    Oracle const Limited { boundedFacts("x", 0, 8), TinyBudget };
    CHECK_FALSE(Limited.rangeOf(parse("max(x, 8 - x)")).has_value());
    CHECK(Limited.lastOutcome() == QueryOutcomes::QuotaExhausted);

    Oracle const Unrestricted { boundedFacts("x", 0, 8) };
    CHECK(Unrestricted.rangeOf(parse("x")).has_value());
    CHECK(Unrestricted.lastOutcome() == QueryOutcomes::Answered);
}

TEST_CASE("An ISL oracle's answer does not depend on the queries it answered before", "[musym][isl-oracle]")
{
    // The pool can supply a fresh oracle or one that has already answered other queries on these facts. Under the
    // same operation budget, both must give the same answer.
    auto Facts = symbols({ "x", "y", "z" });
    addBounds(Facts, "x", 0, 64);
    addBounds(Facts, "y", 0, 64);
    addBounds(Facts, "z", 0, 64);
    for (auto const* Text : { "x + y <= 70", "y - z >= 3", "x - 2*z <= 5" })
        Facts.Relations.push_back(relation(Text));
    auto const Query = parse("x + 2*y - z");

    auto Answered = false;
    for (unsigned long Budget = 1; Budget <= 20'000 && !Answered; Budget += 25)
    {
        CAPTURE(Budget);
        QueryLimits const Limits { .MaxOperations = Budget };
        Oracle const      Fresh { Facts, Limits };
        Oracle const      Used { Facts, Limits };
        std::ignore = Used.signOf(parse("x"));

        auto const FreshRange   = Fresh.rangeOf(Query);
        auto const FreshOutcome = Fresh.lastOutcome();
        auto const UsedRange    = Used.rangeOf(Query);
        CHECK(Used.lastOutcome() == FreshOutcome);
        CHECK(UsedRange == FreshRange);
        Answered = FreshOutcome == QueryOutcomes::Answered;
    }
    CHECK(Answered);
}

TEST_CASE("The ISL oracle bounds the depth of a translated expression", "[musym][isl-oracle]")
{
    // abs(x + 1) is three nodes deep on its longest path; each further level adds two.
    QueryLimits Limits;
    Limits.MaxExpressionDepth = 3;
    Oracle const Limited { boundedFacts("x", 0, 1), Limits };

    auto const AtLimit = Limited.rangeOf(nestedAbs(1));
    REQUIRE(AtLimit.has_value());
    CHECK(*AtLimit == interval(1, 2));

    CHECK_FALSE(Limited.rangeOf(nestedAbs(2)).has_value());
    CHECK(Limited.lastOutcome() == QueryOutcomes::QuotaExhausted);
}

TEST_CASE("The ISL oracle stays fast on shared-subexpression graphs", "[musym][isl-oracle]")
{
    // Each level references the previous one twice, so an unmemoized pre-translation walk would take
    // 2^40 steps; the memoized walk declines promptly on the piece quota.
    Oracle const Isl { boundedFacts("x", 0, 8) };

    core::Expr Shared = symbol("x");
    for (int I = 0; I < 40; ++I)
    {
        std::array const Args { Shared, core::scale(3, Shared) };
        Shared = core::min(Args);
    }
    REQUIRE(Shared);

    CHECK_FALSE(Isl.rangeOf(Shared).has_value());
    CHECK(Isl.lastOutcome() == QueryOutcomes::QuotaExhausted);
    CHECK(Isl.signOf(Shared) == Signs::Indeterminate);
    CHECK(Isl.lastOutcome() == QueryOutcomes::QuotaExhausted);
}

TEST_CASE("The ISL oracle translates a shared subexpression once", "[musym][isl-oracle]")
{
    // Each level holds the previous one twice, and the piece estimate stays at one: translating every path instead of
    // every node exhausts the operation budget.
    core::Expr Shared = symbol("x");
    for (int i = 0; i < 16; ++i)
        Shared = core::add(core::floorDiv(Shared, core::constant(context(), 2)), core::mod(Shared, core::constant(context(), 3)));
    REQUIRE(Shared);

    Oracle const Isl { boundedFacts("x", 0, 1000) };
    CHECK(Isl.rangeOf(Shared).has_value());
    CHECK(Isl.lastOutcome() == QueryOutcomes::Answered);
}

TEST_CASE("A predicate deeper than the limit is omitted rather than failing the ISL domain", "[musym][isl-oracle]")
{
    // The domain drops a fact it cannot translate, so one deep predicate does not disable the others.
    QueryLimits Limits;
    Limits.MaxExpressionDepth = 3;

    auto Facts = boundedFacts("x", 0, 1);
    Facts.Relations.push_back(core::relation(core::Comparisons::Equal, nestedAbs(2), core::constant(context(), 0)));

    Oracle const Isl { std::move(Facts), Limits };
    auto const   Range = Isl.rangeOf(parse("x"));
    REQUIRE(Range.has_value());
    CHECK(*Range == interval(0, 1));
    CHECK(Isl.lastOutcome() == QueryOutcomes::Answered);
}

TEST_CASE("The ISL oracle counts its outcomes", "[musym][isl-oracle]")
{
    Backend::current().resetOutcomeCounts();

    Oracle const Isl { symbols({ "x" }) };
    CHECK(Isl.isZeroOnDomain(parse("0")));
    CHECK(Isl.lastOutcome() == QueryOutcomes::Answered);
    CHECK(Backend::current().outcomeCount(QueryOutcomes::Answered) == 1);

    CHECK_FALSE(Isl.rangeOf(parse("x*x")).has_value());
    CHECK(Isl.lastOutcome() == QueryOutcomes::Unsupported);
    CHECK(Backend::current().outcomeCount(QueryOutcomes::Unsupported) == 1);
    CHECK(Backend::current().outcomeCount(QueryOutcomes::Count) == 0);
}

TEST_CASE("An ISL oracle with no dimensions has no supported space", "[musym][isl-oracle]")
{
    // The facts name no symbol, so the space has no dimensions and there is nothing to reason over.
    Oracle const Isl { DomainFacts {} };
    CHECK_FALSE(Isl.hasSupportedSpace());
    CHECK_FALSE(Isl.rangeOf(parse("1")).has_value());
}

TEST_CASE("An ISL oracle remains valid after its creator thread exits", "[musym][isl-oracle]")
{
    std::optional<Oracle> OracleFromCreatorThread;
    bool                  QuerySucceeded = false;
    auto const            S              = parse("s");
    std::thread           Builder { [&]
                                    {
                              OracleFromCreatorThread.emplace(boundedFacts("s", 0, 576));
                              QuerySucceeded = OracleFromCreatorThread->rangeOf(S).has_value();
                          } };
    Builder.join();

    REQUIRE(QuerySucceeded);
    REQUIRE(OracleFromCreatorThread.has_value());
    CHECK(OracleFromCreatorThread->hasSupportedSpace());
    CHECK(OracleFromCreatorThread->signOf(S) == Signs::NonNegative);
}

TEST_CASE("An ISL oracle can transfer to and be destroyed on another thread", "[musym][isl-oracle]")
{
    Oracle               Isl { boundedFacts("s", 0, 576) };
    std::optional<Signs> TransferredSign;
    auto const           S = parse("s");
    std::thread          Other { [Moved = std::move(Isl), &TransferredSign, S]() mutable { TransferredSign = Moved.signOf(S); } };
    Other.join();

    REQUIRE(TransferredSign.has_value());
    CHECK(*TransferredSign == Signs::NonNegative);
}

TEST_CASE("The ISL oracle counts the queries it answers", "[musym][isl-oracle]")
{
    // The counter is how the High effort tests prove a query actually reached ISL.
    Oracle const Isl { boundedFacts("s", 0, 576) };
    Backend::current().resetQueryCount();
    CHECK(Backend::current().queryCount() == 0);

    std::ignore = Isl.signOf(parse("s"));
    std::ignore = Isl.rangeOf(parse("s"));
    CHECK(Backend::current().queryCount() == 2);

    // An oracle with no dimensions returns before calling ISL and does not increment the counter.
    Oracle const NoDimensions { DomainFacts {} };
    std::ignore = NoDimensions.signOf(parse("s"));
    CHECK(Backend::current().queryCount() == 2);
}

}    // namespace musym::detail::isl_bridge::test
