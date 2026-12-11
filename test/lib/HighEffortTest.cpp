// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <catch2/catch_all.hpp>

#include "musym/Canonicalize.hpp"
#include "musym/Prove.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/RangeAnalysis.hpp"
#include "musym/ReasoningPolicy.hpp"
#include "musym/SymEnv.hpp"
#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"

#include "CoreAccess.hpp"
#include "Inputs.hpp"
#include "IslBridge.hpp"
#include "Reasoning.hpp"

namespace musym::test
{

namespace
{

using detail::isl_bridge::Backend;
using detail::isl_bridge::QueryOutcomes;

constexpr ReasoningPolicy MediumEffort { .Effort = Efforts::Medium };
constexpr ReasoningPolicy HighEffort { .Effort = Efforts::High };

QueryFacts facts(std::initializer_list<char const*> Texts)
{
    SymPredicateList Predicates;
    for (auto const* Text : Texts)
        Predicates.push_back(predicate(Text));
    return makeQueryFacts(std::move(Predicates));
}

/// \brief Inclusive bounds, an unbounded side as \c nullopt.
using Bounds = std::pair<std::optional<std::int64_t>, std::optional<std::int64_t>>;

Bounds bounds(std::optional<std::int64_t> const Lower, std::optional<std::int64_t> const Upper)
{
    return { Lower, Upper };
}

/// \brief The interval of \p Expr under \p Facts.
Bounds range(SymInt const& Expr, QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    auto const Range = rangeOf(Expr, Facts, Policy);
    return { Range.Lower, Range.Upper };
}

/// \brief The interval of the parsed \p Value under \p Facts.
Bounds range(std::string const& Value, QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    return range(integer(Value), Facts, Policy);
}

enum class Questions : std::uint8_t
{
    Prove,
    Sign,
    Range,
    Canonical,
};

/// \brief A question of one kind, its text, its parsed value and the facts it is asked under.
/// \details Parsed on the test thread: Catch2 assertions, such as the ones in \c integer, are not thread-safe.
struct Question
{
    Questions                          Kind;
    std::string                        Text;
    QueryFacts                         Facts;
    std::variant<SymPredicate, SymInt> Value;
};

Question question(Questions const Kind, std::string const& Text, QueryFacts const& Facts)
{
    if (Kind == Questions::Prove)
        return Question { Kind, Text, Facts, predicate(Text) };
    return Question { Kind, Text, Facts, integer(Text) };
}

using Answer = std::variant<Tribool, Signs, Bounds, SymInt>;

Answer answer(Question const& Q)
{
    switch (Q.Kind)
    {
    case Questions::Prove: return prove(std::get<SymPredicate>(Q.Value), Q.Facts, HighEffort);
    case Questions::Sign: return signOf(std::get<SymInt>(Q.Value), Q.Facts, HighEffort);
    case Questions::Range: return range(std::get<SymInt>(Q.Value), Q.Facts, HighEffort);
    case Questions::Canonical: return canonicalize(std::get<SymInt>(Q.Value), Q.Facts, HighEffort);
    }
    return Tribool {};
}

bool isSame(Answer const& LHS, Answer const& RHS)
{
    if (LHS.index() != RHS.index())
        return false;
    if (auto const* Form = std::get_if<SymInt>(&LHS))
        return structurallyEqual(*Form, std::get<SymInt>(RHS));
    if (auto const* Truth = std::get_if<Tribool>(&LHS))
        return *Truth == std::get<Tribool>(RHS);
    if (auto const* Sign = std::get_if<Signs>(&LHS))
        return *Sign == std::get<Signs>(RHS);
    return std::get<Bounds>(LHS) == std::get<Bounds>(RHS);
}

}    // namespace

TEST_CASE("High proves relations the core leaves undecided", "[musym][high-effort]")
{
    // Each relation depends on a residue that the core's bounds and projection do not determine.
    std::vector<std::tuple<char const*, QueryFacts, bool>> const Cases {
        { "mod(5*b, 32) <= 1", facts({ "1 <= b", "b <= 11" }), false },
        { "j != 4", facts({ "1 <= j", "j <= 9", "mod(j, 4) == 2" }), true },
        { "floordiv(9*j, 8) == 8", facts({ "1 <= j", "j <= 11" }), false },
        { "b == mod(2*b, 4)", facts({ "1 <= b", "b <= 10" }), false },
    };
    for (auto const& [Text, Facts, Truth] : Cases)
    {
        INFO("question = " << Text);
        clearReasoningCaches();
        CHECK(prove(predicate(Text), Facts, MediumEffort).isIndeterminate());
        CHECK(prove(predicate(Text), Facts, HighEffort) == Tribool { Truth });
    }
}

TEST_CASE("High asks ISL about the form the core simplifies under the facts", "[musym][high-effort]")
{
    // Under t <= 128, min(136, t) is t. Translated as written, the nested min and max exceed ISL's piece limit.
    auto const        Facts = facts({ "0 <= t", "t <= 128", "0 == mod(t, 128)" });
    std::string const Text  = "128 < -max(0, min(136, t)) + max(min(130, max(0, 6*max(0, -129 + min(130, 128 + t)) + "
                              "min(130, 128 + t))), min(136, t))";
    CHECK(prove(predicate(Text), Facts, MediumEffort).isIndeterminate());
    CHECK(prove(predicate(Text), Facts, HighEffort).isFalse());
}

TEST_CASE("isSatisfiable detects contradictions and finds integer solutions", "[musym][high-effort]")
{
    constexpr ReasoningPolicy LowEffort { .Effort = Efforts::Low };
    clearReasoningCaches();

    auto const ContradictoryBounds = facts({ "5 <= x", "x <= 3" });
    for (auto const& Policy : { LowEffort, MediumEffort, HighEffort })
    {
        CHECK(isSatisfiable(ContradictoryBounds, Policy).isFalse());
        CHECK(prove(predicate("x <= 0"), ContradictoryBounds, Policy).isIndeterminate());
    }

    // The bounds force a remainder of 1 or 2 modulo 3. ISL detects the conflict with mod(x, 3) == 0.
    auto const NoMultiple = facts({ "1 <= x - 3*y", "x - 3*y <= 2", "mod(x, 3) == 0" });
    CHECK(isSatisfiable(NoMultiple, MediumEffort).isIndeterminate());
    CHECK(isSatisfiable(NoMultiple, HighEffort).isFalse());

    auto const SatisfiableFacts = facts({ "0 <= x", "x <= 10", "mod(x, 4) == 1" });
    CHECK(isSatisfiable(SatisfiableFacts, LowEffort).isIndeterminate());
    CHECK(isSatisfiable(SatisfiableFacts, HighEffort).isTrue());

    CHECK(isSatisfiable(noFacts(), LowEffort).isTrue());
}

TEST_CASE("isSatisfiable includes facts from enclosing scopes", "[musym][high-effort]")
{
    SymEnv     Env;
    auto const Child = Env.createScope(Env.rootScope());
    Env.addPredicate(predicate("1 <= n"));
    Env.addPredicate(Child, predicate("n <= 0"));
    auto const Sibling = Env.createScope(Env.rootScope());
    Env.addPredicate(Sibling, predicate("2 <= m"));
    Env.addPredicate(Sibling, predicate("m <= 1"));

    CHECK(isSatisfiable(Child, MediumEffort).isFalse());
    CHECK(isSatisfiable(Sibling, MediumEffort).isFalse());
    CHECK(isSatisfiable(Env.rootScope(), HighEffort).isTrue());
}

TEST_CASE("High proves under a scope's facts", "[musym][high-effort]")
{
    SymEnv Env;
    for (auto const* Fact : { "0 <= j", "j <= 11", "1 <= b", "b <= 10", "1 <= N", "N <= 12", "0 == mod(N, 4)" })
        Env.addPredicate(predicate(Fact));

    // mod(2*b, 4) is 0 or 2, and b == 2 makes it 0.
    CHECK(prove(predicate("b == mod(2*b, 4)"), Env.rootScope(), MediumEffort).isIndeterminate());
    CHECK(prove(predicate("b == mod(2*b, 4)"), Env.rootScope(), HighEffort).isFalse());
}

TEST_CASE("High signs what the core leaves without a definite sign", "[musym][high-effort]")
{
    auto const Odd = facts({ "1 <= N", "N <= 4", "mod(N, 2) == 1" });
    CHECK(signOf(integer("2*N + floordiv(33*N, 32) - 6*ceildiv(N + 5, 6) + 6"), Odd, MediumEffort) == Signs::Indeterminate);
    CHECK(signOf(integer("2*N + floordiv(33*N, 32) - 6*ceildiv(N + 5, 6) + 6"), Odd, HighEffort) == Signs::Positive);

    // The core proves the remainder nonnegative and ISL that it is never zero.
    auto const Small = facts({ "1 <= b", "b <= 11" });
    CHECK(signOf(integer("mod(5*b, 32)"), Small, MediumEffort) == Signs::NonNegative);
    CHECK(signOf(integer("mod(5*b, 32)"), Small, HighEffort) == Signs::Positive);
}

TEST_CASE("High meets the core's range with ISL's", "[musym][high-effort]")
{
    // 5*b mod 32 takes the values 5, 10, ..., 30, 3, 8, ..., 23 for b in [1, 11].
    auto const Small = facts({ "1 <= b", "b <= 11" });
    CHECK(range("mod(5*b, 32)", Small, MediumEffort) == bounds(0, 31));
    CHECK(range("mod(5*b, 32)", Small, HighEffort) == bounds(3, 30));
}

TEST_CASE("High canonicalizes a form that takes one value to that literal", "[musym][high-effort]")
{
    std::vector<std::tuple<char const*, QueryFacts, std::int64_t>> const Cases {
        { "2*N + floordiv(33*N, 32) - 6*ceildiv(N + 5, 6) + 6", facts({ "1 <= N", "N <= 4", "mod(N, 2) == 1" }), 3 },
        { "truncdiv(-x + 8*truncdiv(x, 8), 8)", facts({ "-100 <= x", "x <= 100" }), 0 },
    };
    for (auto const& [Text, Facts, Literal] : Cases)
    {
        INFO("expression = " << Text);
        CHECK_FALSE(canonicalize(integer(Text), Facts, MediumEffort).isIntegerLiteral());
        CHECK(structurallyEqual(canonicalize(integer(Text), Facts, HighEffort), SymInt { Literal }));
    }
}

TEST_CASE("High decides nothing under contradictory facts", "[musym][high-effort]")
{
    auto& Counters = Backend::current();

    // The core finds these facts contradictory, so ISL is not asked.
    auto const Contradictory = facts({ "1 <= x", "x <= 0" });
    clearReasoningCaches();
    Counters.resetQueryCount();
    CHECK(prove(predicate("x == 5"), Contradictory, HighEffort).isIndeterminate());
    CHECK(signOf(integer("x"), Contradictory, HighEffort) == Signs::Indeterminate);
    CHECK(range("x", Contradictory, HighEffort) == bounds(std::nullopt, std::nullopt));
    CHECK(Counters.queryCount() == 0);

    // Only ISL finds these contradictory: 5*b mod 32 is at least 3 for b in [1, 11].
    auto const IslContradictory = facts({ "1 <= b", "b <= 11", "mod(5*b, 32) <= 1" });
    clearReasoningCaches();
    Counters.resetOutcomeCounts();
    CHECK(prove(predicate("b == 3"), IslContradictory, HighEffort).isIndeterminate());
    CHECK(signOf(integer("b - 3"), IslContradictory, HighEffort) == Signs::Indeterminate);
    CHECK(Counters.outcomeCount(QueryOutcomes::ContradictoryDomain) > 0);
}

TEST_CASE("High keeps the core answer for questions ISL cannot translate", "[musym][high-effort]")
{
    auto const Box = facts({ "1 <= x", "x <= 8", "1 <= y", "y <= 8" });
    // Sampled values do not rule out tighter signs or bounds, so these queries reach ISL. The exact ranges of
    // x*y - 2*x - 2*y and floordiv(x, y) - x are [-10, 32] and [-7, 0], strictly inside the core's ranges.
    for (auto const* Text : { "x*y - 2*x - 2*y", "floordiv(x, y) - x", "mod(x*y, 4) - 1" })
    {
        INFO("expression = " << Text);
        clearReasoningCaches();
        auto& Counters = Backend::current();
        Counters.resetOutcomeCounts();
        CHECK(signOf(integer(Text), Box, HighEffort) == signOf(integer(Text), Box, MediumEffort));
        CHECK(range(Text, Box, HighEffort) == range(Text, Box, MediumEffort));
        CHECK(Counters.outcomeCount(QueryOutcomes::Unsupported) > 0);
        CHECK(Counters.outcomeCount(QueryOutcomes::Answered) == 0);
    }
}

TEST_CASE("High asks ISL only what the core leaves undecided", "[musym][high-effort]")
{
    auto const Small = facts({ "1 <= b", "b <= 11" });
    clearReasoningCaches();
    auto& Counters = Backend::current();
    Counters.resetQueryCount();

    CHECK(prove(predicate("b <= 11"), Small, HighEffort).isTrue());
    CHECK(signOf(integer("b"), Small, HighEffort) == Signs::Positive);
    CHECK(range("b - b", Small, HighEffort) == bounds(0, 0));
    CHECK(canonicalize(integer("floordiv(b, 16)"), Small, HighEffort).isIntegerLiteral());
    CHECK(Counters.queryCount() == 0);

    CHECK(prove(predicate("mod(5*b, 32) <= 1"), Small, HighEffort).isFalse());
    CHECK(Counters.queryCount() > 0);
}

TEST_CASE("High skips ISL when sampled values rule out a stronger answer", "[musym][high-effort]")
{
    auto const Small    = facts({ "1 <= b", "b <= 11" });
    auto&      Counters = Backend::current();
    clearReasoningCaches();
    Counters.resetQueryCount();
    // At b = 1 and b = 11, among others, mod(5*b, 32) is 5 and 23, b <= 5 is true and false, and b - 5 is -4 and 6.
    // These values rule out a constant or a definite truth value and show that the sign and range cannot be narrowed.
    CHECK_FALSE(canonicalize(integer("mod(5*b, 32)"), Small, HighEffort).isIntegerLiteral());
    CHECK(prove(predicate("b <= 5"), Small, HighEffort).isIndeterminate());
    CHECK(signOf(integer("b - 5"), Small, HighEffort) == Signs::Indeterminate);
    CHECK(range("b - 5", Small, HighEffort) == bounds(-4, 6));
    // b - 1 is 0 and 10 at b = 1 and b = 11, so ISL cannot narrow the core's NonNegative.
    CHECK(signOf(integer("b - 1"), Small, HighEffort) == Signs::NonNegative);
    CHECK(Counters.queryCount() == 0);
    // All points give 2 for max(mod(b, 3), mod(b + 1, 3), mod(b + 2, 3)); only ISL proves it is always 2.
    CHECK(structurallyEqual(canonicalize(integer("max(mod(b, 3), mod(b + 1, 3), mod(b + 2, 3))"), Small, HighEffort), std::int64_t { 2 }));
    CHECK(range("max(mod(b, 3), mod(b + 1, 3), mod(b + 2, 3))", Small, HighEffort) == bounds(2, 2));
    CHECK(Counters.queryCount() > 0);
}

TEST_CASE("High skips ISL when nearby points rule out a stronger answer", "[musym][high-effort]")
{
    auto const Box      = facts({ "0 <= a", "a <= 10", "0 <= b", "b <= 10", "0 <= c", "c <= 10" });
    auto&      Counters = Backend::current();
    clearReasoningCaches();
    Counters.resetQueryCount();
    // a + b - 2*c takes neither 20 nor -20 at the sampled points, but reaches both with one more symbol at a range bound.
    CHECK(range("a + b - 2*c", Box, HighEffort) == bounds(-20, 20));
    // a - b - 3 is not 0 at the sampled points, but is at a = b + 3.
    CHECK(prove(predicate("a == b + 3"), Box, HighEffort).isIndeterminate());
    CHECK(prove(predicate("a != b + 3"), Box, HighEffort).isIndeterminate());
    // mod(a - b, 10) is 0 at the sampled points, but 1 at a = 1, b = 0.
    CHECK_FALSE(canonicalize(integer("mod(a - b, 10)"), Box, HighEffort).isIntegerLiteral());
    CHECK(Counters.queryCount() == 0);
}

TEST_CASE("Ray evaluation computes remainders with divisors above INT64_MAX / 2 without overflow", "[musym][high-effort]")
{
    // At x = -9e18, floordiv(x, 5e18) is -2, and 5e18 * -2 leaves int64; a sanitizer build stops on that product.
    auto const Facts = facts({ "x <= -9000000000000000000" });
    CHECK(range("y + mod(x, 5000000000000000000)", Facts, HighEffort) == bounds(std::nullopt, std::nullopt));
}

TEST_CASE("High skips ISL when a ray shows that a value has no upper bound", "[musym][high-effort]")
{
    auto& Counters = Backend::current();
    clearReasoningCaches();
    Counters.resetQueryCount();
    // s1 grows by 32 per step, and s9 by 32*s0 with it; s0 grows by 32, and s9 by 32*s1 with it. So neither value has an
    // upper bound for ISL to find.
    auto const Multiple = facts({ "2 <= s1", "mod(s1, 32) == 0", "1 <= s0", "s9 == s0*s1" });
    CHECK(range("s1 - mod(s1, 32)", Multiple, HighEffort) == bounds(32, std::nullopt));
    CHECK(range("s0", Multiple, HighEffort) == bounds(1, std::nullopt));
    CHECK(Counters.queryCount() == 0);
}

TEST_CASE("High queries ISL for bounds that sampled points and rays cannot establish", "[musym][high-effort]")
{
    auto& Counters = Backend::current();
    clearReasoningCaches();
    Counters.resetQueryCount();
    // Only a = 0 satisfies the facts, but no ray leaves a = 0.
    auto const Zero = facts({ "0 <= a", "truncdiv(a, 6) == abs(a)" });
    CHECK(range("a", Zero, HighEffort) == bounds(0, 0));
    CHECK(Counters.queryCount() > 0);
}

TEST_CASE("High effort avoids exponential traversal of shared subexpressions", "[musym][high-effort]")
{
    // Each level uses the previous expression twice, so traversal without caching takes 2^30 steps. The core finds
    // no lower bound, so sampling, ray analysis and ISL translation all traverse the expression.
    SymInt Shared = integer("x");
    for (int i = 0; i < 30; ++i)
        Shared = min(Shared, 3 * Shared);
    auto const Facts = facts({ "-8 <= x", "x <= 8" });
    clearReasoningCaches();
    auto const High   = rangeOf(Shared, Facts, HighEffort);
    auto const Medium = rangeOf(Shared, Facts, MediumEffort);
    // High may narrow Medium's range, never widen it.
    CHECK((!Medium.Lower || (High.Lower && *High.Lower >= *Medium.Lower)));
    CHECK((!Medium.Upper || (High.Upper && *High.Upper <= *Medium.Upper)));
}

TEST_CASE("Sampling rejects points where a fact is undefined", "[musym][high-effort]")
{
    // exactdiv(x, 4) requires x to be divisible by 4. Within [1, 8], only x = 4 or x = 8 can satisfy the facts, so sampling rejects x = 1.
    auto const Divisible = facts({ "1 <= x", "x <= 8", "0 <= k", "k <= 1", "floordiv(exactdiv(x, 4) + k, 2) <= 1" });
    clearReasoningCaches();
    CHECK(prove(predicate("4 <= x"), Divisible, HighEffort).isTrue());
    CHECK(prove(predicate("mod(x, 4) == 0"), Divisible, HighEffort).isTrue());
    CHECK(structurallyEqual(canonicalize(integer("mod(x, 4)"), Divisible, HighEffort), std::int64_t { 0 }));
    CHECK(signOf(integer("x - 4"), Divisible, HighEffort) == Signs::NonNegative);
}

TEST_CASE("Entry points without a policy take the scoped effort", "[musym][high-effort]")
{
    // mod(5*b, 32) is never 0 or 1 for b in [1, 11]; only ISL shows it, so a High question queries ISL.
    auto const Small      = facts({ "1 <= b", "b <= 11" });
    auto const Value      = integer("mod(5*b, 32)");
    auto const NeverSmall = predicate("mod(5*b, 32) <= 1");
    // One of b and b + 1 is odd, so this expression is always 1; only ISL proves it. Equal sampled values do not prove
    // constancy, so canonicalize and simplify must still query ISL.
    auto const Parity = integer("max(mod(b, 2), mod(b + 1, 2))");

    std::vector<std::pair<std::string, std::function<void()>>> const Calls {
        { "canonicalize(SymInt, QueryFacts)", [&] { (void)canonicalize(Parity, Small); } },
        { "SymInt::simplify", [&] { (void)Parity.simplify(Small); } },
        { "prove(SymPredicate, QueryFacts)", [&] { (void)prove(NeverSmall, Small); } },
        { "SymPredicate::prove", [&] { (void)NeverSmall.prove(Small); } },
        { "signOf(SymInt, QueryFacts)", [&] { (void)signOf(Value, Small); } },
        { "rangeOf(SymInt, QueryFacts)", [&] { CHECK(rangeOf(Value, Small).Lower.has_value()); } },
    };
    auto& Counters = Backend::current();
    for (auto const& [Name, Call] : Calls)
    {
        INFO("entry point = " << Name);
        {
            ScopedReasoningContext const Scope { ReasoningContext { .Policy = HighEffort } };
            clearReasoningCaches();
            Counters.resetQueryCount();
            Call();
            CHECK(Counters.queryCount() > 0);
        }
        {
            ScopedReasoningContext const Scope { ReasoningContext { .Policy = MediumEffort } };
            clearReasoningCaches();
            Counters.resetQueryCount();
            Call();
            CHECK(Counters.queryCount() == 0);
        }
        {
            // An explicit policy overrides the scope.
            ScopedReasoningContext const Scope { ReasoningContext { .Policy = HighEffort } };
            clearReasoningCaches();
            Counters.resetQueryCount();
            (void)canonicalize(Value, Small, MediumEffort);
            CHECK(Counters.queryCount() == 0);
        }
    }
}

TEST_CASE("Questions settled before ISL construct no ISL oracle", "[musym][high-effort]")
{
    clearReasoningCaches();
    Backend::current().resetOracleConstructionCount();

    std::ignore = canonicalize(integer("max(x, 2*x)"), noFacts(), HighEffort);
    std::ignore = prove(predicate("mod(513*x, 512) == mod(x, 512)"), noFacts(), HighEffort);

    CHECK(Backend::current().oracleConstructionCount() == 0);
}

TEST_CASE("High handles query symbols absent from the predicates", "[musym][high-effort]")
{
    clearReasoningCaches();
    auto const Facts = facts({ "a >= 0" });

    CHECK(prove(predicate("max(min(x, y), min(x, z)) == min(x, max(y, z))"), Facts, HighEffort).isTrue());
    CHECK(prove(predicate("-a < mod(64*x + 3, 256)"), Facts, HighEffort).isTrue());
    CHECK(structurallyEqual(canonicalize(integer("max(mod(x, 2), mod(x + 1, 2))"), Facts, HighEffort), SymInt { 1 }));
    CHECK(signOf(integer("mod(64*x + 3, 256)"), Facts, HighEffort) == Signs::Positive);
    CHECK(range("x*64 + 3 - 256*truncdiv(x*64 + 3, 256)", Facts, HighEffort) == bounds(-253, 195));
    CHECK(range("x*64 + 3 - 256*truncdiv(x*64 + 3, 256)", noFacts(), HighEffort) == bounds(-253, 195));
}

TEST_CASE("Equal snapshots reuse ISL oracles for the same symbol set", "[musym][high-effort]")
{
    auto const First  = facts({ "a >= 0" });
    auto const Second = facts({ "0 <= a", "0 <= a" });
    auto&      Counts = Backend::current();
    clearReasoningCaches();
    Counts.resetOracleConstructionCount();

    CHECK(range("x*64 + 3 - 256*truncdiv(x*64 + 3, 256)", First, HighEffort) == bounds(-253, 195));
    CHECK(Counts.oracleConstructionCount() == 1);
    CHECK(range("y*64 + 3 - 256*truncdiv(y*64 + 3, 256)", Second, HighEffort) == bounds(-253, 195));
    CHECK(Counts.oracleConstructionCount() == 2);
    CHECK(range("x*64 + 5 - 256*truncdiv(x*64 + 5, 256)", Second, HighEffort) == bounds(-251, 197));
    CHECK(Counts.oracleConstructionCount() == 2);
}

TEST_CASE("A fact set keeps its eight most recently used extended domains", "[musym][high-effort]")
{
    auto const Facts  = facts({ "a >= 0" });
    auto&      Counts = Backend::current();
    clearReasoningCaches();
    Counts.resetOracleConstructionCount();

    // Only ISL bounds this remainder, and each symbol set builds its own domain and oracle.
    auto const remainder = [](std::string const& Symbol, std::string const& Offset)
    { return Symbol + "*64 + " + Offset + " - 256*truncdiv(" + Symbol + "*64 + " + Offset + ", 256)"; };
    for (int Index = 0; Index < 9; ++Index)
        CHECK(range(remainder("x" + std::to_string(Index), "3"), Facts, HighEffort) == bounds(-253, 195));
    CHECK(Counts.oracleConstructionCount() == 9);

    // The ninth symbol set evicts the first domain, which is the least recently used.
    // Changing the offset avoids a cached answer.
    CHECK(range(remainder("x8", "5"), Facts, HighEffort) == bounds(-251, 197));
    CHECK(Counts.oracleConstructionCount() == 9);
    CHECK(range(remainder("x0", "5"), Facts, HighEffort) == bounds(-251, 197));
    CHECK(Counts.oracleConstructionCount() == 10);
}

TEST_CASE("A product of symbols that no predicate names builds no ISL oracle", "[musym][high-effort]")
{
    auto const Facts  = facts({ "a >= 0" });
    auto&      Counts = Backend::current();
    clearReasoningCaches();
    Counts.resetOracleConstructionCount();

    // The core's range is inexact, so the sampled points cannot establish exactness.
    // ISL cannot translate the product, so the domain is not extended.
    auto const Range = range("x*y*64 + 3 - 256*truncdiv(x*y*64 + 3, 256)", Facts, HighEffort);
    CHECK(Range != bounds(-253, 195));
    CHECK(Counts.oracleConstructionCount() == 0);

    // Without the product, ISL makes the range exact over the domain extended with x.
    CHECK(range("x*64 + 3 - 256*truncdiv(x*64 + 3, 256)", Facts, HighEffort) == bounds(-253, 195));
    CHECK(Counts.oracleConstructionCount() == 1);
}

TEST_CASE("Questions over one fact set share one ISL oracle until the caches are cleared", "[musym][high-effort]")
{
    auto const Small    = facts({ "1 <= b", "b <= 11" });
    auto&      Counters = Backend::current();
    clearReasoningCaches();
    Counters.resetOracleConstructionCount();

    CHECK(prove(predicate("mod(5*b, 32) <= 1"), Small, HighEffort).isFalse());
    CHECK(signOf(integer("mod(5*b, 32)"), Small, HighEffort) == Signs::Positive);
    CHECK(Counters.oracleConstructionCount() == 1);

    clearReasoningCaches();
    Counters.resetOracleConstructionCount();
    CHECK(prove(predicate("mod(5*b, 32) <= 1"), Small, HighEffort).isFalse());
    CHECK(Counters.oracleConstructionCount() == 1);
}

TEST_CASE("High answers do not depend on the number of threads", "[musym][high-effort]")
{
    auto const            Small = facts({ "1 <= b", "b <= 11" });
    auto const            Odd   = facts({ "1 <= N", "N <= 4", "mod(N, 2) == 1" });
    auto const            Wide  = facts({ "-100 <= x", "x <= 100", "0 <= y", "y <= 64", "x + y <= 70" });
    std::vector<Question> Asked;
    for (auto const* Text : { "mod(5*b, 32) <= 1", "b == mod(2*b, 4)", "mod(3*b, 7) != 0", "floordiv(9*b, 8) == 8" })
        Asked.push_back(question(Questions::Prove, Text, Small));
    for (auto const* Text : { "x + y <= 70", "truncdiv(x, 8) <= 8", "mod(x + 2*y, 3) <= 1" })
        Asked.push_back(question(Questions::Prove, Text, Wide));
    for (auto const Kind : { Questions::Sign, Questions::Range, Questions::Canonical })
    {
        for (auto const* Text : { "mod(5*b, 32)", "mod(7*b, 16) - 1" })
            Asked.push_back(question(Kind, Text, Small));
        Asked.push_back(question(Kind, "2*N + floordiv(33*N, 32) - 6*ceildiv(N + 5, 6) + 6", Odd));
        for (auto const* Text : { "truncdiv(-x + 8*truncdiv(x, 8), 8)", "min(y, 70 - x)", "max(0, mod(x, 8) - 8) + y" })
            Asked.push_back(question(Kind, Text, Wide));
    }

    clearReasoningCaches();
    std::vector<Answer> Reference;
    for (auto const& Q : Asked)
        Reference.push_back(answer(Q));

    // Each thread asks every question, starting at a different one, so the threads race for each table entry and
    // each fact set's oracle.
    constexpr std::size_t            Threads = 8;
    std::vector<std::vector<Answer>> Answers(Threads, std::vector<Answer>(Asked.size()));
    clearReasoningCaches();
    {
        std::vector<std::jthread> Workers;
        for (std::size_t T = 0; T < Threads; ++T)
            Workers.emplace_back(
                [&, T]
                {
                    for (std::size_t K = 0; K < Asked.size(); ++K)
                    {
                        auto const I  = (T * Asked.size() / Threads + K) % Asked.size();
                        Answers[T][I] = answer(Asked[I]);
                    }
                }
            );
    }
    for (std::size_t T = 0; T < Threads; ++T)
        for (std::size_t I = 0; I < Asked.size(); ++I)
        {
            INFO("thread " << T << ", question " << I << ": " << Asked[I].Text);
            CHECK(isSame(Answers[T][I], Reference[I]));
        }
}

TEST_CASE("MU is not a theorem of the MIU system", "[musym][high-effort]")
{
    // The MU puzzle from Douglas Hofstadter's "Gödel, Escher, Bach" asks whether the MIU system derives MU from MI.
    // https://en.wikipedia.org/wiki/MU_puzzle
    // The proof tracks n, the number of I's. MI starts at n = 1, Mx -> Mxx doubles n, III -> U removes three, and
    // the other rules keep n. So n is never a multiple of 3, and MU, with n = 0, is unreachable.
    auto const Invariant = predicate("mod(n, 3) != 0");
    CHECK(prove(predicate("mod(1, 3) != 0"), noFacts(), HighEffort).isTrue());
    CHECK(prove(predicate("mod(2*n, 3) != 0"), makeQueryFacts({ Invariant }), HighEffort).isTrue());
    CHECK(prove(predicate("mod(n - 3, 3) != 0"), makeQueryFacts({ Invariant, predicate("3 <= n") }), HighEffort).isTrue());
    CHECK(prove(predicate("mod(0, 3) != 0"), noFacts(), HighEffort).isFalse());
}

}    // namespace musym::test
