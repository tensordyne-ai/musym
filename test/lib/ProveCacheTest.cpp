// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <catch2/catch_all.hpp>

#include "musym/Canonicalize.hpp"
#include "musym/Prove.hpp"
#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"

#include "CoreAccess.hpp"
#include "Inputs.hpp"
#include "Reasoning.hpp"

namespace musym::test
{
namespace
{

constexpr ReasoningPolicy LowPolicy { .Effort = Efforts::Low };
constexpr ReasoningPolicy MediumPolicy { .Effort = Efforts::Medium };

/// \brief The canonical form of \p Value under \p Facts, through the canonical-form table.
core::Expr canonicalOf(SymInt const& Value, QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    return detail::canonical(detail::Access::expr(Value), Facts, Policy);
}

}    // namespace

TEST_CASE("clearReasoningCaches empties the canonical-form table", "[musym][prove-cache]")
{
    clearReasoningCaches();
    REQUIRE(detail::answerTableSizes().Canonical == 0);

    canonicalOf(SymInt::symbol("x") + SymInt { 1 }, bounded("x", 0, 4), MediumPolicy);
    CHECK(detail::answerTableSizes().Canonical == 1);

    clearReasoningCaches();
    CHECK(detail::answerTableSizes().Canonical == 0);
}

TEST_CASE("Context-free predicates bypass reasoning caches", "[musym][prove-cache]")
{
    clearReasoningCaches();

    auto const   X = SymInt::symbol("x");
    SymEnv const Env;

    CHECK((X == X).prove(noFacts()).isTrue());
    CHECK((X <= X).prove(Env.rootScope()).isTrue());
    CHECK((X >= X).prove(Env.rootScope()).isTrue());
    CHECK((X != X).prove(noFacts()).isFalse());
    CHECK((X < X).prove(Env.rootScope()).isFalse());
    CHECK((X > X).prove(Env.rootScope()).isFalse());
    CHECK(detail::answerTableSizes().Canonical == 0);
    CHECK(detail::answerTableSizes().Proofs == 0);
}

TEST_CASE("A repeated proof returns the same answer", "[musym][prove-cache]")
{
    clearReasoningCaches();

    auto const Predicate = predicate("x >= 0");
    auto const Facts     = bounded("x", 2, 7);

    auto const First = prove(Predicate, Facts);
    REQUIRE(First.isTrue());
    REQUIRE(detail::answerTableSizes().Proofs == 1);
    CHECK(prove(Predicate, Facts) == First);
    CHECK(detail::prove(detail::Access::relation(Predicate), Facts, currentReasoningPolicy()) == First);
    CHECK(detail::answerTableSizes().Proofs == 1);
}

TEST_CASE("Proof answers key on the facts, not just the predicate", "[musym][prove-cache]")
{
    clearReasoningCaches();

    auto const Predicate = predicate("x >= 0");

    CHECK(prove(Predicate, bounded("x", 2, 7)).isTrue());
    CHECK(prove(Predicate, bounded("x", -7, -2)).isFalse());
    CHECK(prove(Predicate, bounded("x", 2, 7)).isTrue());
    CHECK(detail::answerTableSizes().Proofs == 2);
}

TEST_CASE("Proof answers key on the effort", "[musym][prove-cache]")
{
    clearReasoningCaches();

    // Only the Medium effort splits the min into its members.
    auto const Predicate = predicate("min(x, 8 - x) <= 4");
    auto const Facts     = makeQueryFacts({ predicate("x >= 0") });

    CHECK(prove(Predicate, Facts, LowPolicy).isIndeterminate());
    CHECK(prove(Predicate, Facts, MediumPolicy).isTrue());
    CHECK(prove(Predicate, Facts, LowPolicy).isIndeterminate());
}

TEST_CASE("Equivalent independently built facts share one table entry", "[musym][prove-cache]")
{
    clearReasoningCaches();

    auto const X         = SymInt::symbol("x");
    auto const Lower     = X >= SymInt { 2 };
    auto const Upper     = X <= SymInt { 7 };
    auto const Predicate = predicate("x >= 0");
    auto const Facts     = makeQueryFacts({ Lower, Upper });

    // makeQueryFacts canonicalizes and interns, so a reordered and duplicated fact list is the same key.
    auto const Reordered = makeQueryFacts({ Upper, Lower, Lower });
    CHECK(detail::Access::identity(Reordered) == detail::Access::identity(Facts));

    REQUIRE(prove(Predicate, Facts).isTrue());
    CHECK(prove(Predicate, Reordered).isTrue());
    CHECK(detail::answerTableSizes().Proofs == 1);

    canonicalOf(X + SymInt { 1 }, Facts, MediumPolicy);
    REQUIRE(detail::answerTableSizes().Canonical == 1);
    canonicalOf(X + SymInt { 1 }, Reordered, MediumPolicy);
    CHECK(detail::answerTableSizes().Canonical == 1);
}

TEST_CASE("Canonical-form entries key on the expression, the facts and the effort", "[musym][prove-cache]")
{
    clearReasoningCaches();

    auto const X     = SymInt::symbol("x");
    auto const Facts = bounded("x", 0, 4);

    canonicalOf(X + SymInt { 1 }, Facts, MediumPolicy);
    REQUIRE(detail::answerTableSizes().Canonical == 1);
    canonicalOf(X + SymInt { 1 }, Facts, MediumPolicy);
    CHECK(detail::answerTableSizes().Canonical == 1);

    canonicalOf(X + SymInt { 2 }, Facts, MediumPolicy);
    CHECK(detail::answerTableSizes().Canonical == 2);
    canonicalOf(X + SymInt { 1 }, bounded("x", 0, 8), MediumPolicy);
    CHECK(detail::answerTableSizes().Canonical == 3);
    canonicalOf(X + SymInt { 1 }, Facts, LowPolicy);
    CHECK(detail::answerTableSizes().Canonical == 4);
}

TEST_CASE("A repeated indeterminate proof stays indeterminate", "[musym][prove-cache]")
{
    clearReasoningCaches();

    auto const Predicate = predicate("x >= y");

    REQUIRE(prove(Predicate, noFacts()).isIndeterminate());
    CHECK(prove(Predicate, noFacts()).isIndeterminate());
    CHECK(detail::answerTableSizes().Proofs == 1);
}

TEST_CASE("Contradictory facts decide nothing", "[musym][prove-cache]")
{
    clearReasoningCaches();

    auto const Facts = bounded("x", 5, 2);
    auto const X     = detail::Access::expr(SymInt::symbol("x"));
    auto const Floor = detail::Access::expr(divFloor(SymInt::symbol("x"), SymInt { 8 }));

    CHECK(detail::prove(detail::Access::relation(predicate("x >= 0")), Facts, MediumPolicy).isIndeterminate());
    CHECK(detail::signOf(X, Facts, MediumPolicy) == Signs::Indeterminate);
    CHECK(detail::rangeOf(X, Facts, MediumPolicy) == core::Interval {});
    CHECK(detail::canonical(Floor, Facts, MediumPolicy) == Floor);
}

}    // namespace musym::test
