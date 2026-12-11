// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <string>

#include <catch2/catch_all.hpp>

#include "musym/Canonicalize.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/SymEnv.hpp"
#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"

#include "Inputs.hpp"
#include "Reasoning.hpp"

namespace musym::test
{

namespace
{

SymInt sumXY()
{
    return SymInt::symbol("x") + SymInt::symbol("y");
}

}    // namespace

TEST_CASE("The canonicalization cache reports and clears its size", "[musym][canon-cache]")
{
    clearReasoningCaches();
    REQUIRE(detail::answerTableSizes().Canonical == 0);

    canonicalize(sumXY(), noFacts());
    CHECK(detail::answerTableSizes().Canonical == 1);

    clearReasoningCaches();
    CHECK(detail::answerTableSizes().Canonical == 0);
}

TEST_CASE("The canonicalization cache hits on equal facts from distinct environments", "[musym][canon-cache]")
{
    clearReasoningCaches();

    SymEnv First;
    SymEnv Second;
    First.addPredicate(SymInt::symbol("x") >= SymInt { 0 });
    Second.addPredicate(SymInt::symbol("x") >= SymInt { 0 });

    auto const Result = canonicalize(sumXY(), First.rootScope());
    REQUIRE(detail::answerTableSizes().Canonical == 1);

    // The second environment states the same facts, so its query hits the first one's entry.
    CHECK(structurallyEqual(canonicalize(sumXY(), Second.rootScope()), Result));
    CHECK(detail::answerTableSizes().Canonical == 1);
}

TEST_CASE("The canonicalization cache ignores predicate order and duplicates", "[musym][canon-cache]")
{
    clearReasoningCaches();

    auto const A = SymInt::symbol("x") >= SymInt { 0 };
    auto const B = SymInt::symbol("y") >= SymInt { 0 };

    canonicalize(sumXY(), makeQueryFacts({ A, B }));
    REQUIRE(detail::answerTableSizes().Canonical == 1);

    canonicalize(sumXY(), makeQueryFacts({ B, A, A }));
    CHECK(detail::answerTableSizes().Canonical == 1);
}

TEST_CASE("A repeated query under a scope without facts or under noFacts hits its entry", "[musym][canon-cache]")
{
    SymEnv     Env;
    auto const Scope = Env.createScope(Env.rootScope());
    auto const Expr  = integer("a - (b + c)");

    clearReasoningCaches();
    REQUIRE(detail::answerTableSizes().Canonical == 0);

    auto const ByScope    = canonicalize(Expr, Scope);
    auto const AfterScope = detail::answerTableSizes().Canonical;
    REQUIRE(AfterScope > 0);
    CHECK(structurallyEqual(canonicalize(Expr, Scope), ByScope));
    CHECK(detail::answerTableSizes().Canonical == AfterScope);

    CHECK(structurallyEqual(canonicalize(Expr, noFacts()), ByScope));
    auto const AfterNoFacts = detail::answerTableSizes().Canonical;
    CHECK(structurallyEqual(canonicalize(Expr, noFacts()), ByScope));
    CHECK(detail::answerTableSizes().Canonical == AfterNoFacts);
}

TEST_CASE("A fact registered twice in a scope hits the entries of the fact registered once", "[musym][canon-cache]")
{
    SymEnv     Env;
    auto const Scope = Env.createScope(Env.rootScope());
    auto const Expr  = integer("abs(x)");

    clearReasoningCaches();
    Env.addPredicate(Env.createProvenance(Scope), predicate("x >= 0"));
    auto const Once = canonicalize(Expr, Scope);
    CHECK(Once.toString() == "x");
    auto const OnceEntries = detail::answerTableSizes().Canonical;
    clearReasoningCaches();

    // The duplicate states the same fact, so it must not fork the cache into a second fact snapshot.
    Env.addPredicate(Env.createProvenance(Scope), predicate("x >= 0"));
    CHECK(structurallyEqual(canonicalize(Expr, Scope), Once));
    CHECK(detail::answerTableSizes().Canonical == OnceEntries);
}

TEST_CASE("The canonicalization cache separates different facts", "[musym][canon-cache]")
{
    clearReasoningCaches();

    auto const A = SymInt::symbol("x") >= SymInt { 0 };
    auto const B = SymInt::symbol("y") >= SymInt { 0 };

    canonicalize(sumXY(), makeQueryFacts({ A }));
    REQUIRE(detail::answerTableSizes().Canonical == 1);

    canonicalize(sumXY(), makeQueryFacts({ B }));
    CHECK(detail::answerTableSizes().Canonical == 2);
}

TEST_CASE("Relevant predicates produce distinct canonicalization cache entries", "[musym][canon-cache]")
{
    clearReasoningCaches();

    auto const Expr    = SymInt::symbol("a") + SymInt::symbol("b");
    auto const NoFacts = makeQueryFacts({});
    auto const Facts   = makeQueryFacts({ predicate("a >= 0") });

    auto const WithoutFacts     = canonicalize(Expr, NoFacts);
    auto const SizeWithoutFacts = detail::answerTableSizes().Canonical;
    REQUIRE(SizeWithoutFacts > 0);

    auto const WithFacts     = canonicalize(Expr, Facts);
    auto const SizeWithFacts = detail::answerTableSizes().Canonical;
    REQUIRE(SizeWithFacts > SizeWithoutFacts);
    REQUIRE(structurallyEqual(WithoutFacts, WithFacts));

    REQUIRE(structurallyEqual(canonicalize(Expr, Facts), WithFacts));
    REQUIRE(detail::answerTableSizes().Canonical == SizeWithFacts);
}

TEST_CASE("Bare-symbol equality folds uniformly across scaled occurrences", "[musym][canon-cache]")
{
    clearReasoningCaches();

    auto const Expr = SymInt::parse("1614464 + 512*(1 + c) - (1614464 + 512*c)");
    REQUIRE(Expr.has_value());
    auto const Result = canonicalize(*Expr, makeQueryFacts({ predicate("0 == c") }));

    CHECK(Result.toString() == "512");
    CHECK(Result.freeSymbols().empty());
}

TEST_CASE("The complete fact snapshot is part of canonicalization cache identity", "[musym][canon-cache]")
{
    clearReasoningCaches();

    auto const Expr = SymInt::symbol("a") + SymInt::symbol("b");
    canonicalize(Expr, makeQueryFacts({}));
    auto const SizeBeforeIrrelevantPredicate = detail::answerTableSizes().Canonical;
    REQUIRE(SizeBeforeIrrelevantPredicate > 0);

    canonicalize(Expr, makeQueryFacts({ predicate("c >= 0") }));
    auto const SizeAfterIrrelevantPredicate = detail::answerTableSizes().Canonical;
    REQUIRE(SizeAfterIrrelevantPredicate > SizeBeforeIrrelevantPredicate);

    canonicalize(Expr, makeQueryFacts({ predicate("1 == 0") }));
    REQUIRE(detail::answerTableSizes().Canonical > SizeAfterIrrelevantPredicate);
}

}    // namespace musym::test
