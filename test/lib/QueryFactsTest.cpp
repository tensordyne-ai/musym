// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/QueryFacts.hpp"

#include <cstddef>
#include <string>

#include <catch2/catch_all.hpp>

#include "musym/SymEnv.hpp"
#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"

#include "CoreAccess.hpp"

namespace musym::test
{

namespace
{

SymPredicate geZero(std::string const& Name)
{
    return SymInt::symbol(Name) >= SymInt { 0 };
}

/// \brief Whether \p LHS and \p RHS list structurally equal predicates in the same order.
bool samePredicates(QueryFacts const& LHS, QueryFacts const& RHS)
{
    if (LHS.predicates().size() != RHS.predicates().size())
        return false;
    for (std::size_t i = 0; i < LHS.predicates().size(); ++i)
        if (!structurallyEqual(LHS.predicates()[i], RHS.predicates()[i]))
            return false;
    return true;
}

}    // namespace

TEST_CASE("noFacts returns the shared empty snapshot", "[musym][queryfacts]")
{
    CHECK(noFacts().predicates().empty());
    CHECK(&noFacts() == &noFacts());
    CHECK(makeQueryFacts({}) == noFacts());
    CHECK(detail::Access::identity(makeQueryFacts({})) == detail::Access::identity(noFacts()));
}

TEST_CASE("QueryFacts identity is stable under predicate reordering", "[musym][queryfacts]")
{
    auto const A = geZero("a");
    auto const B = geZero("b");
    auto const C = SymInt::symbol("a") == SymInt::symbol("c");

    auto const Forward = makeQueryFacts({ A, B, C });
    auto const Reverse = makeQueryFacts({ C, B, A });

    CHECK(samePredicates(Forward, Reverse));
    CHECK(Forward == Reverse);
    CHECK(detail::Access::identity(Forward) == detail::Access::identity(Reverse));
    CHECK(Forward.hash() == Reverse.hash());
}

TEST_CASE("QueryFacts identity is stable under duplicate predicates", "[musym][queryfacts]")
{
    auto const A = geZero("a");
    auto const B = geZero("b");

    auto const Deduplicated = makeQueryFacts({ A, B });
    auto const Duplicated   = makeQueryFacts({ B, A, A, B, A });

    CHECK(Duplicated.predicates().size() == 2);
    CHECK(Deduplicated == Duplicated);
    CHECK(detail::Access::identity(Deduplicated) == detail::Access::identity(Duplicated));
    CHECK(Deduplicated.hash() == Duplicated.hash());
}

TEST_CASE("Spellings of one normalized relation deduplicate", "[musym][queryfacts]")
{
    auto const X = SymInt::symbol("x");
    auto const Y = SymInt::symbol("y");

    // Each list states one relation: `x <= 0`, `x - y <= 2`, `x == y`.
    auto const Strict  = makeQueryFacts({ X < 1, X <= 0, 0 >= X, 2 * X <= 0 });
    auto const Scaled  = makeQueryFacts({ X - Y <= 2, 3 * X <= 3 * Y + 6, X < Y + 3 });
    auto const Swapped = makeQueryFacts({ X == Y, Y == X, 2 * X == 2 * Y });

    CHECK(Strict.predicates().size() == 1);
    CHECK(Scaled.predicates().size() == 1);
    CHECK(Swapped.predicates().size() == 1);
    CHECK(Strict == makeQueryFacts({ X <= 0 }));
}

TEST_CASE("The constant true drops out of QueryFacts", "[musym][queryfacts]")
{
    auto const X = SymInt::symbol("x");

    CHECK(makeQueryFacts({ SymPredicate::alwaysTrue(), X <= X + 1 }) == noFacts());
    CHECK(makeQueryFacts({ X >= 0, X <= X }) == makeQueryFacts({ X >= 0 }));
    CHECK(makeQueryFacts({ X >= 0 }).with({ SymPredicate::alwaysTrue() }) == makeQueryFacts({ X >= 0 }));
    CHECK(makeQueryFacts({ SymPredicate::alwaysFalse() }).predicates().size() == 1);
}

TEST_CASE("Different predicate sets produce distinct QueryFacts", "[musym][queryfacts]")
{
    auto const WithA = makeQueryFacts({ geZero("a") });
    auto const WithB = makeQueryFacts({ geZero("b") });

    CHECK_FALSE(WithA == WithB);
    CHECK(detail::Access::identity(WithA) != detail::Access::identity(WithB));
    CHECK_FALSE(makeQueryFacts({ geZero("a"), geZero("b") }) == WithA);
}

TEST_CASE("Requested symbols that select no additional predicates leave the snapshot unchanged", "[musym][queryfacts]")
{
    auto const A = geZero("a");
    SymEnv     Env;
    Env.addPredicate(A);

    auto const First  = Env.snapshot(Env.rootScope(), SymbolSet { "a", "b" });
    auto const Second = Env.snapshot(Env.rootScope(), SymbolSet { "a", "c" });

    CHECK(First == Second);
    CHECK(First == makeQueryFacts({ A }));
    CHECK(First.hash() == Second.hash());
    CHECK(detail::Access::identity(First) == detail::Access::identity(Second));
}

TEST_CASE("QueryFacts::with adds predicates", "[musym][queryfacts]")
{
    auto const A = geZero("a");
    auto const C = geZero("c");

    auto const Facts = makeQueryFacts({ A });

    CHECK(Facts.with({ C }) == makeQueryFacts({ A, C }));
    CHECK(Facts.with({ A }) == Facts);
    CHECK(detail::Access::identity(Facts.with({})) == detail::Access::identity(Facts));
}

TEST_CASE("QueryFacts copies share immutable storage", "[musym][queryfacts]")
{
    auto const Facts = makeQueryFacts({ geZero("a") });
    auto const Copy  = Facts;

    CHECK(&Copy.predicates() == &Facts.predicates());
    CHECK(detail::Access::identity(Copy) == detail::Access::identity(Facts));
    CHECK(Copy == Facts);
    CHECK(Copy.hash() == Facts.hash());
}

TEST_CASE("Equal predicate sets built independently share one storage", "[musym][queryfacts]")
{
    auto const X = SymInt::symbol("x");
    auto const N = SymInt::symbol("n");

    auto const First  = makeQueryFacts({ X < N, geZero("x") });
    auto const Second = makeQueryFacts({ SymPredicate::parse("0 <= x").value(), SymPredicate::parse("x + 1 <= n").value() });

    CHECK(First == Second);
    CHECK(detail::Access::identity(First) == detail::Access::identity(Second));
    CHECK(&First.predicates() == &Second.predicates());
}

TEST_CASE("Snapshots from distinct environments share identity when facts match", "[musym][queryfacts]")
{
    auto const A = geZero("a");
    auto const B = geZero("b");

    SymEnv First;
    First.addPredicate(A);
    First.addPredicate(B);

    SymEnv Second;
    Second.addPredicate(B);
    Second.addPredicate(A);

    auto const Symbols    = SymbolSet { "a", "b" };
    auto const FromFirst  = First.snapshot(First.rootScope(), Symbols);
    auto const FromSecond = Second.snapshot(Second.rootScope(), Symbols);

    CHECK(FromFirst == FromSecond);
    CHECK(detail::Access::identity(FromFirst) == detail::Access::identity(FromSecond));
    CHECK(FromFirst.hash() == FromSecond.hash());
}

TEST_CASE("Snapshot excludes direct-overlap-irrelevant predicates", "[musym][queryfacts]")
{
    SymEnv Env;
    Env.addPredicate(geZero("a"));
    Env.addPredicate(geZero("c"));

    auto const Facts = Env.snapshot(Env.rootScope(), SymbolSet { "a" });

    CHECK(Facts == makeQueryFacts({ geZero("a") }));
}

TEST_CASE("SymEnv snapshots include facts about transitively connected symbols only", "[musym][queryfacts]")
{
    auto const A = SymInt::symbol("a");
    auto const B = SymInt::symbol("b");
    auto const C = SymInt::symbol("c");

    SymEnv Env;
    Env.addPredicate(A == B);
    Env.addPredicate(B == SymInt { 0 });
    Env.addPredicate(C == SymInt { 0 });

    // `a == b` adds the facts about `b`; no fact connects `c`.
    auto const Facts = Env.snapshot(Env.rootScope(), SymbolSet { "a" });
    CHECK(Facts == makeQueryFacts({ A == B, B == SymInt { 0 } }));
}

TEST_CASE("QueryFacts prints its predicates sorted by text", "[musym][queryfacts]")
{
    auto const X = SymInt::symbol("x");
    auto const N = SymInt::symbol("n");

    CHECK(noFacts().toString() == "{  }");
    CHECK(makeQueryFacts({ geZero("b"), geZero("a") }).toString() == "{ 0 <= a, 0 <= b }");
    CHECK(makeQueryFacts({ X < N, X != 3 }).toString() == "{ x != 3, x + 1 <= n }");
}

}    // namespace musym::test
