// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/SymEnv.hpp"

#include <stdexcept>
#include <type_traits>

#include <catch2/catch_all.hpp>

#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"

#include "CoreAccess.hpp"
#include "QueryFactsInternal.hpp"

namespace musym::test
{

namespace
{

}    // namespace

TEST_CASE("emptyEnv returns the shared immutable environment", "[musym][symenv]")
{
    auto const X = SymInt::symbol("x");

    CHECK(emptyEnv().snapshot(emptyEnv().rootScope(), X.freeSymbols()).predicates().empty());
    CHECK(&emptyEnv() == &emptyEnv());
}

TEST_CASE("A sealed root scope takes no facts, while its descendants still do", "[musym][symenv]")
{
    SymEnv     Env;
    auto const X     = SymInt::symbol("x");
    auto const Child = Env.createScope(Env.rootScope());
    auto const Early = Env.createProvenance(Env.rootScope());
    Env.sealRootScope();

    CHECK_THROWS_AS(Env.addPredicate(X < 4), std::invalid_argument);
    CHECK_THROWS_AS(Env.addPredicate(Env.rootScope(), X < 4), std::invalid_argument);
    CHECK_THROWS_AS(Env.createProvenance(Env.rootScope()), std::invalid_argument);
    CHECK_THROWS_AS(Env.addPredicate(Early, X < 4), std::invalid_argument);

    Env.addPredicate(Child, X < 4);
    CHECK(Env.snapshot(Child, X.freeSymbols()).predicates().size() == 1);
    CHECK(Env.snapshot(Env.rootScope(), X.freeSymbols()).predicates().empty());
}

TEST_CASE("Root snapshots deduplicate repeated predicates", "[musym][symenv]")
{
    SymEnv Env;

    auto const X    = SymInt::symbol("x");
    auto const Y    = SymInt::symbol("y");
    auto const Pred = X < Y;

    Env.addPredicate(Pred);
    Env.addPredicate(Pred);

    auto const Predicates = Env.snapshot(Env.rootScope(), X.freeSymbols()).predicates();
    REQUIRE(Predicates.size() == 1);
    CHECK(structurallyEqual(Predicates.front(), Pred));
}

TEST_CASE("Root snapshots exclude disconnected predicates", "[musym][symenv]")
{
    SymEnv Env;

    auto const X = SymInt::symbol("x");
    auto const Y = SymInt::symbol("y");
    auto const Z = SymInt::symbol("z");

    auto const Relevant = X >= SymInt { 0 };
    Env.addPredicate(Relevant);
    Env.addPredicate(Y < Z);

    auto const Predicates = Env.snapshot(Env.rootScope(), X.freeSymbols()).predicates();
    REQUIRE(Predicates.size() == 1);
    CHECK(structurallyEqual(Predicates.front(), Relevant));
}

TEST_CASE("A full snapshot includes all facts from the scope and its ancestors", "[musym][symenv]")
{
    SymEnv     Env;
    auto const Child = Env.createScope(Env.rootScope());
    auto const X     = SymInt::symbol("x");
    auto const Y     = SymInt::symbol("y");
    Env.addPredicate(X >= SymInt { 0 });
    Env.addPredicate(Child, Y < X);
    Env.addPredicate(Child, SymInt::symbol("z") <= SymInt { 4 });

    CHECK(Env.snapshot(Env.rootScope()).predicates().size() == 1);
    CHECK(Env.snapshot(Child).predicates().size() == 3);
    CHECK(emptyEnv().snapshot(emptyEnv().rootScope()).predicates().empty());
}

TEST_CASE("A multi-symbol predicate applies to a query naming any one of its symbols", "[musym][symenv]")
{
    SymEnv Env;

    auto const X    = SymInt::symbol("x");
    auto const Y    = SymInt::symbol("y");
    auto const Pred = X < Y;

    Env.addPredicate(Pred);

    // A query mentioning only `x` still sees the predicate: overlap with any indexed symbol is enough.
    for (auto const& Query : { X + Y, X + SymInt { 1 } })
    {
        auto const Predicates = Env.snapshot(Env.rootScope(), Query.freeSymbols()).predicates();
        REQUIRE(Predicates.size() == 1);
        CHECK(structurallyEqual(Predicates.front(), Pred));
    }
}

TEST_CASE("clearPredicates empties the index and leaves it reusable", "[musym][symenv]")
{
    SymEnv Env;

    auto const X    = SymInt::symbol("x");
    auto const Y    = SymInt::symbol("y");
    auto const Pred = X < Y;

    Env.addPredicate(Pred);
    REQUIRE(Env.snapshot(Env.rootScope(), X.freeSymbols()).predicates().size() == 1);

    Env.clearPredicates();
    CHECK(Env.snapshot(Env.rootScope(), X.freeSymbols()).predicates().empty());

    // Re-registration after a clear indexes the predicate exactly once, not twice.
    Env.addPredicate(Pred);
    auto const Predicates = Env.snapshot(Env.rootScope(), X.freeSymbols()).predicates();
    REQUIRE(Predicates.size() == 1);
    CHECK(structurallyEqual(Predicates.front(), Pred));
}

TEST_CASE("SymEnv ignores the constant true and rejects the constant false without changing its contents", "[musym][symenv]")
{
    auto const     Symbols        = SymbolSet { "x" };
    constexpr char FalseMessage[] = "SymEnv predicates must contain a free symbol, and this one is false or undefined everywhere";
    auto const     rootVersion    = [](SymEnv const& Env) { return Env.version(Env.rootScope()); };

    SECTION("without provenance")
    {
        SymEnv     Env;
        auto const Before = rootVersion(Env);

        CHECK_NOTHROW(Env.addPredicate(SymPredicate::alwaysTrue()));
        CHECK_THROWS_WITH(Env.addPredicate(SymPredicate::alwaysFalse()), FalseMessage);
        // A comparison that construction decides is a Boolean constant too
        CHECK_NOTHROW(Env.addPredicate(SymInt { 1 } < SymInt { 2 }));
        CHECK_THROWS_WITH(Env.addPredicate(2 * SymInt::symbol("x") == SymInt { 3 }), FalseMessage);
        CHECK(Env.snapshot(Env.rootScope(), Symbols).predicates().empty());
        CHECK(rootVersion(Env) == Before);
    }

    SECTION("with provenance")
    {
        SymEnv     Env;
        auto const Provenance = Env.createProvenance(Env.rootScope());
        auto const Before     = rootVersion(Env);

        CHECK_NOTHROW(Env.addPredicate(Provenance, SymPredicate::alwaysTrue()));
        CHECK_THROWS_WITH(Env.addPredicate(Provenance, SymPredicate::alwaysFalse()), FalseMessage);
        CHECK(Env.snapshot(Env.rootScope(), Symbols).predicates().empty());
        CHECK(rootVersion(Env) == Before);
    }
}

TEST_CASE("SymEnv rejects a predicate that names no symbol and has no value", "[musym][symenv]")
{
    // exactdiv(1, 2) is undefined, so construction cannot fold the comparison to a Boolean constant.
    auto const Undefined = SymPredicate::parse("exactdiv(1, 2) <= 0");
    REQUIRE(Undefined.has_value());
    CHECK(Undefined->freeSymbols().empty());
    CHECK(Undefined->isStatic());

    SymEnv     Env;
    auto const Before = Env.version(Env.rootScope());
    CHECK_THROWS_WITH(
        Env.addPredicate(*Undefined), "SymEnv predicates must contain a free symbol, and this one is false or undefined everywhere"
    );
    CHECK(Env.version(Env.rootScope()) == Before);
}

TEST_CASE("SymEnv provenance registration preserves predicate visibility", "[musym][symenv]")
{
    SymEnv Env;

    auto const X          = SymInt::symbol("x");
    auto const Provenance = Env.createProvenance(Env.rootScope());
    auto const Pred       = X >= SymInt { 0 };

    Env.addPredicate(Provenance, Pred);

    auto const Predicates = Env.snapshot(Env.rootScope(), X.freeSymbols()).predicates();
    REQUIRE(Predicates.size() == 1);
    CHECK(structurallyEqual(Predicates.front(), Pred));
}

TEST_CASE("SymEnv provenance is bound to its creating environment", "[musym][symenv]")
{
    SymEnv Owner;
    SymEnv Other;

    auto const Provenance      = Owner.createProvenance(Owner.rootScope());
    auto const OtherProvenance = Other.createProvenance(Other.rootScope());
    auto const X               = SymInt::symbol("x");

    CHECK_FALSE(Provenance == OtherProvenance);
    CHECK_THROWS_WITH(Other.addPredicate(Provenance, X >= SymInt { 0 }), "FactProvenance belongs to a different SymEnv");
    CHECK(Other.snapshot(Other.rootScope(), X.freeSymbols()).predicates().empty());
}

TEST_CASE("SymEnv is not copyable or movable because its index stores element addresses", "[musym][symenv]")
{
    STATIC_REQUIRE_FALSE(std::is_copy_constructible_v<SymEnv>);
    STATIC_REQUIRE_FALSE(std::is_move_constructible_v<SymEnv>);
}

namespace
{

bool contains(QueryFacts const& Facts, SymPredicate const& Predicate)
{
    for (auto const& Stored : Facts.predicates())
        if (structurallyEqual(Stored, Predicate))
            return true;
    return false;
}

}    // namespace

TEST_CASE("Scoped snapshots inherit outer facts, including facts added after child creation", "[musym][symenv][scope]")
{
    SymEnv Env;

    auto const X     = SymInt::symbol("x");
    auto const Outer = X >= SymInt { 0 };
    Env.addPredicate(Outer);

    auto const Child      = Env.createScope(Env.rootScope());
    auto const Grandchild = Env.createScope(Child);

    auto const Late = X < SymInt { 8 };
    Env.addPredicate(Late);    // added to the root after both children exist

    auto const Facts = Env.snapshot(Grandchild, X.freeSymbols());
    CHECK(contains(Facts, Outer));
    CHECK(contains(Facts, Late));
}

TEST_CASE("Sibling scopes remain isolated", "[musym][symenv][scope]")
{
    SymEnv Env;

    auto const X     = SymInt::symbol("x");
    auto const Left  = Env.createScope(Env.rootScope());
    auto const Right = Env.createScope(Env.rootScope());

    auto const P = X >= SymInt { 0 };
    Env.addPredicate(Left, P);
    Env.addPredicate(Right, !P);

    CHECK(contains(Env.snapshot(Left, X.freeSymbols()), P));
    CHECK_FALSE(contains(Env.snapshot(Left, X.freeSymbols()), !P));
    CHECK(contains(Env.snapshot(Right, X.freeSymbols()), !P));
    CHECK_FALSE(contains(Env.snapshot(Right, X.freeSymbols()), P));
    CHECK(Env.snapshot(Env.rootScope(), X.freeSymbols()).predicates().empty());    // not visible from the root
}

TEST_CASE("Destroying a child leaves parent facts unchanged", "[musym][symenv][scope]")
{
    SymEnv Env;

    auto const X      = SymInt::symbol("x");
    auto const Parent = Env.createScope(Env.rootScope());
    auto const Child  = Env.createScope(Parent);

    auto const ParentFact = X >= SymInt { 0 };
    Env.addPredicate(Parent, ParentFact);
    Env.addPredicate(Child, X < SymInt { 8 });

    CHECK_THROWS_AS(Env.destroyScope(Parent), std::invalid_argument);    // still has a child
    Env.destroyScope(Child);
    CHECK(contains(Env.snapshot(Parent, X.freeSymbols()), ParentFact));
    CHECK_THROWS_AS(Env.snapshot(Child, X.freeSymbols()), std::invalid_argument);
    CHECK_THROWS_AS(Env.destroyScope(Env.rootScope()), std::invalid_argument);
    Env.destroyScope(Parent);    // no children left, so destruction succeeds
}

TEST_CASE("Duplicate facts with several provenance sources survive until the final source is removed", "[musym][symenv][scope]")
{
    SymEnv Env;

    auto const X      = SymInt::symbol("x");
    auto const Scope  = Env.createScope(Env.rootScope());
    auto const First  = Env.createProvenance(Scope);
    auto const Second = Env.createProvenance(Scope);
    auto const P      = X >= SymInt { 0 };

    Env.addPredicate(First, P);
    Env.addPredicate(Second, P);

    Env.removeFactsOf(First);
    CHECK(contains(Env.snapshot(Scope, X.freeSymbols()), P));

    Env.removeFactsOf(Second);
    CHECK_FALSE(contains(Env.snapshot(Scope, X.freeSymbols()), P));
}

TEST_CASE("An untracked registration keeps a fact after its provenance is removed", "[musym][symenv][scope]")
{
    SymEnv Env;

    auto const X          = SymInt::symbol("x");
    auto const Provenance = Env.createProvenance(Env.rootScope());
    auto const P          = X >= SymInt { 0 };

    Env.addPredicate(P);
    Env.addPredicate(Provenance, P);
    Env.removeFactsOf(Provenance);

    CHECK(contains(Env.snapshot(Env.rootScope(), X.freeSymbols()), P));
}

TEST_CASE("Scoped snapshots compute transitive relevance over the visible chain", "[musym][symenv][scope]")
{
    SymEnv Env;

    auto const Start = SymInt::symbol("Start");
    auto const Loop  = Env.createScope(Env.rootScope());
    auto const C     = SymInt::symbol("c");

    auto const StartBound   = Start >= SymInt { 0 };
    auto const CounterBound = C >= Start;
    Env.addPredicate(StartBound);    // root fact about Start
    Env.addPredicate(Loop, CounterBound);

    // A query about the counter alone must also collect the Start bound.
    auto const Facts = Env.snapshot(Loop, C.freeSymbols());
    CHECK(contains(Facts, CounterBound));
    CHECK(contains(Facts, StartBound));
}

TEST_CASE("Root snapshots close over the facts of the symbols they collect", "[musym][symenv][scope]")
{
    SymEnv Env;

    auto const A          = SymInt::symbol("a");
    auto const B          = SymInt::symbol("b");
    auto const Chain      = A <= B;
    auto const OuterBound = B <= SymInt { 10 };

    Env.addPredicate(Chain);
    Env.addPredicate(OuterBound);

    // The root is a scope like any other: a query about `a` alone still collects what bounds `b`.
    auto const Facts = Env.snapshot(Env.rootScope(), A.freeSymbols());
    CHECK(contains(Facts, Chain));
    CHECK(contains(Facts, OuterBound));
}

TEST_CASE("Snapshot selection includes predicates that relate requested symbols to other symbols", "[musym][symenv][scope]")
{
    SymEnv Env;

    auto const C     = SymInt::symbol("c");
    auto const N     = SymInt::symbol("n");
    auto const Scope = Env.createScope(Env.rootScope());

    auto const CounterBound = C <= N;
    Env.addPredicate(Scope, CounterBound);

    // The fact about `c` names `n`, so a query about `c` reaches both.
    auto const Snapshot = Env.snapshot(Scope, SymbolSet { "c" });
    CHECK(contains(Snapshot, CounterBound));
    CHECK(Snapshot.predicates().size() == 1);
    CHECK(Snapshot == makeQueryFacts({ CounterBound }));

    auto const Lone = Env.snapshot(Env.rootScope(), SymbolSet { "z" });
    CHECK(Lone == noFacts());
}

TEST_CASE("hasFactsAbout reports the symbols that a visible fact names", "[musym][symenv][scope]")
{
    SymEnv Env;

    auto const C          = SymInt::symbol("c");
    auto const End        = SymInt::symbol("end");
    auto const Child      = Env.createScope(Env.rootScope());
    auto const Grandchild = Env.createScope(Child);
    auto const Sibling    = Env.createScope(Env.rootScope());
    auto const Provenance = Env.createProvenance(Child);
    Env.addPredicate(Provenance, C <= End);

    // A fact counts for every symbol it names, from its scope and the scopes below it.
    CHECK(Env.hasFactsAbout(Child, "c"));
    CHECK(Env.hasFactsAbout(Child, "end"));
    CHECK(Env.hasFactsAbout(Grandchild, "c"));
    CHECK_FALSE(Env.hasFactsAbout(Env.rootScope(), "c"));
    CHECK_FALSE(Env.hasFactsAbout(Sibling, "c"));

    CHECK_FALSE(Env.hasFactsAbout(Child, "z"));

    Env.removeFactsOf(Provenance);
    CHECK_FALSE(Env.hasFactsAbout(Child, "c"));
    CHECK_FALSE(Env.hasFactsAbout(Child, "end"));

    SymEnv const Other;
    CHECK_THROWS_AS(Other.hasFactsAbout(Child, "c"), std::invalid_argument);
}

TEST_CASE("A fact token whose scope was destroyed is rejected as an argument", "[musym][symenv][scope]")
{
    SymEnv Env;

    auto const X          = SymInt::symbol("x");
    auto const Scope      = Env.createScope(Env.rootScope());
    auto const Provenance = Env.createProvenance(Scope);

    Env.destroyScope(Scope);
    CHECK_THROWS_WITH(Env.addPredicate(Provenance, X >= SymInt { 0 }), "ScopeId names a destroyed or unknown scope");
}

TEST_CASE("Equivalent snapshots from different scopes are identical", "[musym][symenv][scope]")
{
    SymEnv Env;

    auto const X     = SymInt::symbol("x");
    auto const Left  = Env.createScope(Env.rootScope());
    auto const Right = Env.createScope(Env.rootScope());
    auto const P     = X >= SymInt { 0 };

    Env.addPredicate(Left, P);
    Env.addPredicate(Right, P);

    auto const LeftFacts  = Env.snapshot(Left, X.freeSymbols());
    auto const RightFacts = Env.snapshot(Right, X.freeSymbols());
    CHECK(LeftFacts == RightFacts);
    CHECK(LeftFacts.hash() == RightFacts.hash());
}

TEST_CASE("Reparenting keeps scope identity and rejects cycles", "[musym][symenv][scope]")
{
    SymEnv Env;

    auto const OuterLoop = Env.createScope(Env.rootScope());
    auto const InnerLoop = Env.createScope(OuterLoop);
    auto const Elsewhere = Env.createScope(Env.rootScope());

    auto const OuterCounter = SymInt::symbol("i");
    Env.addPredicate(InnerLoop, OuterCounter >= SymInt { 0 });

    SECTION("a reparented scope keeps its own facts")
    {
        Env.reparentScope(InnerLoop, Elsewhere);
        CHECK(contains(Env.snapshot(InnerLoop, OuterCounter.freeSymbols()), OuterCounter >= SymInt { 0 }));
    }

    SECTION("a legal reparent keeps facts visible")
    {
        auto const Sibling = Env.createScope(OuterLoop);
        Env.reparentScope(InnerLoop, Sibling);
        CHECK(contains(Env.snapshot(InnerLoop, OuterCounter.freeSymbols()), OuterCounter >= SymInt { 0 }));
    }

    SECTION("a reparent trades the old ancestor's facts for the new one's")
    {
        auto const Bound      = SymInt::symbol("Bound");
        auto const WasVisible = Bound <= SymInt { 4 };
        auto const NowVisible = Bound <= SymInt { 8 };
        Env.addPredicate(OuterLoop, WasVisible);
        Env.addPredicate(Elsewhere, NowVisible);

        REQUIRE(contains(Env.snapshot(InnerLoop, Bound.freeSymbols()), WasVisible));
        Env.reparentScope(InnerLoop, Elsewhere);
        CHECK(contains(Env.snapshot(InnerLoop, Bound.freeSymbols()), NowVisible));
        CHECK_FALSE(contains(Env.snapshot(InnerLoop, Bound.freeSymbols()), WasVisible));
    }

    SECTION("cycles are rejected")
    {
        CHECK_THROWS_AS(Env.reparentScope(OuterLoop, InnerLoop), std::invalid_argument);
        CHECK_THROWS_AS(Env.reparentScope(OuterLoop, OuterLoop), std::invalid_argument);
    }
}

TEST_CASE("Scope handles are bound to their creating environment", "[musym][symenv][scope]")
{
    SymEnv Owner;
    SymEnv Other;

    auto const Scope = Owner.createScope(Owner.rootScope());
    CHECK_THROWS_WITH(Other.createScope(Scope), "ScopeId belongs to a different SymEnv");
    CHECK_FALSE(Owner.rootScope() == Other.rootScope());
}

TEST_CASE("A scoped snapshot collects predicates transitively across scopes", "[musym][symenv][scope]")
{
    SymEnv Env;

    auto const A = SymInt::symbol("a");
    auto const B = SymInt::symbol("b");
    auto const C = SymInt::symbol("c");
    auto const D = SymInt::symbol("d");    // queried, and named by no fact

    Env.addPredicate(A <= B);
    auto const Child = Env.createScope(Env.rootScope());
    Env.addPredicate(Child, C >= A);    // reaches `a <= b` transitively

    SymbolSet Query = C.freeSymbols();
    Query.merge(D.freeSymbols());
    auto const Facts = Env.snapshot(Child, Query);

    CHECK(Facts == makeQueryFacts({ A <= B, C >= A }));
}

TEST_CASE("Only visible changes increase a scope's version", "[musym][symenv][version]")
{
    SymEnv     Env;
    auto const X = SymInt::symbol("x");
    Env.addPredicate(X >= SymInt { 0 });
    auto const Holder = Env.createProvenance(Env.rootScope());
    Env.addPredicate(Holder, X <= SymInt { 8 });

    auto const Version = Env.version(Env.rootScope());
    // Duplicate registrations, redundant provenance, an empty scope, and unchanged ancestry preserve the version.
    Env.addPredicate(X >= SymInt { 0 });
    auto const Second = Env.createProvenance(Env.rootScope());
    Env.addPredicate(Second, X <= SymInt { 8 });
    Env.removeFactsOf(Second);
    auto const RedundantProvenance = Env.createProvenance(Env.rootScope());
    Env.addPredicate(RedundantProvenance, X >= SymInt { 0 });
    Env.removeFactsOf(RedundantProvenance);
    Env.destroyScope(Env.createScope(Env.rootScope()));
    auto const Child = Env.createScope(Env.rootScope());
    Env.reparentScope(Child, Env.rootScope());
    // The child's chain includes the root, so this covers both.
    CHECK(Env.version(Child) == Version);

    // The last holder leaving erases the fact.
    Env.removeFactsOf(Holder);
    CHECK(Env.version(Env.rootScope()) > Version);
    CHECK(Env.snapshot(Env.rootScope(), SymbolSet { "x" }).predicates().size() == 1);
}

TEST_CASE("A scope's visible version ignores changes outside its chain", "[musym][symenv][version]")
{
    SymEnv     Env;
    auto const Left  = Env.createScope(Env.rootScope());
    auto const Right = Env.createScope(Env.rootScope());
    auto const Inner = Env.createScope(Left);
    Env.addPredicate(SymInt::symbol("x") >= SymInt { 0 });

    auto const Visible = Env.version(Inner);
    Env.addPredicate(Right, SymInt::symbol("y") >= SymInt { 0 });
    CHECK(Env.version(Inner) == Visible);
    CHECK(Env.version(Right) > Visible);

    // A fact in an ancestor, and moving the scope's chain, both change what it sees.
    Env.addPredicate(Left, SymInt::symbol("z") >= SymInt { 0 });
    auto const AfterFact = Env.version(Inner);
    CHECK(AfterFact > Visible);
    Env.reparentScope(Left, Right);
    auto const AfterMove = Env.version(Inner);
    CHECK(AfterMove > AfterFact);

    // Clearing every fact changes what every scope sees, though no scope's own facts were touched one by one.
    Env.clearPredicates();
    CHECK(Env.version(Inner) > AfterMove);
    CHECK(Env.version(Env.rootScope()) > AfterMove);
}

TEST_CASE("A memoized snapshot follows changes to its scope's chain", "[musym][symenv][version]")
{
    SymEnv     Env;
    auto const Outer     = Env.createScope(Env.rootScope());
    auto const Elsewhere = Env.createScope(Env.rootScope());
    auto const Inner     = Env.createScope(Outer);
    auto const B         = SymInt::symbol("b");
    auto const Tight     = B <= SymInt { 4 };
    auto const Loose     = B <= SymInt { 8 };
    auto const Query     = detail::Access::expr(B);

    auto const snapshotOfInner = [&] { return detail::scopeSnapshot(Inner, Query); };

    // Each query below is first memoized, then must see the change made to an ancestor or to the chain.
    REQUIRE_FALSE(contains(snapshotOfInner(), Tight));
    Env.addPredicate(Outer, Tight);
    CHECK(contains(snapshotOfInner(), Tight));

    Env.addPredicate(Elsewhere, Loose);
    Env.reparentScope(Inner, Elsewhere);
    CHECK(contains(snapshotOfInner(), Loose));
    CHECK_FALSE(contains(snapshotOfInner(), Tight));

    Env.clearPredicates();
    CHECK_FALSE(contains(snapshotOfInner(), Loose));
}

TEST_CASE("substitute renames the symbols of a predicate at once", "[musym][symenv]")
{
    auto const A = SymInt::symbol("a");
    auto const B = SymInt::symbol("b");

    auto const Swapped = substitute(A < B, SymIntSubstitutionMap { { A, B }, { B, A } });

    // Simultaneous, so the swap does not collapse both sides onto one symbol.
    CHECK(structurallyEqual(Swapped, B < A));
}

}    // namespace musym::test
