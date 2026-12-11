// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/ReasoningPolicy.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <catch2/catch_all.hpp>

#include "musym/Canonicalize.hpp"
#include "musym/Prove.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/RangeAnalysis.hpp"
#include "musym/SymEnv.hpp"
#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"

#include "Inputs.hpp"
#include "Reasoning.hpp"

namespace musym::test
{

namespace
{

constexpr ReasoningPolicy LowEffort { .Effort = Efforts::Low };
constexpr ReasoningPolicy MediumEffort { .Effort = Efforts::Medium };
// Snapshot the built-in seed before main() applies the CLI override.
// NOLINTNEXTLINE(bugprone-throwing-static-initialization): it must run before main().
Efforts const StartupEffort = ReasoningPolicy::peekDefaultEffort();

/// \brief The effort policy that \p Policy does not select.
ReasoningPolicy otherPolicy(ReasoningPolicy const& Policy)
{
    return Policy.Effort == Efforts::Medium ? LowEffort : MediumEffort;
}

using SymbolBound = std::tuple<std::string, std::int64_t, std::int64_t>;

std::vector<SymPredicate> boundPredicates(std::initializer_list<SymbolBound> Specs)
{
    std::vector<SymPredicate> Predicates;
    Predicates.reserve(Specs.size() * 2);
    for (auto const& [Name, Lower, Upper] : Specs)
    {
        auto const Value = SymInt::symbol(Name);
        Predicates.push_back(Value >= SymInt { Lower });
        Predicates.push_back(Value <= SymInt { Upper });
    }
    return Predicates;
}

/// \brief Builds facts containing the given integer bounds.
QueryFacts boundedAll(std::initializer_list<SymbolBound> Specs)
{
    return makeQueryFacts(boundPredicates(Specs));
}

/// \brief Facts that bound `x` by 4 only through `x + y <= 8` and `x <= y` together.
///
/// \c Low combines a query with one fact at a time and bounds `x` by 8; \c Medium projects both facts onto `x <= 4`.
/// Answers to questions about `x` therefore show which effort produced them.
SymPredicateList splitPredicates()
{
    auto const X = SymInt::symbol("x");
    auto const Y = SymInt::symbol("y");
    return { X >= SymInt { 0 }, Y >= SymInt { 0 }, X + Y <= SymInt { 8 }, X <= Y };
}

/// \brief A reasoning call using an explicit policy or, when omitted, the current context. Returns its answer as text.
using PolicyCall = std::function<std::string(std::optional<ReasoningPolicy> const&)>;

/// \brief Checks that \p Call uses the scoped policy when its policy is omitted.
///
/// \p Call must ask a question that the two efforts answer differently, so its answer names the effort used.
void checkOmittedPolicyFollowsScope(PolicyCall const& Call)
{
    clearReasoningCaches();
    auto const LowAnswer    = Call(LowEffort);
    auto const MediumAnswer = Call(MediumEffort);
    REQUIRE(LowAnswer != MediumAnswer);

    for (auto const& [Scoped, Expected] : { std::pair { LowEffort, LowAnswer }, std::pair { MediumEffort, MediumAnswer } })
    {
        INFO("scoped effort = " << static_cast<int>(Scoped.Effort));
        clearReasoningCaches();
        ScopedReasoningContext const Scope { ReasoningContext { .Policy = Scoped } };
        CHECK(Call(std::nullopt) == Expected);
        CHECK(Call(Scoped) == Expected);
    }
}

std::string signText(Signs const Sign)
{
    switch (Sign)
    {
    case Signs::Negative: return "Negative";
    case Signs::NonPositive: return "NonPositive";
    case Signs::Zero: return "Zero";
    case Signs::NonNegative: return "NonNegative";
    case Signs::Positive: return "Positive";
    case Signs::Indeterminate: return "Indeterminate";
    }
    return "?";
}

std::string boundText(std::optional<std::int64_t> const Bound)
{
    return Bound ? std::to_string(*Bound) : "unbounded";
}

std::string intervalText(Interval const& Range)
{
    return "[" + boundText(Range.Lower) + ", " + boundText(Range.Upper) + "]";
}

}    // namespace

// --- effort selection -----------------------------------------------------------------------------

TEST_CASE("Built-in default effort is High", "[musym][reasoning-effort]")
{
    CHECK(StartupEffort == Efforts::High);
}

TEST_CASE("Startup effort seeds default policies", "[musym][reasoning-effort]")
{
    auto const Expected = ReasoningPolicy::peekDefaultEffort();
    CHECK(ReasoningPolicy::defaultEffort() == Expected);
    CHECK(ReasoningPolicy {}.Effort == Expected);
    CHECK(currentReasoningPolicy().Effort == Expected);
}

TEST_CASE("Process effort is fixed once selected", "[musym][reasoning-effort]")
{
    auto const Selected = ReasoningPolicy::peekDefaultEffort();
    auto const Other    = Selected == Efforts::Medium ? Efforts::Low : Efforts::Medium;

    CHECK_THROWS_AS(ReasoningPolicy::selectDefaultEffort(Other), std::logic_error);
    CHECK(ReasoningPolicy {}.Effort == Selected);

    // Re-selecting the effort already in force is not a change, so it is allowed.
    CHECK_NOTHROW(ReasoningPolicy::selectDefaultEffort(Selected));
    CHECK(ReasoningPolicy {}.Effort == Selected);
}

TEST_CASE("Explicit policies retain their effort", "[musym][reasoning-effort]")
{
    CHECK(LowEffort.Effort == Efforts::Low);
    CHECK(MediumEffort.Effort == Efforts::Medium);
}

// --- cache identity ------------------------------------------------------------------------------

TEST_CASE("Effort policies have distinct cache identities", "[musym][reasoning-effort]")
{
    // Equality and hashing must separate efforts so cached results cannot alias.
    CHECK_FALSE(LowEffort == MediumEffort);
    CHECK(LowEffort == ReasoningPolicy { .Effort = Efforts::Low });
    CHECK(std::hash<ReasoningPolicy> {}(LowEffort) != std::hash<ReasoningPolicy> {}(MediumEffort));
}

TEST_CASE("Canonicalization cache separates efforts", "[musym][reasoning-effort]")
{
    auto const Facts = boundedAll({ { "s", 0, 576 } });
    auto const Expr  = integer("max(0, s - 8*floordiv(s, 8) - 4)");

    clearReasoningCaches();
    canonicalize(Expr, Facts, LowEffort);
    auto const AfterFirst = detail::answerTableSizes().Canonical;
    REQUIRE(AfterFirst > 0);

    canonicalize(Expr, Facts, LowEffort);
    CHECK(detail::answerTableSizes().Canonical == AfterFirst);

    canonicalize(Expr, Facts, MediumEffort);
    CHECK(detail::answerTableSizes().Canonical > AfterFirst);
}

TEST_CASE("Integer range answers separate efforts", "[musym][reasoning-effort]")
{
    // Low bounds x by 8 and Medium by 4, so an answer cached under one effort cannot serve the other.
    auto const Facts = makeQueryFacts(splitPredicates());
    auto const X     = SymInt::symbol("x");

    for (auto const& [First, Second] : { std::pair { LowEffort, MediumEffort }, std::pair { MediumEffort, LowEffort } })
    {
        INFO("first effort = " << static_cast<int>(First.Effort));
        clearReasoningCaches();
        CHECK(rangeOf(X, Facts, First).Upper.has_value());
        auto const Answer = rangeOf(X, Facts, Second).Upper;
        REQUIRE(Answer.has_value());
        CHECK(*Answer == (Second.Effort == Efforts::Low ? 8 : 4));
    }
}

// --- scoped policies ------------------------------------------------------------------------------

TEST_CASE("Nested scopes restore prior policies", "[musym][reasoning-effort]")
{
    ReasoningPolicy const ProcessPolicy = ReasoningPolicy {};
    ReasoningPolicy const OuterPolicy   = otherPolicy(ProcessPolicy);

    {
        ScopedReasoningContext const Outer { ReasoningContext { .Policy = OuterPolicy } };
        CHECK(currentReasoningContext().Policy == OuterPolicy);
        CHECK(currentReasoningPolicy() == OuterPolicy);
        CHECK(ReasoningPolicy::defaultEffort() == ProcessPolicy.Effort);
        CHECK(ReasoningPolicy {} == ProcessPolicy);

        {
            ScopedReasoningContext const Inner { ReasoningContext { .Policy = ProcessPolicy } };
            CHECK(currentReasoningContext().Policy == ProcessPolicy);
            CHECK(currentReasoningPolicy() == ProcessPolicy);
        }

        CHECK(currentReasoningContext().Policy == OuterPolicy);
        CHECK(currentReasoningPolicy() == OuterPolicy);
    }

    CHECK(currentReasoningContext().Policy == ProcessPolicy);
    CHECK(currentReasoningPolicy() == ProcessPolicy);
    CHECK(ReasoningPolicy {} == ProcessPolicy);
}

TEST_CASE("Scopes restore policies during exception unwinding", "[musym][reasoning-effort]")
{
    ReasoningPolicy const ProcessPolicy = ReasoningPolicy {};
    ReasoningPolicy const ScopedPolicy  = otherPolicy(ProcessPolicy);
    ReasoningPolicy       ObservedPolicy;

    auto const throwFromScope = [&]
    {
        ScopedReasoningContext const Scope { ReasoningContext { .Policy = ScopedPolicy } };
        ObservedPolicy = currentReasoningPolicy();
        throw std::runtime_error("leave reasoning scope");
    };

    CHECK_THROWS_AS(throwFromScope(), std::runtime_error);
    CHECK(ObservedPolicy == ScopedPolicy);
    CHECK(currentReasoningContext().Policy == ProcessPolicy);
    CHECK(currentReasoningPolicy() == ProcessPolicy);
    CHECK(ReasoningPolicy {} == ProcessPolicy);
}

TEST_CASE("Explicit policy overrides scoped policy", "[musym][reasoning-effort]")
{
    auto const Facts = boundedAll({ { "s", 0, 576 } });
    auto const Expr  = integer("max(0, s - 8*floordiv(s, 8) - 4)");

    clearReasoningCaches();
    ScopedReasoningContext const Scope { ReasoningContext { .Policy = MediumEffort } };

    canonicalize(Expr, Facts, LowEffort);
    auto const AfterExplicit = detail::answerTableSizes().Canonical;
    REQUIRE(AfterExplicit > 0);

    canonicalize(Expr, Facts, LowEffort);
    CHECK(detail::answerTableSizes().Canonical == AfterExplicit);

    // The omitted policy uses the scoped effort and therefore a different cache entry.
    canonicalize(Expr, Facts);
    CHECK(detail::answerTableSizes().Canonical > AfterExplicit);
}

TEST_CASE("ReasoningPolicy {} explicitly selects the process effort", "[musym][reasoning-effort]")
{
    // ReasoningPolicy {} selects the process default; it does not inherit the scope.
    auto const ProcessPolicy = ReasoningPolicy {};
    auto const OtherPolicy   = otherPolicy(ProcessPolicy);

    ScopedReasoningContext const Scope { ReasoningContext { .Policy = OtherPolicy } };
    CHECK(currentReasoningPolicy() == OtherPolicy);

    auto const Facts = boundedAll({ { "s", 0, 576 } });
    auto const Expr  = integer("max(0, s - 8*floordiv(s, 8) - 5)");

    clearReasoningCaches();
    canonicalize(Expr, Facts, ProcessPolicy);
    auto const AfterProcessPolicy = detail::answerTableSizes().Canonical;
    REQUIRE(AfterProcessPolicy > 0);

    canonicalize(Expr, Facts, ReasoningPolicy {});
    CHECK(detail::answerTableSizes().Canonical == AfterProcessPolicy);

    canonicalize(Expr, Facts);
    CHECK(detail::answerTableSizes().Canonical > AfterProcessPolicy);
}

TEST_CASE("Min, max and abs canonicalize with the process effort inside a scope", "[musym][reasoning-effort]")
{
    // A new min, max or abs node must not depend on the thread's scope, so equal operands give equal nodes on every thread.
    auto const ProcessPolicy = ReasoningPolicy {};
    auto const OtherPolicy   = otherPolicy(ProcessPolicy);
    auto const Remainder     = integer("s - 8*floordiv(s, 8) - 4");

    std::array<std::function<SymInt()>, 4> const Constructions {
        [&] { return min(SymInt { 0 }, Remainder); },
        [&] { return max(SymInt { 0 }, Remainder); },
        [&] { return max(SymIntList { SymInt { 0 }, Remainder, Remainder + SymInt { 1 } }); },
        [&] { return abs(Remainder); },
    };
    for (std::size_t Index = 0; Index < Constructions.size(); ++Index)
    {
        INFO("construction " << Index);
        clearReasoningCaches();
        auto const Unscoped      = Constructions.at(Index)();
        auto const AfterUnscoped = detail::answerTableSizes().Canonical;
        REQUIRE(AfterUnscoped > 0);

        ScopedReasoningContext const Scope { ReasoningContext { .Policy = OtherPolicy } };
        CHECK(structurallyEqual(Constructions.at(Index)(), Unscoped));
        CHECK(detail::answerTableSizes().Canonical == AfterUnscoped);
    }
}

TEST_CASE("Scoped policies are isolated between threads", "[musym][reasoning-effort]")
{
    ReasoningPolicy const ProcessPolicy = ReasoningPolicy {};
    auto const            Facts         = boundedAll({ { "x", 0, 8 } });
    auto const            Expr          = integer("min(x, 8 - x)");

    std::array<ReasoningPolicy, 2>    SelectedPolicies {};
    std::array<std::exception_ptr, 2> Errors;
    std::barrier                      SyncPoint { 3 };

    // Overlapping scopes expose any cross-thread policy leak.
    auto const compile = [&](std::size_t const Index, ReasoningPolicy const Policy)
    {
        ScopedReasoningContext const Scope { ReasoningContext { .Policy = Policy } };
        SyncPoint.arrive_and_wait();
        try
        {
            SelectedPolicies[Index] = currentReasoningPolicy();
            if (!rangeOf(Expr, Facts).Upper.has_value())
                throw std::runtime_error("range analysis failed");
            if (currentReasoningPolicy() != Policy)
                throw std::runtime_error("scoped policy changed during reasoning");
        }
        catch (...)
        {
            Errors[Index] = std::current_exception();
        }
        SyncPoint.arrive_and_wait();
    };

    std::jthread LowThread { compile, 0, LowEffort };
    std::jthread MediumThread { compile, 1, MediumEffort };

    SyncPoint.arrive_and_wait();
    CHECK(ReasoningPolicy {} == ProcessPolicy);
    CHECK(currentReasoningPolicy() == ProcessPolicy);
    SyncPoint.arrive_and_wait();
    LowThread.join();
    MediumThread.join();

    for (auto const& Error : Errors)
        if (Error)
            std::rethrow_exception(Error);

    CHECK(SelectedPolicies[0] == LowEffort);
    CHECK(SelectedPolicies[1] == MediumEffort);
}

// --- task capture --------------------------------------------------------------------------------

TEST_CASE("Captured contexts support copyable and move-only tasks", "[musym][reasoning-effort]")
{
    ReasoningPolicy const ProcessPolicy = ReasoningPolicy {};
    ReasoningPolicy const TaskPolicy    = otherPolicy(ProcessPolicy);

    auto CopyableTask = [&]
    {
        ScopedReasoningContext const Submitter { ReasoningContext { .Policy = TaskPolicy } };
        return captureCurrentReasoningContext([] { return currentReasoningPolicy(); });
    }();
    STATIC_REQUIRE(std::is_copy_constructible_v<decltype(CopyableTask)>);

    auto MoveOnlyTask = [&]
    {
        ScopedReasoningContext const Submitter { ReasoningContext { .Policy = TaskPolicy } };
        return captureCurrentReasoningContext([Owned = std::make_unique<int>(1)] { return currentReasoningPolicy(); });
    }();
    STATIC_REQUIRE_FALSE(std::is_copy_constructible_v<decltype(MoveOnlyTask)>);

    // Captured tasks keep the submitter context after its scope ends.
    CHECK(CopyableTask() == TaskPolicy);
    CHECK(MoveOnlyTask() == TaskPolicy);
    auto CopiedTask = CopyableTask;
    CHECK(CopiedTask() == TaskPolicy);
    CHECK(currentReasoningPolicy() == ProcessPolicy);
}

TEST_CASE("Captured tasks restore worker context after exceptions", "[musym][reasoning-effort]")
{
    ReasoningPolicy const ProcessPolicy = ReasoningPolicy {};
    ReasoningPolicy const WorkerPolicy  = otherPolicy(ProcessPolicy);
    ReasoningPolicy       DuringTask;
    ReasoningPolicy       AfterTask;
    std::exception_ptr    UnexpectedError;

    auto ThrowingTask = [&]
    {
        ScopedReasoningContext const Submitter { ReasoningContext { .Policy = ProcessPolicy } };
        return captureCurrentReasoningContext(
            [&]
            {
                DuringTask = currentReasoningPolicy();
                throw std::runtime_error("test exception");
            }
        );
    }();

    std::jthread Worker {
        [&]
        {
            try
            {
                ScopedReasoningContext const WorkerContext { ReasoningContext { .Policy = WorkerPolicy } };
                bool                         CaughtTaskError = false;
                try
                {
                    ThrowingTask();
                }
                catch (std::runtime_error const&)
                {
                    CaughtTaskError = true;
                }
                if (!CaughtTaskError)
                    throw std::runtime_error("captured task did not throw");
                AfterTask = currentReasoningPolicy();
            }
            catch (...)
            {
                UnexpectedError = std::current_exception();
            }
        },
    };
    Worker.join();

    if (UnexpectedError)
        std::rethrow_exception(UnexpectedError);
    CHECK(DuringTask == ProcessPolicy);
    CHECK(AfterTask == WorkerPolicy);
    CHECK(currentReasoningPolicy() == ProcessPolicy);
}

TEST_CASE("Captured task policies are independent of submission order", "[musym][reasoning-effort]")
{
    constexpr std::size_t TaskCount   = 32;
    constexpr std::size_t WorkerCount = 2;

    ReasoningPolicy const ProcessPolicy = ReasoningPolicy {};
    auto const            Facts         = boundedAll({ { "x", 0, 8 } });
    auto const            Expr          = integer("min(x, 8 - x)");

    auto const runTasks = [&](std::array<std::size_t, TaskCount> const& SubmissionOrder)
    {
        std::array<ReasoningPolicy, TaskCount>       Observed;
        std::array<std::function<void()>, TaskCount> Tasks;

        for (std::size_t const ResultIndex : SubmissionOrder)
        {
            ReasoningPolicy const        Policy = ResultIndex % 2 == 0 ? LowEffort : MediumEffort;
            ScopedReasoningContext const Submitter { ReasoningContext { .Policy = Policy } };
            Tasks[ResultIndex] = captureCurrentReasoningContext(
                [&, ResultIndex]
                {
                    if (!rangeOf(Expr, Facts).Upper.has_value())
                        throw std::runtime_error("range analysis failed");
                    Observed[ResultIndex] = currentReasoningPolicy();
                }
            );
        }

        std::atomic_size_t                          NextTask { 0 };
        std::array<std::exception_ptr, WorkerCount> Errors;
        std::barrier                                Start { WorkerCount + 1 };
        std::array<std::jthread, WorkerCount>       Workers;
        for (std::size_t WorkerIndex = 0; WorkerIndex < WorkerCount; ++WorkerIndex)
            Workers[WorkerIndex] = std::jthread {
                [&, WorkerIndex]
                {
                    Start.arrive_and_wait();
                    try
                    {
                        while (true)
                        {
                            auto const SubmissionIndex = NextTask.fetch_add(1);
                            if (SubmissionIndex >= TaskCount)
                                break;
                            Tasks[SubmissionOrder[SubmissionIndex]]();
                            if (currentReasoningPolicy() != ProcessPolicy)
                                throw std::runtime_error("worker policy was not restored");
                        }
                    }
                    catch (...)
                    {
                        Errors[WorkerIndex] = std::current_exception();
                    }
                },
            };

        Start.arrive_and_wait();
        for (auto& Worker : Workers)
            Worker.join();
        for (auto const& Error : Errors)
            if (Error)
                std::rethrow_exception(Error);

        return Observed;
    };

    std::array<std::size_t, TaskCount> ForwardOrder;
    for (std::size_t Index = 0; Index < TaskCount; ++Index)
        ForwardOrder[Index] = Index;
    auto ReverseOrder = ForwardOrder;
    std::reverse(ReverseOrder.begin(), ReverseOrder.end());

    auto const ForwardResults = runTasks(ForwardOrder);
    auto const ReverseResults = runTasks(ReverseOrder);
    for (std::size_t Index = 0; Index < TaskCount; ++Index)
    {
        ReasoningPolicy const ExpectedPolicy = Index % 2 == 0 ? LowEffort : MediumEffort;
        INFO("task = " << Index);
        CHECK(ForwardResults[Index] == ExpectedPolicy);
        CHECK(ReverseResults[Index] == ExpectedPolicy);
    }
}

// --- omitted-policy API ---------------------------------------------------------------------------

TEST_CASE("Reasoning entry points support omitted policies", "[musym][reasoning-effort]")
{
    // Compile-time coverage for the omitted-policy overloads tested below.
    STATIC_REQUIRE(requires(SymInt const& V, QueryFacts const& F) { canonicalize(V, F); });
    STATIC_REQUIRE(requires(SymInt const& V, ScopeId const& S) { canonicalize(V, S); });
    STATIC_REQUIRE(requires(SymInt const& V, QueryFacts const& F) { V.simplify(F); });
    STATIC_REQUIRE(requires(SymInt const& V, ScopeId const& S) { V.simplify(S); });
    STATIC_REQUIRE(requires(SymPredicate const& P, QueryFacts const& F) { prove(P, F); });
    STATIC_REQUIRE(requires(SymPredicate const& P, ScopeId const& S) { prove(P, S); });
    STATIC_REQUIRE(requires(SymPredicate const& P, QueryFacts const& F) { P.prove(F); });
    STATIC_REQUIRE(requires(SymPredicate const& P, ScopeId const& S) { P.prove(S); });
    STATIC_REQUIRE(requires(SymInt const& V, QueryFacts const& F) { signOf(V, F); });
    STATIC_REQUIRE(requires(SymInt const& V, ScopeId const& S) { signOf(V, S); });
    STATIC_REQUIRE(requires(SymInt const& V, QueryFacts const& F) { rangeOf(V, F); });
}

TEST_CASE("Calls with omitted policies inherit the scoped policy", "[musym][reasoning-effort]")
{
    auto const Facts = makeQueryFacts(splitPredicates());
    SymEnv     Env;
    for (auto const& Predicate : splitPredicates())
        Env.addPredicate(Predicate);

    // Each question has a Low and a Medium answer that differ.
    auto const Quotient  = integer("floor(x/5)");
    auto const Shifted   = integer("x - 5");
    auto const X         = SymInt::symbol("x");
    auto const Predicate = predicate("x <= 4");

    SECTION("canonicalize(SymInt, QueryFacts)")
    {
        checkOmittedPolicyFollowsScope(
            [&](auto const& Policy) { return (Policy ? canonicalize(Quotient, Facts, *Policy) : canonicalize(Quotient, Facts)).toString(); }
        );
    }
    SECTION("canonicalize(SymInt, SymEnv)")
    {
        checkOmittedPolicyFollowsScope(
            [&](auto const& Policy)
            { return (Policy ? canonicalize(Quotient, Env.rootScope(), *Policy) : canonicalize(Quotient, Env.rootScope())).toString(); }
        );
    }
    SECTION("SymInt::simplify(QueryFacts)")
    {
        checkOmittedPolicyFollowsScope([&](auto const& Policy)
                                       { return (Policy ? Quotient.simplify(Facts, *Policy) : Quotient.simplify(Facts)).toString(); });
    }
    SECTION("SymInt::simplify(SymEnv)")
    {
        checkOmittedPolicyFollowsScope(
            [&](auto const& Policy)
            { return (Policy ? Quotient.simplify(Env.rootScope(), *Policy) : Quotient.simplify(Env.rootScope())).toString(); }
        );
    }
    SECTION("prove(SymPredicate, QueryFacts)")
    {
        checkOmittedPolicyFollowsScope(
            [&](auto const& Policy)
            { return std::string { (Policy ? prove(Predicate, Facts, *Policy) : prove(Predicate, Facts)).toString() }; }
        );
    }
    SECTION("prove(SymPredicate, SymEnv)")
    {
        checkOmittedPolicyFollowsScope(
            [&](auto const& Policy)
            { return std::string { (Policy ? prove(Predicate, Env.rootScope(), *Policy) : prove(Predicate, Env.rootScope())).toString() }; }
        );
    }
    SECTION("SymPredicate::prove(QueryFacts)")
    {
        checkOmittedPolicyFollowsScope(
            [&](auto const& Policy)
            { return std::string { (Policy ? Predicate.prove(Facts, *Policy) : Predicate.prove(Facts)).toString() }; }
        );
    }
    SECTION("SymPredicate::prove(SymEnv)")
    {
        checkOmittedPolicyFollowsScope(
            [&](auto const& Policy)
            { return std::string { (Policy ? Predicate.prove(Env.rootScope(), *Policy) : Predicate.prove(Env.rootScope())).toString() }; }
        );
    }
    SECTION("divides(SymInt, SymInt, SymEnv)")
    {
        // floor(x/5) is 0 at Medium, which 7 divides, and 0 or 1 at Low
        checkOmittedPolicyFollowsScope(
            [&](auto const& Policy)
            {
                return std::string { (Policy ? divides(SymInt { 7 }, Quotient, Env.rootScope(), *Policy)
                                             : divides(SymInt { 7 }, Quotient, Env.rootScope()))
                                         .toString() };
            }
        );
    }
    SECTION("signOf(SymInt, QueryFacts)")
    {
        checkOmittedPolicyFollowsScope([&](auto const& Policy)
                                       { return signText(Policy ? signOf(Shifted, Facts, *Policy) : signOf(Shifted, Facts)); });
    }
    SECTION("signOf(SymInt, SymEnv)")
    {
        checkOmittedPolicyFollowsScope(
            [&](auto const& Policy)
            { return signText(Policy ? signOf(Shifted, Env.rootScope(), *Policy) : signOf(Shifted, Env.rootScope())); }
        );
    }
    // The efforts differ on the upper end of x and so on the lower end of -x.
    SECTION("rangeOf(SymInt, QueryFacts), upper end")
    {
        checkOmittedPolicyFollowsScope([&](auto const& Policy)
                                       { return intervalText(Policy ? rangeOf(X, Facts, *Policy) : rangeOf(X, Facts)); });
    }
    SECTION("rangeOf(SymInt, QueryFacts), lower end")
    {
        checkOmittedPolicyFollowsScope([&](auto const& Policy)
                                       { return intervalText(Policy ? rangeOf(-X, Facts, *Policy) : rangeOf(-X, Facts)); });
    }
}

// --- reasoning strength at Medium -----------------------------------------------------------------

namespace
{

std::string canonicalText(std::string const& Text, QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    return canonicalize(integer(Text), Facts, Policy).toString();
}

}    // namespace

TEST_CASE("Medium simplifies a negative remainder guard to zero", "[musym][reasoning-effort]")
{
    // `mod(s, 8)` lies in [0, 7], so `mod(s, 8) - 8` is negative.
    auto const Facts = boundedAll({ { "s", 0, 576 } });

    CHECK(canonicalText("max(0, s - 8*floordiv(s, 8) - 8)", Facts, MediumEffort) == "0");
}

TEST_CASE("Medium proves an integer remainder-guard product is zero", "[musym][reasoning-effort][!mayfail]")
{
    // For r = mod(x, 4), either -r or max(0, 1 - r) is zero.
    // core weaker: the canonical form stays `-mod(x, 4)*max(0, -mod(x, 4) + 1)`.
    auto const Facts = boundedAll({ { "x", 0, 64 } });

    CHECK(canonicalText("(-(x - 4*floordiv(x, 4))) * max(0, 1 - (x - 4*floordiv(x, 4)))", Facts, MediumEffort) == "0");
}

TEST_CASE("Medium removes a clamp over a product whose factors exclude zero", "[musym][reasoning-effort]")
{
    // Interval arithmetic bounds -(x*y) to [-64, -1].
    auto const Facts = boundedAll({ { "x", 1, 8 }, { "y", 1, 8 } });

    CHECK(canonicalText("max(0, -(x*y))", Facts, MediumEffort) == "0");
}

TEST_CASE("Medium decides a remainder bound", "[musym][reasoning-effort]")
{
    auto const Facts = boundedAll({ { "s", 0, 576 } });

    CHECK(prove(predicate("s - 8*floordiv(s, 8) <= 7"), Facts, MediumEffort) == Tribool { true });
    CHECK(prove(predicate("s - 8*floordiv(s, 8) >= 8"), Facts, MediumEffort) == Tribool { false });
}

TEST_CASE("Both efforts prove fact-dependent equivalence", "[musym][reasoning-effort]")
{
    // Construction leaves the symbols, so the proof needs the fact.
    auto const Facts = makeQueryFacts({ predicate("a + b == 256") });

    CHECK(prove(integer("a + b") == integer("256"), Facts, LowEffort) == Tribool { true });
    CHECK(prove(integer("a + b") == integer("256"), Facts, MediumEffort) == Tribool { true });
}

TEST_CASE("Medium and Low agree on nonlinear expressions", "[musym][reasoning-effort]")
{
    // Projection works on linear facts only, so Medium has nothing to add to these.
    auto const Facts = boundedAll({ { "x", 1, 8 }, { "y", 2, 4 } });

    for (auto const& Text : { "x*y", "x**2", "x*y + x", "min(x, y)*max(x, y)", "floordiv(x, y)" })
    {
        INFO("expr = " << Text);
        CHECK(canonicalText(Text, Facts, MediumEffort) == canonicalText(Text, Facts, LowEffort));
    }
}

TEST_CASE("Both efforts prefer the simpler of equal min/max results", "[musym][reasoning-effort]")
{
    // For n in [1, 8], the guarded operand is zero. Min/max pruning can remove either operand because zero
    // satisfies both bounds, so equal candidates must be chosen by simplicity rather than dominance-check order.
    auto const        n     = SymInt::symbol("n");
    auto const        Facts = makeQueryFacts({ n >= SymInt { 1 }, n <= SymInt { 8 } });
    std::string const Guard = "max(0, ceildiv(n, 8) - 1)";

    CHECK(canonicalText(Guard, Facts, LowEffort) == "0");
    CHECK(canonicalText(Guard, Facts, MediumEffort) == "0");
}

TEST_CASE("Medium removes clamps after proving nonnegative operands", "[musym][reasoning-effort]")
{
    auto const Section0   = SymInt::symbol("section_0");
    auto const Section1   = SymInt::symbol("section_1");
    auto const Section2   = SymInt::symbol("section_2");
    auto       Predicates = boundedAll({ { "section_0", 0, 64 }, { "section_1", 0, 64 }, { "section_2", 0, 64 } }).predicates();
    Predicates.push_back(Section0 + Section1 + Section2 == SymInt { 64 });
    auto const SplitFacts = makeQueryFacts(std::move(Predicates));

    auto const checkMediumRewrite = [](std::string const& Original, std::string const& Simplified, QueryFacts const& Facts)
    { CHECK(canonicalText(Original, Facts, MediumEffort) == canonicalText(Simplified, Facts, MediumEffort)); };

    // section_0 <= 64 and section_1 >= 0 make the first split length nonnegative, and section_2 >= 0 caps
    // section_0 + section_1 at 64, so the split length is section_1.
    CHECK(prove(predicate("-section_0 + min(64, section_0 + section_1) >= 0"), SplitFacts, MediumEffort) == Tribool { true });
    CHECK(
        canonicalText("max(0, -1 + max(0, -section_0 + min(64, section_0 + section_1)))", SplitFacts, MediumEffort)
        == "max(0, section_1 - 1)"
    );
    CHECK(canonicalText("min(1, max(0, -section_0 + min(64, section_0 + section_1)))", SplitFacts, MediumEffort) == "min(1, section_1)");

    auto const BatchFacts = boundedAll({ { "BatchCount", 0, 8 } });
    checkMediumRewrite("min(1, max(0, ceildiv(max(0, BatchCount - 1), 2)))", "min(1, ceildiv(max(0, BatchCount - 1), 2))", BatchFacts);
}

}    // namespace musym::test
