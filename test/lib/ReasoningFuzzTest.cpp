// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <expected>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <catch2/catch_all.hpp>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include "musym/Canonicalize.hpp"
#include "musym/Difference.hpp"
#include "musym/Prove.hpp"
#include "musym/RangeAnalysis.hpp"
#include "musym/ReasoningPolicy.hpp"
#include "musym/SymEnv.hpp"
#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"

#include "CoreAccess.hpp"
#include "FuzzModel.hpp"

// Check random expressions and reasoning queries against an independent integer evaluator.
//
// Enumerate a small box of symbol values and retain points satisfying the visible facts. Check proof, sign and bound
// answers on every retained point; sample points for value and rewrite checks. If any symbol lacks an upper bound,
// points outside the box may also satisfy the facts: a counterexample still disproves an answer, but agreement within
// the box cannot establish the answer for the full domain.
//
// Remove facts, reparent scopes or destroy leaf scopes between query rounds to detect stale cached answers.
//
// Each group of four cases uses two general arithmetic generators, one index arithmetic generator,
// and one index arithmetic generator with constant tile sizes and divisors. Split cases into FuzzSliceCount tests
// for parallel execution with ctest.
//
// Environment overrides, for longer runs and reproduction (numbers are decimal; a flag is off when empty or 0):
//     MUSYM_FUZZ_SEED   run seed (fixed default)
//     MUSYM_FUZZ_CASES  number of cases (default 180)
//     MUSYM_FUZZ_CASE   run only this case index, as printed by a failure
//     MUSYM_FUZZ_FIRST  first case index
//     MUSYM_FUZZ_REPORT write all failures to this file (the test log shows at most 25 per slice)
//     MUSYM_FUZZ_STATS  print how often each query was left undecided
//     MUSYM_FUZZ_MISSES write every undecided answer whose truth is the same at every point to this file, as
//                       query, expression, truth, facts, case index and run seed, tab-separated
//     MUSYM_FUZZ_THREAD_CASES  cases per thread in the concurrent test (default 20)
// Each slice writes the REPORT and MISSES files with its two-digit index appended (<file>.00 to <file>.63), so
// slices running in parallel do not overwrite each other. Concatenate them with: cat <file>.*

namespace musym::test
{

namespace
{

using namespace fuzz;

constexpr ReasoningPolicy LowEffort { .Effort = Efforts::Low };
constexpr ReasoningPolicy MediumEffort { .Effort = Efforts::Medium };
constexpr ReasoningPolicy HighEffort { .Effort = Efforts::High };
constexpr std::array      AllPolicies { LowEffort, MediumEffort, HighEffort };

constexpr std::uint64_t DefaultSeed        = 20261004;
constexpr std::size_t   DefaultCases       = 180;
constexpr std::size_t   MaxReportedFailure = 25;
constexpr std::size_t   MaxBoxPoints       = 3000;
// Limit substitution checks, which cost more than independent evaluation.
constexpr std::size_t SampledPoints  = 24;
constexpr std::size_t FuzzSliceCount = 64;

/// \brief Creates a tuple type of slice indices for Catch2 template test discovery.
template<std::size_t... SliceIndices>
std::tuple<std::integral_constant<std::size_t, SliceIndices>...> fuzzSliceTypes(std::index_sequence<SliceIndices...>);
using FuzzSliceTypes = decltype(fuzzSliceTypes(std::make_index_sequence<FuzzSliceCount> {}));

std::string toString(Signs S)
{
    switch (S)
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

std::string effortName(ReasoningPolicy const& Policy)
{
    switch (Policy.Effort)
    {
    case Efforts::Low: return "low";
    case Efforts::Medium: return "medium";
    case Efforts::High: return "high";
    }
    return "?";
}

std::string valueText(std::optional<Value> const& V)
{
    return V ? std::to_string(*V) : "no integer";
}

std::uint64_t caseSeed(std::uint64_t RunSeed, std::size_t Index)
{
    // splitmix64, so neighbouring indices give unrelated cases.
    std::uint64_t Z = RunSeed + 0x9e3779b97f4a7c15ULL * (Index + 1);
    Z               = (Z ^ (Z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    Z               = (Z ^ (Z >> 27U)) * 0x94d049bb133111ebULL;
    return Z ^ (Z >> 31U);
}

/// \brief FNV-1a, so seeds derived from check names are the same under every standard library.
std::uint64_t stableHash(std::string_view Text)
{
    std::uint64_t Hash = 0xcbf29ce484222325ULL;
    for (char const C : Text)
        Hash = (Hash ^ static_cast<unsigned char>(C)) * 0x100000001b3ULL;
    return Hash;
}

/// \brief The decimal value of environment variable \p Name; \c std::nullopt when unset or empty.
/// \throws std::invalid_argument if the value is not a decimal number that fits in 64 bits.
std::optional<std::uint64_t> environmentNumber(char const* Name)
{
    char const* const      Raw  = std::getenv(Name);
    std::string_view const Text = Raw != nullptr ? Raw : "";
    if (Text.empty())
        return std::nullopt;
    std::uint64_t Number    = 0;
    auto const [End, Error] = std::from_chars(Text.data(), Text.data() + Text.size(), Number);
    if (Error != std::errc {} || End != Text.data() + Text.size())
        throw std::invalid_argument(fmt::format("{}={} is not a decimal number", Name, Text));
    return Number;
}

/// \brief Whether environment variable \p Name is set to anything but empty or \c 0.
bool environmentFlag(char const* Name)
{
    char const* const Text = std::getenv(Name);
    return Text != nullptr && std::string_view { Text } != "" && std::string_view { Text } != "0";
}

/// \brief Returns the case range [first, end) for slice \p Slice.
///
/// Split \c MUSYM_FUZZ_CASES cases starting at \c MUSYM_FUZZ_FIRST into \c FuzzSliceCount slices.
/// Slice sizes differ by at most one case. \c MUSYM_FUZZ_CASE selects a single case in the last slice; the rest are empty.
std::pair<std::size_t, std::size_t> sliceRange(std::size_t Slice)
{
    std::size_t First = environmentNumber("MUSYM_FUZZ_FIRST").value_or(0);
    std::size_t Cases = environmentNumber("MUSYM_FUZZ_CASES").value_or(DefaultCases);
    if (auto const Only = environmentNumber("MUSYM_FUZZ_CASE"))
    {
        First = *Only;
        Cases = 1;
    }
    return { First + Cases * Slice / FuzzSliceCount, First + Cases * (Slice + 1) / FuzzSliceCount };
}

/// \brief Decided and undecided answers per query, across all cases of a run.
using QueryStats = std::map<std::string, std::pair<std::size_t, std::size_t>>;

/// \brief Query answers of each case in order, keyed by case index.
using AnswerLog = std::map<std::size_t, std::vector<std::string>>;

struct RunState
{
    std::uint64_t            Seed;
    std::vector<std::string> Failures;
    QueryStats               Stats;
    // Repeat each case's queries after clearing caches. Concurrent tests clear caches in a separate thread instead.
    bool ClearCaches = true;
    // Query answers per case, for comparison across threads.
    std::optional<AnswerLog> Answers = std::nullopt;
    // Undecided queries with a definite answer across the enumerated domain.
    std::vector<std::string> Misses = {};
};

/// \brief Whether \p Values has a value at every point.
template<typename T>
bool allDefined(std::vector<std::optional<T>> const& Values)
{
    return std::ranges::all_of(Values, [](auto const& V) { return V.has_value(); });
}

class FuzzCase
{
public:
    FuzzCase(RunState& Run, std::size_t Index) : mRun(Run), mIndex(Index), mSeed(caseSeed(Run.Seed, Index)), mGen(mSeed)
    {
        createSymbols();
        createScopes();
        createFacts();
    }

    FuzzCase(FuzzCase const&)            = delete;
    FuzzCase& operator=(FuzzCase const&) = delete;

    void run()
    {
        for (int I = 0; I < 2; ++I)
        {
            beginStep();
            checkWideArithmetic(mGen.wideTerm(3));
        }

        std::vector<std::pair<Formula, std::size_t>> QueriedFormulas;
        for (int I = 0; I < 3; ++I)
        {
            beginStep();
            Term const        T     = mGen.term(mNames.size(), 3, true);
            std::size_t const Scope = randomScope();
            checkValues(T);
            checkExpression(T, Scope);
        }
        for (int I = 0; I < 3; ++I)
        {
            beginStep();
            Formula const     F     = mGen.formula(mNames.size(), 2, true);
            std::size_t const Scope = randomScope();
            checkFormula(F, Scope);
            QueriedFormulas.emplace_back(F, Scope);
        }
        checkEnvironment();

        beginStep();
        if (!changeFactsAndScopes())
            return;
        checkEnvironment();

        // Repeat queries after changing the facts to detect stale cached answers.
        // Each formula gets its own step, so the checks of different formulas draw different numbers.
        for (auto const& [F, Scope] : QueriedFormulas)
        {
            beginStep();
            if (!mScopes[Scope].Destroyed)
                checkFormula(F, Scope);
        }
        // Sequence random draws explicitly so cases replay despite unspecified argument evaluation order.
        beginStep();
        Term const        T     = mGen.term(mNames.size(), 3, true);
        std::size_t const Scope = randomScope();
        checkExpression(T, Scope);
        if (mRun.ClearCaches)
            checkCacheIndependence(QueriedFormulas);
    }

private:
    struct ScopeModel
    {
        std::size_t Parent;
        ScopeId     Id;
        bool        Destroyed = false;
    };

    struct FactModel
    {
        Formula      Fact;
        SymPredicate Predicate;
        std::size_t  Scope;
        bool         Transient;
    };

    // --- Setup ------------------------------------------------------------------------------------------------------

    void createSymbols()
    {
        static constexpr char const* Pool[] = { "a", "b", "c", "N", "T", "i0", "j", "x_1" };
        std::size_t const            Count  = static_cast<std::size_t>(mGen.percent(30) ? mGen.between(4, 5) : mGen.between(1, 3));
        std::vector<std::string>     Names { std::begin(Pool), std::end(Pool) };
        for (std::size_t I = 0; I < Count; ++I)
        {
            auto const Pick = static_cast<std::size_t>(mGen.between(0, static_cast<Value>(Names.size()) - 1));
            mNames.push_back(Names[Pick]);
            Names.erase(Names.begin() + static_cast<std::ptrdiff_t>(Pick));
        }

        std::vector<Value> Widths;
        for (std::size_t I = 0; I < Count; ++I)
            Widths.push_back(mGen.between(0, 12));
        auto const Points = [&]
        {
            std::size_t P = 1;
            for (Value const W : Widths)
                P *= static_cast<std::size_t>(W + 1);
            return P;
        };
        while (Points() > MaxBoxPoints)
        {
            auto const Widest = std::ranges::max_element(Widths);
            *Widest /= 2;
        }

        // Treat a lone symbol as a size to keep index arithmetic mode enabled.
        bool const        IndexArithmetic = mIndex % 4 >= 2;
        std::size_t const Sizes           = !IndexArithmetic ? 0 : Count == 1 ? 1 : std::min<std::size_t>(2, Count - 1);
        for (std::size_t I = 0; I < Count; ++I)
        {
            // Compiler symbols are mostly sizes and indices, so ranges often start at 0 or 1.
            Value const Lo = IndexArithmetic ? (I < Sizes ? 1 : 0) : (mGen.percent(40) ? mGen.between(0, 1) : mGen.between(-6, 4));
            mBounds.emplace_back(Lo, Lo + Widths[I]);
            mHasUpperBounds.push_back(IndexArithmetic || !mGen.percent(12));
        }
        if (IndexArithmetic)
            mGen.restrictToIndexArithmetic(Sizes, mIndex % 4 == 3);
        mHasMissingUpperBounds = std::ranges::find(mHasUpperBounds, false) != mHasUpperBounds.end();

        Point At(Count);
        enumerateBox(At, 0);
    }

    void enumerateBox(Point& At, std::size_t Symbol)
    {
        if (Symbol == At.size())
        {
            mBox.push_back(At);
            return;
        }
        for (Value V = mBounds[Symbol].first; V <= mBounds[Symbol].second; ++V)
        {
            At[Symbol] = V;
            enumerateBox(At, Symbol + 1);
        }
    }

    void createScopes()
    {
        mScopes.push_back({ 0, mEnv.rootScope() });
        for (Value I = mGen.between(0, 2); I > 0; --I)
        {
            auto const Parent = static_cast<std::size_t>(mGen.between(0, static_cast<Value>(mScopes.size()) - 1));
            mScopes.push_back({ Parent, mEnv.createScope(mScopes[Parent].Id) });
        }
    }

    void createFacts()
    {
        for (std::size_t I = 0; I < mNames.size(); ++I)
        {
            auto const       Symbol = SymInt::symbol(mNames[I]);
            SymPredicateList Bounds { Symbol >= SymInt { mBounds[I].first } };
            if (mHasUpperBounds[I])
                Bounds.push_back(Symbol <= SymInt { mBounds[I].second });
            for (auto const& Bound : Bounds)
            {
                mEnv.addPredicate(mEnv.rootScope(), Bound);
                mRootFacts.push_back(Bound);
            }
        }

        auto const Extra = mGen.between(0, 3);
        for (Value I = 0; I <= Extra; ++I)
        {
            bool const Transient = I == Extra;
            if (Transient && !mGen.percent(30))
                break;
            // Add loop guard facts in the body scope, as a compiler does for a loop.
            std::size_t const Scope = randomScope();
            for (auto& Fact : generateFacts())
                addFact(std::move(Fact), Scope, Transient);
        }
    }

    /// \brief One fact, or the pair of bounds a loop guard states.
    std::vector<Formula> generateFacts()
    {
        std::size_t const Symbols = mNames.size();
        auto const        Choice  = mGen.between(0, 99);
        if (Choice < 20)
        {
            // Alignment fact: symbol modulo modulus equals remainder.
            Formula     Fact;
            Value const Modulus = mGen.between(2, 4);
            Fact.Relation       = Relations::Equal;
            Fact.Lhs            = node(Ops::ModuloSize, { mGen.symbol(Symbols), constantTerm(Modulus) });
            Fact.Rhs            = constantTerm(mGen.between(0, Modulus - 1));
            return { Fact };
        }
        if (Choice < 40 && Symbols >= 2)
        {
            // Loop guard: 0 <= c < bound, with a tile count or clamped extent as the bound.
            // Any symbol may be a tile size; addFact rejects bounds undefined at any box point.
            Term const Counter = mGen.symbol(Symbols);
            Formula    Lower;
            Lower.Relation = Relations::GreaterEqual;
            Lower.Lhs      = Counter;
            Lower.Rhs      = constantTerm(0);
            Formula Upper;
            Upper.Relation = Relations::Less;
            Upper.Lhs      = Counter;
            Upper.Rhs      = mGen.percent(60) ? mGen.indexPattern(Symbols, true) : mGen.term(Symbols, 1, false);
            return { Lower, Upper };
        }
        if (Choice < 55 && Symbols >= 2)
        {
            // Offset definition: s1 == s0 + n.
            Formula Fact;
            Fact.Relation = Relations::Equal;
            Fact.Lhs      = mGen.symbol(Symbols);
            Fact.Rhs      = node(Ops::Add, { mGen.symbol(Symbols), mGen.leaf(Symbols) });
            return { Fact };
        }
        return { mGen.relation(Symbols, 1, false) };
    }

    void addFact(Formula Fact, std::size_t Scope, bool Transient)
    {
        // Accept only facts that evaluate to true or false at every box point.
        if (std::ranges::any_of(mBox, [&](Point const& At) { return !evaluate(Fact, At).has_value(); }))
            return;
        std::optional<SymPredicate> Built;
        try
        {
            Built = toSymPredicate(Fact, mNames);
        }
        catch (std::exception const&)
        {
            return;
        }
        // A generated relation can fold to a constant, which SymEnv ignores when true and rejects when false.
        if (Built->freeSymbols().empty())
            return;

        if (Transient)
        {
            if (!mProvenance)
                mProvenance.emplace(mEnv.createProvenance(mScopes[Scope].Id));
            mEnv.addPredicate(*mProvenance, *Built);
        }
        else
            mEnv.addPredicate(mScopes[Scope].Id, *Built);
        mFacts.push_back({ std::move(Fact), std::move(*Built), Scope, Transient });
    }

    std::size_t randomScope()
    {
        std::vector<std::size_t> Live;
        for (std::size_t S = 0; S < mScopes.size(); ++S)
            if (!mScopes[S].Destroyed)
                Live.push_back(S);
        return Live[static_cast<std::size_t>(mGen.between(0, static_cast<Value>(Live.size()) - 1))];
    }

    /// \brief Removes transient facts and may reparent or destroy a scope; returns whether anything changed.
    bool changeFactsAndScopes()
    {
        bool Changed = false;
        if (mProvenance)
        {
            mEnv.removeFactsOf(*mProvenance);
            std::vector<std::string> Removed;
            for (auto const& Fact : mFacts)
                if (Fact.Transient)
                    Removed.push_back(fmt::format("[scope {}] {}", Fact.Scope, Fact.Predicate.toString()));
            mChanges.push_back(fmt::format("transient facts removed: {}", fmt::join(Removed, "; ")));
            std::erase_if(mFacts, [](FactModel const& Fact) { return Fact.Transient; });
            mProvenance.reset();
            Changed = true;
        }

        if (mScopes.size() > 1 && mGen.percent(40))
        {
            auto const               Moved = static_cast<std::size_t>(mGen.between(1, static_cast<Value>(mScopes.size()) - 1));
            std::vector<std::size_t> Targets;
            for (std::size_t S = 0; S < mScopes.size(); ++S)
                if (S != mScopes[Moved].Parent && !isWithin(S, Moved))
                    Targets.push_back(S);
            if (!Targets.empty())
            {
                auto const Target = Targets[static_cast<std::size_t>(mGen.between(0, static_cast<Value>(Targets.size()) - 1))];
                mEnv.reparentScope(mScopes[Moved].Id, mScopes[Target].Id);
                mScopes[Moved].Parent = Target;
                mChanges.push_back(fmt::format("scope {} moved under scope {}", Moved, Target));
                Changed = true;
            }
        }

        // Destroy a leaf scope with its facts; queries continue from the scopes that remain.
        if (mGen.percent(25))
        {
            std::vector<std::size_t> Leaves;
            for (std::size_t S = 1; S < mScopes.size(); ++S)
                if (!mScopes[S].Destroyed
                    && std::ranges::none_of(
                        mScopes, [&](ScopeModel const& Other) { return !Other.Destroyed && &Other != &mScopes[S] && Other.Parent == S; }
                    ))
                    Leaves.push_back(S);
            if (!Leaves.empty())
            {
                auto const Leaf = Leaves[static_cast<std::size_t>(mGen.between(0, static_cast<Value>(Leaves.size()) - 1))];
                mEnv.destroyScope(mScopes[Leaf].Id);
                mScopes[Leaf].Destroyed = true;
                std::erase_if(mFacts, [&](FactModel const& Fact) { return Fact.Scope == Leaf; });
                mChanges.push_back(fmt::format("scope {} destroyed", Leaf));
                Changed = true;
            }
        }

        if (Changed)
        {
            mSatisfying.clear();
            mProofAnswers.clear();    // Discard answers based on the previous facts.
        }
        return Changed;
    }

    /// \brief Whether \p Scope is \p Ancestor or lies below it.
    bool isWithin(std::size_t Scope, std::size_t Ancestor) const
    {
        for (std::size_t S = Scope;; S = mScopes[S].Parent)
        {
            if (S == Ancestor)
                return true;
            if (S == 0)
                return false;
        }
    }

    /// \brief The box points satisfying every fact visible from \p Scope.
    std::vector<Point> const& satisfying(std::size_t Scope)
    {
        if (auto const It = mSatisfying.find(Scope); It != mSatisfying.end())
            return It->second;

        std::vector<Point> Points;
        for (auto const& At : mBox)
        {
            bool Holds = true;
            for (auto const& Fact : mFacts)
                if (isWithin(Scope, Fact.Scope) && evaluate(Fact.Fact, At) != std::optional<bool> { true })
                {
                    Holds = false;
                    break;
                }
            if (Holds)
                Points.push_back(At);
        }
        return mSatisfying.emplace(Scope, std::move(Points)).first->second;
    }

    /// \brief Samples up to \c SampledPoints evenly spaced entries from \p Points, plus the last entry if needed.
    static std::vector<Point const*> sample(std::vector<Point> const& Points)
    {
        std::vector<Point const*> Sampled;
        if (Points.empty())
            return Sampled;
        std::size_t const Step = (Points.size() + SampledPoints - 1) / SampledPoints;
        for (std::size_t I = 0; I < Points.size(); I += Step)
            Sampled.push_back(&Points[I]);
        if (Sampled.back() != &Points.back())
            Sampled.push_back(&Points.back());
        return Sampled;
    }

    // --- Reporting --------------------------------------------------------------------------------------------------

    std::string pointText(Point const& At) const
    {
        std::vector<std::string> Parts;
        for (std::size_t I = 0; I < mNames.size(); ++I)
            Parts.push_back(fmt::format("{}={}", mNames[I], At[I]));
        return fmt::format("{}", fmt::join(Parts, ", "));
    }

    void fail(std::string const& Check, std::string const& Detail, std::optional<std::size_t> Scope = std::nullopt)
    {
        std::vector<std::string> Root;
        for (auto const& Fact : mRootFacts)
            Root.push_back(Fact.toString());
        std::vector<std::string> Scoped;
        for (auto const& Fact : mFacts)
            Scoped.push_back(fmt::format("[scope {}{}] {}", Fact.Scope, Fact.Transient ? ", transient" : "", Fact.Predicate.toString()));
        std::vector<std::string> Parents;
        for (std::size_t S = 1; S < mScopes.size(); ++S)
            Parents.push_back(fmt::format("{}->{}", S, mScopes[S].Parent));

        mRun.Failures.push_back(
            fmt::format(
                "{}: {}\n  reproduce: MUSYM_FUZZ_SEED={} MUSYM_FUZZ_CASE={}\n  root facts: {}\n  scoped facts: {}\n"
                "  scopes (child->parent): {}{}{}{}",
                Check,
                Detail,
                mRun.Seed,
                mIndex,
                fmt::join(Root, " & "),
                Scoped.empty() ? "none" : fmt::format("{}", fmt::join(Scoped, "; ")),
                Parents.empty() ? "root only" : fmt::format("{}", fmt::join(Parents, ", ")),
                Scope ? fmt::format("\n  queried from scope {}, {} satisfying points", *Scope, satisfying(*Scope).size()) : "",
                mChanges.empty() ? "" : fmt::format("\n  changes before the query: {}", fmt::join(mChanges, "; ")),
                mHasMissingUpperBounds ? "\n  some symbols have no upper bound; points come from a box" : ""
            )
        );
    }

    // --- Random streams ---------------------------------------------------------------------------------------------
    //
    // Whether a check draws, and how much, can depend on musym: a construction that folds to a constant or
    // throws ends a check early. One shared sequence would then hand every later step different numbers, so a change
    // in the library would change the questions, and miss logs of two versions could not be compared. Each step of
    // run() and each check therefore draws from its own sequence, seeded from the case, the step and the check name.

    /// \brief Starts the next step of run() on a sequence of its own.
    void beginStep()
    {
        ++mStep;
        mGen.reseed(caseSeed(mSeed, mStep));
    }

    /// \brief Runs \p Call on a sequence of its own, reporting an exception as a failure of \p Check.
    template<typename CallT>
    void guarded(std::string const& Check, std::string const& Query, CallT const& Call, std::optional<std::size_t> Scope = std::nullopt)
    {
        mGen.reseed(caseSeed(mSeed ^ stableHash(Check), mStep));
        try
        {
            Call();
        }
        catch (std::exception const& Error)
        {
            fail(Check, fmt::format("'{}' threw: {}", Query, Error.what()), Scope);
        }
    }

    /// \brief Records an undecided query with answer \p Truth across the enumerated domain.
    void miss(std::string const& Query, std::string const& Text, std::string const& Truth, std::size_t Scope)
    {
        if (mHasMissingUpperBounds)
            return;    // Missing upper bounds prevent checking the full domain.
        std::vector<std::string> Facts;
        for (auto const& Fact : mRootFacts)
            Facts.push_back(Fact.toString());
        for (auto const& Fact : mFacts)
            if (isWithin(Scope, Fact.Scope))
                Facts.push_back(Fact.Predicate.toString());
        mRun.Misses.push_back(fmt::format("{}\t{}\t{}\t{}\t{}\t{}", Query, Text, Truth, fmt::join(Facts, " & "), mIndex, mRun.Seed));
    }

    /// \brief Counts a query answer and optionally appends it to the answer log.
    void count(std::string const& Query, bool Undecided, std::string_view Answer)
    {
        if (mRun.Answers)
            (*mRun.Answers)[mIndex].push_back(fmt::format("{} {}", Query, Answer));
        auto& [Total, UndecidedCount] = mRun.Stats[Query];
        ++Total;
        UndecidedCount += Undecided ? 1 : 0;
    }

    // --- Environment checks -----------------------------------------------------------------------------------------

    /// \brief Prints registered facts in \c SymEnv::toString format, deduplicated within each scope.
    std::string expectedEnvironmentText() const
    {
        std::set<std::pair<std::size_t, std::string>> Registered;
        for (auto const& Fact : mRootFacts)
            Registered.emplace(0, Fact.toString());
        for (auto const& Fact : mFacts)
            Registered.emplace(Fact.Scope, Fact.Predicate.toString());
        std::vector<std::string> Predicates;
        for (auto const& [Scope, Text] : Registered)
            Predicates.push_back(Text);
        std::ranges::sort(Predicates);
        return fmt::format("{{ {} }}", fmt::join(Predicates, ", "));
    }

    /// \brief Checks the printed facts.
    void checkEnvironment()
    {
        guarded(
            "environment",
            "SymEnv",
            [&]
            {
                std::string const Printed = mEnv.toString();
                if (std::string const Expected = expectedEnvironmentText(); Printed != Expected)
                    fail("environment/toString", fmt::format("prints {}\n  but the case registered {}", Printed, Expected));
            }
        );
    }

    // --- Value checks without facts ---------------------------------------------------------------------------------

    void checkValues(Term const& T)
    {
        std::optional<SymInt> Built;
        try
        {
            Built = toSymInt(T, mNames);
        }
        catch (std::exception const&)
        {
            return;    // Construction may fold a divisor to zero; reasoning checks validate construction separately.
        }
        SymInt const&     Expr = *Built;
        std::string const Text = Expr.toString();
        auto const        Box  = sample(mBox);

        auto const modelValueAt = [&](Point const& At) { return evaluate(T, At); };
        // Every sampled point where the generated term is defined must give musym's form the same value.
        auto const agrees = [&](std::string const& Check, SymInt const& Form, std::string const& What)
        {
            for (auto const* At : Box)
            {
                auto const Expected = modelValueAt(*At);
                if (!Expected)
                    continue;
                if (auto const Actual = substitutedValue(Form, *At, mNames); Actual != Expected)
                {
                    fail(
                        Check,
                        fmt::format(
                            "{} built as '{}', {} '{}', at {} is {} but evaluates to {}",
                            termText(T, mNames),
                            Text,
                            What,
                            Form.toString(),
                            pointText(*At),
                            *Expected,
                            valueText(Actual)
                        )
                    );
                    return false;
                }
            }
            return true;
        };

        guarded(
            "values/construction",
            Text,
            [&]
            {
                if (!agrees("values/construction", Expr, "itself"))
                    return;

                SymInt const Again = toSymInt(T, mNames);
                if (!structurallyEqual(Expr, Again) || SymIntHash {}(Expr) != SymIntHash {}(Again))
                    fail(
                        "values/construction",
                        fmt::format("building {} twice gave '{}' and '{}'", termText(T, mNames), Text, Again.toString())
                    );
            }
        );

        guarded("values/freeSymbols", Text, [&] { checkFreeSymbols(T, Expr); });
        guarded("values/structurallyEqual", Text, [&] { checkStructuralEquality(T, Expr); });
        guarded("values/substitute", Text, [&] { checkSubstitution(T, Expr); });
        guarded("values/substitute(term key)", Text, [&] { checkTermKeySubstitution(T, Expr); });
        guarded("values/rename", Text, [&] { checkRenaming(Expr); });
        checkTextRoundTrips("values", Expr, agrees);
    }

    /// \brief Checks that text printed with and without a symbol renderer preserves values and remains stable after
    ///        parsing and printing.
    /// \param Check  Prefix of the check names.
    /// \param agrees Reports value mismatches at sampled points and returns false on mismatch.
    template<typename FormT, typename AgreesT>
    void checkTextRoundTrips(std::string const& Check, FormT const& Built, AgreesT const& agrees)
    {
        std::string const Text       = Built.toString();
        std::string const ParseCheck = Check + "/parse";
        guarded(
            ParseCheck,
            Text,
            [&]
            {
                auto const Parsed = FormT::parse(Text);
                if (!Parsed)
                {
                    fail(ParseCheck, fmt::format("'{}' does not parse back", Text));
                    return;
                }
                if (!agrees(ParseCheck, *Parsed, "parsed from its text as"))
                    return;
                if (Parsed->toString() != Text)
                    fail(ParseCheck, fmt::format("'{}' parses to '{}', which prints differently", Text, Parsed->toString()));
            }
        );
        std::string const RenderedCheck = Check + "/renderedString";
        guarded(
            RenderedCheck,
            Text,
            [&]
            {
                auto const        Identity = [](std::string const& Name) { return Name; };
                std::string const Rendered = Built.toString(Identity);
                auto const        Parsed   = FormT::parse(Rendered);
                if (!Parsed)
                {
                    fail(RenderedCheck, fmt::format("'{}' printed as '{}', which does not parse", Text, Rendered));
                    return;
                }
                if (!agrees(RenderedCheck, *Parsed, "printed and parsed as"))
                    return;
                if (std::string const Again = Parsed->toString(Identity); Again != Rendered)
                    fail(RenderedCheck, fmt::format("'{}' printed as '{}' reprints as '{}'", Text, Rendered, Again));
            }
        );
    }

    void checkFreeSymbols(Term const& T, SymInt const& Expr)
    {
        SymbolSet const Free = Expr.freeSymbols();
        if (Expr.isStatic() != Free.empty())
            fail(
                "values/freeSymbols",
                fmt::format("'{}' has free symbols {{{}}} but isStatic() is {}", Expr.toString(), fmt::join(Free, ", "), Expr.isStatic())
            );

        for (std::size_t I = 0; I < mNames.size(); ++I)
        {
            bool const Named = mentions(T, I);
            if (!Named && Free.contains(mNames[I]))
                fail(
                    "values/freeSymbols",
                    fmt::format("'{}' reports free symbol {} that {} never names", Expr.toString(), mNames[I], termText(T, mNames))
                );
            if (!Named || Free.contains(mNames[I]))
                continue;
            // A symbol simplified away must not affect the value.
            for (auto const* At : sample(mBox))
            {
                auto const Base = evaluate(T, *At);
                if (!Base)
                    continue;
                Point Moved = *At;
                for (Value V = mBounds[I].first; V <= mBounds[I].second; ++V)
                {
                    Moved[I]         = V;
                    auto const Other = evaluate(T, Moved);
                    if (Other && *Other != *Base)
                    {
                        fail(
                            "values/freeSymbols",
                            fmt::format(
                                "'{}' dropped {} from {}, whose value at {} is {} but at {} is {}",
                                Expr.toString(),
                                mNames[I],
                                termText(T, mNames),
                                pointText(*At),
                                *Base,
                                pointText(Moved),
                                *Other
                            )
                        );
                        return;
                    }
                }
            }
        }

        if (Expr.isStatic())
        {
            auto const Exact = Expr.evaluateExact();
            for (auto const& At : mBox)
                if (auto const Expected = evaluate(T, At))
                {
                    if (!Exact || *Exact != *Expected)
                        fail(
                            "values/freeSymbols",
                            fmt::format(
                                "static '{}' from {} is {} but evaluateExact gives {}",
                                Expr.toString(),
                                termText(T, mNames),
                                *Expected,
                                Exact ? std::to_string(*Exact) : "an error"
                            )
                        );
                    else if (Expr.literalInt64() && *Expr.literalInt64() != *Expected)
                        fail(
                            "values/freeSymbols",
                            fmt::format("static '{}' is {} but literalInt64 gives {}", Expr.toString(), *Expected, *Expr.literalInt64())
                        );
                    break;
                }
        }
    }

    void checkStructuralEquality(Term const& T, SymInt const& Expr)
    {
        Term const V = mGen.variant(T, mNames.size());
        SymInt     Other;
        try
        {
            Other = toSymInt(V, mNames);
        }
        catch (std::exception const&)
        {
            return;
        }
        if (!structurallyEqual(Expr, Other))
            return;
        if (SymIntHash {}(Expr) != SymIntHash {}(Other))
            fail(
                "values/structurallyEqual",
                fmt::format("'{}' and '{}' are structurally equal but hash differently", Expr.toString(), Other.toString())
            );
        for (auto const& At : mBox)
        {
            auto const L = evaluate(T, At);
            auto const R = evaluate(V, At);
            if (L && R && *L != *R)
            {
                fail(
                    "values/structurallyEqual",
                    fmt::format(
                        "{} and {} build structurally equal ('{}') but differ at {}: {} vs {}",
                        termText(T, mNames),
                        termText(V, mNames),
                        Expr.toString(),
                        pointText(At),
                        *L,
                        *R
                    )
                );
                return;
            }
        }
    }

    void checkSubstitution(Term const& T, SymInt const& Expr)
    {
        // Replace selected symbols with small terms over the same symbols.
        std::vector<std::optional<Term>> Replacements(mNames.size());
        SymIntSubstitutionMap            Mapping;
        for (std::size_t I = 0; I < mNames.size(); ++I)
            if (mGen.percent(60))
            {
                Replacements[I] = mGen.percent(30) ? mGen.constant(false) : mGen.term(mNames.size(), 1, false);
                Mapping.emplace(SymInt::symbol(mNames[I]), toSymInt(*Replacements[I], mNames));
            }
        if (Mapping.empty())
            return;

        // Evaluate replacements at the original point, then evaluate the term at the substituted point.
        auto const substitutedAt = [&](Point const& At) -> std::optional<Value>
        {
            Point SubstitutedPoint = At;
            for (std::size_t I = 0; I < mNames.size(); ++I)
                if (Replacements[I])
                {
                    auto const V = evaluate(*Replacements[I], At);
                    if (!V)
                        return std::nullopt;
                    SubstitutedPoint[I] = *V;
                }
            return evaluate(T, SubstitutedPoint);
        };

        // Substitution throws std::domain_error if a replacement makes a divisor zero, and std::overflow_error if the result
        // needs a literal or coefficient beyond int64, which the evaluator cannot predict; other exceptions fail in guarded().
        std::optional<SymInt> Result;
        try
        {
            Result = substitute(Expr, Mapping);
        }
        catch (std::overflow_error const&)
        {
            return;
        }
        catch (std::domain_error const& Error)
        {
            for (auto const* At : sample(mBox))
                if (substitutedAt(*At))
                {
                    fail(
                        "values/substitute",
                        fmt::format(
                            "'{}' under {} threw although it is defined at {}: {}",
                            Expr.toString(),
                            musym::toString(Mapping),
                            pointText(*At),
                            Error.what()
                        )
                    );
                    return;
                }
            return;
        }
        SymInt const& Substituted = *Result;
        for (auto const* At : sample(mBox))
        {
            auto const Expected = substitutedAt(*At);
            if (!Expected)
                continue;
            if (auto const Actual = substitutedValue(Substituted, *At, mNames); Actual != Expected)
            {
                fail(
                    "values/substitute",
                    fmt::format(
                        "'{}' under {} became '{}', which at {} is {} instead of {}",
                        Expr.toString(),
                        musym::toString(Mapping),
                        Substituted.toString(),
                        pointText(*At),
                        valueText(Actual),
                        *Expected
                    )
                );
                return;
            }
        }
    }

    /// \brief Replaces a subterm of \p T with a fresh symbol and checks values using the subterm's value for that symbol.
    void checkTermKeySubstitution(Term const& T, SymInt const& Expr)
    {
        std::vector<Term const*> Inner;
        auto const               collect = [&](auto const& Self, Term const& Of) -> void
        {
            if (!Of.Operands.empty())
                Inner.push_back(&Of);
            for (auto const& Operand : Of.Operands)
                Self(Self, Operand);
        };
        collect(collect, T);
        if (Inner.empty())
            return;
        Term const&  Key   = *Inner[static_cast<std::size_t>(mGen.between(0, static_cast<Value>(Inner.size()) - 1))];
        SymInt const Built = toSymInt(Key, mNames);
        if (Built.isStatic())
            return;

        // Check structural subterm replacement, as callers use it.
        SymInt const Replaced = substitute(Expr, { { Built, SymInt::symbol("w") } });
        if (structurallyEqual(Replaced, Expr))
            return;

        SymbolNames Extended = mNames;
        Extended.push_back("w");
        for (auto const* At : sample(mBox))
        {
            auto const Expected = evaluate(T, *At);
            auto const KeyValue = evaluate(Key, *At);
            if (!Expected || !KeyValue)
                continue;
            Point ExtendedPoint = *At;
            ExtendedPoint.push_back(*KeyValue);
            if (auto const Actual = substitutedValue(Replaced, ExtendedPoint, Extended); Actual != Expected)
            {
                fail(
                    "values/substitute(term key)",
                    fmt::format(
                        "'{}' with '{}' replaced by w became '{}', which at {}, w={} is {} instead of {}",
                        Expr.toString(),
                        Built.toString(),
                        Replaced.toString(),
                        pointText(*At),
                        *KeyValue,
                        valueText(Actual),
                        *Expected
                    )
                );
                return;
            }
        }
    }

    void checkPredicateSubstitution(Formula const& F, SymPredicate const& Predicate)
    {
        std::vector<std::optional<Term>> Replacements(mNames.size());
        SymIntSubstitutionMap            Mapping;
        for (std::size_t I = 0; I < mNames.size(); ++I)
            if (mGen.percent(50))
            {
                Replacements[I] = mGen.term(mNames.size(), 1, false);
                Mapping.emplace(SymInt::symbol(mNames[I]), toSymInt(*Replacements[I], mNames));
            }
        if (Mapping.empty())
            return;

        // Evaluate each replacement, then evaluate the formula at the resulting point.
        auto const substitutedAt = [&](Point const& At) -> std::optional<bool>
        {
            Point SubstitutedPoint = At;
            for (std::size_t I = 0; I < mNames.size(); ++I)
                if (Replacements[I])
                {
                    auto const V = evaluate(*Replacements[I], At);
                    if (!V)
                        return std::nullopt;
                    SubstitutedPoint[I] = *V;
                }
            return evaluate(F, SubstitutedPoint);
        };

        std::optional<SymPredicate> Result;
        try
        {
            Result = substitute(Predicate, Mapping);
        }
        catch (std::overflow_error const&)
        {
            return;    // A literal or coefficient beyond int64, as in checkSubstitution.
        }
        catch (std::domain_error const& Error)
        {
            // Reject std::domain_error if the substituted predicate is defined at any sampled point.
            for (auto const* At : sample(mBox))
                if (substitutedAt(*At))
                {
                    fail(
                        "values/predicate",
                        fmt::format(
                            "'{}' under {} threw although it is defined at {}: {}",
                            Predicate.toString(),
                            musym::toString(Mapping),
                            pointText(*At),
                            Error.what()
                        )
                    );
                    return;
                }
            return;
        }
        for (auto const* At : sample(mBox))
        {
            auto const Expected = substitutedAt(*At);
            if (!Expected)
                continue;
            if (auto const Actual = substitutedTruth(*Result, *At, mNames); Actual != Expected)
            {
                fail(
                    "values/predicate",
                    fmt::format(
                        "'{}' under {} became '{}', which at {} is {} instead of {}",
                        Predicate.toString(),
                        musym::toString(Mapping),
                        Result->toString(),
                        pointText(*At),
                        Actual ? (*Actual ? "true" : "false") : "no constant",
                        *Expected
                    )
                );
                return;
            }
        }
    }

    /// \brief Symbol-free arithmetic near the int64 limits: a built value must be exact, never wrapped.
    ///
    /// Construction throws \c std::overflow_error only when some subterm lies outside the core's literal range, and
    /// \c std::domain_error only for a zero divisor.
    void checkWideArithmetic(Term const& T)
    {
        auto const            Expected = evaluateWide(T);
        auto const            Hazards  = wideHazards(T);
        std::optional<SymInt> Built;
        try
        {
            Built = toSymInt(T, mNames);
        }
        catch (std::overflow_error const& Error)
        {
            if (!Hazards.BeyondLiteralRange)
                fail(
                    "values/bigArithmetic",
                    fmt::format("{} stays within the literal range but failed to build: {}", termText(T, mNames), Error.what())
                );
            return;
        }
        catch (std::domain_error const& Error)
        {
            if (!Hazards.ZeroDivisor)
                fail(
                    "values/bigArithmetic", fmt::format("{} divides by no zero but failed to build: {}", termText(T, mNames), Error.what())
                );
            return;
        }
        catch (std::exception const& Error)
        {
            fail("values/bigArithmetic", fmt::format("{} failed to build: {}", termText(T, mNames), Error.what()));
            return;
        }
        if (!Expected)
        {
            fail("values/bigArithmetic", fmt::format("{} is undefined but built as '{}'", termText(T, mNames), Built->toString()));
            return;
        }

        std::string const Want  = fmt::format("{}", *Expected);
        auto const        Exact = Built->evaluateExact();
        if (!Exact || std::to_string(*Exact) != Want)
        {
            fail(
                "values/bigArithmetic",
                fmt::format(
                    "{} is {} but built as '{}', which evaluates to {}",
                    termText(T, mNames),
                    Want,
                    Built->toString(),
                    Exact ? std::to_string(*Exact) : "an error"
                )
            );
            return;
        }
        bool const Fits = *Expected >= std::numeric_limits<Value>::min() && *Expected <= std::numeric_limits<Value>::max();
        if (Built->literalInt64().has_value() != Fits || (Fits && *Built->literalInt64() != static_cast<Value>(*Expected)))
            fail(
                "values/bigArithmetic",
                fmt::format(
                    "{} is {} but literalInt64 gives {}",
                    termText(T, mNames),
                    Want,
                    Built->literalInt64() ? std::to_string(*Built->literalInt64()) : "nothing"
                )
            );
        if (!Built->isIntegerLiteral())
            fail("values/bigArithmetic", fmt::format("{} built as '{}' is not an integer literal", termText(T, mNames), Built->toString()));
    }

    void checkRenaming(SymInt const& Expr)
    {
        static constexpr char const* Fresh[] = { "r0", "r1", "zz" };
        SymbolRenaming               Renaming;
        SymIntSubstitutionMap        AsSubstitution;
        for (auto const& Name : mNames)
            if (mGen.percent(60))
            {
                // Targets include the case's own names, so renamings can swap or merge symbols.
                std::string const Target = mGen.percent(50)
                                               ? mNames[static_cast<std::size_t>(mGen.between(0, static_cast<Value>(mNames.size()) - 1))]
                                               : Fresh[mGen.between(0, 2)];
                Renaming.emplace(Name, Target);
                AsSubstitution.emplace(SymInt::symbol(Name), SymInt::symbol(Target));
            }
        // substitute and rename throw std::domain_error alike when merging symbols makes a divisor zero.
        auto const attempt = [](auto const& Apply) -> std::optional<SymInt>
        {
            try
            {
                return Apply();
            }
            catch (std::domain_error const&)
            {
                return std::nullopt;
            }
        };
        auto const Result  = attempt([&] { return substitute(Expr, AsSubstitution); });
        auto const Renamed = attempt([&] { return rename(Expr, Renaming); });
        if (Result.has_value() != Renamed.has_value())
        {
            fail(
                "values/rename",
                fmt::format(
                    "'{}' {} under renaming but {} under substitution {}",
                    Expr.toString(),
                    Renamed ? "is defined" : "throws",
                    Result ? "is defined" : "throws",
                    musym::toString(AsSubstitution)
                )
            );
            return;
        }
        if (!Result)
            return;
        SymInt const& Substituted = *Result;
        if (!structurallyEqual(*Renamed, Substituted))
            fail(
                "values/rename",
                fmt::format(
                    "'{}' renamed as '{}' but substituted as '{}' under {}",
                    Expr.toString(),
                    Renamed->toString(),
                    Substituted.toString(),
                    musym::toString(AsSubstitution)
                )
            );
    }

    // --- Reasoning on an expression ---------------------------------------------------------------------------------

    void checkExpression(Term const& T, std::size_t Scope)
    {
        auto const& Points = satisfying(Scope);
        if (Points.empty())
            return;    // No points are available to check an answer.

        std::vector<std::optional<Value>> Values;
        for (auto const& At : Points)
            Values.push_back(evaluate(T, At));
        bool const Defined = allDefined(Values);

        std::optional<SymInt> Built;
        try
        {
            Built = toSymInt(T, mNames);
        }
        catch (std::exception const& Error)
        {
            if (Defined)
                fail(
                    "construction",
                    fmt::format("{} is defined on every satisfying point but failed to build: {}", termText(T, mNames), Error.what()),
                    Scope
                );
            return;
        }
        // Check reasoning only for terms defined at every satisfying point.
        if (!Defined)
            return;

        SymInt const&     Expr  = *Built;
        std::string const Text  = Expr.toString();
        ScopeId const     Id    = mScopes[Scope].Id;
        QueryFacts const  Facts = mEnv.snapshot(Id, Expr.freeSymbols());

        auto const [MinIt, MaxIt] = std::ranges::minmax_element(Values, [](auto const& L, auto const& R) { return *L < *R; });
        Value const Lowest        = **MinIt;
        Value const Highest       = **MaxIt;

        auto const valueAt = [&](Point const* At) { return Values[static_cast<std::size_t>(At - Points.data())]; };
        auto const checkCanonical =
            [&](std::string const& Check, SymInt const& Canonical, std::vector<Point> const& On, auto const& ExpectedAt)
        {
            for (auto const* At : sample(On))
                if (auto const Actual = substitutedValue(Canonical, *At, mNames); Actual != ExpectedAt(At))
                {
                    fail(
                        Check,
                        fmt::format(
                            "'{}' became '{}', which at {} is {} instead of {}",
                            Text,
                            Canonical.toString(),
                            pointText(*At),
                            valueText(Actual),
                            valueText(ExpectedAt(At))
                        ),
                        Scope
                    );
                    return;
                }
        };

        for (auto const& Policy : AllPolicies)
        {
            std::string const Effort = effortName(Policy);
            // Checks under High draw from a copy of the generator, so they leave the cases of the other efforts as they are
            std::optional<Generator> const Draws = Policy.Effort == Efforts::High ? std::optional { mGen } : std::nullopt;

            guarded(
                "canonicalize/" + Effort,
                Text,
                [&]
                {
                    checkCanonical("canonicalize/" + Effort, Expr.simplify(Id, Policy), Points, valueAt);
                    checkCanonical("canonicalize(facts)/" + Effort, Expr.simplify(Facts, Policy), Points, valueAt);
                },
                Scope
            );

            guarded(
                "canonicalize(preconditions)/" + Effort,
                Text,
                [&]
                {
                    Formula const      Precondition = mGen.relation(mNames.size(), 1, false);
                    SymPredicate const Predicate    = toSymPredicate(Precondition, mNames);
                    std::vector<Point> Narrowed;
                    for (auto const& At : Points)
                        if (evaluate(Precondition, At) == std::optional<bool> { true })
                            Narrowed.push_back(At);
                    if (Narrowed.empty())
                        return;
                    SymInt const Canonical = Expr.simplify(Id, SymPredicateList { Predicate }, Policy);
                    checkCanonical(
                        "canonicalize(preconditions)/" + Effort, Canonical, Narrowed, [&](Point const* At) { return evaluate(T, *At); }
                    );
                },
                Scope
            );

            guarded(
                "signOf/" + Effort,
                Text,
                [&]
                {
                    Signs const ByScope = signOf(Expr, Id, Policy);
                    if (ByScope == Signs::Indeterminate && (Lowest >= 0 || Highest <= 0))
                        miss("signOf/" + Effort, Text, fmt::format("[{}, {}]", Lowest, Highest), Scope);
                    for (Signs const Sign : { ByScope, signOf(Expr, Facts, Policy) })
                    {
                        count("signOf/" + Effort, Sign == Signs::Indeterminate, toString(Sign));
                        bool const Sound = (Sign == Signs::Negative && Highest < 0) || (Sign == Signs::NonPositive && Highest <= 0)
                                           || (Sign == Signs::Zero && Lowest == 0 && Highest == 0)
                                           || (Sign == Signs::NonNegative && Lowest >= 0) || (Sign == Signs::Positive && Lowest > 0)
                                           || Sign == Signs::Indeterminate;
                        if (!Sound)
                            fail(
                                "signOf/" + Effort,
                                fmt::format("'{}' claimed {} but ranges over [{}, {}]", Text, toString(Sign), Lowest, Highest),
                                Scope
                            );
                    }
                },
                Scope
            );

            guarded(
                "range/" + Effort,
                Text,
                [&]
                {
                    auto const [Min, Max] = rangeOf(Expr, Facts, Policy);
                    count(
                        "range/" + Effort,
                        !Max || !Min,
                        fmt::format("[{}, {}]", Min ? std::to_string(*Min) : "unbounded", Max ? std::to_string(*Max) : "unbounded")
                    );
                    if (Max && *Max < Highest)
                        fail("range/" + Effort, fmt::format("max of '{}' claimed {} but reaches {}", Text, *Max, Highest), Scope);
                    if (Min && *Min > Lowest)
                        fail("range/" + Effort, fmt::format("min of '{}' claimed {} but reaches {}", Text, *Min, Lowest), Scope);
                },
                Scope
            );

            guarded(
                "divides/" + Effort,
                Text,
                [&]
                {
                    Value const       Divisor = mGen.between(2, 4);
                    Tribool const     Answer  = divides(SymInt { Divisor }, Expr, Id, Policy);
                    std::size_t const Multiples =
                        static_cast<std::size_t>(std::ranges::count_if(Values, [&](auto const& V) { return *V % Divisor == 0; }));
                    count("divides/" + Effort, Answer.isIndeterminate(), Answer.toString());
                    if (Answer.isIndeterminate() && (Multiples == 0 || Multiples == Values.size()))
                        miss(fmt::format("divides({})/{}", Divisor, Effort), Text, Multiples == 0 ? "False" : "True", Scope);
                    if ((Answer.isTrue() && Multiples != Values.size()) || (Answer.isFalse() && Multiples != 0))
                        fail(
                            "divides/" + Effort,
                            fmt::format(
                                "divides({}, '{}') claimed {} but {} of {} values are multiples",
                                Divisor,
                                Text,
                                Answer.toString(),
                                Multiples,
                                Values.size()
                            ),
                            Scope
                        );
                },
                Scope
            );

            guarded("forwardDifference/" + Effort, Text, [&] { checkForwardDifference(T, Expr, Scope, Policy); }, Scope);
            if (Draws)
                mGen = *Draws;
        }
    }

    void checkForwardDifference(Term const& T, SymInt const& Expr, std::size_t Scope, ReasoningPolicy const& Policy)
    {
        std::vector<std::size_t> Named;
        for (std::size_t I = 0; I < mNames.size(); ++I)
            if (mentions(T, I))
                Named.push_back(I);
        if (Named.empty())
            return;
        std::size_t const   Symbol = Named[static_cast<std::size_t>(mGen.between(0, static_cast<Value>(Named.size()) - 1))];
        std::uint32_t const Step   = static_cast<std::uint32_t>(mGen.between(1, 2));
        std::uint32_t const Order  = static_cast<std::uint32_t>(mGen.between(1, 2));

        auto const Difference = forwardDifference(Expr, SymInt::symbol(mNames[Symbol]), mScopes[Scope].Id, Step, Order, Policy);
        count("forwardDifference/" + effortName(Policy), !Difference.has_value(), Difference ? Difference->toString() : "undecided");
        if (!Difference)
            return;

        // The k-th forward difference: sum over j of (-1)^(k-j) C(k, j) f(x + j*Step).
        auto const expected = [&](Point const& At) -> std::optional<Value>
        {
            static constexpr Value Binomial[3][3] = { { 1, 0, 0 }, { 1, 1, 0 }, { 1, 2, 1 } };
            Value                  Sum            = 0;
            for (std::uint32_t J = 0; J <= Order; ++J)
            {
                Point Shifted = At;
                Shifted[Symbol] += static_cast<Value>(J * Step);
                auto const F = evaluate(T, Shifted);
                if (!F)
                    return std::nullopt;
                Value const Sign = (Order - J) % 2 == 0 ? 1 : -1;
                Sum += Sign * Binomial[Order][J] * *F;
            }
            return Sum;
        };

        for (auto const* At : sample(satisfying(Scope)))
        {
            auto const Expected = expected(*At);
            if (!Expected)
                continue;
            if (auto const Actual = substitutedValue(*Difference, *At, mNames); Actual != Expected)
            {
                fail(
                    "forwardDifference/" + effortName(Policy),
                    fmt::format(
                        "difference of order {} and step {} of '{}' in {} is '{}', which at {} is {} instead of {}",
                        Order,
                        Step,
                        Expr.toString(),
                        mNames[Symbol],
                        Difference->toString(),
                        pointText(*At),
                        valueText(Actual),
                        *Expected
                    ),
                    Scope
                );
                return;
            }
        }
    }

    // --- Reasoning on a predicate -----------------------------------------------------------------------------------

    void checkFormula(Formula const& F, std::size_t Scope)
    {
        auto const& Points = satisfying(Scope);
        if (Points.empty())
            return;

        std::vector<std::optional<bool>> Truths;
        for (auto const& At : Points)
            Truths.push_back(evaluate(F, At));

        std::optional<SymPredicate> BuiltPredicate;
        try
        {
            BuiltPredicate = toSymPredicate(F, mNames);
        }
        catch (std::exception const& Error)
        {
            if (allDefined(Truths))
                fail("construction", fmt::format("a formula defined on every satisfying point failed to build: {}", Error.what()), Scope);
            return;
        }
        SymPredicate const& Predicate = *BuiltPredicate;
        std::string const   Text      = Predicate.toString();

        checkPredicateValues(F, Predicate);

        if (!allDefined(Truths))
            return;
        auto const TrueCount = static_cast<std::size_t>(std::ranges::count(Truths, std::optional<bool> { true }));

        ScopeId const    Id    = mScopes[Scope].Id;
        QueryFacts const Facts = mEnv.snapshot(Id, Predicate.freeSymbols());

        for (auto const& Policy : AllPolicies)
        {
            std::string const Effort = effortName(Policy);

            // A negated relation is a relation, so every generated formula builds one that prove() decides.
            guarded(
                "prove/" + Effort,
                Text,
                [&]
                {
                    Tribool const ByScope                                    = prove(Predicate, Id, Policy);
                    mProofAnswers[{ formulaText(F, mNames), Scope, Effort }] = ByScope;
                    if (ByScope.isIndeterminate() && (TrueCount == 0 || TrueCount == Truths.size()))
                        miss("prove/" + Effort, Text, TrueCount == 0 ? "False" : "True", Scope);
                    for (Tribool const Answer : { ByScope, prove(Predicate, Facts, Policy) })
                    {
                        count("prove/" + Effort, Answer.isIndeterminate(), Answer.toString());
                        if ((Answer.isTrue() && TrueCount != Truths.size()) || (Answer.isFalse() && TrueCount != 0))
                            fail(
                                "prove/" + Effort,
                                fmt::format(
                                    "'{}' claimed {} but holds at {} of {} points", Text, Answer.toString(), TrueCount, Truths.size()
                                ),
                                Scope
                            );
                    }
                },
                Scope
            );
        }
    }

    void checkPredicateValues(Formula const& F, SymPredicate const& Predicate)
    {
        std::string const Text = Predicate.toString();
        guarded(
            "values/predicate",
            Text,
            [&]
            {
                for (auto const* At : sample(mBox))
                {
                    auto const Expected = evaluate(F, *At);
                    if (!Expected)
                        continue;
                    if (auto const Actual = substitutedTruth(Predicate, *At, mNames); Actual != Expected)
                    {
                        fail(
                            "values/predicate",
                            fmt::format(
                                "{} built as '{}' at {} is {} but folds to {}",
                                formulaText(F, mNames),
                                Text,
                                pointText(*At),
                                *Expected,
                                Actual ? (*Actual ? "true" : "false") : "no constant"
                            )
                        );
                        return;
                    }
                }
            }
        );
        guarded("values/predicate", Text, [&] { checkPredicateSubstitution(F, Predicate); });
        // Relation sides get the expression round-trips, so text suffices here.
        checkTextRoundTrips("values/predicate", Predicate, [](auto const&...) { return true; });
    }

    /// \brief Repeats \p QueriedFormulas with caches cleared and compares proof answers.
    void checkCacheIndependence(std::vector<std::pair<Formula, std::size_t>> const& QueriedFormulas)
    {
        clearReasoningCaches();
        for (auto const& [F, Scope] : QueriedFormulas)
            for (auto const& Policy : AllPolicies)
                if (!mScopes[Scope].Destroyed)
                {
                    auto const It = mProofAnswers.find({ formulaText(F, mNames), Scope, effortName(Policy) });
                    if (It == mProofAnswers.end())
                        continue;
                    SymPredicate const Predicate = toSymPredicate(F, mNames);
                    guarded(
                        "cache/" + effortName(Policy),
                        Predicate.toString(),
                        [&]
                        {
                            if (Tribool const Fresh = prove(Predicate, mScopes[Scope].Id, Policy); Fresh != It->second)
                                fail(
                                    "cache/" + effortName(Policy),
                                    fmt::format(
                                        "'{}' proved {} before clearing caches but {} afterward",
                                        Predicate.toString(),
                                        It->second.toString(),
                                        Fresh.toString()
                                    ),
                                    Scope
                                );
                        },
                        Scope
                    );
                }
    }

    RunState&                                                            mRun;
    std::size_t                                                          mIndex;
    std::uint64_t                                                        mSeed;
    std::size_t                                                          mStep = 0;
    Generator                                                            mGen;
    SymEnv                                                               mEnv;
    SymbolNames                                                          mNames;
    std::vector<std::pair<Value, Value>>                                 mBounds;
    std::vector<bool>                                                    mHasUpperBounds;
    bool                                                                 mHasMissingUpperBounds = false;
    std::vector<Point>                                                   mBox;
    std::vector<ScopeModel>                                              mScopes;
    SymPredicateList                                                     mRootFacts;
    std::vector<FactModel>                                               mFacts;
    std::optional<FactProvenance>                                        mProvenance;
    std::vector<std::string>                                             mChanges;
    std::map<std::size_t, std::vector<Point>>                            mSatisfying;
    std::map<std::tuple<std::string, std::size_t, std::string>, Tribool> mProofAnswers;
};

}    // namespace

TEMPLATE_LIST_TEST_CASE(
    "Reasoning answers agree with exhaustive evaluation on random bounded cases", "[musym][fuzz][fuzz-cases]", FuzzSliceTypes
)
{
    RunState Run { .Seed = environmentNumber("MUSYM_FUZZ_SEED").value_or(DefaultSeed), .Failures = {}, .Stats = {} };
    auto const [First, End] = sliceRange(TestType::value);

    std::vector<std::pair<double, std::size_t>> Durations;
    for (std::size_t Index = First; Index < End; ++Index)
    {
        clearReasoningCaches();
        auto const Start = std::chrono::steady_clock::now();
        try
        {
            FuzzCase Case { Run, Index };
            Case.run();
            Durations.emplace_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - Start).count(), Index);
        }
        catch (std::exception const& Error)
        {
            Run.Failures.push_back(fmt::format("case {} (seed {}) threw outside a checked query: {}", Index, Run.Seed, Error.what()));
        }
    }

    auto const sliceFile = [](char const* Path) { return fmt::format("{}.{:02}", Path, TestType::value); };
    if (char const* const Report = std::getenv("MUSYM_FUZZ_REPORT"); Report != nullptr && *Report != '\0')
    {
        std::ofstream Out { sliceFile(Report) };
        for (auto const& Failure : Run.Failures)
            Out << Failure << "\n\n";
    }
    if (char const* const Misses = std::getenv("MUSYM_FUZZ_MISSES"); Misses != nullptr && *Misses != '\0')
    {
        std::ofstream Out { sliceFile(Misses) };
        for (auto const& Miss : Run.Misses)
            Out << Miss << "\n";
    }
    if (environmentFlag("MUSYM_FUZZ_STATS"))
    {
        std::ranges::sort(Durations, std::greater {});
        for (std::size_t I = 0; I < std::min<std::size_t>(5, Durations.size()); ++I)
            std::cout << fmt::format("slow case {:6}: {:.3f} s\n", Durations[I].second, Durations[I].first);
        for (auto const& [Query, Counts] : Run.Stats)
            std::cout << fmt::format(
                "{:32} {:7} asked, {:5.1f}% undecided\n",
                Query,
                Counts.first,
                100.0 * static_cast<double>(Counts.second) / static_cast<double>(Counts.first)
            );
    }

    for (std::size_t I = 0; I < std::min(Run.Failures.size(), MaxReportedFailure); ++I)
        FAIL_CHECK(Run.Failures[I]);
    INFO(fmt::format("{} failures in total, seed {}", Run.Failures.size(), Run.Seed));
    CHECK(Run.Failures.empty());
}

TEST_CASE("Reasoning answers do not depend on concurrent queries", "[musym][fuzz][fuzz-threads]")
{
    // Compare concurrent answers with a single-threaded reference. Workers start at different case indices
    // to mix environments in shared caches. A separate thread clears caches.
    constexpr std::size_t Threads    = 4;
    constexpr auto        ClearEvery = std::chrono::milliseconds { 10 };
    std::uint64_t const   Seed       = environmentNumber("MUSYM_FUZZ_SEED").value_or(DefaultSeed);
    std::size_t const     Cases      = environmentNumber("MUSYM_FUZZ_THREAD_CASES").value_or(20);

    auto const newRun = [&]
    { return RunState { .Seed = Seed, .Failures = {}, .Stats = {}, .ClearCaches = false, .Answers = AnswerLog {} }; };
    auto const runCases = [Cases](RunState& Run, std::size_t Start)
    {
        for (std::size_t K = 0; K < Cases; ++K)
        {
            std::size_t const Index = (Start + K) % Cases;
            try
            {
                FuzzCase Case { Run, Index };
                Case.run();
            }
            catch (std::exception const& Error)
            {
                Run.Failures.push_back(fmt::format("case {} threw outside a checked query: {}", Index, Error.what()));
            }
        }
    };

    RunState Reference = newRun();
    runCases(Reference, 0);
    clearReasoningCaches();

    std::vector<RunState> Runs;
    for (std::size_t T = 0; T < Threads; ++T)
        Runs.push_back(newRun());
    {
        // jthread destruction stops cache clearing, including when worker creation throws.
        std::jthread const Clearer(
            [ClearEvery](std::stop_token const& Stop)
            {
                while (!Stop.stop_requested())
                {
                    clearReasoningCaches();
                    std::this_thread::sleep_for(ClearEvery);
                }
            }
        );
        std::vector<std::jthread> Workers;
        for (std::size_t T = 0; T < Threads; ++T)
            Workers.emplace_back([&, T] { runCases(Runs[T], T * Cases / Threads); });
    }

    for (std::size_t I = 0; I < std::min(Reference.Failures.size(), MaxReportedFailure); ++I)
        FAIL_CHECK(Reference.Failures[I]);
    CHECK(Reference.Failures.empty());
    for (std::size_t T = 0; T < Threads; ++T)
    {
        INFO("thread " << T);
        for (std::size_t I = 0; I < std::min(Runs[T].Failures.size(), MaxReportedFailure); ++I)
            FAIL_CHECK(Runs[T].Failures[I]);
        CHECK(Runs[T].Failures.empty());
        std::size_t Mismatches = 0;
        for (auto const& [Index, Answers] : *Reference.Answers)
            if (auto const It = Runs[T].Answers->find(Index); It == Runs[T].Answers->end() || It->second != Answers)
                if (++Mismatches <= MaxReportedFailure)
                    FAIL_CHECK(
                        fmt::format(
                            "case {} answered differently on a thread\n  reproduce: MUSYM_FUZZ_SEED={} MUSYM_FUZZ_THREAD_CASES={}\n"
                            "  alone: {}\n  thread: {}",
                            Index,
                            Seed,
                            Cases,
                            fmt::join(Answers, "; "),
                            It == Runs[T].Answers->end() ? "nothing" : fmt::format("{}", fmt::join(It->second, "; "))
                        )
                    );
        INFO(fmt::format("{} cases answered differently in total", Mismatches));
        CHECK(Mismatches == 0);
    }
}

}    // namespace musym::test
