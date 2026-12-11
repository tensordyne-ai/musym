// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/QueryFacts.hpp"

#include <algorithm>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "CoreAccess.hpp"
#include "Hashing.hpp"

namespace musym
{

using detail::Access;

namespace
{

/// \brief The kind of \p Predicate in the order facts are sorted: constants, then relations by kind.
int kindOrder(SymPredicate const& Predicate)
{
    auto const Relation = Access::relation(Predicate);
    if (auto const* Truth = std::get_if<bool>(&Relation))
        return *Truth ? 1 : 0;
    return 2 + static_cast<int>(std::get<core::Relation>(Relation).Kind);
}

/// \brief Strict-weak ordering over predicates by the core's structural order, so it does not depend on addresses or
///        on which expressions were built first. Used for canonical sorting, not for logical meaning.
bool predicateLess(SymPredicate const& LHS, SymPredicate const& RHS)
{
    if (auto const Order = kindOrder(LHS) <=> kindOrder(RHS); Order != 0)
        return Order < 0;
    auto const L = Access::operand(LHS);
    auto const R = Access::operand(RHS);
    if (!L || !R)
        return false;
    return core::compare(L, R) < 0;
}

std::size_t hashOf(SymPredicateList const& Predicates)
{
    std::size_t Seed = 0;
    for (auto const& Predicate : Predicates)
        Seed = detail::hashCombine(Seed, SymPredicateHash {}(Predicate));
    return Seed;
}

/// \brief Returns \p Predicates in a canonical order with duplicates and the constant true removed.
SymPredicateList canonicalizePredicates(SymPredicateList Predicates)
{
    std::erase_if(Predicates, [](SymPredicate const& Predicate) { return structurallyEqual(Predicate, SymPredicate::alwaysTrue()); });
    std::ranges::sort(Predicates, predicateLess);
    Predicates.erase(
        std::unique(
            Predicates.begin(),
            Predicates.end(),
            [](SymPredicate const& LHS, SymPredicate const& RHS) { return !predicateLess(LHS, RHS) && !predicateLess(RHS, LHS); }
        ),
        Predicates.end()
    );
    return Predicates;
}

}    // namespace

struct QueryFacts::Data final
{
    Data(SymPredicateList Predicates, std::size_t const Hash) : Predicates(std::move(Predicates)), Hash(Hash) {}

    SymPredicateList                         Predicates;
    std::size_t                              Hash;
    mutable std::once_flag                   SymbolsOnce;
    mutable std::shared_ptr<SymbolSet const> PredicateSymbols;
};

namespace detail
{

std::shared_ptr<SymbolSet const> Access::predicateSymbols(QueryFacts const& Facts)
{
    auto const& Data = *Facts.mData;
    std::call_once(
        Data.SymbolsOnce,
        [&Data]
        {
            SymbolSet Symbols;
            for (auto const& Predicate : Data.Predicates)
                if (auto const Operand = Access::operand(Predicate))
                    collectSymbols(Operand, Symbols);
            Data.PredicateSymbols = std::make_shared<SymbolSet const>(std::move(Symbols));
        }
    );
    return Data.PredicateSymbols;
}

/// \brief Interns snapshot contents, so equal snapshots share one \c QueryFacts::Data and compare by address.
/// \details Entries live for the process, like the core expressions they hold, so a cache keyed by a snapshot's address
/// can never see the address reused by another snapshot.
class FactsInterner final
{
public:
    static FactsInterner& instance()
    {
        static FactsInterner* const Interner = new FactsInterner;    // NOLINT(cppcoreguidelines-owning-memory): never destroyed
        return *Interner;
    }

    std::shared_ptr<QueryFacts::Data const> intern(SymPredicateList Predicates, std::size_t const Hash)
    {
        QueryFacts::Data      Candidate { std::move(Predicates), Hash };
        std::lock_guard const Lock { mMutex };
        auto const            It = mEntries.find(Candidate);
        if (It != mEntries.end())
            return It->Shared;
        auto Shared = std::make_shared<QueryFacts::Data const>(std::move(Candidate.Predicates), Hash);
        mEntries.insert(Entry { Shared });
        return Shared;
    }

private:
    struct Entry
    {
        std::shared_ptr<QueryFacts::Data const> Shared;
    };

    struct EntryHash
    {
        using is_transparent = void;

        std::size_t operator()(Entry const& E) const noexcept { return E.Shared->Hash; }

        std::size_t operator()(QueryFacts::Data const& D) const noexcept { return D.Hash; }
    };

    struct EntryEqual
    {
        using is_transparent = void;

        static bool same(QueryFacts::Data const& L, QueryFacts::Data const& R)
        {
            return L.Hash == R.Hash
                   && std::ranges::equal(
                       L.Predicates, R.Predicates, [](SymPredicate const& A, SymPredicate const& B) { return structurallyEqual(A, B); }
                   );
        }

        bool operator()(Entry const& L, Entry const& R) const { return same(*L.Shared, *R.Shared); }

        bool operator()(QueryFacts::Data const& L, Entry const& R) const { return same(L, *R.Shared); }

        bool operator()(Entry const& L, QueryFacts::Data const& R) const { return same(*L.Shared, R); }
    };

    std::mutex                                       mMutex;
    std::unordered_set<Entry, EntryHash, EntryEqual> mEntries;
};

}    // namespace detail

QueryFacts makeQueryFacts(SymPredicateList Predicates)
{
    auto       Canonical = canonicalizePredicates(std::move(Predicates));
    auto const Hash      = hashOf(Canonical);
    return QueryFacts { detail::FactsInterner::instance().intern(std::move(Canonical), Hash) };
}

QueryFacts const& noFacts()
{
    static QueryFacts const Empty = makeQueryFacts(SymPredicateList {});
    return Empty;
}

SymPredicateList const& QueryFacts::predicates() const noexcept
{
    return mData->Predicates;
}

std::size_t QueryFacts::hash() const noexcept
{
    return mData->Hash;
}

QueryFacts QueryFacts::with(SymPredicateList const& Additional) const
{
    if (Additional.empty())
        return *this;
    auto Predicates = mData->Predicates;
    Predicates.insert(Predicates.end(), Additional.begin(), Additional.end());
    return makeQueryFacts(std::move(Predicates));
}

std::string QueryFacts::toString() const
{
    std::vector<std::string> Predicates;
    Predicates.reserve(mData->Predicates.size());
    for (auto const& Predicate : mData->Predicates)
        Predicates.push_back(Predicate.toString());
    std::ranges::sort(Predicates);
    return fmt::format("{{ {} }}", fmt::join(Predicates, ", "));
}

bool operator==(QueryFacts const& LHS, QueryFacts const& RHS)
{
    // Interning gives equal snapshots one shared state
    return LHS.mData == RHS.mData;
}

}    // namespace musym
