// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "PreparedFacts.hpp"

#include <algorithm>
#include <array>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>

#include "musym/core/Relation.hpp"

#include "CoreAccess.hpp"
#include "Hashing.hpp"

namespace musym::detail
{
namespace
{

/// \brief Returns the relations in predicate order.
std::vector<core::RelationResult> relationsOf(QueryFacts const& Facts)
{
    std::vector<core::RelationResult> Relations;
    Relations.reserve(Facts.predicates().size());
    for (auto const& Predicate : Facts.predicates())
        Relations.push_back(Access::relation(Predicate));
    return Relations;
}

/// \brief Caches prepared fact sets under one mutex, evicting the least recently used set when exceeding \c Capacity.
/// \details Fact set identities live for the process lifetime, so their addresses cannot be reused by other sets.
class alignas(core::detail::ShardAlignment) PreparedFactsCacheShard final
{
public:
    std::shared_ptr<PreparedFacts const> preparedFor(QueryFacts const& Facts)
    {
        {
            std::lock_guard const Lock { mMutex };
            if (auto const It = mEntries.find(Access::identity(Facts)); It != mEntries.end())
            {
                mOrder.splice(mOrder.begin(), mOrder, It->second.Position);
                return It->second.Prepared;
            }
        }
        // Preparation runs outside the lock; a thread that loses a race uses the facts prepared first
        auto Prepared = std::make_shared<PreparedFacts const>(Facts);

        std::lock_guard const Lock { mMutex };
        auto const [It, Inserted] = mEntries.try_emplace(Access::identity(Facts));
        if (!Inserted)
            return It->second.Prepared;
        mOrder.push_front(Access::identity(Facts));
        It->second = Entry { std::move(Prepared), mOrder.begin() };
        if (mEntries.size() > Capacity)
        {
            mEntries.erase(mOrder.back());
            mOrder.pop_back();
        }
        return It->second.Prepared;
    }

    void clear()
    {
        std::lock_guard const Lock { mMutex };
        mEntries.clear();
        mOrder.clear();
    }

private:
    static constexpr std::size_t Capacity = 4096 / ShardCount;

    struct Entry
    {
        std::shared_ptr<PreparedFacts const> Prepared;
        std::list<void const*>::iterator     Position;
    };

    std::mutex                             mMutex;
    std::list<void const*>                 mOrder;    // most recently used first
    std::unordered_map<void const*, Entry> mEntries;
};

/// \brief Caches prepared fact sets in shards selected by fact set identity.
/// \details Each shard has its own mutex and least-recently-used eviction order.
class PreparedFactsCache final
{
public:
    static PreparedFactsCache& instance()
    {
        static PreparedFactsCache* const Cache = new PreparedFactsCache;    // NOLINT(cppcoreguidelines-owning-memory): never destroyed
        return *Cache;
    }

    std::shared_ptr<PreparedFacts const> preparedFor(QueryFacts const& Facts)
    {
        return mShards[shardIndex(std::hash<void const*> {}(Access::identity(Facts)))].preparedFor(Facts);
    }

    void clear()
    {
        for (auto& Shard : mShards)
            Shard.clear();
    }

private:
    std::array<PreparedFactsCacheShard, ShardCount> mShards;
};

}    // namespace

PreparedFacts::PreparedFacts(QueryFacts const& Facts) : mFacts(Facts), mContradictory(leaseReasoner()->isContradictory())
{
}

Pool<core::Reasoner, PreparedFacts::MaxReasoners>::Lease PreparedFacts::leaseReasoner() const
{
    return mReasoners.lease([this] { return std::make_unique<core::Reasoner const>(context(), relationsOf(mFacts)); });
}

bool PreparedFacts::allowsIsl(ReasoningPolicy const& Policy) const
{
    return Policy.Effort == Efforts::High && !mContradictory;
}

core::Expr PreparedFacts::islForm(core::Expr const Value, core::Efforts const Effort) const
{
    return leaseReasoner()->simplify(Value, Effort);
}

FactDomain const& PreparedFacts::domain() const
{
    std::call_once(mDomainOnce, [this] { mDomain.emplace(Access::predicateSymbols(mFacts)); });
    return *mDomain;
}

std::shared_ptr<FactDomain const> PreparedFacts::extendedDomain(core::Expr const Value) const
{
    auto Symbols = domain().symbols();
    collectSymbols(Value, Symbols);
    std::lock_guard const Lock { mDomainsMutex };
    auto const            Position =
        std::ranges::find(mExtendedDomains, Symbols, [](auto const& Domain) -> SymbolSet const& { return Domain->symbols(); });
    if (Position != mExtendedDomains.end())
        mExtendedDomains.splice(mExtendedDomains.begin(), mExtendedDomains, Position);
    else
    {
        mExtendedDomains.push_front(std::make_shared<FactDomain const>(std::make_shared<SymbolSet const>(std::move(Symbols))));
        if (mExtendedDomains.size() > MaxExtendedDomains)
            mExtendedDomains.pop_back();
    }
    return mExtendedDomains.front();
}

Pool<isl_bridge::Oracle, FactDomain::MaxOracles>::Lease FactDomain::leaseOracle(QueryFacts const& Facts) const
{
    return mOracles.lease(
        [this, &Facts] { return std::make_unique<isl_bridge::Oracle const>(isl_bridge::DomainFacts { relationsOf(Facts), symbols() }); }
    );
}

FactPoints const& FactDomain::points(PreparedFacts const& Prepared) const
{
    std::call_once(
        mPointsOnce,
        [this, &Prepared]
        {
            std::vector<SymbolRange> Symbols;
            {
                auto const Reasoner = Prepared.leaseReasoner();
                for (auto const& Name : symbols())
                {
                    auto const Symbol = core::symbol(context(), Name);
                    Symbols.push_back(SymbolRange { Symbol.get(), Reasoner->range(Symbol, core::Efforts::Low) });
                }
            }
            mPoints.emplace(relationsOf(Prepared.facts()), std::move(Symbols));
        }
    );
    return *mPoints;
}

std::shared_ptr<PreparedFacts const> preparedFor(QueryFacts const& Facts)
{
    return PreparedFactsCache::instance().preparedFor(Facts);
}

void clearPreparedFacts()
{
    PreparedFactsCache::instance().clear();
}

}    // namespace musym::detail
