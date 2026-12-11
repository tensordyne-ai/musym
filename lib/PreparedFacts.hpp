// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

// Private per-fact-set pools of core reasoners and ISL oracles, and the process-wide cache of them.

#include <cstddef>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "musym/QueryFacts.hpp"
#include "musym/ReasoningPolicy.hpp"
#include "musym/core/Expr.hpp"
#include "musym/core/Reasoner.hpp"

#include "FactPoints.hpp"
#include "IslBridge.hpp"
#include "Pool.hpp"

namespace musym::detail
{

class PreparedFacts;

/// \brief Sampled points and a pool of ISL oracles for a predicate set over a fixed set of symbols.
/// \details The domain creates its first oracle on demand and adds oracles only for concurrent queries. Every oracle
/// for a domain gives the same answer to a given query, regardless of previous queries.
class FactDomain final
{
    /// \brief Maximum oracles per domain, limiting concurrent ISL queries on that domain.
    static constexpr std::size_t MaxOracles = 4;

public:
    explicit FactDomain(std::shared_ptr<SymbolSet const> Symbols) : mSymbols(std::move(Symbols)) {}

    SymbolSet const& symbols() const noexcept { return *mSymbols; }

    /// \brief Leases an oracle for this domain, constructing one if needed. The lease holds the oracle's lock.
    Pool<isl_bridge::Oracle, MaxOracles>::Lease leaseOracle(QueryFacts const& Facts) const;

    /// \brief Returns points satisfying the facts, sampled on first use from the domain's symbol ranges at
    ///        \c Efforts::Low.
    FactPoints const& points(PreparedFacts const& Prepared) const;

private:
    std::shared_ptr<SymbolSet const>     mSymbols;
    Pool<isl_bridge::Oracle, MaxOracles> mOracles;
    mutable std::once_flag               mPointsOnce;
    mutable std::optional<FactPoints>    mPoints;
};

/// \brief A fact set's pool of core reasoners and its ISL domains, shared by queries with the same canonical predicates.
/// \details Prepares one reasoner at construction and adds reasoners only for concurrent queries. Every reasoner for
/// the same facts gives the same answer to a given query, regardless of previous queries. The query's symbols
/// determine the domain. Rebuilding an evicted domain changes only the cost of a later query.
class PreparedFacts final
{
    /// \brief Maximum reasoners per fact set, limiting concurrent core queries for that set.
    static constexpr std::size_t MaxReasoners = 4;

    /// \brief Maximum number of cached extended domains per fact set. Inserting a domain beyond this limit evicts
    ///        the least recently used domain, which can be rebuilt on demand.
    static constexpr std::size_t MaxExtendedDomains = 8;

public:
    explicit PreparedFacts(QueryFacts const& Facts);

    /// \brief Leases a reasoner for these facts, holding its lock until the lease is destroyed.
    Pool<core::Reasoner, MaxReasoners>::Lease leaseReasoner() const;

    /// \brief Whether the core detected a contradiction during fact preparation.
    bool isContradictory() const noexcept { return mContradictory; }

    /// \brief Whether \p Policy selects \c Efforts::High and the facts are not contradictory.
    bool allowsIsl(ReasoningPolicy const& Policy) const;

    /// \brief Simplifies \p Value under these facts for translation to ISL.
    /// \details The result has the same value wherever the facts hold. Rewrites that the facts allow keep its
    /// translation small: under `x <= 128`, the core reduces `min(136, x)` to `x`.
    core::Expr islForm(core::Expr Value, core::Efforts Effort) const;

    QueryFacts const& facts() const noexcept { return mFacts; }

    /// \brief The domain over the predicates' free symbols, built on first use.
    FactDomain const& domain() const;

    /// \brief A domain over the predicates' symbols and the free symbols of \p Value.
    /// \details Keeps up to \c MaxExtendedDomains recently used domains for reuse across questions.
    std::shared_ptr<FactDomain const> extendedDomain(core::Expr Value) const;

private:
    QueryFacts                         mFacts;
    Pool<core::Reasoner, MaxReasoners> mReasoners;
    // Must follow mReasoners: initialization uses the first reasoner to check whether the facts are unsatisfiable.
    bool                                                 mContradictory;
    mutable std::once_flag                               mDomainOnce;
    mutable std::optional<FactDomain>                    mDomain;
    mutable std::mutex                                   mDomainsMutex;
    mutable std::list<std::shared_ptr<FactDomain const>> mExtendedDomains;
};

/// \brief Returns the cached reasoners and oracles for \p Facts, preparing a new entry on a cache miss.
/// \details The cache keeps up to 4096 fact sets in shards selected by fact set identity. Each shard has its own mutex
/// and evicts its least recently used set.
std::shared_ptr<PreparedFacts const> preparedFor(QueryFacts const& Facts);

/// \brief Clears the cache of prepared fact sets.
void clearPreparedFacts();

}    // namespace musym::detail
