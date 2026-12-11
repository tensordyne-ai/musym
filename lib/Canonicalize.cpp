// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/Canonicalize.hpp"

#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>

#include "CoreAccess.hpp"
#include "Hashing.hpp"
#include "QueryFactsInternal.hpp"
#include "Reasoning.hpp"

namespace musym
{

namespace detail
{
namespace
{

/// \brief Caches scope snapshots by environment state, scope, and expression.
///
/// A snapshot depends on the facts visible from the scope and the expression's free symbols. Keying by
/// expression avoids traversing those symbols on cache hits.
///
/// The environment ID distinguishes environments even if their addresses are reused. The scope distinguishes
/// siblings, and its version changes when a mutation affects the scope's view. Changes outside that view leave the
/// cached result valid.
class EnvSnapshotMemo final
{
public:
    static EnvSnapshotMemo& instance()
    {
        static EnvSnapshotMemo* const Memo = new EnvSnapshotMemo;    // NOLINT(cppcoreguidelines-owning-memory): never destroyed
        return *Memo;
    }

    struct Key
    {
        std::uint64_t     EnvId;
        std::uint64_t     Version;
        ScopeId           Scope;
        core::Node const* Value;

        friend bool operator==(Key const&, Key const&) = default;
    };

    /// \brief Built outside the lock: the visible version walks the scope's ancestors.
    static Key keyOf(ScopeId const& Scope, core::Expr const Value)
    {
        auto const& Env = Scope.env();
        return Key { .EnvId = Env.id(), .Version = Env.version(Scope), .Scope = Scope, .Value = Value.get() };
    }

    std::optional<QueryFacts> lookup(Key const& K) const
    {
        std::lock_guard const Lock { mMutex };
        auto const            It = mEntries.find(K);
        if (It == mEntries.end())
            return std::nullopt;
        return It->second;
    }

    void insert(Key const& K, QueryFacts const& Facts)
    {
        std::lock_guard const Lock { mMutex };
        if (mEntries.size() >= Limit)
            mEntries.clear();
        mEntries.emplace(K, Facts);
    }

    void clear()
    {
        std::lock_guard const Lock { mMutex };
        mEntries.clear();
    }

private:
    /// \brief Maximum retained snapshots. The cache is cleared when full.
    static constexpr std::size_t Limit = 1U << 16U;

    struct KeyHash
    {
        std::size_t operator()(Key const& K) const noexcept
        {
            auto Seed = std::hash<core::Node const*> {}(K.Value);
            Seed      = hashCombine(Seed, std::hash<ScopeId> {}(K.Scope));
            Seed      = hashCombine(Seed, static_cast<std::size_t>(K.EnvId));
            return hashCombine(Seed, static_cast<std::size_t>(K.Version));
        }
    };

    mutable std::mutex                           mMutex;
    std::unordered_map<Key, QueryFacts, KeyHash> mEntries;
};

}    // namespace

QueryFacts scopeSnapshot(ScopeId const& Scope, core::Expr const Value)
{
    auto&      Memo    = EnvSnapshotMemo::instance();
    auto const MemoKey = EnvSnapshotMemo::keyOf(Scope, Value);
    if (auto Cached = Memo.lookup(MemoKey))
        return std::move(*Cached);

    auto Facts = Scope.env().snapshot(Scope, Value ? symbolsOf(Value) : SymbolSet {});
    Memo.insert(MemoKey, Facts);
    return Facts;
}

}    // namespace detail

SymInt canonicalize(SymInt const& Expr, QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    if (Expr.isIntegerLiteral())
        return Expr;
    return detail::Access::symInt(detail::canonical(detail::Access::expr(Expr), Facts, Policy));
}

SymInt canonicalize(SymInt const& Expr, ScopeId const& Scope, ReasoningPolicy const& Policy)
{
    if (Expr.isIntegerLiteral())
        return Expr;
    auto const Value = detail::Access::expr(Expr);
    return detail::Access::symInt(detail::canonical(Value, detail::scopeSnapshot(Scope, Value), Policy));
}

SymInt canonicalize(SymInt const& Expr, ScopeId const& Scope, SymPredicateList const& Preconditions, ReasoningPolicy const& Policy)
{
    if (Expr.isIntegerLiteral() || Preconditions.empty())
        return canonicalize(Expr, Scope, Policy);

    // Include symbols from the expression and preconditions so the scope provides facts for both.
    SymbolSet Symbols = Expr.freeSymbols();
    for (auto const& Predicate : Preconditions)
        Symbols.merge(Predicate.freeSymbols());

    return canonicalize(Expr, Scope.env().snapshot(Scope, Symbols).with(Preconditions), Policy);
}

void clearReasoningCaches()
{
    detail::clearReasoningTables();
    detail::EnvSnapshotMemo::instance().clear();
}

}    // namespace musym
