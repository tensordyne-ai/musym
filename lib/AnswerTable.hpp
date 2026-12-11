// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

// Private process-wide answer tables for the reasoning entry points, sharded by question hash.

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <unordered_map>

#include "musym/core/Expr.hpp"

#include "Hashing.hpp"

namespace musym::detail
{

/// \brief A question's identity: what is asked, of which node, under which fact set, at which effort.
struct QuestionKey
{
    core::Node const* Value;
    void const*       Facts;
    std::uint8_t      Kind;    // the relation kind of a proof, 0 otherwise
    std::uint8_t      Effort;

    friend bool operator==(QuestionKey const&, QuestionKey const&) = default;
};

struct QuestionKeyHash
{
    std::size_t operator()(QuestionKey const& Key) const noexcept
    {
        auto Seed = std::hash<core::Node const*> {}(Key.Value);
        Seed      = hashCombine(Seed, std::hash<void const*> {}(Key.Facts));
        return hashCombine(Seed, static_cast<std::size_t>(Key.Kind) << 8U | Key.Effort);
    }
};

/// \brief One shard of an answer table, behind one mutex.
template<typename ValueT>
class alignas(core::detail::ShardAlignment) AnswerTableShard final
{
public:
    std::optional<ValueT> lookup(QuestionKey const& Key) const
    {
        std::lock_guard const Lock { mMutex };
        if (auto const It = mAnswers.find(Key); It != mAnswers.end())
            return It->second;
        return std::nullopt;
    }

    void insert(QuestionKey const& Key, ValueT const& Answer)
    {
        std::lock_guard const Lock { mMutex };
        mAnswers.emplace(Key, Answer);
    }

    void clear()
    {
        std::lock_guard const Lock { mMutex };
        mAnswers.clear();
    }

    std::size_t size() const
    {
        std::lock_guard const Lock { mMutex };
        return mAnswers.size();
    }

private:
    mutable std::mutex                                       mMutex;
    std::unordered_map<QuestionKey, ValueT, QuestionKeyHash> mAnswers;
};

/// \brief Caches answers process-wide for one query type, with shards selected by question hash.
/// \details Each shard has its own mutex.
template<typename ValueT>
class AnswerTable final
{
public:
    std::optional<ValueT> lookup(QuestionKey const& Key) const { return shardOf(Key).lookup(Key); }

    void insert(QuestionKey const& Key, ValueT const& Answer) { shardOf(Key).insert(Key, Answer); }

    void clear()
    {
        for (auto& Shard : mShards)
            Shard.clear();
    }

    std::size_t size() const
    {
        std::size_t Size = 0;
        for (auto const& Shard : mShards)
            Size += Shard.size();
        return Size;
    }

private:
    AnswerTableShard<ValueT>& shardOf(QuestionKey const& Key) const { return mShards[shardIndex(QuestionKeyHash {}(Key))]; }

    mutable std::array<AnswerTableShard<ValueT>, ShardCount> mShards;
};

/// \brief Answers the question of \p Key by \p Answer on a table miss, and records it.
template<typename ValueT, typename AnswerFn>
    requires std::invocable<AnswerFn const&>
ValueT answered(AnswerTable<ValueT>& Table, QuestionKey const& Key, AnswerFn const& Answer)
{
    if (auto Cached = Table.lookup(Key))
        return *Cached;
    ValueT const Result = Answer();
    Table.insert(Key, Result);
    return Result;
}

}    // namespace musym::detail
