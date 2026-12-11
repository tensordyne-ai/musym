// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

// Private hashing helpers for musym cache keys and cache shards.

#include <bit>
#include <cstddef>

#include "musym/core/Hashing.hpp"

namespace musym::detail
{

// FxHash-style mixing step: rotate the seed, xor in the value, multiply.
inline std::size_t hashCombine(std::size_t Seed, std::size_t Value) noexcept
{
    return (std::rotl(Seed, 5) ^ Value) * 0x517cc1b727220a95ull;
}

/// \brief Number of hash bits used to select a shard in the cache of prepared fact sets and in each answer table.
inline constexpr std::size_t ShardBits  = 4;
inline constexpr std::size_t ShardCount = std::size_t { 1 } << ShardBits;

/// \brief Selects a shard from the high bits of \p Hash multiplied by a 64-bit golden-ratio constant.
inline std::size_t shardIndex(std::size_t const Hash)
{
    return (Hash * core::detail::GoldenRatio64) >> (64U - ShardBits);
}

}    // namespace musym::detail
