// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstddef>
#include <cstdint>

/// \file
/// \brief Hash and shard constants shared by the core's tables and the library's caches (library-internal).

namespace musym::core::detail
{

/// \brief The 64-bit golden-ratio constant of boost::hash_combine; multiplying by it spreads the bits of consecutive values.
inline constexpr std::uint64_t GoldenRatio64 = 0x9e3779b97f4a7c15ULL;

/// \brief Alignment of a shard, so that no two shards' mutexes share a cache line: 128 bytes is a line on Apple silicon,
///        and the pair of 64-byte lines that the adjacent-line prefetcher of x86-64 fetches together.
inline constexpr std::size_t ShardAlignment = 128;

}    // namespace musym::core::detail
