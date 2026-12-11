// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "musym/core/Hashing.hpp"

namespace musym::core
{
class Node;
}    // namespace musym::core

namespace musym::core::detail
{

// GCC and upstream Clang define __SANITIZE_ADDRESS__; Apple Clang only reports the feature.
#if defined(__SANITIZE_ADDRESS__)
inline constexpr bool AddressSanitized = true;    ///< whether this build runs AddressSanitizer
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
inline constexpr bool AddressSanitized = true;
#else
inline constexpr bool AddressSanitized = false;
#endif
#else
inline constexpr bool AddressSanitized = false;
#endif

/// \brief Maps node pointers to values for caches and indexes that only grow.
/// \details Uses open addressing with entries stored directly in a table whose size is a power of two. At most three
/// quarters of the slots are occupied. Supports the subset of std::unordered_map's interface used by the reasoner,
/// with `find` returning an entry pointer and `end()` returning null. Keys must be non-null.
/// Unlike std::unordered_map, `try_emplace`, `insert_or_assign` and `operator[]` can move every entry, even for an
/// existing key. Do not retain references into the map across these calls or pass them as arguments to these calls.
/// AddressSanitizer builds also move every entry on some calls that do not grow the table, so AddressSanitizer
/// reports a retained reference. `find` moves no entries.
template<typename ValueT>
class NodeMap
{
public:
    struct Entry
    {
        Node const* first = nullptr;    // null for a free slot
        ValueT      second {};
    };

    Entry* find(Node const* const Key) noexcept { return const_cast<Entry*>(std::as_const(*this).find(Key)); }

    Entry const* find(Node const* const Key) const noexcept
    {
        if (mSlots.empty())
            return nullptr;
        auto const& S = mSlots[slotOf(Key)];
        return S.first == Key ? &S : nullptr;
    }

    Entry* end() noexcept { return nullptr; }

    Entry const* end() const noexcept { return nullptr; }

    bool empty() const noexcept { return mCount == 0; }

    /// \brief Returns the entry for \p Key and whether it was inserted; constructs new values from \p Args.
    template<typename... ArgsT>
    std::pair<Entry*, bool> try_emplace(Node const* const Key, ArgsT&&... Args)
    {
        // Grow before probing, even for an existing key, to avoid probing twice.
        if (4 * (mCount + 1) > 3 * mSlots.size())    // at most three quarters full
            grow();
        else if (AddressSanitized && indexOf(Key) < InitialCapacity)
            relocate();
        auto const i = slotOf(Key);
        if (mSlots[i].first == Key)
            return { &mSlots[i], false };
        mSlots[i] = Entry { Key, ValueT(std::forward<ArgsT>(Args)...) };
        ++mCount;
        return { &mSlots[i], true };
    }

    void insert_or_assign(Node const* const Key, ValueT Value)
    {
        // try_emplace leaves Value untouched when Key is present
        if (auto const [Found, Inserted] = try_emplace(Key, std::move(Value)); !Inserted)
            Found->second = std::move(Value);
    }

    ValueT& operator[](Node const* const Key) { return try_emplace(Key).first->second; }

private:
    /// \brief Computes the first probe index by Fibonacci hashing the address; its low bits reflect node alignment.
    std::size_t indexOf(Node const* const Key) const noexcept
    {
        auto const Address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(Key));
        return (Address * GoldenRatio64) >> (64U - mIndexBits);
    }

    /// \brief Finds the slot holding \p Key or the first free slot in its probe sequence.
    std::size_t slotOf(Node const* const Key) const noexcept
    {
        assert(Key != nullptr && "null marks a free slot");
        auto i = indexOf(Key);
        // A free slot means the key is absent. This holds only because no entry is removed: removing one would
        // leave a free slot in front of the entries that were placed past it.
        while (mSlots[i].first != Key && mSlots[i].first != nullptr)
            i = (i + 1) & (mSlots.size() - 1);
        return i;
    }

    void grow()
    {
        auto OldSlots = std::exchange(mSlots, std::vector<Entry>(std::max(InitialCapacity, 2 * mSlots.size())));
        mIndexBits    = static_cast<unsigned>(std::countr_zero(mSlots.size()));
        for (auto& E : OldSlots)
            if (E.first != nullptr)
                mSlots[slotOf(E.first)] = std::move(E);
    }

    /// \brief Moves every entry to a new table of the same size, so AddressSanitizer reports references to the old one.
    /// \details try_emplace calls this for keys whose first probe index is below InitialCapacity: on every call at the
    /// initial capacity, and on InitialCapacity / capacity of the calls above it. A call moves InitialCapacity slots on
    /// average.
    void relocate()
    {
        std::vector<Entry> Moved(mSlots.size());
        std::ranges::move(mSlots, Moved.begin());
        mSlots = std::move(Moved);
    }

    static constexpr std::size_t InitialCapacity = 16;

    std::vector<Entry> mSlots;
    std::size_t        mCount     = 0;
    unsigned           mIndexBits = 0;    // log2 of mSlots.size()
};

}    // namespace musym::core::detail
