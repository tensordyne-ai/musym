// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

// Private object pool for per-fact-set reasoners and oracles.

#include <array>
#include <cstddef>
#include <memory>
#include <mutex>
#include <utility>

namespace musym::detail
{

/// \brief Stores up to \p Size objects, each constructed on first use and leased to one thread at a time.
/// \details Leases the first available object, or waits for the first object if all are leased.
/// Sequential leases reuse the first object; additional objects are constructed only for concurrent leases.
template<typename T, std::size_t Size>
class Pool final
{
public:
    /// \brief Holds a pool object's lock until the lease is destroyed.
    class Lease final
    {
    public:
        Lease(std::unique_lock<std::mutex> Lock, T const& Object) : mLock(std::move(Lock)), mObject(&Object) {}

        T const& operator*() const noexcept { return *mObject; }

        T const* operator->() const noexcept { return mObject; }

    private:
        std::unique_lock<std::mutex> mLock;
        T const*                     mObject;
    };

    /// \brief Leases the first available object, calling \p Build if it has not been constructed.
    /// \details If all objects are leased, waits for the first object's lock.
    /// \pre The calling thread holds no other lease from this pool; waiting on its own lease could deadlock.
    template<typename BuildFn>
    Lease lease(BuildFn const& Build) const
    {
        for (auto& Slot : mSlots)
            if (std::unique_lock Lock { Slot.Mutex, std::try_to_lock }; Lock)
                return leaseLockedSlot(std::move(Lock), Slot, Build);
        return leaseLockedSlot(std::unique_lock { mSlots.front().Mutex }, mSlots.front(), Build);
    }

private:
    struct Slot
    {
        std::mutex               Mutex;
        std::unique_ptr<T const> Object;
    };

    template<typename BuildFn>
    static Lease leaseLockedSlot(std::unique_lock<std::mutex> Lock, Slot& LockedSlot, BuildFn const& Build)
    {
        if (!LockedSlot.Object)
            LockedSlot.Object = Build();
        return { std::move(Lock), *LockedSlot.Object };
    }

    mutable std::array<Slot, Size> mSlots;
};

}    // namespace musym::detail
