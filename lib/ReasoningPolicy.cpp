// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/ReasoningPolicy.hpp"

#include <atomic>
#include <exception>
#include <stdexcept>
#include <utility>

namespace musym
{
namespace
{

constexpr Efforts BuiltInDefault = Efforts::High;

/// \brief Value of \c FixedDefault before any effort has been selected or read.
constexpr int UnsetDefault = -1;

/// \brief The process default effort once selected or first read, otherwise \c UnsetDefault.
///
/// Reasoning calls normally read the process default; selecting a different effort is rare.
/// Atomic loads avoid a mutex on these frequent reads. Compare-exchange sets the default once and
/// returns the existing value to callers attempting to select a different effort.
std::atomic<int> FixedDefault { UnsetDefault };

/// \brief Sets an unset default to \p Effort and returns the process default.
Efforts initializeDefaultEffort(Efforts Effort)
{
    int Fixed = UnsetDefault;
    if (FixedDefault.compare_exchange_strong(Fixed, static_cast<int>(Effort)))
        return Effort;
    return static_cast<Efforts>(Fixed);
}

thread_local ReasoningContext const* ActiveReasoningContext = nullptr;

}    // namespace

void ReasoningPolicy::selectDefaultEffort(Efforts Effort)
{
    if (initializeDefaultEffort(Effort) != Effort)
        throw std::logic_error("cannot change the default reasoning effort after it has been selected or read");
}

Efforts ReasoningPolicy::peekDefaultEffort()
{
    auto const Fixed = FixedDefault.load();
    return Fixed == UnsetDefault ? BuiltInDefault : static_cast<Efforts>(Fixed);
}

Efforts ReasoningPolicy::defaultEffort()
{
    if (auto const Fixed = FixedDefault.load(); Fixed != UnsetDefault)
        return static_cast<Efforts>(Fixed);
    return initializeDefaultEffort(BuiltInDefault);
}

ReasoningContext currentReasoningContext()
{
    if (ActiveReasoningContext != nullptr)
        return *ActiveReasoningContext;
    return ReasoningContext { .Policy = { .Effort = ReasoningPolicy::defaultEffort() } };
}

ReasoningPolicy currentReasoningPolicy()
{
    return currentReasoningContext().Policy;
}

ScopedReasoningContext::ScopedReasoningContext(ReasoningContext Context) :
    mContext { std::move(Context) },
    mPrevious { ActiveReasoningContext }
{
    // A live scope freezes the process default.
    (void)ReasoningPolicy::defaultEffort();
    ActiveReasoningContext = &mContext;
}

ScopedReasoningContext::~ScopedReasoningContext()
{
    // LIFO destruction on the creating thread is required to restore the context chain.
    if (ActiveReasoningContext != &mContext)
        std::terminate();
    ActiveReasoningContext = mPrevious;
}

}    // namespace musym
