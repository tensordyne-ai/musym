// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <utility>

#include "musym/Pinned.hpp"

namespace musym
{

/// \brief The reasoning methods a query may use (musym's core, musym/core/Reasoner.hpp).
enum class Efforts : std::uint8_t
{
    /// \brief Bounds over intervals, linear facts, congruences and one-step combination.
    Low,

    /// \brief Also Fourier–Motzkin projection and case splits when the \c Low bounds do not decide.
    Medium,

    /// \brief Also exact Presburger reasoning with ISL on what the core leaves undecided. The built-in process default.
    ///
    /// ISL answers only quasi-affine questions within a per-query operation budget. High decides every question Medium
    /// decides, at a higher cost.
    High,
};

/// \brief Options that affect reasoning or cache identity.
///
/// Equal policies must be interchangeable because policy is part of cache identity.
struct ReasoningPolicy
{
    /// \brief Selects the effort that a default-constructed policy will use.
    ///
    /// Call once at startup, before anything reads the default. The first selection fixes the process
    /// default. Re-selecting it is a no-op; selecting another effort throws \c std::logic_error. Explicit
    /// policies are unaffected.
    static void selectDefaultEffort(Efforts Effort);

    /// \brief Returns the selected default, or the built-in default, without fixing it.
    static Efforts peekDefaultEffort();

    /// \brief Returns the effort used by a default-constructed policy.
    ///
    /// Reading fixes the selected effort, or the built-in effort if none was selected.
    static Efforts defaultEffort();

    /// \brief The reasoning methods a query may use. Defaults to the process default.
    Efforts Effort = defaultEffort();

    friend bool operator==(ReasoningPolicy const&, ReasoningPolicy const&) = default;
};

/// \brief Copyable context inherited by calls that omit a policy.
///
/// \c min, \c max and \c abs do not inherit it when they construct a node: they use the process default, so equal
/// operands give equal nodes on every thread.
///
/// The context carries policy by value. Callers supply facts separately, and the library manages mutable query state.
struct ReasoningContext
{
    ReasoningPolicy Policy;

    friend bool operator==(ReasoningContext const&, ReasoningContext const&) = default;
};

/// \brief Returns this thread's context, or one using the process default.
ReasoningContext currentReasoningContext();

/// \brief Returns the policy inherited by calls that omit one.
///
/// Explicit policies take precedence, even when default-constructed.
ReasoningPolicy currentReasoningPolicy();

/// \brief Sets the current thread's context until the guard is destroyed.
///
/// Contexts nest and restore on normal return or exception unwinding. Destroy guards in LIFO order on the
/// creating thread. Capture a \c ReasoningContext, not the guard, across task or thread boundaries.
class ScopedReasoningContext final : detail::Pinned
{
public:
    explicit ScopedReasoningContext(ReasoningContext Context);
    ~ScopedReasoningContext();

private:
    ReasoningContext        mContext;
    ReasoningContext const* mPrevious;
};

// A ReasoningContext can be copied. A ScopedReasoningContext cannot be copied or moved, and its destructor does not
// throw.
static_assert(std::is_copy_constructible_v<ReasoningContext>);
static_assert(std::is_copy_assignable_v<ReasoningContext>);
static_assert(!std::is_copy_constructible_v<ScopedReasoningContext>);
static_assert(!std::is_copy_assignable_v<ScopedReasoningContext>);
static_assert(!std::is_move_constructible_v<ScopedReasoningContext>);
static_assert(!std::is_move_assignable_v<ScopedReasoningContext>);
static_assert(std::is_nothrow_destructible_v<ScopedReasoningContext>);

/// \brief Wraps a task so each invocation uses the captured reasoning context.
///
/// Use when submitting asynchronous work. The wrapper restores the worker's context on return or
/// exception unwinding. It has the same copyability as \p Task and supports move-only tasks.
///
/// This wrapper does not cross coroutine suspension; schedulers must capture and install the context at
/// each resumption.
template<typename Callable>
[[nodiscard]] auto captureCurrentReasoningContext(Callable&& Task)
{
    using TaskType = std::decay_t<Callable>;
    return [Context = currentReasoningContext(), Task = TaskType { std::forward<Callable>(Task) }]<typename... ArgumentTypes>(
               ArgumentTypes&&... Arguments
           ) mutable -> decltype(auto)
    {
        ScopedReasoningContext const Scope { Context };
        return std::invoke(Task, std::forward<ArgumentTypes>(Arguments)...);
    };
}

}    // namespace musym

template<>
struct std::hash<musym::ReasoningPolicy>
{
    std::size_t operator()(musym::ReasoningPolicy const& Policy) const noexcept
    {
        return std::hash<std::uint8_t> {}(static_cast<std::uint8_t>(Policy.Effort));
    }
};
