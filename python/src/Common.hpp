// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "musym/Errors.hpp"
#include "musym/ReasoningPolicy.hpp"
#include "musym/SymInt.hpp"

namespace musym::py
{
namespace nb = nanobind;

using OptPolicy = std::optional<ReasoningPolicy>;

/// \brief Resolves an omitted policy at call time.
///
/// Reading the process default any earlier (a default argument, module registration) would freeze it on import and
/// bypass later scoped contexts.
inline ReasoningPolicy resolve(OptPolicy const& Policy)
{
    return Policy.has_value() ? *Policy : currentReasoningPolicy();
}

/// \brief A Python int as an int64 in [-(2**63 - 1), 2**63 - 1], the range of an integer literal. The error messages
///        name the argument by \p What.
/// \throws nb::type_error for a bool or a non-int, and std::overflow_error (OverflowError) outside the range.
std::int64_t int64FromInt(nb::handle Value, char const* What);

/// \brief A Python int as the exponent of a power.
/// \throws nb::type_error for a bool or a non-int, nb::value_error for a negative int, and std::overflow_error
///         (OverflowError) from 2**64 on.
std::uint64_t exponentFromInt(nb::handle Value);

/// \brief Raise the Python exception mirroring an error struct (musym.errors), carrying kind and detail.
[[noreturn]] void raise(SortError const& Error);
/// \brief Text that does not parse is a ValueError; text of the wrong sort is a SortError.
[[noreturn]] void raise(ParseFailure const& Failure);
[[noreturn]] void raise(EvaluationError const& Error);

template<typename T, typename E>
T valueOrRaise(std::expected<T, E> Result)
{
    if (!Result.has_value())
        raise(Result.error());
    return std::move(*Result);
}

void bindTribool(nb::module_& m);
void bindSymInt(nb::module_& m);
void bindSymPredicate(nb::module_& m);
void bindReasoning(nb::module_& m);

}    // namespace musym::py
