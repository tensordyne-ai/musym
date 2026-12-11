// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstdint>
#include <expected>

#include "musym/Errors.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/ReasoningPolicy.hpp"
#include "musym/SymEnv.hpp"
#include "musym/SymInt.hpp"

namespace musym
{

/// \brief Forward difference of \p Expr in \p Symbol over one \p Step.
/// \param Step How far \p Symbol advances, one unit by default.
/// \param Order Number of times to apply the forward difference.
/// \throws std::overflow_error if \p Expr with \p Symbol advanced, or a difference, needs a literal outside the int64
///         range.
std::expected<SymInt, DifferenceError> forwardDifference(
    SymInt const&          Expr,
    SymInt const&          Symbol,
    QueryFacts const&      Facts,
    std::uint32_t          Step   = 1,
    std::uint32_t          Order  = 1,
    ReasoningPolicy const& Policy = currentReasoningPolicy()
);

/// \copydoc forwardDifference(SymInt const&, SymInt const&, QueryFacts const&, std::uint32_t, std::uint32_t, ReasoningPolicy const&)
std::expected<SymInt, DifferenceError> forwardDifference(
    SymInt const&          Expr,
    SymInt const&          Symbol,
    ScopeId const&         Scope,
    std::uint32_t          Step   = 1,
    std::uint32_t          Order  = 1,
    ReasoningPolicy const& Policy = currentReasoningPolicy()
);

}    // namespace musym
