// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstdint>

namespace musym
{

/// \brief The operator of a single comparison.
///
/// Comparisons are normalized to these four: `a > b` is stated as `b < a`, and `a >= b` as `b <= a`.
enum class RelationKinds : std::uint8_t
{
    Equal,        ///< `==`
    NotEqual,     ///< `!=`
    Less,         ///< `<`
    LessEqual,    ///< `<=`
};

}    // namespace musym
