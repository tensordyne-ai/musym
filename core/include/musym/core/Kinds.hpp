// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstdint>

namespace musym::core
{

/// The kind of an expression node.
enum class Kinds : std::uint8_t
{
    /// An integer literal.
    Const,
    /// A named integer symbol.
    Sym,
    /// A constant plus a sum of scaled operands.
    Add,
    /// A product of operands raised to positive integer powers.
    Mul,
    /// floor(a/b).
    FloorDiv,
    /// ceil(a/b).
    CeilDiv,
    /// a - b*floor(a/b).
    Mod,
    /// a/b rounded towards zero.
    TruncDiv,
    /// a/b, defined only where b divides a and b is nonzero.
    ExactDiv,
    /// The minimum of two or more operands.
    Min,
    /// The maximum of two or more operands.
    Max,
    /// The absolute value of an operand.
    Abs,
};

}    // namespace musym::core
