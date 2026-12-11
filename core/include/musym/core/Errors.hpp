// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstdint>
#include <string>

namespace musym::core
{

/// \brief Why text could not be parsed.
enum class ParseErrors : std::uint8_t
{
    Syntax,
    /// A literal that is not an integer, such as `1.5`. Division outside a rounding function denotes exact division.
    NonIntegerLiteral,
    UnknownFunction,
    /// A literal or normalized expression exceeds the int64 range, or parsing or node depth exceeds \c MaxDepth.
    Overflow,
};

/// \brief Error from parsing text, with a diagnostic detail.
struct ParseError
{
    ParseErrors Kind;
    std::string Detail;
};

}    // namespace musym::core
