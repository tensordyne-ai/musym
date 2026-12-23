// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

// Shared by musym-bench and the separately built SymEngine comparison drivers.
#pragma once

#include <string>
#include <string_view>

/// \brief Quotes \p Text for JSON and replaces control characters below U+0020 with spaces.
inline std::string quoteJsonString(std::string_view Text)
{
    std::string Result = "\"";
    for (char const C : Text)
    {
        if (C == '"' || C == '\\')
            Result += '\\';
        if (static_cast<unsigned char>(C) < 0x20)
            Result += ' ';
        else
            Result += C;
    }
    return Result + '"';
}
