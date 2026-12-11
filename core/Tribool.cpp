// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/core/Tribool.hpp"

#include <ostream>

namespace musym::core
{

std::ostream& operator<<(std::ostream& Stream, Tribool T)
{
    return Stream << T.toString();
}

}    // namespace musym::core
