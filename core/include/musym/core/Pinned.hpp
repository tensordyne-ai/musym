// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

namespace musym::core::detail
{

/// \brief Inheriting from this class makes children uncopyable and immovable.
struct Pinned
{
    Pinned()  = default;
    ~Pinned() = default;

    Pinned(Pinned const&)            = delete;
    Pinned(Pinned&&)                 = delete;
    Pinned& operator=(Pinned const&) = delete;
    Pinned& operator=(Pinned&&)      = delete;
};

}    // namespace musym::core::detail
