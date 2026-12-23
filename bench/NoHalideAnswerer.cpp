// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "HalideAnswerer.hpp"

namespace musym::bench
{

std::unique_ptr<Answerer> makeHalideAnswerer(std::vector<CorpusQuery> const& /*Queries*/)
{
    return nullptr;
}

}    // namespace musym::bench
