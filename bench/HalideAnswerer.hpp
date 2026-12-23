// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <memory>
#include <vector>

#include "Answerer.hpp"
#include "Corpus.hpp"

namespace musym::bench
{

/// \brief The answerer that asks Halide's simplifier and bounds inference, or null when musym-bench was built
/// without Halide (`MUSYM_HALIDE_DIR`, ADAPTERS.md).
std::unique_ptr<Answerer> makeHalideAnswerer(std::vector<CorpusQuery> const& Queries);

}    // namespace musym::bench
