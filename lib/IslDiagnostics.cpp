// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <cstddef>
#include <cstdint>

#include "IslBridge.hpp"

namespace musym::detail::isl_bridge
{

Backend& Backend::current()
{
    thread_local Backend Instance;
    return Instance;
}

std::uint64_t Backend::queryCount() const
{
    return mQueryCount;
}

void Backend::resetQueryCount()
{
    mQueryCount = 0;
}

std::uint64_t Backend::oracleConstructionCount() const
{
    return mOracleConstructionCount;
}

void Backend::resetOracleConstructionCount()
{
    mOracleConstructionCount = 0;
}

std::uint64_t Backend::outcomeCount(QueryOutcomes Outcome) const
{
    auto const Index = static_cast<std::size_t>(Outcome);
    return Index < mOutcomeCounts.size() ? mOutcomeCounts[Index] : 0;
}

void Backend::resetOutcomeCounts()
{
    mOutcomeCounts.fill(0);
}

void Backend::beginQuery()
{
    ++mQueryCount;
}

void Backend::recordOracleConstruction()
{
    ++mOracleConstructionCount;
}

void Backend::recordOutcome(QueryOutcomes Outcome)
{
    ++mOutcomeCounts[static_cast<std::size_t>(Outcome)];
}

}    // namespace musym::detail::isl_bridge
