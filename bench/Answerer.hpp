// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "musym/Pinned.hpp"

#include "Corpus.hpp"

namespace musym::bench
{

/// \brief Answers a corpus parsed at construction. Concurrent \c answer calls require Isolated=false.
class Answerer : detail::Pinned
{
public:
    virtual ~Answerer() = default;

    /// \brief Whether query \p Index and all its facts parsed. A query that did not parse is answered `!unparsed`.
    virtual bool isParsed(std::size_t Index) const = 0;

    /// \brief Returns the answer to query \p Index with its measured and full query times
    ///        (ADAPTERS.md, Answerers and timing).
    /// \param Isolated Answer without reasoning state from earlier queries.
    virtual Answer answer(std::size_t Index, bool Isolated) = 0;

    /// \brief Clears reasoning state from earlier queries.
    virtual void reset() = 0;
};

/// \brief The nanoseconds from \p Start to now.
inline std::int64_t nanosecondsSince(std::chrono::steady_clock::time_point Start)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - Start).count();
}

/// \brief Formats a sign for the answer file. The public and core \c Signs types use the same enumerators.
template<typename SignsT>
std::string signText(SignsT Sign)
{
    switch (Sign)
    {
    case SignsT::Negative: return "Negative";
    case SignsT::NonPositive: return "NonPositive";
    case SignsT::Zero: return "Zero";
    case SignsT::NonNegative: return "NonNegative";
    case SignsT::Positive: return "Positive";
    case SignsT::Indeterminate: return "Indeterminate";
    }
    std::unreachable();
}

}    // namespace musym::bench
