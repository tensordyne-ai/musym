// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "musym/QueryFacts.hpp"
#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"

#include "Answerer.hpp"
#include "Corpus.hpp"

namespace musym::bench
{

/// \brief Answers through musym's public entry points at the process default effort. Timing includes fact
///        preparation; the full time adds parsing the query and, for the first query with a fact list, its facts
///        (ADAPTERS.md).
class MusymAnswerer final : public Answerer
{
public:
    explicit MusymAnswerer(std::vector<CorpusQuery> const& Queries);

    bool isParsed(std::size_t Index) const override { return mQueries[Index].has_value(); }

    /// \brief With \p Isolated, clears reasoning caches before timing and makes fresh \c QueryFacts during timing.
    Answer answer(std::size_t Index, bool Isolated) override;

    /// \brief Clears reasoning caches and prepared \c QueryFacts. Must not run concurrently with \c answer.
    void reset() override;

private:
    struct ParsedQuery
    {
        QueryKinds                         Kind;
        std::variant<SymInt, SymPredicate> Question;    ///< the predicate for `prove`, else the expression
        std::size_t                        FactList;    ///< the index of its distinct fact list
    };

    /// \brief A distinct, successfully parsed fact list and its parse time.
    struct FactList
    {
        SymPredicateList Facts;
        Setup            Parse;
    };

    /// \brief Prepares \c QueryFacts once per distinct fact list, on first use.
    struct Prepared
    {
        std::once_flag            Once;
        std::optional<QueryFacts> Facts;
        Setup                     Prepare;
    };

    static std::optional<ParsedQuery> parse(CorpusQuery const& Query, std::size_t FactList);
    /// \brief The answer to \p Query as text; calls \p stop after the reasoning, before printing.
    static std::string answerText(ParsedQuery const& Query, QueryFacts const& Facts, std::function<void()> const& stop);

    std::vector<std::optional<ParsedQuery>> mQueries;
    std::vector<std::int64_t>               mParseNanoseconds;    ///< parse time per query, measured in the constructor
    std::vector<FactList>                   mFactLists;
    std::vector<Prepared>                   mPrepared;    ///< per distinct fact list
};

}    // namespace musym::bench
