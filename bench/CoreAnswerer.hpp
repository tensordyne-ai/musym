// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "musym/core/Expr.hpp"
#include "musym/core/Reasoner.hpp"
#include "musym/core/Relation.hpp"

#include "Answerer.hpp"
#include "Corpus.hpp"

namespace musym::bench
{

/// \brief Answers with musym's core at one effort. Timing includes reasoner preparation; the full time adds parsing
///        the query and its facts into the shared or isolated context (ADAPTERS.md).
class CoreAnswerer final : public Answerer
{
public:
    /// \brief Retains \p Queries for reparsing isolated queries; the corpus must outlive this answerer.
    CoreAnswerer(std::vector<CorpusQuery> const& Queries, core::Efforts Effort);

    bool isParsed(std::size_t Index) const override { return mQueries[Index].has_value(); }

    /// \brief With \p Isolated, both modes time reasoner preparation. Only full timing includes parsing in the fresh context.
    Answer answer(std::size_t Index, bool Isolated) override;

    /// \brief Drops prepared reasoners while keeping interned nodes. Must not run concurrently with \c answer.
    void reset() override;

private:
    struct ParsedQuery
    {
        QueryKinds                                     Kind;
        std::variant<core::Expr, core::RelationResult> Question;    ///< the relation for `prove`, else the expression
        std::vector<core::RelationResult>              Facts;       ///< without the domain facts, which the core implies
    };

    static std::optional<ParsedQuery> parse(core::Context& Ctx, CorpusQuery const& Query);
    /// \brief The answer to \p Query as text; calls \p stop after the reasoning, before printing.
    std::string answerText(core::Reasoner const& Reasoner, ParsedQuery const& Query, std::function<void()> const& stop) const;

    /// \brief A reasoner shared by queries with the same fact list. The first such query prepares it.
    struct Prepared
    {
        std::once_flag                        Once;
        std::unique_ptr<core::Reasoner const> Reasoner;
        Setup                                 Prepare;
    };

    std::vector<CorpusQuery> const&         mCorpus;
    core::Efforts                           mEffort;
    core::Context                           mContext;
    std::vector<std::optional<ParsedQuery>> mQueries;
    std::vector<std::int64_t>               mParseNanoseconds;    ///< parse time per query, measured in the constructor
    std::vector<std::size_t>                mFactLists;           ///< per query, the index of its distinct fact list
    std::vector<Prepared>                   mPrepared;            ///< per distinct fact list
};

}    // namespace musym::bench
