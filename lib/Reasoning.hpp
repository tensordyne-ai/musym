// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

// Reasoning entry points using per-fact-set pools of core::Reasoner instances and ISL oracles, with process-wide answer
// tables. At Efforts::High, ISL answers queries the core leaves undecided. Answers depend only on the question, fact set
// and effort, so a cached answer equals a fresh one from any reasoner or oracle of the fact set.

#include <cstddef>

#include "musym/Declarations.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/ReasoningPolicy.hpp"
#include "musym/Tribool.hpp"
#include "musym/core/Expr.hpp"
#include "musym/core/Relation.hpp"

namespace musym::detail
{

/// \brief Whether \p Question holds wherever \p Facts do. Under facts the core or ISL finds contradictory, nothing is
///        decided.
Tribool prove(core::RelationResult const& Question, QueryFacts const& Facts, ReasoningPolicy const& Policy);

/// \see musym::isSatisfiable
Tribool isSatisfiable(QueryFacts const& Facts, ReasoningPolicy const& Policy);

/// \brief The tightest sign of \p Value proved under \p Facts.
Signs signOf(core::Expr Value, QueryFacts const& Facts, ReasoningPolicy const& Policy);

/// \brief An interval containing every value \p Value takes where \p Facts hold.
core::Interval rangeOf(core::Expr Value, QueryFacts const& Facts, ReasoningPolicy const& Policy);

/// \brief The canonical form of \p Value under \p Facts; \p Value itself under contradictory facts.
core::Expr canonical(core::Expr Value, QueryFacts const& Facts, ReasoningPolicy const& Policy);

/// \brief Entry counts of the answer tables, for tests that check a repeated question hits its entry.
struct AnswerTableSizes
{
    std::size_t Proofs;
    std::size_t Signs;
    std::size_t Ranges;
    std::size_t Canonical;
};

AnswerTableSizes answerTableSizes();

/// \brief Clears the answer tables and the cached fact sets' reasoners and ISL oracles.
void clearReasoningTables();

}    // namespace musym::detail
