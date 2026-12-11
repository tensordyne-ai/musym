// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include "musym/Pinned.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/core/Expr.hpp"
#include "musym/core/Relation.hpp"

namespace musym::detail
{

#if MUSYM_QUERY_RECORDER

/// \brief Records outermost reasoning queries when \c MUSYM_RECORD is set. Nested queries on this thread are skipped.
///
/// \details \c MUSYM_RECORD is a path prefix in an existing directory. Each process appends each distinct query to
/// `PREFIX.<pid>.tsv` when first asked, and writes its call counts to `PREFIX.<pid>.calls` at exit. The count file is
/// renamed into place once complete, and a process removes a count file left under its name when it starts. A forked
/// child starts its own files with its first query. Queries and facts are in the core printer's syntax.
///
/// Record an outermost `canonicalize`, `prove`, `signOf`, or range query and skip its nested queries. Constructing
/// `min`, `max`, or `abs` canonicalizes without facts, so the recorder sees a fact-free `canon` query. The
/// recording omits reasoning effort. Literal expressions and Boolean proof results return before reaching the
/// recorder.
///
/// A file failure produces a warning and stops recording. If the query file cannot be opened, recording never starts;
/// if a later write fails, recording stops at that write. If the count file cannot be written, no count file appears.
///
/// Building with \c MUSYM_QUERY_RECORDER adds out-of-line constructor and destructor calls at each entry point that
/// reaches the recorder, even without \c MUSYM_RECORD.
class RecordedQuery final : Pinned
{
public:
    /// \brief Records the query \p Kind (`canon`, `sign` or `range`) of \p Value under \p Facts.
    RecordedQuery(char const* Kind, core::Expr Value, QueryFacts const& Facts);
    /// \brief Records the proof of \p Question under \p Facts.
    RecordedQuery(core::Relation const& Question, QueryFacts const& Facts);
    ~RecordedQuery();

private:
    bool mCountsDepth;    ///< whether this guard counts toward the thread's query depth
};

#else

/// \brief Compiles away when musym is built without \c MUSYM_QUERY_RECORDER.
class RecordedQuery final : Pinned
{
public:
    RecordedQuery(char const* /*Kind*/, core::Expr /*Value*/, QueryFacts const& /*Facts*/) {}

    RecordedQuery(core::Relation const& /*Question*/, QueryFacts const& /*Facts*/) {}
};

#endif

}    // namespace musym::detail
