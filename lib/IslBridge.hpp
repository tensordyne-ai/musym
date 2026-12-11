// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "musym/Declarations.hpp"
#include "musym/Tribool.hpp"
#include "musym/core/Expr.hpp"
#include "musym/core/Relation.hpp"

namespace musym::detail::isl_bridge
{

/// \brief Limits on ISL work while building a domain and answering each query.
struct QueryLimits
{
    unsigned long MaxOperations      = 250'000;    ///< ISL operations for each of: translating a query, building the domain, answering it.
    std::size_t   MaxDimensions      = 64;         ///< Symbols, one dimension each, in one ISL space.
    std::size_t   MaxPredicates      = 256;        ///< Domain relations translated into one ISL space.
    std::size_t   MaxExpressionDepth = 256;        ///< Nodes on the longest path of a translated expression.
    std::size_t   MaxPieces          = 256;        ///< Pieces in one translated piecewise-affine expression.
};

/// \brief Facts that define one ISL reasoning domain.
struct DomainFacts
{
    /// \brief Relations assumed to hold together. The constant true constrains nothing and is ignored.
    std::vector<core::RelationResult> Relations;

    /// \brief The symbols that become the domain's dimensions.
    /// \details The space is built once for these symbols, so an expression that names another symbol is not
    /// representable.
    SymbolSet Symbols;
};

/// \brief Categorized result of the most recent ISL query.
enum class QueryOutcomes : std::uint8_t
{
    Answered,
    Undecided,
    Unsupported,
    ContradictoryDomain,
    QuotaExhausted,
    BackendFailure,
    Count,
};

/// \brief Per-thread ISL backend diagnostics.
class Backend final
{
public:
    static Backend& current();

    std::uint64_t queryCount() const;
    void          resetQueryCount();

    /// \brief Number of Oracles constructed on this thread.
    std::uint64_t oracleConstructionCount() const;
    void          resetOracleConstructionCount();

    std::uint64_t outcomeCount(QueryOutcomes Outcome) const;
    void          resetOutcomeCounts();

    void beginQuery();
    void recordOracleConstruction();
    void recordOutcome(QueryOutcomes Outcome);

private:
    std::uint64_t                                                             mQueryCount              = 0;
    std::uint64_t                                                             mOracleConstructionCount = 0;
    std::array<std::uint64_t, static_cast<std::size_t>(QueryOutcomes::Count)> mOutcomeCounts {};
};

/// \brief ISL reasoning domain for one set of facts.
///
/// Checks whether the domain is empty and answers range, sign, relational, and zero queries for quasi-affine core
/// expressions: sums, divisions and remainders by positive literals, min, max, and abs. Unsupported queries, quota
/// exhaustion, and ISL failures return conservative results. Allocation failures propagate. Symbol names map to
/// generated ISL dimensions.
///
/// An exact division is defined where its divisor divides its dividend. A fact restricts the domain to the points where
/// it is defined and true. Sign, relational and zero queries decide a property only where their expressions are defined
/// on the whole domain.
///
/// In a supported space, the first call to \c isDomainEmpty or the first query that translates all its expressions
/// builds the domain under a separate operation budget. A query's answer does not depend on earlier calls, but its
/// outcome can. Later queries reuse the domain or report why it is unavailable. Expression queries return conservative
/// results on an empty domain and report \c ContradictoryDomain. An untranslatable expression reports \c Unsupported
/// unless an earlier call found the domain empty or could not build it. In that case, it reports that failure.
///
/// An Oracle owns one ISL context. It may move between threads and be destroyed on any thread, but callers
/// must not query it concurrently.
class Oracle final
{
public:
    explicit Oracle(DomainFacts Facts, QueryLimits Limits = {});
    ~Oracle();

    Oracle(Oracle&&) noexcept;
    Oracle& operator=(Oracle&&) noexcept;
    Oracle(Oracle const&)            = delete;
    Oracle& operator=(Oracle const&) = delete;

    /// \brief Whether the facts define a supported dimension set within the configured limits.
    ///
    /// This cheap pre-check does not guarantee an answer: building the domain can still find contradictory
    /// facts, exhaust the quota, or fail.
    bool hasSupportedSpace() const;

    /// \brief Categorized outcome of the most recent query against this Oracle.
    QueryOutcomes lastOutcome() const;

    /// \brief Range of \p Value over the points of the domain where it is defined, or \c nullopt if not representable.
    /// \details The domain omits facts ISL cannot translate (products, symbolic divisors, facts exceeding configured
    ///          limits). The range is therefore a sound outer bound under the full set of facts, but may not be exact.
    ///          A bound outside [-INT64_MAX, INT64_MAX], the range of core literals, is reported as unbounded.
    std::optional<core::Interval> rangeOf(core::Expr Value) const;

    /// \brief Tightest provable sign of \p Value over the domain.
    Signs signOf(core::Expr Value) const;

    /// \brief Whether \p Lhs <= \p Rhs holds everywhere on the domain (\c true), nowhere (\c false), or
    ///        cannot be decided (\c Indeterminate).
    Tribool provesLessEqual(core::Expr Lhs, core::Expr Rhs) const;

    /// \brief Whether \p Value is identically zero everywhere on the domain.
    bool isZeroOnDomain(core::Expr Value) const;

    /// \brief Whether \p Value is defined and nonzero at every integer point of the domain.
    ///
    /// Decides equalities that no sign settles, such as `8*j != 1` or `N != 3` given `mod(N, 4) == 0`: the
    /// difference takes both signs over the domain, but no integer point makes it zero.
    bool isNonzeroOnDomain(core::Expr Value) const;

    /// \brief Whether the facts ISL can translate rule out every integer assignment.
    /// \details Returns false if ISL finds a nonempty domain, cannot build the domain, or has no supported space.
    /// Use \c lastOutcome to tell a nonempty domain from a failure.
    bool isDomainEmpty() const;

private:
    class Impl;
    std::unique_ptr<Impl> mImpl;
};

}    // namespace musym::detail::isl_bridge
