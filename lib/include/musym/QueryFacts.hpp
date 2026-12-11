// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <utility>

#include "musym/Declarations.hpp"
#include "musym/SymPredicate.hpp"

namespace musym
{

namespace detail
{

class FactsInterner;

}    // namespace detail

/// \brief Immutable snapshot of the predicates assumed for reasoning.
///
/// Snapshots with equal canonical predicates compare equal, even when built from distinct
/// environments: the library interns each snapshot for the lifetime of the process, so equal snapshots share one
/// storage. Copies are safe to use in cache keys and remain valid after the source \c SymEnv changes.
///
/// A moved-from \c QueryFacts holds no snapshot: only assign to it or destroy it.
class QueryFacts final
{
public:
    /// \brief The canonical, deduplicated relevant predicates.
    SymPredicateList const& predicates() const noexcept;

    /// \brief Precomputed hash of the canonical predicates.
    std::size_t hash() const noexcept;

    /// \brief Returns a snapshot containing this snapshot's predicates and \p Additional.
    QueryFacts with(SymPredicateList const& Additional) const;

    /// \brief Returns all predicates in a stable order.
    /// \throws std::length_error if a predicate's text exceeds \c MaxTextLength bytes.
    std::string toString() const;

    /// \brief Equality of the canonical predicate lists.
    friend bool operator==(QueryFacts const& LHS, QueryFacts const& RHS);

    friend QueryFacts makeQueryFacts(SymPredicateList Predicates);

private:
    friend struct detail::Access;
    friend class detail::FactsInterner;

    struct Data;

    explicit QueryFacts(std::shared_ptr<Data const> Data) : mData(std::move(Data)) {}

    std::shared_ptr<Data const> mData;
};

/// \brief Builds an immutable snapshot of \p Predicates in canonical order, without duplicates or the constant true.
QueryFacts makeQueryFacts(SymPredicateList Predicates);

/// \brief The immutable snapshot containing no predicates.
///
/// Reusing this process-lifetime value avoids rebuilding the empty snapshot for assumption-free
/// queries.
QueryFacts const& noFacts();

}    // namespace musym

template<>
struct std::hash<musym::QueryFacts>
{
    std::size_t operator()(musym::QueryFacts const& Facts) const noexcept { return Facts.hash(); }
};
