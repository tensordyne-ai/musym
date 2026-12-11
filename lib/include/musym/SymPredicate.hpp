// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <string>
#include <utility>

#include <fmt/format.h>

#include "musym/Declarations.hpp"
#include "musym/Errors.hpp"
#include "musym/ReasoningPolicy.hpp"
#include "musym/Tribool.hpp"

namespace musym
{

/// \brief A relation between integer expressions, or a Boolean constant.
///
/// A relation is stored as a comparison of one core expression `v` with 0: `v == 0`, `v != 0` or `v <= 0` (see
/// musym/core/Relation.hpp). For example, `x < y` is stored as `x - y + 1 <= 0`. Construction folds a relation that it
/// can decide without facts, such as `2*x == 3`, to a Boolean constant. A predicate cannot hold a conjunction or a
/// disjunction, so prove each relation separately.
class SymPredicate final
{
public:
    /// \brief The constant true / false predicates.
    static SymPredicate alwaysTrue();
    static SymPredicate alwaysFalse();

    /// \brief Parse \p Text and require a relation or a Boolean constant.
    /// \return the \c SymPredicate, a \c ParseError when the text does not parse, or a \c SortError on an
    ///         arithmetic root.
    static std::expected<SymPredicate, ParseFailure> parse(std::string const& Text);

    SymbolSet freeSymbols() const;

    /// \brief Prints the predicate in the syntax accepted by \c parse.
    /// \details Division appears only as named calls, as in \c SymInt::toString(). Terms print in a deterministic order.
    /// \throws std::length_error if the full predicate text exceeds \c MaxTextLength bytes.
    std::string toString() const;

    /// \brief Prints the predicate as \c toString() does, with each symbol's name rendered by \p RenderSymbol.
    /// \details \p RenderSymbol must not throw.
    /// \throws std::length_error if the full predicate text exceeds \c MaxTextLength bytes.
    std::string toString(SymbolRenderer const& RenderSymbol) const;

    /// \brief Whether the predicate contains no free symbols.
    bool isStatic() const;

    /// \brief The negated relation: `v <= 0` becomes `-v + 1 <= 0`, `v == 0` becomes `v != 0`.
    friend SymPredicate operator!(SymPredicate const& Value);

    /// \brief Whether two predicates have the same structure.
    ///
    /// There is no \c operator==: it builds a predicate for \c SymInt, so structural identity is
    /// consistently spelled \c structurallyEqual for both sorts.
    friend bool structurallyEqual(SymPredicate const& LHS, SymPredicate const& RHS);

    // These overloads call the proof functions declared in Prove.hpp.

    /// \brief Proves or disproves this predicate under the facts visible from \p Scope.
    Tribool prove(ScopeId const& Scope, ReasoningPolicy const& Policy = currentReasoningPolicy()) const;

    /// \brief Proves or disproves this predicate under \p Facts.
    Tribool prove(QueryFacts const& Facts, ReasoningPolicy const& Policy = currentReasoningPolicy()) const;

private:
    friend struct detail::Access;
    friend struct SymPredicateHash;

    enum class Kinds : std::uint8_t
    {
        False,
        True,
        Equal,        ///< `mValue == 0`
        NotEqual,     ///< `mValue != 0`
        LessEqual,    ///< `mValue <= 0`
    };

    SymPredicate(Kinds Kind, core::Node const* Value) noexcept : mKind(Kind), mValue(Value) {}

    Kinds             mKind;
    core::Node const* mValue;
};

/// \brief Namespace-scope redeclaration of the hidden friend above. \see the \c SymInt counterpart.
bool structurallyEqual(SymPredicate const& LHS, SymPredicate const& RHS);

struct SymPredicateHash
{
    std::size_t operator()(SymPredicate const& Value) const noexcept;
};

struct SymPredicateEqual
{
    bool operator()(SymPredicate const& LHS, SymPredicate const& RHS) const noexcept { return structurallyEqual(LHS, RHS); }
};

}    // namespace musym

template<>
struct std::hash<musym::SymPredicate>
{
    std::size_t operator()(musym::SymPredicate const& Value) const noexcept { return musym::SymPredicateHash {}(Value); }
};

template<>
struct fmt::formatter<musym::SymPredicate> : fmt::formatter<std::string>
{
    auto format(musym::SymPredicate const& Value, fmt::format_context& Ctx) const
    {
        return fmt::formatter<std::string>::format(Value.toString(), Ctx);
    }
};
