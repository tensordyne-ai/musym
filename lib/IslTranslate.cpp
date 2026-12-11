// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "musym/core/Fold.hpp"

#include "IslBridgeInternal.hpp"

namespace musym::detail::isl_bridge
{

bool constrainsDomain(core::RelationResult const& Fact)
{
    auto const* Truth = std::get_if<bool>(&Fact);
    return Truth == nullptr || !*Truth;
}

namespace
{

/// \brief The divisor of \p Division when it is a positive literal.
std::optional<std::int64_t> positiveLiteralDivisor(core::Node const& Division)
{
    auto const Divisor = core::literal(Division.args()[1]);
    if (!Divisor || *Divisor <= 0)
        return std::nullopt;
    return Divisor;
}

/// \brief The value a piece estimate saturates at.
constexpr std::size_t SaturatedPieces = std::numeric_limits<std::size_t>::max();

std::size_t addPieceEstimates(std::size_t const Lhs, std::size_t const Rhs)
{
    return Rhs > SaturatedPieces - Lhs ? SaturatedPieces : Lhs + Rhs;
}

std::size_t multiplyPieceEstimates(std::size_t const Lhs, std::size_t const Rhs)
{
    return Lhs != 0 && Rhs > SaturatedPieces / Lhs ? SaturatedPieces : Lhs * Rhs;
}

/// \brief Estimate a conservative upper bound on the number of pieces in \p Value's translation from its operands' piece estimates.
/// \return \c Unsupported for division by a nonpositive or nonliteral divisor anywhere in \p Value, which \c Space
///         cannot translate under any limit. Otherwise \c QuotaExhausted if the bound exceeds \p Limit.
std::expected<std::size_t, QueryOutcomes> estimatePieceCount(core::Expr const Value, std::size_t const Limit)
{
    using core::Kinds;
    // Estimates saturate rather than fail, so the fold ends only at an untranslatable division.
    auto const estimate = [](core::Expr const E, std::span<std::size_t const> const Operands) -> std::optional<std::size_t>
    {
        switch (E->kind())
        {
        case Kinds::Const:
        case Kinds::Sym: return 1;
        case Kinds::Mul: std::unreachable();    // pwAff rejects products
        case Kinds::Add:
        {
            std::size_t Pieces = 1;
            for (auto const OperandPieces : Operands)
                Pieces = multiplyPieceEstimates(Pieces, OperandPieces);
            return Pieces;
        }
        case Kinds::FloorDiv:
        case Kinds::CeilDiv:
        case Kinds::Mod:
        case Kinds::TruncDiv:
        case Kinds::ExactDiv:
            // A symbolic divisor is not quasi-affine, and a zero divisor is undefined
            if (!positiveLiteralDivisor(*E))
                return std::nullopt;
            return E->kind() == Kinds::TruncDiv ? addPieceEstimates(Operands[0], Operands[0]) : Operands[0];
        case Kinds::Min:
        case Kinds::Max:
        {
            std::size_t Pieces = Operands[0];
            for (auto const OperandPieces : Operands.subspan(1))
            {
                auto const CrossProduct = multiplyPieceEstimates(Pieces, OperandPieces);
                Pieces                  = addPieceEstimates(CrossProduct, CrossProduct);
            }
            return Pieces;
        }
        case Kinds::Abs:
        {
            auto const CrossProduct = multiplyPieceEstimates(Operands[0], Operands[0]);
            return addPieceEstimates(CrossProduct, CrossProduct);
        }
        }
        return 1;
    };
    auto const Pieces = core::foldPostOrder<std::size_t>(Value, estimate);
    if (!Pieces)
        return std::unexpected(QueryOutcomes::Unsupported);
    if (*Pieces > Limit)
        return std::unexpected(QueryOutcomes::QuotaExhausted);
    return *Pieces;
}

}    // namespace

Space::Space(Context const& Context, DomainFacts const& Facts, QueryLimits const& Limits) :
    mContext(Context),
    mFacts(Facts),
    mLimits(Limits)
{
    mSetSpace      = isl::space::unit(ctx()).add_unnamed_tuple(static_cast<unsigned>(Facts.Symbols.size()));
    mUniverse      = mSetSpace.universe_set();
    mZero          = mSetSpace.zero_aff_on_domain();
    auto const All = mSetSpace.identity_multi_aff_on_domain();

    for (auto const& Name : Facts.Symbols)
    {
        auto const Dimension = mDimensions.size();
        mSourceDimensions.emplace(Name, Dimension);
        mDimensions.emplace_back(All.at(static_cast<int>(Dimension)));
    }
}

bool Space::isEmpty() const
{
    return mSourceDimensions.empty();
}

isl::ctx Space::ctx() const
{
    return mContext.ctx();
}

std::optional<isl::pw_aff> Space::pwAff(core::Expr const Value) const
{
    mTranslationQuotaExhausted = false;
    // Products of symbolic factors are not affine. Reject them here; piece estimation and translation assume none.
    if (Value->hasKindWithin(core::Kinds::Mul))
        return std::nullopt;
    // Check the depth after the estimate, so an untranslatable division reports Unsupported in a deep value too.
    if (auto const Pieces = estimatePieceCount(Value, mLimits.MaxPieces); !Pieces)
    {
        mTranslationQuotaExhausted = Pieces.error() == QueryOutcomes::QuotaExhausted;
        return std::nullopt;
    }
    if (Value->depth() > mLimits.MaxExpressionDepth)
    {
        mTranslationQuotaExhausted = true;
        return std::nullopt;
    }
    auto Result = translateExpression(Value);
    if (Result.has_value() && static_cast<std::size_t>(Result->n_piece()) > mLimits.MaxPieces)
    {
        mTranslationQuotaExhausted = true;
        return std::nullopt;
    }
    return Result;
}

QueryOutcomes Space::translationOutcome() const
{
    return mTranslationQuotaExhausted ? QueryOutcomes::QuotaExhausted : QueryOutcomes::Unsupported;
}

isl::pw_aff Space::zero() const
{
    return mZero;
}

isl::set Space::domain() const
{
    isl::set Acc = mUniverse;
    for (auto const& Fact : mFacts.Relations)
        if (auto const Set = relationSet(Fact))
            Acc = Acc.intersect(*Set);
    // A fact holds only where its value is defined. Removing the zeros of `e != 0` can split a basic set in two, so it
    // runs after the other facts have trimmed the domain.
    for (auto const& Fact : mFacts.Relations)
        if (auto const Value = notEqualValue(Fact))
            Acc = Acc.intersect(Value->domain()).subtract(Value->eq_set(zero()));
    return Acc;
}

isl::val Space::value(std::int64_t const Value) const
{
    return isl::val { ctx(), static_cast<long>(Value) };
}

isl::pw_aff Space::constant(std::int64_t const Value) const
{
    return mZero.add_constant(value(Value));
}

std::optional<isl::set> Space::relationSet(core::RelationResult const& Fact) const
{
    if (!constrainsDomain(Fact))
        return std::nullopt;
    // A fact that construction decided reaches here as the constant false, a contradiction that must empty the domain
    if (std::holds_alternative<bool>(Fact))
        return zero().eq_set(constant(1));
    auto const& Relation = std::get<core::Relation>(Fact);
    if (Relation.Kind == core::Relations::NotEqual || !Relation.Value)
        return std::nullopt;
    auto const Value = pwAff(Relation.Value);
    if (!Value.has_value())
        return std::nullopt;
    return Relation.Kind == core::Relations::Equal ? Value->eq_set(zero()) : Value->le_set(zero());
}

std::optional<isl::pw_aff> Space::notEqualValue(core::RelationResult const& Fact) const
{
    auto const* Relation = std::get_if<core::Relation>(&Fact);
    if (Relation == nullptr || Relation->Kind != core::Relations::NotEqual || !Relation->Value)
        return std::nullopt;
    return pwAff(Relation->Value);
}

std::optional<isl::pw_aff> Space::translateExpression(core::Expr const Value) const
{
    using core::Kinds;
    auto const translateNode = [&](core::Expr const E, std::span<isl::pw_aff const> const Operands) -> std::optional<isl::pw_aff>
    {
        switch (E->kind())
        {
        case Kinds::Const: return constant(E->value());
        case Kinds::Sym:
        {
            auto const It = mSourceDimensions.find(E->name());
            if (It == mSourceDimensions.end())
                return std::nullopt;    // not in this domain's space
            return mDimensions[It->second];
        }
        case Kinds::Add:
        {
            auto Sum = constant(E->value());
            for (std::size_t i = 0; i < Operands.size(); ++i)
                Sum = Sum.add(Operands[i].scale(value(E->terms()[i].Coefficient)));
            return Sum;
        }
        case Kinds::Mul: std::unreachable();    // pwAff rejects products
        case Kinds::FloorDiv:
        case Kinds::CeilDiv:
        case Kinds::Mod:
        case Kinds::TruncDiv:
        case Kinds::ExactDiv: return translateDivision(*E, Operands[0]);
        case Kinds::Min:
        case Kinds::Max:
        {
            auto Result = Operands[0];
            for (auto const& Operand : Operands.subspan(1))
                Result = E->kind() == Kinds::Max ? Result.max(Operand) : Result.min(Operand);
            return Result;
        }
        case Kinds::Abs: return Operands[0].max(Operands[0].neg());
        }
        return std::nullopt;
    };
    return core::foldPostOrder<isl::pw_aff>(Value, translateNode);
}

isl::pw_aff Space::translateDivision(core::Node const& Division, isl::pw_aff const& Dividend) const
{
    using core::Kinds;
    auto const D = value(*positiveLiteralDivisor(Division));
    switch (Division.kind())
    {
    case Kinds::FloorDiv: return Dividend.scale_down(D).floor();
    case Kinds::CeilDiv: return Dividend.scale_down(D).ceil();
    case Kinds::Mod: return Dividend.mod(D);
    case Kinds::TruncDiv: return truncate(Dividend.scale_down(D));
    // Defined only where the divisor divides the dividend
    case Kinds::ExactDiv: return Dividend.scale_down(D).floor().intersect_domain(Dividend.mod(D).eq_set(zero()));
    default: std::unreachable();
    }
}

isl::pw_aff Space::truncate(isl::pw_aff const& Arg) const
{
    // The pieces must cover the argument's domain: ISL silently drops undefined points from later queries.
    auto const NonNegative = Arg.ge_set(mZero);
    auto const FloorPart   = Arg.floor().intersect_domain(NonNegative);
    auto const CeilPart    = Arg.ceil().intersect_domain(NonNegative.complement());
    return FloorPart.union_add(CeilPart);
}

}    // namespace musym::detail::isl_bridge
