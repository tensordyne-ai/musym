// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/SymInt.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "musym/Canonicalize.hpp"
#include "musym/SymPredicate.hpp"
#include "musym/core/CheckedInt.hpp"
#include "musym/core/Fold.hpp"
#include "musym/core/Parse.hpp"
#include "musym/core/Print.hpp"
#include "musym/core/Relation.hpp"

#include "CoreAccess.hpp"
#include "Hashing.hpp"
#include "Print.hpp"
#include "Substitution.hpp"

namespace musym
{

using detail::Access;

namespace
{

/// \brief The quotient and remainder of truncating \c int64_t division.
struct QuotientRemainder
{
    std::int64_t Quotient;
    std::int64_t Remainder;
};

/// \brief Divides inline literals, which are never INT64_MIN, so the quotient fits; \p Divisor is not zero.
QuotientRemainder truncatingDivide(std::int64_t const Dividend, std::int64_t const Divisor)
{
    return QuotientRemainder { .Quotient = Dividend / Divisor, .Remainder = Dividend % Divisor };
}

/// \brief Whether the truncated quotient is greater than the floor quotient.
bool quotientExceedsFloor(QuotientRemainder const& Division, std::int64_t const Divisor)
{
    return Division.Remainder != 0 && ((Division.Remainder < 0) != (Divisor < 0));
}

/// \brief \p Value built by the core for \p Operation, as a \c SymInt.
SymInt built(core::Expr const Value, std::string_view const Operation)
{
    return Access::symInt(detail::checked(Value, Operation));
}

core::Expr exprOf(SymInt const& Value)
{
    return Access::expr(Value);
}

/// \brief Rejects a literal zero divisor, which would make the quotient undefined everywhere.
void requireNonzeroDivisor(SymInt const& Dividend, SymInt const& Divisor, std::string_view const Operation)
{
    if (structurallyEqual(Divisor, 0))
        throw std::domain_error(fmt::format("{} of '{}' by zero", Operation, detail::diagnosticText(Dividend)));
}

}    // namespace

void SymInt::throwOutOfRange()
{
    throw std::overflow_error("a symbolic integer literal must lie in [-INT64_MAX, INT64_MAX]");
}

SymInt SymInt::symbol(std::string const& Name)
{
    auto const Symbol = core::symbol(detail::context(), Name);
    if (!Symbol)
        throw std::invalid_argument(fmt::format("'{}' is not a symbol name: an identifier [A-Za-z_][A-Za-z0-9_]*", Name));
    return Access::symInt(Symbol);
}

std::expected<SymInt, ParseFailure> SymInt::parse(std::string const& Text)
{
    auto Parsed = core::parseExpr(detail::context(), Text);
    if (Parsed.has_value())
        return Access::symInt(*Parsed);
    if (core::parseRelation(detail::context(), Text).has_value())
        return std::unexpected(
            SortError { SortErrorKinds::RelationalInIntegerContext,
                        fmt::format("relational expression '{}' cannot be an integer sort", Text) }
        );
    auto const Kind =
        Parsed.error().Kind == core::ParseErrors::Syntax ? ParseErrorKinds::InvalidSyntax : ParseErrorKinds::InvalidExpression;
    return std::unexpected(ParseError { Kind, fmt::format("cannot parse '{}': {}", Text, Parsed.error().Detail) });
}

SymbolSet SymInt::freeSymbols() const
{
    if (isInline())
        return {};
    return detail::symbolsOf(core::Expr { mNode });
}

std::string SymInt::toString() const
{
    if (isInline())
        return std::to_string(mValue);
    return detail::print(core::Expr { mNode });
}

std::string SymInt::toString(SymbolRenderer const& RenderSymbol) const
{
    if (isInline())
        return std::to_string(mValue);
    return detail::print(core::Expr { mNode }, &RenderSymbol);
}

std::string SymInt::toDiagnosticString() const
{
    return detail::diagnosticText(*this);
}

bool SymInt::isStatic() const
{
    if (isInline())
        return true;
    return !mNode->hasKindWithin(core::Kinds::Sym);
}

bool SymInt::isSymbol() const
{
    return !isInline() && mNode->kind() == core::Kinds::Sym;
}

bool SymInt::isIntegerValued() const
{
    return isInline() || !mNode->hasKindWithin(core::Kinds::ExactDiv);
}

std::expected<std::int64_t, EvaluationError> SymInt::evaluateExact() const
{
    if (isInline())
        return mValue;
    if (!isStatic())
        return std::unexpected(
            EvaluationError { EvaluationErrorKinds::NotStatic,
                              fmt::format("integer expression '{}' has free symbols", detail::diagnosticText(*this)) }
        );
    // A static expression that is not a literal divides by zero or leaves a remainder in an exact division
    if (detail::dividesByZero(core::Expr { mNode }))
        return std::unexpected(
            EvaluationError { EvaluationErrorKinds::Undefined,
                              fmt::format("static expression '{}' divides by zero", detail::diagnosticText(*this)) }
        );
    return std::unexpected(
        EvaluationError { EvaluationErrorKinds::NotInteger,
                          fmt::format("static expression '{}' leaves a remainder in an exact division", detail::diagnosticText(*this)) }
    );
}

SymInt operator+(SymInt const& LHS, SymInt const& RHS)
{
    if (LHS.isInline() && RHS.isInline())
        if (auto const Sum = core::detail::plusOpt(LHS.mValue, RHS.mValue))
            return SymInt { *Sum };
    return built(core::add(exprOf(LHS), exprOf(RHS)), "the sum");
}

SymInt operator-(SymInt const& LHS, SymInt const& RHS)
{
    if (LHS.isInline() && RHS.isInline())
        if (auto const Difference = core::detail::minusOpt(LHS.mValue, RHS.mValue))
            return SymInt { *Difference };
    return built(core::sub(exprOf(LHS), exprOf(RHS)), "the difference");
}

SymInt operator*(SymInt const& LHS, SymInt const& RHS)
{
    if (LHS.isInline() && RHS.isInline())
        if (auto const Product = core::detail::timesOpt(LHS.mValue, RHS.mValue))
            return SymInt { *Product };
    return built(core::mul(exprOf(LHS), exprOf(RHS)), "the product");
}

SymInt operator-(SymInt const& Value)
{
    if (Value.isInline())
        return SymInt { -Value.mValue };
    return built(core::neg(exprOf(Value)), "the negation");
}

SymInt& SymInt::operator+=(SymInt const& RHS)
{
    return *this = *this + RHS;
}

SymInt& SymInt::operator-=(SymInt const& RHS)
{
    return *this = *this - RHS;
}

SymInt& SymInt::operator*=(SymInt const& RHS)
{
    return *this = *this * RHS;
}

SymInt divFloor(SymInt const& LHS, SymInt const& RHS)
{
    requireNonzeroDivisor(LHS, RHS, "floor division");
    if (LHS.isInline() && RHS.isInline())
    {
        auto const Division = truncatingDivide(LHS.mValue, RHS.mValue);
        return SymInt { quotientExceedsFloor(Division, RHS.mValue) ? Division.Quotient - 1 : Division.Quotient };
    }
    return built(core::floorDiv(exprOf(LHS), exprOf(RHS)), "the floor division");
}

SymInt divCeil(SymInt const& LHS, SymInt const& RHS)
{
    requireNonzeroDivisor(LHS, RHS, "ceiling division");
    if (LHS.isInline() && RHS.isInline())
    {
        auto const Division             = truncatingDivide(LHS.mValue, RHS.mValue);
        bool const QuotientBelowCeiling = Division.Remainder != 0 && !quotientExceedsFloor(Division, RHS.mValue);
        return SymInt { QuotientBelowCeiling ? Division.Quotient + 1 : Division.Quotient };
    }
    return built(core::ceilDiv(exprOf(LHS), exprOf(RHS)), "the ceiling division");
}

SymInt divTruncate(SymInt const& LHS, SymInt const& RHS)
{
    requireNonzeroDivisor(LHS, RHS, "truncating division");
    if (LHS.isInline() && RHS.isInline())
        return SymInt { LHS.mValue / RHS.mValue };
    return built(core::truncDiv(exprOf(LHS), exprOf(RHS)), "the truncating division");
}

SymInt modulo(SymInt const& LHS, SymInt const& RHS)
{
    return LHS - RHS * divTruncate(LHS, RHS);
}

SymInt moduloSize(SymInt const& LHS, SymInt const& RHS)
{
    requireNonzeroDivisor(LHS, RHS, "remainder");
    if (LHS.isInline() && RHS.isInline())
    {
        // The floor remainder has the divisor's sign and a magnitude below it, so it always fits.
        auto const Division = truncatingDivide(LHS.mValue, RHS.mValue);
        return SymInt { quotientExceedsFloor(Division, RHS.mValue) ? Division.Remainder + RHS.mValue : Division.Remainder };
    }
    return built(core::mod(exprOf(LHS), exprOf(RHS)), "the remainder");
}

SymInt roundUp(SymInt const& LHS, SymInt const& RHS)
{
    return RHS * divCeil(LHS, RHS);
}

std::expected<SymInt, EvaluationError> divExact(SymInt const& Dividend, std::int64_t const Divisor)
{
    if (Divisor == 0)
        return std::unexpected(
            EvaluationError { EvaluationErrorKinds::Undefined, fmt::format("'{}' divided by zero", detail::diagnosticText(Dividend)) }
        );
    if (Dividend.isStatic())
    {
        auto const Value = Dividend.evaluateExact();
        if (!Value.has_value())
            return std::unexpected(Value.error());
        SymInt const Literal { *Value };
        if (!structurallyEqual(moduloSize(Literal, Divisor), 0))
            return std::unexpected(
                EvaluationError { EvaluationErrorKinds::NotInteger, fmt::format("{} is not divisible by {}", Literal, Divisor) }
            );
        return divFloor(Literal, Divisor);
    }
    return built(core::exactDiv(exprOf(Dividend), exprOf(SymInt { Divisor })), "the exact division");
}

namespace
{

using core::detail::Int128;

/// \brief A rational `Numerator / Denominator` during affine extraction, kept in lowest terms with a positive
///        denominator. 128 bits wide, so that products of int64 coefficients cannot overflow before reduction.
struct Rational
{
    Int128 Numerator   = 0;
    Int128 Denominator = 1;
};

Int128 gcdOf(Int128 A, Int128 B)
{
    A = A < 0 ? -A : A;
    B = B < 0 ? -B : B;
    while (B != 0)
        A = std::exchange(B, A % B);
    return A;
}

std::optional<Rational> reduced(Int128 Numerator, Int128 Denominator)
{
    if (Denominator == 0)
        return std::nullopt;
    if (Denominator < 0)
    {
        Numerator   = -Numerator;
        Denominator = -Denominator;
    }
    auto const Divisor = gcdOf(Numerator, Denominator);
    if (Divisor > 1)
    {
        Numerator /= Divisor;
        Denominator /= Divisor;
    }
    constexpr Int128 Limit = std::numeric_limits<std::int64_t>::max();
    if (Numerator > Limit || Numerator < -Limit || Denominator > Limit)
        return std::nullopt;
    return Rational { Numerator, Denominator };
}

std::optional<Rational> sumOf(Rational const& A, Rational const& B)
{
    return reduced(A.Numerator * B.Denominator + B.Numerator * A.Denominator, A.Denominator * B.Denominator);
}

/// `Slope*Symbol + Offset` read from a sum of the symbol, literals and exact divisions of such sums by literals.
struct Affine
{
    Rational Slope;
    Rational Offset;
};

std::optional<Affine> affineOf(core::Expr const Value, core::Expr const Symbol)
{
    // Reject unsupported kinds before the fold visits their operands.
    constexpr std::array UnsupportedKinds { core::Kinds::Mul,      core::Kinds::FloorDiv, core::Kinds::CeilDiv, core::Kinds::Mod,
                                            core::Kinds::TruncDiv, core::Kinds::Min,      core::Kinds::Max,     core::Kinds::Abs };
    if (std::ranges::any_of(UnsupportedKinds, [&](core::Kinds const K) { return Value->hasKindWithin(K); }))
        return std::nullopt;
    auto const affineOfNode = [&](core::Expr const E, std::span<Affine const> const Operands) -> std::optional<Affine>
    {
        switch (E->kind())
        {
        case core::Kinds::Const: return Affine { .Slope = {}, .Offset = { E->value(), 1 } };
        case core::Kinds::Sym:
            if (E == Symbol)
                return Affine { .Slope = { 1, 1 }, .Offset = {} };
            return std::nullopt;
        case core::Kinds::ExactDiv:
        {
            auto const Divisor = core::literal(E->args()[1]);
            if (!Divisor)
                return std::nullopt;
            auto const& Dividend = Operands[0];
            auto const  Slope    = reduced(Dividend.Slope.Numerator, Dividend.Slope.Denominator * *Divisor);
            auto const  Offset   = reduced(Dividend.Offset.Numerator, Dividend.Offset.Denominator * *Divisor);
            if (!Slope || !Offset)
                return std::nullopt;
            return Affine { *Slope, *Offset };
        }
        case core::Kinds::Add:
        {
            Affine Result { .Slope = {}, .Offset = { E->value(), 1 } };
            for (std::size_t i = 0; i < Operands.size(); ++i)
            {
                auto const Coefficient = E->terms()[i].Coefficient;
                auto const Slope       = reduced(Operands[i].Slope.Numerator * Coefficient, Operands[i].Slope.Denominator);
                auto const Offset      = reduced(Operands[i].Offset.Numerator * Coefficient, Operands[i].Offset.Denominator);
                auto const SlopeSum    = Slope ? sumOf(Result.Slope, *Slope) : std::nullopt;
                auto const OffsetSum   = Offset ? sumOf(Result.Offset, *Offset) : std::nullopt;
                if (!SlopeSum || !OffsetSum)
                    return std::nullopt;
                Result = Affine { *SlopeSum, *OffsetSum };
            }
            return Result;
        }
        default: return std::nullopt;
        }
    };
    return core::foldPostOrder<Affine>(Value, affineOfNode);
}

ExactRational exactRationalOf(Rational const& Value)
{
    return ExactRational { .Numerator   = static_cast<std::int64_t>(Value.Numerator),
                           .Denominator = static_cast<std::int64_t>(Value.Denominator) };
}

}    // namespace

std::optional<AffineCoefficients> affineCoefficients(SymInt const& Value, SymInt const& Symbol)
{
    if (!Symbol.isSymbol())
        return std::nullopt;
    auto const Coefficients = affineOf(exprOf(Value), exprOf(Symbol));
    if (!Coefficients)
        return std::nullopt;
    return AffineCoefficients { .Slope = exactRationalOf(Coefficients->Slope), .Offset = exactRationalOf(Coefficients->Offset) };
}

namespace
{

/// \brief Returns the selected inline value, or \c std::nullopt if any operand is node-backed.
template<typename Selector>
std::optional<std::int64_t> inlineExtremum(SymIntList const& Operands, Selector SelectValue)
{
    std::optional<std::int64_t> Extremum;
    for (auto const& Operand : Operands)
    {
        auto const Value = Operand.literalInt64();
        if (!Value.has_value())
            return std::nullopt;
        Extremum = Extremum.has_value() ? SelectValue(*Extremum, *Value) : *Value;
    }
    return Extremum;
}

std::vector<core::Expr> exprsOf(SymIntList const& Operands)
{
    std::vector<core::Expr> Exprs;
    Exprs.reserve(Operands.size());
    for (auto const& Operand : Operands)
        Exprs.push_back(exprOf(Operand));
    return Exprs;
}

/// \brief \p Value, a new min, max or abs node, in its canonical form without facts.
SymInt canonicalNewNode(core::Expr const Value, std::string_view const Operation)
{
    return Access::symInt(detail::canonicalWithoutFacts(detail::checked(Value, Operation)));
}

}    // namespace

SymInt min(SymIntList const& Operands)
{
    if (Operands.empty())
        throw std::logic_error("min needs at least one operand");
    if (auto const Smallest = inlineExtremum(Operands, [](std::int64_t A, std::int64_t B) { return std::min(A, B); }))
        return SymInt { *Smallest };
    return canonicalNewNode(core::min(exprsOf(Operands)), "the minimum");
}

SymInt max(SymIntList const& Operands)
{
    if (Operands.empty())
        throw std::logic_error("max needs at least one operand");
    if (auto const Largest = inlineExtremum(Operands, [](std::int64_t A, std::int64_t B) { return std::max(A, B); }))
        return SymInt { *Largest };
    return canonicalNewNode(core::max(exprsOf(Operands)), "the maximum");
}

SymInt min(SymInt const& LHS, SymInt const& RHS)
{
    return min(SymIntList { LHS, RHS });
}

SymInt max(SymInt const& LHS, SymInt const& RHS)
{
    return max(SymIntList { LHS, RHS });
}

SymInt power(SymInt const& Base, std::uint64_t const Exponent)
{
    if (Base.isInline())
        if (auto const Result = core::detail::power(Base.mValue, Exponent).value())
            return SymInt { *Result };
    if (Exponent > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
        throw std::overflow_error(fmt::format("the power of '{}' to {} has too large an exponent", detail::diagnosticText(Base), Exponent));
    return built(core::pow(exprOf(Base), static_cast<std::int64_t>(Exponent)), "the power");
}

SymInt abs(SymInt const& Value)
{
    if (Value.isInline())
        return SymInt { Value.mValue < 0 ? -Value.mValue : Value.mValue };
    return canonicalNewNode(core::abs(exprOf(Value)), "the absolute value");
}

namespace
{

SymPredicate compared(core::Comparisons const Comparison, SymInt const& LHS, SymInt const& RHS)
{
    return Access::predicate(core::relation(Comparison, exprOf(LHS), exprOf(RHS)));
}

}    // namespace

SymPredicate operator<(SymInt const& LHS, SymInt const& RHS)
{
    if (LHS.isInline() && RHS.isInline())
        return LHS.mValue < RHS.mValue ? SymPredicate::alwaysTrue() : SymPredicate::alwaysFalse();
    return compared(core::Comparisons::Less, LHS, RHS);
}

SymPredicate operator<=(SymInt const& LHS, SymInt const& RHS)
{
    if (LHS.isInline() && RHS.isInline())
        return LHS.mValue <= RHS.mValue ? SymPredicate::alwaysTrue() : SymPredicate::alwaysFalse();
    return compared(core::Comparisons::LessEqual, LHS, RHS);
}

SymPredicate operator>(SymInt const& LHS, SymInt const& RHS)
{
    if (LHS.isInline() && RHS.isInline())
        return LHS.mValue > RHS.mValue ? SymPredicate::alwaysTrue() : SymPredicate::alwaysFalse();
    return compared(core::Comparisons::Greater, LHS, RHS);
}

SymPredicate operator>=(SymInt const& LHS, SymInt const& RHS)
{
    if (LHS.isInline() && RHS.isInline())
        return LHS.mValue >= RHS.mValue ? SymPredicate::alwaysTrue() : SymPredicate::alwaysFalse();
    return compared(core::Comparisons::GreaterEqual, LHS, RHS);
}

SymPredicate operator==(SymInt const& LHS, SymInt const& RHS)
{
    if (LHS.isInline() && RHS.isInline())
        return LHS.mValue == RHS.mValue ? SymPredicate::alwaysTrue() : SymPredicate::alwaysFalse();
    return compared(core::Comparisons::Equal, LHS, RHS);
}

SymPredicate operator!=(SymInt const& LHS, SymInt const& RHS)
{
    if (LHS.isInline() && RHS.isInline())
        return LHS.mValue != RHS.mValue ? SymPredicate::alwaysTrue() : SymPredicate::alwaysFalse();
    return compared(core::Comparisons::NotEqual, LHS, RHS);
}

bool structurallyEqual(SymInt const& LHS, SymInt const& RHS)
{
    if (LHS.isInline() || RHS.isInline())
        return LHS.isInline() && RHS.isInline() && LHS.mValue == RHS.mValue;
    return LHS.mNode == RHS.mNode;
}

bool structurallyEqual(SymInt const& LHS, std::int64_t const RHS)
{
    return LHS.isInline() && LHS.mValue == RHS;
}

bool structurallyEqual(SymInt const& LHS, std::uint64_t const RHS)
{
    return LHS.isInline() && LHS.mValue >= 0 && static_cast<std::uint64_t>(LHS.mValue) == RHS;
}

bool structurallyEqual(std::int64_t const LHS, SymInt const& RHS)
{
    return structurallyEqual(RHS, LHS);
}

bool structurallyEqual(std::uint64_t const LHS, SymInt const& RHS)
{
    return structurallyEqual(RHS, LHS);
}

std::size_t SymIntHash::operator()(SymInt const& Value) const noexcept
{
    // A literal hashes to its two's-complement bit pattern
    if (Value.isInline())
        return static_cast<std::size_t>(Value.mValue);
    return Value.mNode->hash();
}

bool SymIntEqual::operator()(SymInt const& LHS, SymInt const& RHS) const noexcept
{
    return structurallyEqual(LHS, RHS);
}

namespace
{

using detail::Rewrites;

/// \brief Replaces each subexpression that is a key of \p Keys by its value, simultaneously.
/// \details A key that is a multiple of one term, such as `2*x`, also replaces that summand of a larger sum.
class Substitution final
{
public:
    explicit Substitution(Rewrites Keys) : mKeys(std::move(Keys))
    {
        for (auto const& [Key, Value] : mKeys)
            if (Key->kind() == core::Kinds::Add && Key->terms().size() == 1 && Key->value() == 0)
                mSummands.emplace(std::pair { Key->terms().front().Coefficient, Key->terms().front().Operand.get() }, Value);
    }

    core::Expr apply(core::Expr const Value)
    {
        if (auto const It = mKeys.find(Value.get()); It != mKeys.end())
            return It->second;
        if (Value->kind() == core::Kinds::Const)
            return Value;
        if (auto const It = mDone.find(Value.get()); It != mDone.end())
            return It->second;
        core::Expr const Result = Value->kind() == core::Kinds::Add && !mSummands.empty() ? sum(Value) : rebuilt(Value);
        mDone.emplace(Value.get(), Result);
        return Result;
    }

private:
    core::Expr rebuilt(core::Expr const Value)
    {
        return detail::checked(core::rebuilt(Value, [this](core::Expr const Operand) { return apply(Operand); }), "the substitution");
    }

    core::Expr sum(core::Expr const Value)
    {
        std::vector<core::Term> Terms;
        bool                    Changed = false;
        for (auto const& T : Value->terms())
        {
            if (auto const It = mSummands.find(std::pair { T.Coefficient, T.Operand.get() }); It != mSummands.end())
            {
                Terms.push_back(core::Term { 1, It->second });
                Changed = true;
                continue;
            }
            Changed |= Terms.emplace_back(core::Term { T.Coefficient, apply(T.Operand) }).Operand != T.Operand;
        }
        if (!Changed)
            return Value;
        return detail::checked(core::add(Value->context(), Terms, Value->value()), "the substitution");
    }

    struct SummandHash
    {
        std::size_t operator()(std::pair<std::int64_t, core::Node const*> const& Key) const noexcept
        {
            return detail::hashCombine(static_cast<std::size_t>(Key.first), std::hash<core::Node const*> {}(Key.second));
        }
    };

    Rewrites                                                                                mKeys;
    std::unordered_map<std::pair<std::int64_t, core::Node const*>, core::Expr, SummandHash> mSummands;
    Rewrites                                                                                mDone;
};

core::Expr substituted(core::Expr const Value, SymIntSubstitutionMap const& Mapping)
{
    Rewrites Keys;
    for (auto const& [From, To] : Mapping)
        if (!From.isIntegerLiteral())
            Keys.emplace(exprOf(From).get(), exprOf(To));
    return detail::rewritten(Value, std::move(Keys));
}

/// \brief Formats substitutions as `{ key=value, ... }`, sorted lexicographically by rendered entry.
template<typename PrintValue>
std::string printSubstitutions(SymIntSubstitutionMap const& Substitutions, PrintValue const& printValue)
{
    std::vector<std::string> Items;
    Items.reserve(Substitutions.size());
    for (auto const& [Counter, Value] : Substitutions)
        Items.emplace_back(fmt::format("{}={}", printValue(Counter), printValue(Value)));
    std::ranges::sort(Items);
    return fmt::format("{{ {} }}", fmt::join(Items, ", "));
}

/// \brief Applies the diagnostic truncation limit independently to each substitution key and value.
std::string diagnosticText(SymIntSubstitutionMap const& Substitutions)
{
    return printSubstitutions(Substitutions, [](SymInt const& Value) { return detail::diagnosticText(Value); });
}

/// \brief The error for a substitution into \p Text under \p Mapping whose \p Result has no value anywhere: \c Undefined
///        for a zero divisor, \c NotInteger for an exact division that leaves a remainder.
EvaluationError undefinedUnder(std::string const& Text, SymIntSubstitutionMap const& Mapping, core::Expr const Result)
{
    if (detail::dividesByZero(Result))
        return EvaluationError { EvaluationErrorKinds::Undefined,
                                 fmt::format("'{}' under {} divides by zero", Text, diagnosticText(Mapping)) };
    return EvaluationError { EvaluationErrorKinds::NotInteger,
                             fmt::format("'{}' under {} leaves a remainder in an exact division", Text, diagnosticText(Mapping)) };
}

}    // namespace

namespace detail
{

core::Expr rewritten(core::Expr const Value, Rewrites Keys)
{
    Substitution Rewrite { std::move(Keys) };
    return Rewrite.apply(Value);
}

template<typename T>
std::expected<T, EvaluationError> rewrittenChecked(T const& Value, SymIntSubstitutionMap const& Mapping, MappingRewrite const rewrite)
{
    if (Mapping.empty() || Value.isStatic())
        return Value;
    if constexpr (std::same_as<T, SymInt>)
    {
        auto const Result = rewrite(exprOf(Value), Mapping);
        if (isUndefinedEverywhere(Result))
            return std::unexpected(undefinedUnder(diagnosticText(Value), Mapping, Result));
        return Access::symInt(Result);
    }
    else
    {
        auto const Relation         = Access::relation(Value);
        auto const& [Kind, Operand] = std::get<core::Relation>(Relation);
        auto const Result           = rewrite(Operand, Mapping);
        if (isUndefinedEverywhere(Result))
            return std::unexpected(undefinedUnder(diagnosticText(Value), Mapping, Result));
        return Access::predicate(core::relation(Kind, Result));
    }
}

template std::expected<SymInt, EvaluationError>       rewrittenChecked(SymInt const&, SymIntSubstitutionMap const&, MappingRewrite);
template std::expected<SymPredicate, EvaluationError> rewrittenChecked(SymPredicate const&, SymIntSubstitutionMap const&, MappingRewrite);

}    // namespace detail

template<typename T>
    requires std::same_as<T, SymInt> || std::same_as<T, SymPredicate>
std::expected<T, EvaluationError> substituteChecked(T const& Value, SymIntSubstitutionMap const& Mapping)
{
    return detail::rewrittenChecked(Value, Mapping, substituted);
}

template std::expected<SymInt, EvaluationError>       substituteChecked(SymInt const&, SymIntSubstitutionMap const&);
template std::expected<SymPredicate, EvaluationError> substituteChecked(SymPredicate const&, SymIntSubstitutionMap const&);

SymInt substitute(SymInt const& Expr, SymIntSubstitutionMap const& Mapping)
{
    return detail::valueOrDomainError(substituteChecked(Expr, Mapping));
}

SymPredicate substitute(SymPredicate const& Predicate, SymIntSubstitutionMap const& Mapping)
{
    return detail::valueOrDomainError(substituteChecked(Predicate, Mapping));
}

namespace
{

/// \brief The symbol keys of \p Renaming that occur in \p Value, so work does not scale with the size of \p Renaming.
Rewrites renamingsIn(core::Expr const Value, SymbolRenaming const& Renaming)
{
    Rewrites Keys;
    for (auto const& Name : detail::symbolsOf(Value))
        if (auto const It = Renaming.find(Name); It != Renaming.end())
            Keys.emplace(exprOf(SymInt::symbol(Name)).get(), exprOf(SymInt::symbol(It->second)));
    return Keys;
}

core::Expr renamed(core::Expr const Value, SymbolRenaming const& Renaming)
{
    auto Keys = renamingsIn(Value, Renaming);
    if (Keys.empty())
        return Value;
    Substitution     Rewrite { std::move(Keys) };
    core::Expr const Result = Rewrite.apply(Value);
    // Renaming one symbol onto another can make a divisor zero, as `floordiv(64, x - y)` with y renamed to x
    if (detail::isUndefinedEverywhere(Result))
        throw std::domain_error(fmt::format("'{}' is undefined after renaming", core::toDiagnosticString(Value)));
    return Result;
}

}    // namespace

SymInt rename(SymInt const& Expr, SymbolRenaming const& Renaming)
{
    if (Renaming.empty() || Expr.isIntegerLiteral())
        return Expr;
    return Access::symInt(renamed(exprOf(Expr), Renaming));
}

SymPredicate rename(SymPredicate const& Predicate, SymbolRenaming const& Renaming)
{
    auto const Operand = Access::operand(Predicate);
    if (Renaming.empty() || !Operand)
        return Predicate;
    auto const Renamed = renamed(Operand, Renaming);
    if (Renamed == Operand)
        return Predicate;
    auto const Kind = std::get<core::Relation>(Access::relation(Predicate)).Kind;
    return Access::predicate(core::relation(Kind, Renamed));
}

std::optional<Comparison> comparisonOf(SymPredicate const& Predicate)
{
    auto const  Relation = Access::relation(Predicate);
    auto const* Compared = std::get_if<core::Relation>(&Relation);
    if (Compared == nullptr)
        return std::nullopt;
    auto const Kind = Compared->Kind == core::Relations::Equal      ? RelationKinds::Equal
                      : Compared->Kind == core::Relations::NotEqual ? RelationKinds::NotEqual
                                                                    : RelationKinds::LessEqual;
    return Comparison { .Kind = Kind, .LHS = Access::symInt(Compared->Value), .RHS = SymInt { 0 } };
}

SymInt SymInt::simplify(ScopeId const& Scope, ReasoningPolicy const& Policy) const
{
    return canonicalize(*this, Scope, Policy);
}

SymInt SymInt::simplify(ScopeId const& Scope, SymPredicateList const& Preconditions, ReasoningPolicy const& Policy) const
{
    return canonicalize(*this, Scope, Preconditions, Policy);
}

SymInt SymInt::simplify(QueryFacts const& Facts, ReasoningPolicy const& Policy) const
{
    return canonicalize(*this, Facts, Policy);
}

}    // namespace musym

std::string musym::toString(musym::SymIntSubstitutionMap const& Substitutions)
{
    return printSubstitutions(Substitutions, [](SymInt const& Value) { return Value.toString(); });
}
