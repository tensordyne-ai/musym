// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "musym/core/CheckedInt.hpp"
#include "musym/core/Expr.hpp"
#include "musym/core/Hashing.hpp"

/// \file
/// \brief Literal arithmetic and interval bounds shared by the normal form and the reasoner (library-internal).

namespace musym::core::detail
{

/// Floor division of literals in the symmetric range; \p Divisor is not zero.
inline std::int64_t floorDivide(std::int64_t const Dividend, std::int64_t const Divisor)
{
    if (Divisor == -1)
        return -Dividend;
    auto Quotient = Dividend / Divisor;
    if (Dividend % Divisor != 0 && ((Dividend < 0) != (Divisor < 0)))
        --Quotient;
    return Quotient;
}

/// Ceiling division of literals in the symmetric range; \p Divisor is not zero.
inline std::int64_t ceilDivide(std::int64_t const Dividend, std::int64_t const Divisor)
{
    if (Divisor == -1)
        return -Dividend;
    auto Quotient = Dividend / Divisor;
    if (Dividend % Divisor != 0 && ((Dividend < 0) == (Divisor < 0)))
        ++Quotient;
    return Quotient;
}

/// Floor remainder of literals, with the sign of \p Divisor; \p Divisor is not zero.
inline std::int64_t floorRemainder(std::int64_t const Dividend, std::int64_t const Divisor)
{
    if (Divisor == -1 || Divisor == 1)
        return 0;
    auto Remainder = Dividend % Divisor;
    if (Remainder != 0 && ((Remainder < 0) != (Divisor < 0)))
        Remainder += Divisor;
    return Remainder;
}

/// Truncating division of literals in the symmetric range; \p Divisor is not zero.
inline std::int64_t truncDivide(std::int64_t const Dividend, std::int64_t const Divisor)
{
    if (Divisor == -1)
        return -Dividend;
    return Dividend / Divisor;
}

/// \brief Whether \p A precedes \p B in the structural order of \c compare.
inline bool structurallyLess(Expr const A, Expr const B)
{
    return compare(A, B) < 0;
}

/// \brief An expression as `Constant + Σ coefficient·term` over non-Add terms.
struct Linear
{
    std::int64_t      Constant = 0;
    std::vector<Term> Terms;
};

/// \brief The terms of \p E as `Constant + Σ coefficient·term`, read in place; \p Single holds `1·E` for a node that
///        is neither a sum nor a literal.
inline std::span<Term const> linearTermsOf(Expr const E, Term& Single)
{
    if (E->kind() == Kinds::Add)
        return E->terms();
    if (E->kind() == Kinds::Const)
        return {};
    Single = Term { 1, E };
    return { &Single, 1 };
}

/// \brief The constant of \p E as `Constant + Σ coefficient·term`.
inline std::int64_t linearConstantOf(Expr const E)
{
    return E->kind() == Kinds::Add || E->kind() == Kinds::Const ? E->value() : 0;
}

inline Linear linearOf(Expr const E)
{
    Term       Single {};
    auto const Terms = linearTermsOf(E, Single);
    return Linear { linearConstantOf(E), { Terms.begin(), Terms.end() } };
}

/// \brief The factors of a non-sum operand, read in place: a Mul's factors, or \p Single holding `E^1`.
inline std::span<Term const> factorTermsOf(Expr const E, Term& Single)
{
    if (E->kind() == Kinds::Mul)
        return E->terms();
    Single = Term { 1, E };
    return { &Single, 1 };
}

/// \brief The factors \c factorTermsOf reads, copied.
inline std::vector<Term> factorsOf(Expr const E)
{
    Term       Single {};
    auto const Factors = factorTermsOf(E, Single);
    return { Factors.begin(), Factors.end() };
}

/// \brief Returns the quotient if \p Divide gives the same result at both finite bounds; otherwise \c nullopt.
inline OptInt quotientFromBounds(Interval const& Bounds, std::int64_t const Divisor, std::int64_t (*Divide)(std::int64_t, std::int64_t))
{
    if (Bounds.Lower && Bounds.Upper && Divide(*Bounds.Lower, Divisor) == Divide(*Bounds.Upper, Divisor))
        return Divide(*Bounds.Lower, Divisor);
    return std::nullopt;
}

/// \brief `Dividend - Divisor·q` when \p Bounds determines a single floor quotient `q`.
inline std::optional<Expr> remainderFromBounds(Expr const Dividend, std::int64_t const Divisor, Interval const& Bounds)
{
    if (auto const Q = quotientFromBounds(Bounds, Divisor, floorDivide))
        if (auto const Multiple = timesOpt(Q, Divisor))
            if (auto const Remainder = add(Dividend, constant(Dividend->context(), -*Multiple)))
                return Remainder;
    return std::nullopt;
}

/// \brief `Base^Exponent` for \p Exponent >= 0, or \c nullopt when it leaves the symmetric range or \p Base is
///        \c nullopt and \p Exponent is positive.
inline OptInt powerOpt(OptInt const Base, std::int64_t const Exponent)
{
    return power(CheckedInt { Base }, static_cast<std::uint64_t>(Exponent)).value();
}

inline Interval intervalPower(Interval const& X, std::int64_t const Exponent)
{
    if (Exponent % 2 == 1)    // monotone
        return Interval { powerOpt(X.Lower, Exponent), powerOpt(X.Upper, Exponent) };
    if (X.Lower && *X.Lower >= 0)
        return Interval { powerOpt(X.Lower, Exponent), powerOpt(X.Upper, Exponent) };
    if (X.Upper && *X.Upper <= 0)
        return Interval { powerOpt(X.Upper, Exponent), powerOpt(X.Lower, Exponent) };
    auto const L = powerOpt(X.Lower, Exponent);
    auto const U = powerOpt(X.Upper, Exponent);
    return Interval { 0, (L && U) ? OptInt { std::max(*L, *U) } : std::nullopt };
}

inline Interval intervalTimes(Interval const& A, Interval const& B)
{
    if (A.Lower && A.Upper && B.Lower && B.Upper)
    {
        OptInt const Corners[] = {
            timesOpt(A.Lower, B.Lower), timesOpt(A.Lower, B.Upper), timesOpt(A.Upper, B.Lower), timesOpt(A.Upper, B.Upper)
        };
        if (std::ranges::any_of(Corners, [](OptInt const& C) { return !C.has_value(); }))
            return Interval {};
        auto const [Lo, Hi] = std::ranges::minmax(Corners, {}, [](OptInt const& C) { return *C; });
        return Interval { Lo, Hi };
    }
    auto const nonNegative = [](Interval const& I) { return I.Lower && *I.Lower >= 0; };
    auto const nonPositive = [](Interval const& I) { return I.Upper && *I.Upper <= 0; };
    if (nonNegative(A) && nonNegative(B))
        return Interval { timesOpt(A.Lower, B.Lower), timesOpt(A.Upper, B.Upper) };
    if (nonPositive(A) && nonPositive(B))
        return Interval { timesOpt(A.Upper, B.Upper), timesOpt(A.Lower, B.Lower) };
    if (nonNegative(A) && nonPositive(B))
        return Interval { timesOpt(A.Upper, B.Lower), timesOpt(A.Lower, B.Upper) };
    if (nonPositive(A) && nonNegative(B))
        return Interval { timesOpt(A.Lower, B.Upper), timesOpt(A.Upper, B.Lower) };
    return Interval {};
}

/// \brief Bound a dividend in \p A divided by a divisor in [\p Low, \p High], with \p Low >= 1.
/// \details A missing \p High means no upper bound. Round according to \p Kind: floor, ceiling, toward zero,
/// or inward for an exact quotient.
/// a/d is increasing in a. In d it is decreasing for a >= 0 and increasing for a <= 0, so the supremum is
/// u/Low for an upper bound u >= 0 and u/High otherwise, and symmetrically for the infimum. As d grows without bound a
/// negative a gives quotients in (-1, 0) and a positive one in (0, 1), which each rounding maps to one integer; an exact
/// quotient of a nonzero a has magnitude at least 1.
inline Interval positiveDivisorQuotientBounds(Kinds const Kind, Interval const& A, std::int64_t const Low, OptInt const High)
{
    auto const round = [&](std::int64_t const N, std::int64_t const M, bool const Upper)
    {
        switch (Kind)
        {
        case Kinds::FloorDiv: return floorDivide(N, M);
        case Kinds::CeilDiv: return ceilDivide(N, M);
        case Kinds::TruncDiv: return truncDivide(N, M);
        default: return Upper ? floorDivide(N, M) : ceilDivide(N, M);
        }
    };
    // The rounding of a quotient strictly between 0 and Sign
    auto const nearZero = [&](int const Sign) -> std::int64_t
    {
        switch (Kind)
        {
        case Kinds::FloorDiv: return Sign < 0 ? -1 : 0;
        case Kinds::CeilDiv: return Sign < 0 ? 0 : 1;
        case Kinds::TruncDiv: return 0;
        default: return Sign;
        }
    };
    Interval Result;
    if (A.Upper)
        Result.Upper = *A.Upper >= 0 ? round(*A.Upper, Low, true) : (High ? round(*A.Upper, *High, true) : nearZero(-1));
    if (A.Lower)
        Result.Lower = *A.Lower <= 0 ? round(*A.Lower, Low, false) : (High ? round(*A.Lower, *High, false) : nearZero(1));
    return Result;
}

/// \brief The signs a divisor takes where its quotient or remainder has a value.
enum class DivisorSigns
{
    None,    ///< The divisor is 0, so the result has no value.
    Positive,
    Negative,
    Both,
};

/// \brief The signs of the divisors in \p D.
/// \details A division or remainder by 0 has no value, so a divisor in [0, hi] is positive wherever the result has one.
inline DivisorSigns divisorSigns(Interval const& D)
{
    if (D.Lower == 0 && D.Upper == 0)
        return DivisorSigns::None;
    if (D.Lower && *D.Lower >= 0)
        return DivisorSigns::Positive;
    if (D.Upper && *D.Upper <= 0)
        return DivisorSigns::Negative;
    return DivisorSigns::Both;
}

/// \brief Bounds of the quotient of a dividend in \p A by a divisor in \p D, rounded as \p Kind rounds. A zero divisor
///        is excluded: the quotient has no value there.
inline Interval symbolicDivisorQuotientBounds(Kinds const Kind, Interval const& A, Interval const& D)
{
    std::optional<Interval> Union;
    auto const              join = [&](Interval const& Part) { Union = Union ? Union->join(Part) : Part; };
    // Divisors in [max(lo, 1), hi]
    auto const PositiveLow = std::max<std::int64_t>(D.Lower.value_or(1), 1);
    if (!D.Upper || *D.Upper >= PositiveLow)
        join(positiveDivisorQuotientBounds(Kind, A, PositiveLow, D.Upper));
    // Divisors in [lo, min(hi, -1)]: a/d = (-a)/|d|. A literal in [-INT64_MAX, INT64_MAX] has a negation.
    auto const NegativeHigh = std::min<std::int64_t>(D.Upper.value_or(-1), -1);
    if (isRepresentable(NegativeHigh) && (!D.Lower || *D.Lower <= NegativeHigh))
        join(positiveDivisorQuotientBounds(
            Kind, Interval { timesOpt(-1, A.Upper), timesOpt(-1, A.Lower) }, -NegativeHigh, timesOpt(-1, D.Lower)
        ));
    return Union.value_or(Interval {});
}

/// \brief The values a node of \p Kind with these operands can take, from its structure and the values \p Child gives
///        each operand.
template<typename ChildBounds>
inline Interval structuralBounds(
    Kinds const                 Kind,
    std::int64_t const          Value,
    std::span<Term const> const Terms,
    std::span<Expr const> const Args,
    ChildBounds const&          Child
)
{
    switch (Kind)
    {
    case Kinds::Const: return Interval { Value, Value };
    case Kinds::Sym: return Interval {};
    case Kinds::Add:
    {
        Interval Sum { Value, Value };
        for (auto const& T : Terms)
        {
            auto const B = Child(T.Operand);
            Sum.Lower    = plusOpt(Sum.Lower, timesOpt(T.Coefficient, T.Coefficient > 0 ? B.Lower : B.Upper));
            Sum.Upper    = plusOpt(Sum.Upper, timesOpt(T.Coefficient, T.Coefficient > 0 ? B.Upper : B.Lower));
        }
        return Sum;
    }
    case Kinds::Mul:
    {
        Interval Product { 1, 1 };
        for (auto const& F : Terms)
            Product = intervalTimes(Product, intervalPower(Child(F.Operand), F.Coefficient));
        return Product;
    }
    case Kinds::FloorDiv:
    case Kinds::CeilDiv:
    case Kinds::TruncDiv:
    case Kinds::ExactDiv:
    {
        auto const A = Child(Args[0]);
        if (auto const C = literal(Args[1]))
            return *C > 0 ? positiveDivisorQuotientBounds(Kind, A, *C, C) : Interval {};
        // An empty divisor interval, e.g. from an exact division with no integer result, gives no bounds.
        auto const D = Child(Args[1]);
        return D.isEmpty() ? Interval {} : symbolicDivisorQuotientBounds(Kind, A, D);
    }
    case Kinds::Mod:
    {
        auto const A = Child(Args[0]);
        auto const C = literal(Args[1]).value_or(0);
        if (C > 0)
        {
            if (A.Lower && *A.Lower >= 0 && A.Upper && *A.Upper < C)
                return A;
            return Interval { 0, C - 1 };
        }
        // A remainder by a positive divisor lies in [0, d - 1], and below a nonnegative dividend.
        auto const D = Child(Args[1]);
        switch (divisorSigns(D))
        {
        case DivisorSigns::None: return Interval {};
        case DivisorSigns::Positive:
        {
            auto Upper = plusOpt(D.Upper, -1);
            if (A.Lower && *A.Lower >= 0 && A.Upper)
                Upper = Upper ? std::min(*Upper, *A.Upper) : *A.Upper;
            return Interval { 0, Upper };
        }
        case DivisorSigns::Negative: return Interval { plusOpt(D.Lower, 1), 0 };
        case DivisorSigns::Both: return Interval { plusOpt(D.Lower, 1), plusOpt(D.Upper, -1) };
        }
        std::unreachable();
    }
    case Kinds::Min:
    case Kinds::Max:
    {
        bool const IsMin = Kind == Kinds::Min;
        // A min's lower bound needs a lower bound for every argument; any argument can bound it above.
        // A max's upper bound needs an upper bound for every argument; any argument can bound it below.
        bool   AllLower = true, AllUpper = true;
        OptInt AnyLower, AnyUpper, EveryLower, EveryUpper;
        for (auto const A : Args)
        {
            auto const B = Child(A);
            AllLower &= B.Lower.has_value();
            AllUpper &= B.Upper.has_value();
            if (B.Lower)
            {
                EveryLower = EveryLower ? (IsMin ? std::min(*EveryLower, *B.Lower) : std::max(*EveryLower, *B.Lower)) : *B.Lower;
                AnyLower   = AnyLower ? std::max(*AnyLower, *B.Lower) : *B.Lower;
            }
            if (B.Upper)
            {
                EveryUpper = EveryUpper ? (IsMin ? std::min(*EveryUpper, *B.Upper) : std::max(*EveryUpper, *B.Upper)) : *B.Upper;
                AnyUpper   = AnyUpper ? std::min(*AnyUpper, *B.Upper) : *B.Upper;
            }
        }
        if (IsMin)    // min >= the least lower bound when all exist; min <= any upper bound
            return Interval { AllLower ? EveryLower : std::nullopt, AnyUpper };
        // max <= the greatest upper bound when all exist; max >= any lower bound
        return Interval { AnyLower, AllUpper ? EveryUpper : std::nullopt };
    }
    case Kinds::Abs:
    {
        auto const X       = Child(Args[0]);
        auto const negated = [](OptInt const V) -> OptInt { return V && isRepresentable(*V) ? OptInt { -*V } : std::nullopt; };
        if (X.Lower && *X.Lower >= 0)
            return X;
        if (X.Upper && *X.Upper <= 0)
            return Interval { negated(X.Upper), negated(X.Lower) };
        auto const L = negated(X.Lower);
        return Interval { 0, (L && X.Upper) ? OptInt { std::max(*L, *X.Upper) } : std::nullopt };
    }
    }
    return Interval {};
}

}    // namespace musym::core::detail
