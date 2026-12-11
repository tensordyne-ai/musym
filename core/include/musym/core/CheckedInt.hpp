// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <concepts>
#include <cstdint>
#include <limits>
#include <optional>

/// \file
/// \brief Checked arithmetic on literals in the symmetric range [-INT64_MAX, INT64_MAX] (library-internal).

namespace musym::core::detail
{

/// \brief A 128-bit integer: it holds any product of two int64 values, so intermediate results can cancel or reduce
///        before they are checked against int64. `__extension__` keeps `-Wpedantic` quiet about `__int128`.
__extension__ using Int128 = __int128;

/// \brief Whether \p Value lies in the symmetric range [-INT64_MAX, INT64_MAX] of literals and coefficients.
/// \details No literal or coefficient is INT64_MIN, so negating one or taking its magnitude never overflows.
constexpr bool isRepresentable(std::int64_t const Value) noexcept
{
    return Value != std::numeric_limits<std::int64_t>::min();
}

// NOTE: C++26 <stdckdint.h> ckd_add, ckd_sub and ckd_mul can replace the builtins in The Future™

/// \brief \p A + \p B, or \c std::nullopt when an operand is \c std::nullopt or the sum leaves the symmetric range.
constexpr std::optional<std::int64_t> plusOpt(std::optional<std::int64_t> const A, std::optional<std::int64_t> const B) noexcept
{
    std::int64_t Sum = 0;
    if (!A || !B || __builtin_add_overflow(*A, *B, &Sum) || !isRepresentable(Sum))
        return std::nullopt;
    return Sum;
}

/// \brief \p A - \p B, or \c std::nullopt when an operand is \c std::nullopt or the difference leaves the symmetric
///        range.
constexpr std::optional<std::int64_t> minusOpt(std::optional<std::int64_t> const A, std::optional<std::int64_t> const B) noexcept
{
    std::int64_t Difference = 0;
    if (!A || !B || __builtin_sub_overflow(*A, *B, &Difference) || !isRepresentable(Difference))
        return std::nullopt;
    return Difference;
}

/// \brief \p A · \p B, or \c std::nullopt when an operand is \c std::nullopt or the product leaves the symmetric
///        range.
constexpr std::optional<std::int64_t> timesOpt(std::optional<std::int64_t> const A, std::optional<std::int64_t> const B) noexcept
{
    std::int64_t Product = 0;
    if (!A || !B || __builtin_mul_overflow(*A, *B, &Product) || !isRepresentable(Product))
        return std::nullopt;
    return Product;
}

/// \brief A literal in the symmetric range [-INT64_MAX, INT64_MAX], or no value.
/// \details `+`, `-` and `*` give no value when an operand has none or the exact result leaves the range. The value is
/// never INT64_MIN, so negating it never overflows.
class CheckedInt final
{
public:
    // Implicit, so an int64 operand needs no cast. Only a signed integer of at most 64 bits converts: an unsigned or
    // floating-point value could wrap into a different literal.
    template<std::signed_integral IntegerT>
        requires(sizeof(IntegerT) <= sizeof(std::int64_t))
    constexpr CheckedInt(IntegerT const Value) noexcept : CheckedInt { std::optional<std::int64_t> { Value } }
    {
    }

    /// \brief \p Value, or no value when \p Value is \c std::nullopt or INT64_MIN.
    constexpr explicit CheckedInt(std::optional<std::int64_t> const Value) noexcept :
        mValue { Value && !isRepresentable(*Value) ? std::nullopt : Value }
    {
    }

    constexpr std::optional<std::int64_t> value() const noexcept { return mValue; }

    friend constexpr CheckedInt operator+(CheckedInt const A, CheckedInt const B) noexcept
    {
        return CheckedInt { plusOpt(A.mValue, B.mValue) };
    }

    friend constexpr CheckedInt operator-(CheckedInt const A, CheckedInt const B) noexcept
    {
        return CheckedInt { minusOpt(A.mValue, B.mValue) };
    }

    friend constexpr CheckedInt operator*(CheckedInt const A, CheckedInt const B) noexcept
    {
        return CheckedInt { timesOpt(A.mValue, B.mValue) };
    }

private:
    std::optional<std::int64_t> mValue;
};

/// \brief \p Base to the power \p Exponent, with `x^0 = 1` for every \p Base.
/// \details Gives no value when \p Exponent is positive and \p Base has no value or the result leaves the range.
constexpr CheckedInt power(CheckedInt Base, std::uint64_t Exponent) noexcept
{
    if (Exponent == 0)
        return 1;
    if (auto const Value = Base.value(); !Value || (*Value >= -1 && *Value <= 1))
        return Value == -1 && Exponent % 2 == 0 ? 1 : Base;
    CheckedInt Result = 1;
    for (;;)
    {
        if (Exponent % 2 != 0)
            Result = Result * Base;
        Exponent /= 2;
        if (Exponent == 0 || !Result.value())
            return Result;
        Base = Base * Base;
    }
}

}    // namespace musym::core::detail
