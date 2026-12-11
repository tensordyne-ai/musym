// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstdint>
#include <iosfwd>
#include <string_view>

namespace musym::core
{

/// \brief Tag type for the third, unknown value of a \c Tribool.
struct IndeterminateType
{
};

inline constexpr IndeterminateType Indeterminate {};

enum class TriboolValues : std::uint8_t
{
    False         = 0,
    True          = 1,
    Indeterminate = 2,
};

/// \brief Three-valued logic: true, false, or indeterminate.
///
/// The logical operators \c !, \c &&, and \c || return \c Tribool and follow strong Kleene logic: false
/// dominates conjunction, true dominates disjunction, and otherwise an indeterminate operand produces
/// an indeterminate result.
///
/// Equality deliberately has a different role. \c operator== returns \c bool and compares the stored states.
/// Thus two indeterminate values compare equal, while
/// an indeterminate value and a definite value compare unequal; \c operator!= is definite state inequality as well.
/// This is object equality, not three-valued logical equivalence between the unknown propositions represented by
/// two results. Callers requiring that operation must express it explicitly rather than infer it from equal
/// indeterminate states.
///
/// \see https://en.wikipedia.org/wiki/Three-valued_logic
class Tribool final
{
public:
    constexpr Tribool() noexcept : mVal(TriboolValues::Indeterminate) {}

    constexpr Tribool(bool Value) noexcept : mVal(Value ? TriboolValues::True : TriboolValues::False) {}

    constexpr Tribool(IndeterminateType) noexcept : mVal(TriboolValues::Indeterminate) {}

    constexpr bool isTrue() const noexcept { return mVal == TriboolValues::True; }

    constexpr bool isFalse() const noexcept { return mVal == TriboolValues::False; }

    constexpr bool isIndeterminate() const noexcept { return mVal == TriboolValues::Indeterminate; }

    constexpr bool valueOr(bool Fallback) const noexcept { return isIndeterminate() ? Fallback : isTrue(); }

    friend constexpr Tribool operator!(Tribool T) noexcept
    {
        switch (T.mVal)
        {
        case TriboolValues::True: return Tribool { false };
        case TriboolValues::False: return Tribool { true };
        case TriboolValues::Indeterminate: return Indeterminate;
        }
        return Indeterminate;
    }

    friend constexpr Tribool operator&&(Tribool LHS, Tribool RHS) noexcept
    {
        if (LHS.isFalse() || RHS.isFalse())
            return Tribool { false };
        if (LHS.isTrue() && RHS.isTrue())
            return Tribool { true };
        return Indeterminate;
    }

    friend constexpr Tribool operator||(Tribool LHS, Tribool RHS) noexcept
    {
        if (LHS.isTrue() || RHS.isTrue())
            return Tribool { true };
        if (LHS.isFalse() && RHS.isFalse())
            return Tribool { false };
        return Indeterminate;
    }

    /// \brief Definite state comparison; see the class-level distinction from logical equivalence.
    friend constexpr bool operator==(Tribool LHS, Tribool RHS) noexcept { return LHS.mVal == RHS.mVal; }

    constexpr std::string_view toString() const noexcept
    {
        switch (mVal)
        {
        case TriboolValues::True: return "True";
        case TriboolValues::False: return "False";
        case TriboolValues::Indeterminate: return "Indeterminate";
        }
        return "Indeterminate";
    }

    friend std::ostream& operator<<(std::ostream& Stream, Tribool T);

private:
    TriboolValues mVal;
};

}    // namespace musym::core
