// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/core/CheckedInt.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

#include <catch2/catch_all.hpp>

namespace musym::core
{

namespace
{

using detail::CheckedInt;
using detail::power;

constexpr std::int64_t Max = std::numeric_limits<std::int64_t>::max();
constexpr std::int64_t Min = std::numeric_limits<std::int64_t>::min();

/// \brief A \c CheckedInt with no value.
constexpr CheckedInt None = CheckedInt { std::optional<std::int64_t> {} };

// A signed integer converts implicitly; an unsigned, boolean or floating-point value does not.
static_assert(std::is_convertible_v<int, CheckedInt> && std::is_convertible_v<std::int64_t, CheckedInt>);
static_assert(!std::is_convertible_v<std::uint64_t, CheckedInt> && !std::is_convertible_v<bool, CheckedInt>);
static_assert(!std::is_convertible_v<double, CheckedInt>);

}    // namespace

TEST_CASE("A CheckedInt holds a literal and has no value for INT64_MIN")
{
    CHECK(CheckedInt { 0 }.value() == 0);
    CHECK(CheckedInt { Max }.value() == Max);
    CHECK(CheckedInt { -Max }.value() == -Max);
    CHECK_FALSE(CheckedInt { Min }.value());
    CHECK_FALSE(CheckedInt { std::optional<std::int64_t> { Min } }.value());
    CHECK_FALSE(None.value());
}

TEST_CASE("CheckedInt arithmetic has no value outside the symmetric range")
{
    CHECK((CheckedInt { Max - 1 } + 1).value() == Max);
    CHECK_FALSE((CheckedInt { Max } + 1).value());
    CHECK_FALSE((CheckedInt { -Max } + -1).value());    // INT64_MIN, which int64 holds
    CHECK_FALSE((CheckedInt { -Max } + -2).value());

    CHECK((CheckedInt { 0 } - Max).value() == -Max);
    CHECK_FALSE((CheckedInt { -1 } - Max).value());    // INT64_MIN
    CHECK_FALSE((CheckedInt { Max } - -1).value());

    constexpr std::int64_t HalfMin = Min / 2;
    CHECK((CheckedInt { HalfMin + 1 } * 2).value() == Min + 2);
    CHECK_FALSE((CheckedInt { HalfMin } * 2).value());    // INT64_MIN
    CHECK_FALSE((CheckedInt { -HalfMin } * 2).value());
    CHECK((CheckedInt { Max } * -1).value() == -Max);
}

TEST_CASE("CheckedInt arithmetic has no value when an operand has none")
{
    CHECK_FALSE((None + 0).value());
    CHECK_FALSE((CheckedInt { 0 } - None).value());
    CHECK_FALSE((None * 0).value());
    CHECK_FALSE((CheckedInt { Min } + 1).value());
}

TEST_CASE("power is 1 at exponent 0 for every base")
{
    CHECK(power(0, 0).value() == 1);
    CHECK(power(-5, 0).value() == 1);
    CHECK(power(None, 0).value() == 1);
}

TEST_CASE("power of 0, 1 and -1 takes any exponent")
{
    constexpr auto Huge = std::numeric_limits<std::uint64_t>::max();
    CHECK(power(0, 1).value() == 0);
    CHECK(power(0, Huge).value() == 0);
    CHECK(power(1, Huge).value() == 1);
    CHECK(power(-1, Huge).value() == -1);
    CHECK(power(-1, Huge - 1).value() == 1);
}

TEST_CASE("power has no value outside the symmetric range")
{
    constexpr std::int64_t TwoTo62 = Max / 2 + 1;
    CHECK(power(2, 62).value() == TwoTo62);
    CHECK_FALSE(power(2, 63).value());
    CHECK(power(-2, 62).value() == TwoTo62);
    CHECK_FALSE(power(-2, 63).value());    // INT64_MIN
    CHECK(power(-3, 3).value() == -27);
    CHECK(power(3, 39).value() == 4'052'555'153'018'976'267);
    CHECK_FALSE(power(3, 40).value());
    CHECK_FALSE(power(2, std::numeric_limits<std::uint64_t>::max()).value());
    CHECK_FALSE(power(None, 1).value());
}

}    // namespace musym::core
