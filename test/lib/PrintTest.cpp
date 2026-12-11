// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <string>

#include <catch2/catch_all.hpp>

#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"

namespace musym::test
{

namespace
{

std::string identity(std::string const& Name)
{
    return Name;
}

// Each printed value parses back to itself
std::string formatDim(std::string const& Text)
{
    SymInt const      Value   = SymInt::parse(Text).value();
    std::string const Printed = Value.toString(identity);
    INFO(Text << " printed as " << Printed);
    CHECK(Value.toString() == Printed);
    auto const Parsed = SymInt::parse(Printed);
    REQUIRE(Parsed.has_value());
    CHECK(structurallyEqual(*Parsed, Value));
    return Printed;
}

std::string formatPredicate(std::string const& Text)
{
    SymPredicate const Value   = SymPredicate::parse(Text).value();
    std::string const  Printed = Value.toString(identity);
    INFO(Text << " printed as " << Printed);
    CHECK(Value.toString() == Printed);
    auto const Parsed = SymPredicate::parse(Printed);
    REQUIRE(Parsed.has_value());
    CHECK(structurallyEqual(*Parsed, Value));
    return Printed;
}

}    // namespace

TEST_CASE("toString prints division as named calls", "[musym][printing]")
{
    SECTION("An exact division prints as a named call")
    {
        CHECK(formatDim("x/3") == "exactdiv(x, 3)");
        CHECK(formatDim("(2/3)*x") == "exactdiv(2*x, 3)");
        CHECK(formatDim("(-1/3)*x + 1") == "exactdiv(-x, 3) + 1");
    }

    SECTION("Rounding prints as a named division")
    {
        CHECK(formatDim("truncate(x/4)") == "truncdiv(x, 4)");
        CHECK(formatDim("floor(x/3)") == "floordiv(x, 3)");
        CHECK(formatDim("ceiling((x+y)/3)") == "ceildiv(x + y, 3)");
        CHECK(formatDim("x/(y/3)") == "exactdiv(3*x, y)");
    }

    SECTION("Nested divisions print as named calls")
    {
        CHECK(formatDim("min(x/3, y/5)") == "min(exactdiv(x, 3), exactdiv(y, 5))");
        CHECK(formatDim("floor((x + y/3)/2)") == "floordiv(3*x + y, 6)");
        CHECK(
            formatDim("ceiling((min(x/3, y/5) + floor((a+b)/2))/4)")
            == "ceildiv(floordiv(a + b, 2) + min(exactdiv(x, 3), exactdiv(y, 5)), 4)"
        );
        CHECK(formatDim("(x + y/3) / (2 + z/5)") == "exactdiv(15*x + 5*y, 3*z + 30)");
    }

    SECTION("Denominator products stay parenthesized")
    {
        // Regression guard: never flatten denominator products into `a/x*y`.
        CHECK(formatDim("a/(x*y)") == "exactdiv(a, x*y)");
        CHECK(formatDim("1/(x*y)") == "exactdiv(1, x*y)");
        CHECK(formatDim("a/(2*y)") == "exactdiv(exactdiv(a, y), 2)");
    }

    SECTION("A relation prints as two sides with nonnegative coefficients")
    {
        CHECK(formatPredicate("floor(x / 4) > 0") == "1 <= floordiv(x, 4)");
        CHECK(formatPredicate("x/3 <= y/5") == "5*x <= 3*y");
        CHECK(formatPredicate("(x + 1)/3 > y/5") == "3*y <= 5*x + 4");
        CHECK(formatPredicate("x == y") == "x == y");
        CHECK(formatPredicate("x >= 0") == "0 <= x");
    }

    SECTION("Boolean constants")
    {
        CHECK(formatPredicate("2*x == 3") == "False");
        CHECK(formatPredicate("x <= x + 1") == "True");
    }

    SECTION("The renderer spells every symbol")
    {
        CHECK(formatDim("x/3 + y") == "y + exactdiv(x, 3)");
        CHECK(formatPredicate("x < 2*y") == "x + 1 <= 2*y");
        auto const renderSymbol = [](std::string const& Name) { return "S." + Name; };
        CHECK(SymInt::parse("x/3 + y").value().toString(renderSymbol) == "S.y + exactdiv(S.x, 3)");
        CHECK(SymPredicate::parse("x < 2*y").value().toString(renderSymbol) == "S.x + 1 <= 2*S.y");
    }
}

}    // namespace musym::test
