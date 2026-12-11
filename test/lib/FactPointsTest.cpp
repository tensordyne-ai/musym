// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_all.hpp>

#include "musym/core/Expr.hpp"
#include "musym/core/Print.hpp"

#include "CoreAccess.hpp"
#include "FactPointsInternal.hpp"
#include "FuzzModel.hpp"

namespace musym::test
{

namespace
{

using Point = detail::FactPoints::Point;
using Steps = detail::FactPoints::Steps;

/// \brief \p At moved by \p k steps of \p Step.
Point stepped(Point At, Steps const& Step, std::int64_t const k)
{
    for (auto const& [Symbol, Delta] : Step.Values)
        At.at(Symbol) += k * Delta;
    return At;
}

/// \brief Build \p T through the public API; return \c nullopt on domain or overflow errors.
/// \details Construction can reduce a divisor to 0 or produce a literal outside the core's range.
std::optional<core::Expr> built(fuzz::Term const& T, fuzz::SymbolNames const& Names)
{
    try
    {
        return detail::Access::expr(fuzz::toSymInt(T, Names));
    }
    catch (std::domain_error const&)
    {
        return std::nullopt;
    }
    catch (std::overflow_error const&)
    {
        return std::nullopt;
    }
}

/// \brief Format each symbol's name, starting value and increment along the ray.
std::string rayText(fuzz::SymbolNames const& Names, std::vector<core::Node const*> const& Symbols, Point const& At, Steps const& Step)
{
    std::string Text;
    for (std::size_t i = 0; i < Names.size(); ++i)
        Text += Names[i] + " = " + std::to_string(At.valueOf(Symbols[i])) + " step " + std::to_string(Step.valueOf(Symbols[i])) + "; ";
    return Text;
}

/// \brief \p Value and its distinct subexpressions.
std::vector<core::Expr> subexpressionsOf(core::Expr const Value)
{
    std::vector<core::Expr> Found { Value };
    auto const              visit = [&](core::Expr const E)
    {
        if (std::ranges::find(Found, E) == Found.end())
            Found.push_back(E);
    };
    for (std::size_t i = 0; i < Found.size(); ++i)
    {
        auto const E = Found[i];
        for (auto const& T : E->terms())
            visit(T.Operand);
        for (auto const A : E->args())
            visit(A);
    }
    return Found;
}

}    // namespace

TEST_CASE("An expression's affine form along a ray matches evaluation at each step", "[musym][high-effort]")
{
    // LargeStep is divisible by every literal divisor the generator uses: 1 to 8 and powers of two up to 2^10.
    // This allows affine quotients and remainders along rays with varying dividends.
    constexpr std::int64_t         LargeStep = 107'520;
    constexpr std::int64_t         LastStep  = 8;
    constexpr std::array           MovingKinds { core::Kinds::Mul, core::Kinds::FloorDiv, core::Kinds::CeilDiv,
                                                 core::Kinds::Mod, core::Kinds::TruncDiv, core::Kinds::ExactDiv,
                                                 core::Kinds::Min, core::Kinds::Max,      core::Kinds::Abs };
    fuzz::Generator                Gen { 20'261'103 };
    fuzz::SymbolNames const        Names { "a", "b", "c" };
    std::vector<core::Node const*> Symbols;
    for (auto const& Name : Names)
        Symbols.push_back(core::symbol(detail::context(), Name).get());
    std::array<std::size_t, MovingKinds.size()> MovingLines {};
    for (int i = 0; i < 5'000; ++i)
    {
        auto const T     = Gen.term(Names.size(), 3, Gen.percent(30));
        auto       Built = built(T, Names);
        if (!Built)
            continue;
        auto Value = *Built;
        if (!core::literal(Value) && Gen.percent(10))
            Value = core::exactDiv(Value, core::constant(detail::context(), Gen.between(2, 4)));
        Point      At { {}, 0 };
        Steps      Step { {}, 0 };
        auto const Scale = Gen.percent(50) ? 1 : LargeStep;
        for (auto const Symbol : Symbols)
        {
            At.at(Symbol) = Gen.between(-20, 20);
            if (Gen.percent(60))
            {
                // Draw in separate statements: the operands of one product have no evaluation order.
                auto const Sign = Gen.percent(50) ? 1 : -1;
                Step.at(Symbol) = Sign * Gen.between(1, 3) * Scale;
            }
        }
        INFO("value = " << fuzz::termText(T, Names) << " as " << core::toString(Value));
        INFO("ray: " << rayText(Names, Symbols, At, Step));
        // Check each subexpression's line, so each operation's rule is checked on its own node.
        for (auto const Node : subexpressionsOf(Value))
        {
            auto const Along = detail::lineAlong(Node, At, Step);
            if (!Along)
                continue;
            INFO("subexpression = " << core::toString(Node));
            bool Matches = true;
            for (std::int64_t k = 0; k <= LastStep && Matches; ++k)
            {
                fuzz::Int128 const Expected = fuzz::Int128 { Along->Start } + fuzz::Int128 { k } * Along->Slope;
                if (Expected > std::numeric_limits<std::int64_t>::max() || Expected < -std::numeric_limits<std::int64_t>::max())
                    break;
                auto const Moved = stepped(At, Step, k);
                auto const Actual =
                    core::evaluate(Node, [&](core::Expr const Symbol) -> core::OptInt { return Moved.valueOf(Symbol.get()); });
                INFO(
                    "step " << k << ": line " << static_cast<std::int64_t>(Expected) << ", value "
                            << (Actual ? std::to_string(*Actual) : std::string { "undefined" })
                );
                Matches = Actual && *Actual == static_cast<std::int64_t>(Expected);
                CHECK(Matches);
            }
            // A remainder's line is constant, so count a remainder whose dividend moves.
            auto const Counted = Node->kind() == core::Kinds::Mod ? detail::lineAlong(Node->args()[0], At, Step) : Along;
            if (auto const Kind = std::ranges::find(MovingKinds, Node->kind()); Kind != MovingKinds.end() && Counted && Counted->Slope != 0)
                ++MovingLines[static_cast<std::size_t>(Kind - MovingKinds.begin())];
        }
    }
    // Exercise each operation-specific rule in lineAlong on a node whose line moves.
    for (std::size_t j = 0; j < MovingKinds.size(); ++j)
    {
        INFO("kind " << static_cast<int>(MovingKinds[j]));
        CHECK(MovingLines[j] > 0);
    }
}

TEST_CASE("No line passes through a coordinate outside the literal range", "[musym]")
{
    auto&      Context = detail::context();
    auto const X       = core::symbol(Context, "x");
    Point      At { {}, 0 };
    Steps      Step { {}, 0 };
    At.at(X.get()) = std::numeric_limits<std::int64_t>::min();
    CHECK_FALSE(detail::lineAlong(X, At, Step));
    CHECK_FALSE(detail::lineAlong(core::abs(X), At, Step));
    At.at(X.get())   = 0;
    Step.at(X.get()) = std::numeric_limits<std::int64_t>::min();
    CHECK_FALSE(detail::lineAlong(X, At, Step));
}

}    // namespace musym::test
