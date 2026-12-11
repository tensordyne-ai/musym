// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/core/NodeMap.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_all.hpp>

#include "musym/core/Expr.hpp"

namespace musym::core
{

namespace
{

/// \brief Creates \p Count distinct symbol nodes in \p Ctx.
std::vector<Node const*> symbolNodes(Context& Ctx, std::size_t const Count)
{
    std::vector<Node const*> Nodes;
    for (std::size_t i = 0; i < Count; ++i)
        Nodes.push_back(symbol(Ctx, "s" + std::to_string(i)).get());
    return Nodes;
}

}    // namespace

TEST_CASE("A NodeMap finds inserted keys after growth and rejects missing keys")
{
    Context              Ctx;
    auto const           Nodes = symbolNodes(Ctx, 200);
    detail::NodeMap<int> Map;
    for (std::size_t i = 0; i < 100; ++i)
        CHECK(Map.try_emplace(Nodes[i], static_cast<int>(i)).second);
    for (std::size_t i = 0; i < 100; ++i)
    {
        auto const* Entry = Map.find(Nodes[i]);
        REQUIRE(Entry != Map.end());
        CHECK(Entry->second == static_cast<int>(i));
    }
    for (std::size_t i = 100; i < 200; ++i)
        CHECK(Map.find(Nodes[i]) == Map.end());
}

TEST_CASE("An empty NodeMap finds no key")
{
    Context                    Ctx;
    auto const                 Nodes = symbolNodes(Ctx, 1);
    detail::NodeMap<int> const Map;
    CHECK(Map.empty());
    CHECK(Map.find(Nodes[0]) == Map.end());
}

TEST_CASE("A NodeMap's insert_or_assign replaces the value of an existing key")
{
    Context              Ctx;
    auto const           Nodes = symbolNodes(Ctx, 2);
    detail::NodeMap<int> Map;
    Map.insert_or_assign(Nodes[0], 1);
    Map.insert_or_assign(Nodes[1], 2);
    Map.insert_or_assign(Nodes[0], 3);
    CHECK(Map.find(Nodes[0])->second == 3);
    CHECK(Map.find(Nodes[1])->second == 2);
}

TEST_CASE("A NodeMap preserves entries when try_emplace grows the table for an existing key")
{
    Context              Ctx;
    auto const           Nodes = symbolNodes(Ctx, 13);
    detail::NodeMap<int> Map;
    // 12 entries fill the initial 16-slot table to its three-quarter limit; the next try_emplace grows it.
    for (std::size_t i = 0; i < 12; ++i)
        Map[Nodes[i]] = static_cast<int>(i);
    CHECK_FALSE(Map.try_emplace(Nodes[0], 7).second);
    CHECK(Map[Nodes[0]] == 0);
    Map.insert_or_assign(Nodes[12], 12);
    for (std::size_t i = 0; i < 13; ++i)
        CHECK(Map.find(Nodes[i])->second == static_cast<int>(i));
}

TEST_CASE("A NodeMap moves its entries for an existing key in AddressSanitizer builds")
{
    if (!detail::AddressSanitized)
        SKIP("Only AddressSanitizer builds move entries without growing the table");
    Context              Ctx;
    auto const           Nodes = symbolNodes(Ctx, 2);
    detail::NodeMap<int> Map;
    Map[Nodes[0]] = 0;
    Map[Nodes[1]] = 1;
    // an address, not a pointer: the old table is freed
    auto const Before = reinterpret_cast<std::uintptr_t>(Map.find(Nodes[0]));
    CHECK_FALSE(Map.try_emplace(Nodes[1]).second);
    CHECK(reinterpret_cast<std::uintptr_t>(Map.find(Nodes[0])) != Before);
    CHECK(Map.find(Nodes[0])->second == 0);
}

TEST_CASE("A NodeMap constructs values with parentheses")
{
    Context                           Ctx;
    auto const                        Nodes = symbolNodes(Ctx, 1);
    detail::NodeMap<std::vector<int>> Map;
    Map.try_emplace(Nodes[0], 3);    // three zeros, not {3}
    CHECK(Map.find(Nodes[0])->second == std::vector<int>(3));
}

}    // namespace musym::core
