// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <optional>
#include <span>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "musym/core/Expr.hpp"

/// \file
/// \brief Fold expression nodes in post-order without recursion.

namespace musym::core
{

/// \brief Up to this depth, only leaves can have multiple paths from the root.
/// \details The root's compound operands are distinct in normal form and have only leaf operands at these depths.
inline constexpr std::uint32_t MaxDepthWithoutSharedCompoundNodes = 3;

/// \brief Fold \p Root operands first. \p Combine receives each node and its operands' results in operand order,
///        and returns the node's result or \c nullopt to stop.
/// \details Calls \p Combine once per compound node and once per leaf occurrence. Uses an explicit stack, so
///          call-stack use does not grow with the depth of \p Root.
/// \return The result of \p Root, or \c nullopt when \p Combine returns \c nullopt for any node.
template<typename T, typename CombineFn>
    requires std::is_invocable_r_v<std::optional<T>, CombineFn const&, Expr, std::span<T const>>
std::optional<T> foldPostOrder(Expr const Root, CombineFn const& Combine)
{
    bool const MayShareCompoundNodes = Root->depth() > MaxDepthWithoutSharedCompoundNodes;

    struct Frame
    {
        Expr        Operation;    // a compound node whose operands are being folded
        std::size_t NextOperand;
        std::size_t FirstOperandResult;    // index in Results
    };

    // Allocate from the stack first, so a small fold makes no heap allocation.
    std::array<std::byte, 4096>             Buffer;
    std::pmr::monotonic_buffer_resource     Arena { Buffer.data(), Buffer.size() };
    std::pmr::unordered_map<Node const*, T> CachedResults(&Arena);
    // Use parentheses: braces would create an element if T converts from a resource pointer.
    std::pmr::vector<T>     Results(&Arena);    // the results of the operands folded so far
    std::pmr::vector<Frame> Path(&Arena);       // the compound nodes from Root to the one being folded
    Path.reserve(Root->depth());
    // Append a leaf's or cached node's result; otherwise push a frame to process its operands. Return false when \p Combine returns nullopt for a leaf.
    auto const enter = [&](Expr const E) -> bool
    {
        if (E->kind() == Kinds::Const || E->kind() == Kinds::Sym)
        {
            auto Result = Combine(E, std::span<T const> {});
            if (!Result)
                return false;
            Results.push_back(std::move(*Result));
        }
        else if (auto const It = MayShareCompoundNodes ? CachedResults.find(E.get()) : CachedResults.end(); It != CachedResults.end())
            Results.push_back(It->second);
        else
            Path.push_back(Frame { E, 0, Results.size() });
        return true;
    };
    if (!enter(Root))
        return std::nullopt;
    while (!Path.empty())
    {
        auto const E     = Path.back().Operation;
        auto const Terms = E->terms();
        auto const Args  = E->args();
        if (auto const Index = Path.back().NextOperand++; Index < Terms.size() + Args.size())
        {
            if (!enter(Index < Terms.size() ? Terms[Index].Operand : Args[Index - Terms.size()]))
                return std::nullopt;
            continue;
        }
        auto const FirstOperandResult = Path.back().FirstOperandResult;
        Path.pop_back();
        auto Result = Combine(E, std::span<T const>(Results).subspan(FirstOperandResult));
        if (!Result)
            return std::nullopt;
        Results.erase(Results.begin() + static_cast<std::ptrdiff_t>(FirstOperandResult), Results.end());
        if (MayShareCompoundNodes)
            CachedResults.emplace(E.get(), *Result);
        Results.push_back(std::move(*Result));
    }
    return std::move(Results.back());
}

}    // namespace musym::core
