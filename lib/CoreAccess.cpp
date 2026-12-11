// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "CoreAccess.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <limits>
#include <memory_resource>
#include <optional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <fmt/format.h>

#include "musym/Canonicalize.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/core/Fold.hpp"
#include "musym/core/Print.hpp"

namespace musym::detail
{

core::Context& context()
{
    static core::Context* const Context = new core::Context;    // NOLINT(cppcoreguidelines-owning-memory): never destroyed
    return *Context;
}

core::Expr checked(core::Expr const Value, std::string_view const Operation)
{
    if (!Value)
        throw std::overflow_error(
            fmt::format(
                "{} needs an integer outside [-INT64_MAX, INT64_MAX] or an expression deeper than {} levels", Operation, core::MaxDepth
            )
        );
    return Value;
}

core::Expr Access::expr(SymInt const& Value)
{
    if (!Value.isInline())
        return core::Expr { Value.mNode };
    return core::constant(context(), Value.mValue);
}

SymInt Access::symInt(core::Expr const Value) noexcept
{
    assert(Value && "a SymInt needs an expression");
    SymInt Result;
    if (auto const Literal = core::literal(Value))
        Result.mValue = *Literal;
    else
        Result.mNode = Value.get();
    return Result;
}

core::RelationResult Access::relation(SymPredicate const& Value) noexcept
{
    using Kinds = SymPredicate::Kinds;
    switch (Value.mKind)
    {
    case Kinds::False: return false;
    case Kinds::True: return true;
    case Kinds::Equal: return core::Relation { core::Relations::Equal, core::Expr { Value.mValue } };
    case Kinds::NotEqual: return core::Relation { core::Relations::NotEqual, core::Expr { Value.mValue } };
    case Kinds::LessEqual: return core::Relation { core::Relations::LessEqual, core::Expr { Value.mValue } };
    }
    std::unreachable();
}

SymPredicate Access::predicate(core::RelationResult const& Value)
{
    using Kinds = SymPredicate::Kinds;
    if (auto const* Truth = std::get_if<bool>(&Value))
        return SymPredicate { *Truth ? Kinds::True : Kinds::False, nullptr };
    auto const& Relation = std::get<core::Relation>(Value);
    checked(Relation.Value, "the relation");
    switch (Relation.Kind)
    {
    case core::Relations::Equal: return SymPredicate { Kinds::Equal, Relation.Value.get() };
    case core::Relations::NotEqual: return SymPredicate { Kinds::NotEqual, Relation.Value.get() };
    case core::Relations::LessEqual: return SymPredicate { Kinds::LessEqual, Relation.Value.get() };
    }
    std::unreachable();
}

core::Expr Access::operand(SymPredicate const& Value) noexcept
{
    return core::Expr { Value.mValue };
}

void collectSymbols(core::Expr const Value, SymbolSet& Symbols)
{
    core::foldPostOrder<std::monostate>(
        Value,
        [&](core::Expr const E, std::span<std::monostate const>) -> std::optional<std::monostate>
        {
            if (E->kind() == core::Kinds::Sym)
                Symbols.insert(E->name());
            return std::monostate {};
        }
    );
}

SymbolSet symbolsOf(core::Expr const Value)
{
    SymbolSet Symbols;
    collectSymbols(Value, Symbols);
    return Symbols;
}

bool isDivision(core::Kinds const Kind)
{
    switch (Kind)
    {
    case core::Kinds::FloorDiv:
    case core::Kinds::CeilDiv:
    case core::Kinds::Mod:
    case core::Kinds::TruncDiv:
    case core::Kinds::ExactDiv: return true;
    default: return false;
    }
}

namespace
{

/// \brief Return whether any division in \p Value satisfies \p IsUndefined.
/// \details Descend only into operands that contain a division. Process each compound node at most once.
template<typename Predicate>
bool hasUndefinedDivision(core::Expr const Value, Predicate const& IsUndefined)
{
    using core::Kinds;
    auto const containsDivision = [](core::Expr const Node)
    {
        return Node->hasKindWithin(Kinds::FloorDiv) || Node->hasKindWithin(Kinds::CeilDiv) || Node->hasKindWithin(Kinds::Mod)
               || Node->hasKindWithin(Kinds::TruncDiv) || Node->hasKindWithin(Kinds::ExactDiv);
    };
    if (!containsDivision(Value))
        return false;
    bool const                                 MayShareCompoundNodes = Value->depth() > core::MaxDepthWithoutSharedCompoundNodes;
    std::array<std::byte, 1024>                Buffer;
    std::pmr::monotonic_buffer_resource        Arena { Buffer.data(), Buffer.size() };
    std::pmr::vector<core::Expr>               Pending(&Arena);
    std::pmr::unordered_set<core::Node const*> SeenOperands(&Arena);
    Pending.push_back(Value);
    while (!Pending.empty())
    {
        auto const Node = Pending.back();
        Pending.pop_back();
        if (isDivision(Node->kind()) && IsUndefined(Node))
            return true;
        auto const pushOperand = [&](core::Expr const Operand)
        {
            if (containsDivision(Operand) && (!MayShareCompoundNodes || SeenOperands.insert(Operand.get()).second))
                Pending.push_back(Operand);
        };
        for (auto const& Term : Node->terms())
            pushOperand(Term.Operand);
        for (auto const Arg : Node->args())
            pushOperand(Arg);
    }
    return false;
}

bool isZeroDivisor(core::Expr const Division)
{
    return core::literal(Division->args()[1]) == 0;
}

}    // namespace

bool isUndefinedEverywhere(core::Expr const Value)
{
    // A normal form keeps a literal dividend of an exact division by a literal only where it leaves a remainder
    return hasUndefinedDivision(
        Value,
        [](core::Expr const Division)
        {
            return isZeroDivisor(Division)
                   || (Division->kind() == core::Kinds::ExactDiv && core::literal(Division->args()[1])
                       && core::literal(Division->args()[0]));
        }
    );
}

bool dividesByZero(core::Expr const Value)
{
    return hasUndefinedDivision(Value, isZeroDivisor);
}

core::Expr canonicalWithoutFacts(core::Expr const Value)
{
    return Access::expr(canonicalize(Access::symInt(Value), noFacts(), ReasoningPolicy {}));
}

}    // namespace musym::detail
