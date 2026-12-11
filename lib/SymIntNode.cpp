// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/SymIntNode.hpp"

#include "musym/core/Expr.hpp"

#include "CoreAccess.hpp"

namespace musym
{

SymIntNode nodeOf(SymInt const& Value)
{
    // A literal is stored inline, without a node to read.
    if (auto const Literal = Value.literalInt64())
        return SymIntNode { .Kind = NodeKinds::Const, .Value = *Literal, .Name = {}, .Terms = {}, .Args = {} };

    core::Expr const Expr = detail::Access::expr(Value);
    SymIntNode       Result { .Kind = Expr->kind(), .Value = Expr->value(), .Name = Expr->name(), .Terms = {}, .Args = {} };
    Result.Terms.reserve(Expr->terms().size());
    for (core::Term const& Term : Expr->terms())
        Result.Terms.push_back(SymIntTerm { .Coefficient = Term.Coefficient, .Operand = detail::Access::symInt(Term.Operand) });
    Result.Args.reserve(Expr->args().size());
    for (core::Expr const Arg : Expr->args())
        Result.Args.push_back(detail::Access::symInt(Arg));
    return Result;
}

}    // namespace musym
