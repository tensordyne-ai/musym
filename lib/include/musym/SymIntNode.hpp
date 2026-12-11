// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "musym/Declarations.hpp"
#include "musym/SymInt.hpp"
#include "musym/core/Kinds.hpp"

namespace musym
{

/// \brief The kind of an expression node. \c core/Expr.hpp lists the invariants of each kind's normal form.
using NodeKinds = core::Kinds;

/// \brief One summand of an Add (`Coefficient·Operand`) or one factor of a Mul (`Operand^Coefficient`): the core's
///        \c core::Term with its operand as a \c SymInt.
struct SymIntTerm
{
    std::int64_t Coefficient;
    SymInt       Operand;
};

/// \brief The top node of the expression tree of a \c SymInt: the fields of the core's \c core::Node, with its
///        operands as \c SymInt values. A field that the kind does not use is zero or empty.
struct SymIntNode
{
    NodeKinds Kind;
    /// The literal of a Const, or the constant summand of an Add.
    std::int64_t Value = 0;
    /// The name of a Sym.
    std::string Name;
    /// The summands of an Add or the factors of a Mul.
    std::vector<SymIntTerm> Terms;
    /// The operands of every other composite kind.
    SymIntList Args;
};

/// \brief The top node of the expression tree of \p Value in musym's normal form, for code that rebuilds an
///        expression in another representation.
/// \details The operands are expressions of their own, so a caller walks the tree by calling \c nodeOf on each. The
/// normal form is the one musym prints. Expressions that differ only in what normalization undoes, such as the order
/// of operands, their grouping or like terms, have the same tree. Equal values can still differ in their trees (the
/// exceptions in \c core/Expr.hpp, and whatever facts decide), so equality is for \c prove.
SymIntNode nodeOf(SymInt const& Value);

}    // namespace musym
