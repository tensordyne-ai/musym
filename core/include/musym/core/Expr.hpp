// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <algorithm>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "musym/core/Kinds.hpp"
#include "musym/core/Pinned.hpp"

/// \file
/// \brief Symbolic integer expressions normalized and interned during construction.
///
/// Every expression is integer-valued wherever it is defined. Division either rounds toward negative infinity
/// (floor), positive infinity (ceiling), or zero (truncation), or requires an exact quotient. Division follows MLIR
/// `arith` and PyTorch: an expression is undefined where a divisor is zero or an exact division leaves a remainder.
/// A rewrite may assume that every divisor is nonzero: `floordiv(s·k, s)` simplifies to `k`. A rewrite may also extend
/// an expression's domain, keeping its value wherever it was defined: `2·exactdiv(x, 2)` simplifies to `x`.
///
/// Literals and coefficients are int64 in the symmetric range [-INT64_MAX, INT64_MAX]. A construction fails, and
/// returns a null \c Expr, when:
/// - the normal form needs a literal or coefficient outside that range;
/// - accumulating constants or like coefficients exceeds signed 128 bits before cancellation;
/// - scaling or merging exact divisions requires an intermediate `k·e` in range before dividing out the greatest
///   common divisor (GCD): with `M = INT64_MAX`, `2·exactdiv(M·x + 1, 2)` is null, although its value is `M·x + 1`;
/// - an argument is invalid: a symbol name that is not an identifier, min or max of no arguments, a negative exponent;
/// - an operand is null; callers can check a composition once after constructing it;
/// - the node would be deeper than \c MaxDepth, so every walk over an expression, recursive or not, is bounded.
///
/// A rewrite whose own arithmetic would leave the range is not made. Other functions require non-null expressions.
///
/// A \c Context owns the nodes built in it:
/// - Interning stores one node per normalized structure within a context. Nodes live until the context is destroyed;
///   expressions, relations and reasoners must not outlive it.
/// - Leaves (\c constant, \c symbol), the n-ary \c add and \c mul, the parser and \c Reasoner take the context; every
///   other constructor takes the context of its operands. Operands from two contexts are a programming error: Debug
///   builds assert, and the behaviour is otherwise undefined.
/// - Within a context, the name identifies the symbol. Give unrelated symbols distinct names.
/// - Construction in one context is thread-safe.
/// - State that stores an \c Expr or a node's address, including caches, must not outlive the expression's context:
///   later contexts may reuse a destroyed context's node addresses.
/// - \c clone copies an expression into another context. To reclaim unused nodes, copy the expressions still in use
///   into a fresh context, then destroy the old context after releasing all references to it.
///
/// Equality compares interned node pointers. Distinct nodes can still represent mathematically equivalent expressions.
/// Terms and arguments are ordered structurally (kind, then contents, symbols by name), never by node address or
/// creation order, so a normal form does not depend on which expressions were built first.
///
/// Normal form. Every node satisfies the invariants of its kind; Debug builds check them for each new node.
/// - Const: an int64 literal other than INT64_MIN.
/// - Sym: named by an identifier.
/// - Add: `constant + Σ coefficient·term`: terms sorted and distinct, none a Const or an Add, coefficients nonzero; not
///   a single term with coefficient 1 and constant 0; every ExactDiv term has coefficient 1 and its own divisor.
/// - Mul: `Π base^exponent`: bases sorted and distinct, none a Const, Mul, ExactDiv or single scaled term; exponents at
///   least 1; at least two factors or an exponent above 1. The numeric factor is the coefficient of an enclosing Add.
/// - FloorDiv: divisions by a literal c: c is 0 or at least 2; except for TruncDiv, the dividend's constant lies in
///   [0, c), c divides none of its coefficients, the gcd of c, the constant and the coefficients is 1, and no nested
///   rule applies (`floor(floor(x/d)/c)`, `floor((x/d)/c)`); the dividend is a literal only for ExactDiv.
/// - CeilDiv: like FloorDiv.
/// - Mod: like FloorDiv, and not `mod(mod(x, d), c)` with c dividing d.
/// - TruncDiv: a literal divisor is 0 or at least 2, under a non-literal dividend.
/// - ExactDiv: like FloorDiv.
/// - Min: at least two arguments, sorted and distinct, none a Min; no two that differ by a literal; no summand common
///   to all of them.
/// - Max: like Min.
/// - Abs: the first coefficient of the argument is positive; the argument is not a literal or an Abs.
///
/// Construction guarantees:
/// - order: permuting the summands of \c add, the factors of \c mul or the arguments of \c min and \c max gives the
///   same node, null or not, except when an intermediate sum in \c add exceeds signed 128 bits;
/// - idempotence: rebuilding a node from its own operands with its kind's constructor returns the node;
/// - regrouping: `add(add(a, b), c)`, `add(a, add(b, c))` and `add({a, b, c})` are one node, and so are the products
///   when the expansion stays within budget, except for the cases below.
///
/// Normalization does not guarantee one form per mathematical value. Known exceptions:
/// - a remainder and its floor quotient by a literal recombine (`m·e - m·c·floordiv(e, c)` is `m·mod(e, c)`, and
///   back) only when the participating summands occur in one \c add call;
/// - a product whose expansion before applying the outer numeric coefficient overflows or exceeds 64 terms can retain its
///   sum factors. Expansion also limits each step to 4096 summand pairs and leaves sum factors with exponents above 4
///   unexpanded. Grouping can therefore affect the form of a product, including the sign or common factor of a sum;
/// - exact divisions by a literal do not regroup in sums or products: reducing the constant, splitting off multiples,
///   dividing out the gcd and merging equal divisors do not commute;
/// - an exact division absorbs its coefficient, sign included (`-exactdiv(y, 2)` is `exactdiv(-y, 2)`), so an `==` or
///   `!=` relation, or an `abs`, whose argument leads with an exact division has two forms: `exactdiv(y, 2) - 1 == 0`
///   and `exactdiv(-y, 2) + 1 == 0`;
/// - a dividend's coefficient is not reduced modulo the divisor: `mod(6·x, 5)` and `mod(x, 5)`;
/// - across calls, intermediate sums must fit int64: with `M = INT64_MAX`, `add(add(M·x, x), -x)` is null,
///   while `add(M·x, add(x, -x))` succeeds.

namespace musym::core
{

class Context;
class Node;

/// \brief An optional int64 value. Depending on the operation, absence means an unbounded interval bound,
///        a non-literal expression, or an arithmetic result outside the representable range.
using OptInt = std::optional<std::int64_t>;

/// \brief The greatest depth of a node. A leaf has depth 1, and a composite node one more than its deepest operand.
inline constexpr std::uint32_t MaxDepth = 128;

namespace detail
{
struct Builder;
}    // namespace detail

/// \brief Handle to an interned node, or null for a construction that failed. Equal expressions are equal handles.
class Expr final
{
public:
    Expr() noexcept = default;

    explicit Expr(Node const* N) noexcept : mNode(N) {}

    explicit operator bool() const noexcept { return mNode != nullptr; }

    Node const& operator*() const noexcept { return *mNode; }

    Node const* operator->() const noexcept { return mNode; }

    Node const* get() const noexcept { return mNode; }

    friend bool operator==(Expr LHS, Expr RHS) noexcept { return LHS.mNode == RHS.mNode; }

private:
    Node const* mNode = nullptr;
};

/// \brief One summand of an Add (`Coefficient·Operand`) or one factor of a Mul (`Operand^Coefficient`).
struct Term
{
    std::int64_t Coefficient;
    Expr         Operand;
};

/// \brief Inclusive integer bounds; a missing bound is unbounded on that side. Lower > Upper denotes an empty interval.
struct Interval
{
    OptInt Lower;
    OptInt Upper;

    /// \brief Intersects with \p Other: takes the larger lower bound and the smaller upper bound.
    Interval meet(Interval const& Other) const noexcept
    {
        Interval Result = *this;
        if (Other.Lower && (!Lower || *Other.Lower > *Lower))
            Result.Lower = Other.Lower;
        if (Other.Upper && (!Upper || *Other.Upper < *Upper))
            Result.Upper = Other.Upper;
        return Result;
    }

    /// \brief Hull with \p Other: the smaller lower bound and the larger upper bound, each missing when either is.
    Interval join(Interval const& Other) const noexcept
    {
        return Interval { Lower && Other.Lower ? OptInt { std::min(*Lower, *Other.Lower) } : std::nullopt,
                          Upper && Other.Upper ? OptInt { std::max(*Upper, *Other.Upper) } : std::nullopt };
    }

    /// \brief Whether both bounds exist and \c Lower > \c Upper.
    bool isEmpty() const noexcept { return Lower && Upper && *Lower > *Upper; }

    /// \brief The only value in the interval, when both bounds exist and are equal.
    OptInt singleValue() const noexcept { return Lower && Upper && *Lower == *Upper ? Lower : std::nullopt; }

    friend bool operator==(Interval const&, Interval const&) = default;
};

class Node final
{
public:
    Kinds kind() const noexcept { return mKind; }

    std::size_t hash() const noexcept { return mHash; }

    /// \brief The length of the longest path from this node to a leaf, counting both; at most \c MaxDepth.
    std::uint32_t depth() const noexcept { return mDepth; }

    /// \brief Whether a node of kind \p K occurs in this node's tree, this node included.
    bool hasKindWithin(Kinds const K) const noexcept { return (mKindsWithin >> static_cast<std::uint32_t>(K) & 1U) != 0; }

    /// The literal of a Const, or the constant summand of an Add.
    std::int64_t value() const noexcept { return mValue; }

    /// The name of a Sym.
    std::string const& name() const noexcept { return mName; }

    /// The summands of an Add or the factors of a Mul.
    std::span<Term const> terms() const noexcept { return mTerms; }

    /// The operands of every other composite kind.
    std::span<Expr const> args() const noexcept { return mArgs; }

    /// The values the node can take at any point, from its structure alone (no facts).
    Interval bounds() const noexcept
    {
        return Interval { mHasLower ? std::optional(mLower) : std::nullopt, mHasUpper ? std::optional(mUpper) : std::nullopt };
    }

    Context& context() const noexcept { return *mContext; }

    /// \brief Restricts node construction to the library's builder, which interns each node in its context.
    class Key final
    {
        Key() = default;
        friend struct detail::Builder;
    };

    Node(Key, Context& Owner, Kinds Kind, std::int64_t Value, std::string Name, std::vector<Term> Terms, std::vector<Expr> Args);
    Node(Node&&) noexcept        = default;
    Node(Node const&)            = delete;
    Node& operator=(Node const&) = delete;
    Node& operator=(Node&&)      = delete;

private:
    Context*          mContext;
    Kinds             mKind;
    std::uint32_t     mDepth;
    std::size_t       mHash;
    std::int64_t      mValue;
    std::string       mName;
    std::vector<Term> mTerms;
    std::vector<Expr> mArgs;
    std::int64_t      mLower    = 0;    // structural bounds, stored without std::optional's padding
    std::int64_t      mUpper    = 0;
    bool              mHasLower = false;
    bool              mHasUpper = false;
    std::uint32_t     mKindsWithin;    // bit k: a node of kind k occurs in the tree
};

/// \brief Interned node count; exact only while no thread is interning, since the interner's shards are counted one at a time.
struct InternerStats
{
    std::size_t Nodes = 0;
};

/// \brief Owns interned nodes and frees them on destruction. Not copyable or movable,
///        since every node refers to it.
class Context final : detail::Pinned
{
public:
    Context();
    ~Context();

    InternerStats stats() const;

private:
    friend struct detail::Builder;
    class Interner;
    std::unique_ptr<Interner> mInterner;
};

Expr constant(Context& Ctx, std::int64_t Value);
/// \brief The symbol named \p Name in \p Ctx, an identifier `[A-Za-z_][A-Za-z0-9_]*`, so that printed expressions
///        parse back.
/// \return null for any other name.
Expr symbol(Context& Ctx, std::string_view Name);

/// \brief `Constant + Σ coefficient·term`, flattened and with equal terms merged.
Expr add(Context& Ctx, std::span<Term const> Terms, std::int64_t Constant = 0);
Expr add(Expr LHS, Expr RHS);
Expr sub(Expr LHS, Expr RHS);
Expr neg(Expr Value);
Expr scale(std::int64_t Factor, Expr Value);
Expr mul(Expr LHS, Expr RHS);
/// \brief `Π base^exponent`; a numeric factor becomes the coefficient of an Add.
Expr mul(Context& Ctx, std::span<Term const> Factors);
Expr pow(Expr Base, std::int64_t Exponent);

Expr floorDiv(Expr Dividend, Expr Divisor);
Expr ceilDiv(Expr Dividend, Expr Divisor);
Expr mod(Expr Dividend, Expr Divisor);
Expr truncDiv(Expr Dividend, Expr Divisor);
/// \brief `Dividend / Divisor` for a divisor that divides the dividend; undefined where it does not.
Expr exactDiv(Expr Dividend, Expr Divisor);
/// \brief The least of \p Args; null for no arguments.
/// \details Normalization compares the arguments with each other, so its time grows with the square of their number.
Expr min(std::span<Expr const> Args);
/// \brief The greatest of \p Args. \see min
Expr max(std::span<Expr const> Args);
Expr abs(Expr Value);

/// \brief Copies \p Value into \p Ctx, preserving its structure. Returns \p Value if it already belongs to \p Ctx,
///        or null if \p Value is null. Cloning back into the original context gives the original node.
Expr clone(Expr Value, Context& Ctx);

/// \brief Total structural order: kind, then contents, symbols by name. Never by address. \p LHS and \p RHS belong
///        to one context.
std::strong_ordering compare(Expr LHS, Expr RHS);

/// \brief The value of \p Value when it is a literal, else \c nullopt.
OptInt literal(Expr Value);

/// \brief Evaluate \p Value using \p ValueOf for symbol values. Evaluate nodes as built, without rebuilding them, so any
///        undefined node makes the result undefined.
/// \details Evaluation stops at the first undefined node; \p ValueOf is not called for symbols later in the traversal.
/// \return \c nullopt for a zero divisor, an exact division with a remainder, a symbol with no value from \p ValueOf,
///         or a symbol value or intermediate result outside [-INT64_MAX, INT64_MAX].
OptInt evaluate(Expr Value, std::function<OptInt(Expr)> const& ValueOf);

/// \brief \p Value rebuilt by its kind's constructor from its operands mapped by \p Map: \p Value itself when no operand
///        changes, and null when the rebuild fails.
template<typename MapFn>
Expr rebuilt(Expr const Value, MapFn const& Map)
{
    // Mapped operands, collected from the first that changes on, after a copy of the unchanged ones before it.
    auto const mapped = [&]<typename T>(std::span<T const> const Operands, auto const& OperandOf, auto const& WithOperand)
    {
        std::vector<T> Result;
        for (std::size_t i = 0; i < Operands.size(); ++i)
        {
            auto const Original = OperandOf(Operands[i]);
            auto const M        = Map(Original);
            if (Result.empty() && M == Original)
                continue;
            if (Result.empty())
            {
                Result.reserve(Operands.size());
                Result.assign(Operands.begin(), Operands.begin() + static_cast<std::ptrdiff_t>(i));
            }
            Result.push_back(WithOperand(Operands[i], M));
        }
        return Result;
    };
    switch (Value->kind())
    {
    case Kinds::Const:
    case Kinds::Sym: return Value;
    case Kinds::Add:
    case Kinds::Mul:
    {
        auto const Terms = mapped(
            Value->terms(), [](Term const& T) { return T.Operand; }, [](Term const& T, Expr const M) { return Term { T.Coefficient, M }; }
        );
        if (Terms.empty())
            return Value;
        return Value->kind() == Kinds::Add ? add(Value->context(), Terms, Value->value()) : mul(Value->context(), Terms);
    }
    default: break;
    }
    auto const Args = mapped(Value->args(), [](Expr const E) { return E; }, [](Expr, Expr const M) { return M; });
    if (Args.empty())
        return Value;
    switch (Value->kind())
    {
    case Kinds::Const:
    case Kinds::Sym:
    case Kinds::Add:
    case Kinds::Mul: std::unreachable();    // returned above
    case Kinds::FloorDiv: return floorDiv(Args[0], Args[1]);
    case Kinds::CeilDiv: return ceilDiv(Args[0], Args[1]);
    case Kinds::Mod: return mod(Args[0], Args[1]);
    case Kinds::TruncDiv: return truncDiv(Args[0], Args[1]);
    case Kinds::ExactDiv: return exactDiv(Args[0], Args[1]);
    case Kinds::Min: return min(Args);
    case Kinds::Max: return max(Args);
    case Kinds::Abs: return abs(Args[0]);
    }
    std::unreachable();
}

}    // namespace musym::core

/// \brief Hashes the node's normalized structure; a null expression hashes to 0.
/// \details Identical structures in different contexts have the same hash. Hash equality does not guarantee
/// identical iteration order in unordered containers.
template<>
struct std::hash<musym::core::Expr>
{
    std::size_t operator()(musym::core::Expr const Value) const noexcept { return Value ? Value->hash() : 0; }
};
