// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <catch2/catch_all.hpp>

#include "musym/core/Expr.hpp"
#include "musym/core/Parse.hpp"
#include "musym/core/Print.hpp"
#include "musym/core/Reasoner.hpp"
#include "musym/core/Relation.hpp"

/// \file
/// \brief Property tests checking constructed expressions and reasoner answers against a reference evaluator of the
///        generated input.
/// \details Check that construction preserves defined values, normalization satisfies the ordering and regrouping
/// contracts in Expr.hpp, printed expressions parse back, and reasoning answers hold at sampled assignments satisfying
/// the facts. Check that a reasoner proves each of its satisfiable facts. Compare fresh and reused reasoners to check
/// independence from query order and cache state.

using namespace musym::core;

namespace
{

/// \brief The context of the expressions in this file; it lives until the process exits.
Context& ctx()
{
    static Context Instance;
    return Instance;
}

__extension__ using Int128  = __int128;
__extension__ using UInt128 = unsigned __int128;

/// Magnitude past which the reference stops: sums and quotients of values within it never overflow 128 bits.
constexpr Int128 ReferenceLimit = static_cast<Int128>(UInt128 { 1 } << 100U);

constexpr std::array<char const*, 3> Names { "x", "y", "z" };

using Point = std::array<std::int64_t, 3>;

/// \brief A reference value: an integer, undefined (a zero divisor or an inexact exact division), or out of the
///        reference's range.
struct Value
{
    enum class States : std::uint8_t
    {
        Defined,
        Undefined,
        OutOfRange,
    };

    States State  = States::Defined;
    Int128 Number = 0;

    bool isDefined() const { return State == States::Defined; }
};

Value number(Int128 const N)
{
    if (N > ReferenceLimit || N < -ReferenceLimit)
        return Value { Value::States::OutOfRange };
    return Value { Value::States::Defined, N };
}

Value times(Value const A, Value const B)
{
    if (!A.isDefined())
        return A;
    if (!B.isDefined())
        return B;
    // Multiply unsigned magnitudes to avoid a link error on Linux AArch64. For signed 128-bit operands, Clang 19
    // compiles __builtin_mul_overflow to a call to __muloti4, which libgcc does not provide.
    auto const magnitude = [](Int128 const N) { return N < 0 ? -static_cast<UInt128>(N) : static_cast<UInt128>(N); };
    UInt128    Product   = 0;
    if (__builtin_mul_overflow(magnitude(A.Number), magnitude(B.Number), &Product) || Product > static_cast<UInt128>(ReferenceLimit))
        return Value { Value::States::OutOfRange };
    auto const ProductMagnitude = static_cast<Int128>(Product);
    return number((A.Number < 0) != (B.Number < 0) ? -ProductMagnitude : ProductMagnitude);
}

Value plus(Value const A, Value const B)
{
    if (!A.isDefined())
        return A;
    if (!B.isDefined())
        return B;
    return number(A.Number + B.Number);
}

/// \brief The value of a node of \p Kind over operand values: Add is `Literal + Σ Weights[i]·Operands[i]`, Mul is
///        `Π Operands[i]^Weights[i]`, Const is `Literal`. An undefined operand makes the node undefined.
Value apply(
    Kinds const Kind, std::int64_t const Literal, std::span<std::int64_t const> const Weights, std::span<Value const> const Operands
)
{
    for (auto const& V : Operands)
        if (V.State == Value::States::Undefined)
            return V;
    for (auto const& V : Operands)
        if (V.State == Value::States::OutOfRange)
            return V;
    switch (Kind)
    {
    case Kinds::Const:
    case Kinds::Sym: return number(Literal);
    case Kinds::Add:
    {
        auto Sum = number(Literal);
        for (std::size_t i = 0; i < Operands.size(); ++i)
            Sum = plus(Sum, times(number(Weights[i]), Operands[i]));
        return Sum;
    }
    case Kinds::Mul:
    {
        auto Product = number(1);
        for (std::size_t i = 0; i < Operands.size(); ++i)
            for (std::int64_t e = 0; e < Weights[i]; ++e)
                Product = times(Product, Operands[i]);
        return Product;
    }
    case Kinds::FloorDiv:
    case Kinds::CeilDiv:
    case Kinds::TruncDiv:
    case Kinds::Mod:
    case Kinds::ExactDiv:
    {
        auto const A = Operands[0].Number;
        auto const B = Operands[1].Number;
        if (B == 0)
            return Value { Value::States::Undefined };
        auto const Quotient  = A / B;
        auto const Remainder = A % B;
        auto const Floor     = Quotient - (Remainder != 0 && ((A < 0) != (B < 0)) ? 1 : 0);
        switch (Kind)
        {
        case Kinds::FloorDiv: return number(Floor);
        case Kinds::CeilDiv: return number(Quotient + (Remainder != 0 && ((A < 0) == (B < 0)) ? 1 : 0));
        case Kinds::TruncDiv: return number(Quotient);
        case Kinds::Mod: return number(A - B * Floor);
        default: return Remainder == 0 ? number(Quotient) : Value { Value::States::Undefined };
        }
    }
    case Kinds::Min:
    case Kinds::Max:
    {
        auto Result = Operands[0].Number;
        for (auto const& V : Operands)
            Result = Kind == Kinds::Min ? std::min(Result, V.Number) : std::max(Result, V.Number);
        return number(Result);
    }
    case Kinds::Abs: return number(Operands[0].Number < 0 ? -Operands[0].Number : Operands[0].Number);
    }
    return Value { Value::States::Undefined };
}

/// \brief An expression tree before core normalization, evaluated independently to check construction rewrites.
/// \details See \c apply for the meaning of \c Literal and \c Weights. A Sym's literal is its index in \c Names.
struct InputExpr
{
    explicit InputExpr(
        Kinds const Kind, std::int64_t const Literal = 0, std::vector<std::int64_t> Weights = {}, std::vector<InputExpr> Operands = {}
    ) :
        Kind(Kind),
        Literal(Literal),
        Weights(std::move(Weights)),
        Operands(std::move(Operands))
    {
    }

    Kinds                     Kind;
    std::int64_t              Literal;
    std::vector<std::int64_t> Weights;
    std::vector<InputExpr>    Operands;
};

Value evaluate(InputExpr const& R, Point const& At)
{
    if (R.Kind == Kinds::Sym)
        return number(At[static_cast<std::size_t>(R.Literal)]);
    std::vector<Value> Operands;
    for (auto const& O : R.Operands)
        Operands.push_back(evaluate(O, At));
    return apply(R.Kind, R.Literal, R.Weights, Operands);
}

Value evaluate(Expr const E, Point const& At)
{
    if (E->kind() == Kinds::Sym)
        return number(At[static_cast<std::size_t>(E->name()[0] - 'x')]);
    std::vector<std::int64_t> Weights;
    std::vector<Value>        Operands;
    for (auto const& T : E->terms())
    {
        Weights.push_back(T.Coefficient);
        Operands.push_back(evaluate(T.Operand, At));
    }
    for (auto const A : E->args())
        Operands.push_back(evaluate(A, At));
    return apply(E->kind(), E->value(), Weights, Operands);
}

/// \brief Whether a node of \p E takes a value outside [-INT64_MAX, INT64_MAX] at \p At, where \c core::evaluate has no
///        value.
bool leavesInt64(Expr const E, Point const& At)
{
    constexpr Int128 Limit = std::numeric_limits<std::int64_t>::max();
    auto const       Here  = evaluate(E, At);
    if (Here.State == Value::States::OutOfRange || (Here.isDefined() && (Here.Number > Limit || Here.Number < -Limit)))
        return true;
    for (auto const& T : E->terms())
        if (leavesInt64(T.Operand, At))
            return true;
    return std::ranges::any_of(E->args(), [&At](Expr const A) { return leavesInt64(A, At); });
}

bool holds(Comparisons const Comparison, Int128 const A, Int128 const B)
{
    switch (Comparison)
    {
    case Comparisons::Equal: return A == B;
    case Comparisons::NotEqual: return A != B;
    case Comparisons::Less: return A < B;
    case Comparisons::LessEqual: return A <= B;
    case Comparisons::Greater: return A > B;
    case Comparisons::GreaterEqual: return A >= B;
    }
    return false;
}

std::string text(Int128 const N)
{
    if (N < 0)
        return "-" + text(-N);
    if (N < 10)
        return std::string(1, static_cast<char>('0' + static_cast<int>(N)));
    return text(N / 10) + static_cast<char>('0' + static_cast<int>(N % 10));
}

std::string text(Value const& V)
{
    switch (V.State)
    {
    case Value::States::Defined: return text(V.Number);
    case Value::States::Undefined: return "undefined";
    case Value::States::OutOfRange: return "out of range";
    }
    return {};
}

std::string text(Point const& At)
{
    return "x = " + std::to_string(At[0]) + ", y = " + std::to_string(At[1]) + ", z = " + std::to_string(At[2]);
}

std::string text(InputExpr const& R)
{
    auto const call = [&](char const* Name)
    {
        std::string Out = std::string(Name) + "(";
        for (std::size_t i = 0; i < R.Operands.size(); ++i)
            Out += (i == 0 ? "" : ", ") + text(R.Operands[i]);
        return Out + ")";
    };
    switch (R.Kind)
    {
    case Kinds::Const: return std::to_string(R.Literal);
    case Kinds::Sym: return Names[static_cast<std::size_t>(R.Literal)];
    case Kinds::Add:
    {
        std::string Out = "(" + std::to_string(R.Literal);
        for (std::size_t i = 0; i < R.Operands.size(); ++i)
            Out += " + " + std::to_string(R.Weights[i]) + "*" + text(R.Operands[i]);
        return Out + ")";
    }
    case Kinds::Mul:
    {
        std::string Out = "(";
        for (std::size_t i = 0; i < R.Operands.size(); ++i)
            Out += (i == 0 ? "" : "*") + text(R.Operands[i]) + "**" + std::to_string(R.Weights[i]);
        return Out + ")";
    }
    case Kinds::FloorDiv: return call("floordiv");
    case Kinds::CeilDiv: return call("ceildiv");
    case Kinds::TruncDiv: return call("truncdiv");
    case Kinds::Mod: return call("mod");
    case Kinds::ExactDiv: return call("exactdiv");
    case Kinds::Min: return call("min");
    case Kinds::Max: return call("max");
    case Kinds::Abs: return call("abs");
    }
    return {};
}

/// \brief Draws directly from the random engine. Its sequence is standardized, so the same seed produces the same
/// cases across standard libraries.
class Generator final
{
public:
    explicit Generator(std::uint64_t const Seed) : mEngine(Seed) {}

    /// A value in [Lo, Hi].
    std::int64_t draw(std::int64_t const Lo, std::int64_t const Hi)
    {
        return Lo + static_cast<std::int64_t>(mEngine() % static_cast<std::uint64_t>(Hi - Lo + 1));
    }

    bool chance(int const Percent) { return draw(1, 100) <= Percent; }

    template<typename T>
    void shuffle(std::vector<T>& Items)
    {
        for (std::size_t i = Items.size(); i > 1; --i)
            std::swap(Items[i - 1], Items[static_cast<std::size_t>(draw(0, static_cast<std::int64_t>(i) - 1))]);
    }

    Point point(std::int64_t const Magnitude)
    {
        return Point { draw(-Magnitude, Magnitude), draw(-Magnitude, Magnitude), draw(-Magnitude, Magnitude) };
    }

    InputExpr leaf()
    {
        if (chance(60))
            return InputExpr { Kinds::Sym, draw(0, 2) };
        return InputExpr { Kinds::Const, draw(-6, 6) };
    }

    /// \brief Mostly a small nonzero literal; sometimes 0 or an expression.
    InputExpr divisor(int const Depth)
    {
        if (chance(5))
            return InputExpr { Kinds::Const, 0 };
        if (chance(25))
            return expression(Depth);
        auto const D = draw(1, 8);
        return InputExpr { Kinds::Const, chance(20) ? -D : D };
    }

    InputExpr expression(int const Depth)
    {
        if (Depth == 0 || chance(20))
            return leaf();
        static constexpr Kinds Divisions[] = { Kinds::FloorDiv, Kinds::CeilDiv, Kinds::TruncDiv, Kinds::Mod, Kinds::ExactDiv };
        auto const             Pick        = draw(0, 15);
        InputExpr              R { Kinds::Add, draw(-6, 6) };
        if (Pick < 5)
            for (auto n = draw(2, 4); n > 0; --n)
            {
                R.Weights.push_back(draw(-4, 4));
                R.Operands.push_back(expression(Depth - 1));
            }
        else if (Pick < 7)
        {
            R = InputExpr { Kinds::Mul };
            for (auto n = draw(2, 3); n > 0; --n)
            {
                R.Weights.push_back(chance(80) ? 1 : draw(0, 3));
                R.Operands.push_back(expression(Depth - 1));
            }
        }
        else if (Pick < 12)
        {
            R            = InputExpr { Divisions[Pick - 7] };
            auto const D = divisor(Depth - 1);
            auto       N = expression(Depth - 1);
            // A multiple of the divisor, so that an exact division is often defined.
            if (R.Kind == Kinds::ExactDiv && chance(50))
                N = InputExpr { Kinds::Mul, 0, { 1, 1 }, { N, D } };
            R.Operands = { N, D };
        }
        else if (Pick < 14)
        {
            R = InputExpr { Pick == 12 ? Kinds::Min : Kinds::Max };
            for (auto n = draw(2, 3); n > 0; --n)
                R.Operands.push_back(expression(Depth - 1));
        }
        else if (Pick == 14)
            R = InputExpr { Kinds::Abs, 0, {}, { expression(Depth - 1) } };
        else
            R = expression(Depth - 1);
        return R;
    }

private:
    std::mt19937_64 mEngine;
};

/// \brief \p R built with the core's constructors; \p Shuffle, when given, permutes the summands, factors and arguments
///        of every node before building them.
Expr build(InputExpr const& R, Generator* const Shuffle)
{
    std::vector<std::size_t> Order(R.Operands.size());
    std::iota(Order.begin(), Order.end(), std::size_t(0));
    if (Shuffle != nullptr && (R.Kind == Kinds::Add || R.Kind == Kinds::Mul || R.Kind == Kinds::Min || R.Kind == Kinds::Max))
        Shuffle->shuffle(Order);
    std::vector<Expr> Operands;
    for (auto const I : Order)
        Operands.push_back(build(R.Operands[I], Shuffle));
    switch (R.Kind)
    {
    case Kinds::Const: return constant(ctx(), R.Literal);
    case Kinds::Sym: return symbol(ctx(), Names[static_cast<std::size_t>(R.Literal)]);
    case Kinds::Add:
    case Kinds::Mul:
    {
        std::vector<Term> Terms;
        for (std::size_t k = 0; k < Order.size(); ++k)
            Terms.push_back(Term { R.Weights[Order[k]], Operands[k] });
        return R.Kind == Kinds::Add ? add(ctx(), Terms, R.Literal) : mul(ctx(), Terms);
    }
    case Kinds::FloorDiv: return floorDiv(Operands[0], Operands[1]);
    case Kinds::CeilDiv: return ceilDiv(Operands[0], Operands[1]);
    case Kinds::TruncDiv: return truncDiv(Operands[0], Operands[1]);
    case Kinds::Mod: return mod(Operands[0], Operands[1]);
    case Kinds::ExactDiv: return exactDiv(Operands[0], Operands[1]);
    case Kinds::Min: return min(Operands);
    case Kinds::Max: return max(Operands);
    case Kinds::Abs: return abs(Operands[0]);
    }
    return constant(ctx(), 0);
}

/// \brief \p R built, or \c nullopt when construction leaves int64 (a null expression).
std::optional<Expr> tryBuild(InputExpr const& R, Generator* const Shuffle = nullptr)
{
    auto const E = build(R, Shuffle);
    return E ? std::optional(E) : std::nullopt;
}

/// \brief \p N built again from its own operands with its kind's constructor.
Expr rebuilt(Expr const N)
{
    auto const Args = N->args();
    switch (N->kind())
    {
    case Kinds::Const: return constant(N->context(), N->value());
    case Kinds::Sym: return symbol(N->context(), N->name());
    case Kinds::Add: return add(N->context(), N->terms(), N->value());
    case Kinds::Mul: return mul(N->context(), N->terms());
    case Kinds::FloorDiv: return floorDiv(Args[0], Args[1]);
    case Kinds::CeilDiv: return ceilDiv(Args[0], Args[1]);
    case Kinds::TruncDiv: return truncDiv(Args[0], Args[1]);
    case Kinds::Mod: return mod(Args[0], Args[1]);
    case Kinds::ExactDiv: return exactDiv(Args[0], Args[1]);
    case Kinds::Min: return min(Args);
    case Kinds::Max: return max(Args);
    case Kinds::Abs: return abs(Args[0]);
    }
    return N;
}

void collectNodes(Expr const E, std::unordered_set<Node const*>& Seen, std::vector<Expr>& Out)
{
    if (!Seen.insert(E.get()).second)
        return;
    Out.push_back(E);
    for (auto const& T : E->terms())
        collectNodes(T.Operand, Seen, Out);
    for (auto const A : E->args())
        collectNodes(A, Seen, Out);
}

Comparisons comparison(Generator& G)
{
    return static_cast<Comparisons>(G.draw(0, 5));
}

}    // namespace

TEST_CASE("Construction keeps the value wherever the input is defined", "[core][property]")
{
    Generator   G(1);
    std::size_t Compared = 0;
    for (int Case = 0; Case < 3000; ++Case)
    {
        auto const R = G.expression(3);
        auto const E = tryBuild(R);
        if (!E)
            continue;
        for (int p = 0; p < 16; ++p)
        {
            auto const At       = G.point(p < 12 ? 12 : 1000);
            auto const Expected = evaluate(R, At);
            if (!Expected.isDefined())
                continue;
            auto const Actual = evaluate(*E, At);
            if (Actual.State == Value::States::OutOfRange)
                continue;
            ++Compared;
            if (!Actual.isDefined() || Actual.Number != Expected.Number)
                FAIL(
                    text(R) << " built as " << toString(*E) << " at " << text(At) << ": " << text(Actual) << ", expected " << text(Expected)
                );
        }
    }
    // The cases reach the property, not only overflow or undefined points.
    CHECK(Compared >= 20000);
}

TEST_CASE("evaluate agrees with the reference evaluator on constructed expressions", "[core][property]")
{
    Generator   G(2);
    std::size_t Compared = 0, Undefined = 0;
    for (int Case = 0; Case < 3000; ++Case)
    {
        auto const E = tryBuild(G.expression(3));
        if (!E)
            continue;
        for (int p = 0; p < 8; ++p)
        {
            auto const At       = G.point(p < 6 ? 12 : 1000);
            auto const Expected = evaluate(*E, At);
            auto const Actual =
                musym::core::evaluate(*E, [&](Expr const S) -> OptInt { return At[static_cast<std::size_t>(S->name()[0] - 'x')]; });
            if (Expected.State == Value::States::Undefined)
            {
                ++Undefined;
                CHECK_FALSE(Actual.has_value());
                continue;
            }
            constexpr Int128 Limit = std::numeric_limits<std::int64_t>::max();
            if (Expected.State == Value::States::OutOfRange || Expected.Number > Limit || Expected.Number < -Limit)
                continue;
            if (!Actual && leavesInt64(*E, At))
                continue;
            ++Compared;
            if (!Actual || *Actual != Expected.Number)
                FAIL(
                    toString(*E) << " at " << text(At) << ": " << (Actual ? std::to_string(*Actual) : "no value") << ", expected "
                                 << text(Expected)
                );
        }
    }
    CHECK(Compared >= 10000);
    CHECK(Undefined > 0);
}

TEST_CASE("A relation decided or normalized at construction keeps its truth wherever both sides are defined", "[core][property]")
{
    Generator   G(2);
    std::size_t Compared = 0;
    for (int Case = 0; Case < 3000; ++Case)
    {
        auto const LHS = G.expression(2);
        auto const RHS = G.expression(2);
        auto const C   = comparison(G);
        auto const L   = tryBuild(LHS);
        auto const R   = tryBuild(RHS);
        if (!L || !R)
            continue;
        auto const Result = relation(C, *L, *R);
        if (auto const* Rel = std::get_if<Relation>(&Result); Rel && !Rel->Value)
            continue;
        for (int p = 0; p < 16; ++p)
        {
            auto const At = G.point(12);
            auto const A  = evaluate(LHS, At);
            auto const B  = evaluate(RHS, At);
            if (!A.isDefined() || !B.isDefined())
                continue;
            auto const Expected = holds(C, A.Number, B.Number);
            bool       Actual   = false;
            if (auto const* Truth = std::get_if<bool>(&Result))
                Actual = *Truth;
            else
            {
                auto const& Rel = std::get<Relation>(Result);
                auto const  V   = evaluate(Rel.Value, At);
                if (V.State == Value::States::OutOfRange)
                    continue;
                if (!V.isDefined())
                    FAIL(toString(Result) << " is undefined at " << text(At));
                Actual = Rel.Kind == Relations::Equal ? V.Number == 0 : (Rel.Kind == Relations::NotEqual ? V.Number != 0 : V.Number <= 0);
            }
            ++Compared;
            if (Actual != Expected)
                FAIL(
                    text(LHS) << " (" << static_cast<int>(C) << ") " << text(RHS) << " normalized as " << toString(Result) << " at "
                              << text(At)
                );
        }
    }
    CHECK(Compared >= 20000);
}

TEST_CASE("Rebuilding a node from its own operands returns the node", "[core][property]")
{
    Generator   G(3);
    std::size_t Compared = 0;
    for (int Case = 0; Case < 3000; ++Case)
    {
        auto const E = tryBuild(G.expression(3));
        if (!E)
            continue;
        std::unordered_set<Node const*> Seen;
        std::vector<Expr>               Nodes;
        collectNodes(*E, Seen, Nodes);
        Compared += Nodes.size();
        for (auto const N : Nodes)
            if (rebuilt(N) != N)
                FAIL(toString(N) << " rebuilds as " << toString(rebuilt(N)));
    }
    CHECK(Compared >= 8000);
}

TEST_CASE("Cloning into another context keeps the printed form and comes back to the same node", "[core][property]")
{
    Generator   G(9);
    Context     Other;
    std::size_t Compared = 0;
    for (int Case = 0; Case < 3000; ++Case)
    {
        auto const E = tryBuild(G.expression(3));
        if (!E)
            continue;
        auto const C = clone(*E, Other);
        ++Compared;
        if (!C || &C->context() != &Other || toString(C) != toString(*E) || clone(C, ctx()) != *E || clone(*E, Other) != C)
            FAIL(toString(*E) << " clones as " << (C ? toString(C) : "null"));
    }
    CHECK(Compared >= 2000);
}

TEST_CASE("Normal forms and overflow do not depend on the order of summands, factors and arguments", "[core][property]")
{
    Generator  G(4);
    auto const sameUnderShuffles = [&](InputExpr const& R)
    {
        auto const First = tryBuild(R);
        for (int s = 0; s < 4; ++s)
        {
            auto const Other = tryBuild(R, &G);
            if (Other.has_value() != First.has_value() || (First && *Other != *First))
                FAIL(text(R) << ": " << (First ? toString(*First) : "overflow") << " vs " << (Other ? toString(*Other) : "overflow"));
        }
    };
    for (int Case = 0; Case < 2000; ++Case)
        sameUnderShuffles(G.expression(3));

    // Summands that cancel near the int64 limits, and products with a zero factor.
    constexpr std::int64_t M       = std::numeric_limits<std::int64_t>::max();
    constexpr std::int64_t TwoTo62 = static_cast<std::int64_t>(std::uint64_t { 1 } << 62U);
    std::int64_t const     Large[] = { M, -M, M - 1, -(M - 1), 1, -1, 2, -2, TwoTo62, -TwoTo62 };
    auto const             large   = [&] { return Large[static_cast<std::size_t>(G.draw(0, std::ssize(Large) - 1))]; };
    for (int Case = 0; Case < 2000; ++Case)
    {
        InputExpr Sum { Kinds::Add, G.chance(50) ? large() : 0 };
        for (auto n = G.draw(2, 5); n > 0; --n)
        {
            Sum.Weights.push_back(large());
            Sum.Operands.push_back(
                G.chance(70) ? InputExpr { Kinds::Sym, G.draw(0, 1) }
                             : InputExpr { Kinds::Add, large(), { large() }, { InputExpr { Kinds::Sym, 0 } } }
            );
        }
        sameUnderShuffles(Sum);
        InputExpr Product { Kinds::Mul };
        for (auto n = G.draw(2, 4); n > 0; --n)
        {
            Product.Weights.push_back(G.draw(1, 2));
            Product.Operands.push_back(
                G.chance(50) ? InputExpr { Kinds::Const, G.chance(30) ? 0 : large() } : InputExpr { Kinds::Sym, G.draw(0, 1) }
            );
        }
        sameUnderShuffles(Product);
    }
}

TEST_CASE("Regrouping a sum, or a product that expands within budget, gives one form", "[core][property]")
{
    Generator   G(5);
    std::size_t Sums = 0, Products = 0;
    // Excluded as the normal-form contract does (Expr.hpp): sums with a floor division or remainder by a literal as a
    // summand, which recombine only from summands that meet in one call, products with an exact division, and products
    // that keep a sum over the expansion budget in some grouping.
    auto const rounding = [](Expr const S)
    { return (S->kind() == Kinds::FloorDiv || S->kind() == Kinds::Mod) && S->args()[1]->kind() == Kinds::Const; };
    auto const regroupable = [&](Expr const E)
    {
        return E->kind() == Kinds::Add ? std::ranges::none_of(E->terms(), [&](Term const& T) { return rounding(T.Operand); })
                                       : !rounding(E);
    };
    auto const small = [](Expr const E)
    {
        std::unordered_set<Node const*> Seen;
        std::vector<Expr>               Nodes;
        collectNodes(E, Seen, Nodes);
        return (E->kind() != Kinds::Add || E->terms().size() <= 3)
               && std::ranges::none_of(Nodes, [](Expr const N) { return N->kind() == Kinds::ExactDiv; });
    };
    for (int Case = 0; Case < 2000; ++Case)
    {
        auto const A = tryBuild(G.expression(2));
        auto const B = tryBuild(G.expression(2));
        auto const C = tryBuild(G.expression(2));
        if (!A || !B || !C || !regroupable(*A) || !regroupable(*B) || !regroupable(*C))
            continue;
        {
            // Across calls, intermediate sums must fit int64, so a grouping can be null where another is not.
            Term const Summands[] = { Term { 1, *A }, Term { 1, *B }, Term { 1, *C } };
            auto const Sum        = add(ctx(), Summands);
            if (!Sum || !add(add(*A, *B), *C) || !add(*A, add(*B, *C)))
                continue;
            ++Sums;
            if (add(add(*A, *B), *C) != Sum || add(*A, add(*B, *C)) != Sum)
                FAIL(
                    "sum of " << toString(*A) << ", " << toString(*B) << ", " << toString(*C) << ": " << toString(Sum) << " vs "
                              << toString(add(add(*A, *B), *C)) << " vs " << toString(add(*A, add(*B, *C)))
                );
            if (!small(*A) || !small(*B) || !small(*C))
                continue;
            auto const Product = mul(ctx(), Summands);
            if (!Product || !mul(mul(*A, *B), *C) || !mul(*A, mul(*B, *C)))
                continue;
            // A product keeps its sums only when the summand counts of its sums multiply to more than the 64-term
            // budget, or a sum has an exponent above 4; a sum kept within the budget still fails below.
            auto const keepsSumOverBudget = [](Expr const E)
            {
                std::unordered_set<Node const*> Seen;
                std::vector<Expr>               Nodes;
                collectNodes(E, Seen, Nodes);
                return std::ranges::any_of(
                    Nodes,
                    [](Expr const N)
                    {
                        if (N->kind() != Kinds::Mul)
                            return false;
                        double Pairs = 1;
                        for (auto const& F : N->terms())
                            if (F.Operand->kind() == Kinds::Add)
                            {
                                if (F.Coefficient > 4)
                                    return true;
                                auto const Summands = F.Operand->terms().size() + (F.Operand->value() != 0 ? 1 : 0);
                                Pairs *= std::pow(static_cast<double>(Summands), static_cast<double>(F.Coefficient));
                            }
                        return Pairs > 64;
                    }
                );
            };
            if (keepsSumOverBudget(Product) || keepsSumOverBudget(mul(mul(*A, *B), *C)) || keepsSumOverBudget(mul(*A, mul(*B, *C))))
                continue;
            ++Products;
            if (mul(mul(*A, *B), *C) != Product || mul(*A, mul(*B, *C)) != Product)
                FAIL(
                    "product of " << toString(*A) << ", " << toString(*B) << ", " << toString(*C) << ": " << toString(Product) << " vs "
                                  << toString(mul(mul(*A, *B), *C)) << " vs " << toString(mul(*A, mul(*B, *C)))
                );
        }
    }
    CHECK(Sums >= 1000);
    CHECK(Products >= 750);
}

TEST_CASE("Printed expressions and relations parse back to themselves", "[core][property]")
{
    Generator   G(6);
    std::size_t Expressions = 0, Relations = 0;
    for (int Case = 0; Case < 3000; ++Case)
    {
        auto const E = tryBuild(G.expression(3));
        if (!E)
            continue;
        ++Expressions;
        auto const Parsed = parseExpr(ctx(), toString(*E));
        if (!Parsed || *Parsed != *E)
            FAIL(toString(*E) << " parses as " << (Parsed ? toString(*Parsed) : Parsed.error().Detail));
        auto const F = tryBuild(G.expression(2));
        if (!F)
            continue;
        auto const Rel = relation(comparison(G), *E, *F);
        if (std::holds_alternative<bool>(Rel))
            continue;
        ++Relations;
        auto const ParsedRelation = parseRelation(ctx(), toString(Rel));
        if (!ParsedRelation || *ParsedRelation != Rel)
            FAIL(toString(Rel) << " parses as " << (ParsedRelation ? toString(*ParsedRelation) : ParsedRelation.error().Detail));
    }
    CHECK(Expressions >= 1500);
    CHECK(Relations >= 1400);
}

TEST_CASE("The parser rejects mutated text or reads it back", "[core][property]")
{
    // Corrupts printed expressions and relations. Text that parses prints as text that parses back to the same value;
    // the sanitizer builds check the rest.
    using namespace std::literals;
    constexpr auto Bytes = "()+-*/<>=!,._ \t0123456789xyzTF\0\x80\xff"sv;
    Generator      G(7);
    std::size_t    Accepted = 0, Rejected = 0;
    for (int Case = 0; Case < 3000; ++Case)
    {
        auto const E = tryBuild(G.expression(3));
        auto const F = tryBuild(G.expression(2));
        if (!E || !F)
            continue;
        auto       Text = G.chance(50) ? toString(*E) : toString(relation(comparison(G), *E, *F));
        auto const at   = [&] { return static_cast<std::size_t>(G.draw(0, static_cast<std::int64_t>(Text.size()))); };
        for (auto n = G.draw(1, 4); n > 0; --n)
        {
            auto const Position = at();
            auto const Byte     = Bytes[static_cast<std::size_t>(G.draw(0, static_cast<std::int64_t>(Bytes.size()) - 1))];
            switch (G.draw(0, 3))
            {
            case 0: Text.erase(Position, 1); break;
            case 1: Text.insert(Position, 1, Byte); break;
            case 2:
                if (Position < Text.size())
                    Text[Position] = Byte;
                break;
            default:
            {
                // Repeating a slice unbalances parentheses and repeats operators and names.
                auto const From = at();
                Text.insert(Position, Text.substr(From, static_cast<std::size_t>(G.draw(1, 12))));
            }
            }
        }
        CAPTURE(Text);
        if (auto const Parsed = parseExpr(ctx(), Text))
        {
            ++Accepted;
            auto const Again = parseExpr(ctx(), toString(*Parsed));
            CHECK((Again && *Again == *Parsed));
        }
        else
            ++Rejected;
        if (auto const Parsed = parseRelation(ctx(), Text))
        {
            ++Accepted;
            auto const Again = parseRelation(ctx(), toString(*Parsed));
            CHECK((Again && *Again == *Parsed));
        }
        else
            ++Rejected;
    }
    CHECK(Accepted >= 400);
    CHECK(Rejected >= 4000);
}

namespace
{

/// \brief Generated facts over x, y and z, with satisfying integer assignments enumerated within a finite domain.
/// \details Each coordinate is bounded by [-CoordinateLimit, CoordinateLimit], and those bounds are included in Facts.
struct FactCase
{
    static constexpr std::int64_t CoordinateLimit = 5;

    std::vector<RelationResult> Facts;
    std::vector<std::string>    Texts;
    std::vector<Point>          SatisfyingPoints;
};

/// \brief Bound each coordinate to [-CoordinateLimit, CoordinateLimit].
std::vector<RelationResult> coordinateBounds()
{
    std::vector<RelationResult> Facts;
    for (auto const* Name : Names)
    {
        Facts.push_back(relation(Comparisons::GreaterEqual, symbol(ctx(), Name), constant(ctx(), -FactCase::CoordinateLimit)));
        Facts.push_back(relation(Comparisons::LessEqual, symbol(ctx(), Name), constant(ctx(), FactCase::CoordinateLimit)));
    }
    return Facts;
}

/// \brief A generated comparison with both operands stored as reference trees.
struct GeneratedFact
{
    InputExpr   LHS, RHS;
    Comparisons Comparison;
};

/// \brief Enumerate points within the coordinate limits in lexicographic order. Keep points where both sides of
///        every fact are defined and the comparison holds.
std::vector<Point> satisfyingPoints(std::span<GeneratedFact const> const Facts)
{
    std::vector<Point> Points;
    for (auto x = -FactCase::CoordinateLimit; x <= FactCase::CoordinateLimit; ++x)
        for (auto y = -FactCase::CoordinateLimit; y <= FactCase::CoordinateLimit; ++y)
            for (auto z = -FactCase::CoordinateLimit; z <= FactCase::CoordinateLimit; ++z)
            {
                Point const At { x, y, z };
                bool        Satisfied = true;
                for (auto const& F : Facts)
                {
                    auto const A = evaluate(F.LHS, At);
                    auto const B = evaluate(F.RHS, At);
                    Satisfied &= A.isDefined() && B.isDefined() && holds(F.Comparison, A.Number, B.Number);
                }
                if (Satisfied)
                    Points.push_back(At);
            }
    return Points;
}

FactCase factCase(Generator& G)
{
    FactCase Case;
    Case.Facts = coordinateBounds();
    std::vector<GeneratedFact> GeneratedFacts;
    for (auto n = G.draw(1, 3); n > 0; --n)
    {
        GeneratedFact const F { G.expression(2),
                                G.chance(50) ? InputExpr { Kinds::Const, G.draw(-6, 6) } : G.expression(1),
                                comparison(G) };
        auto const          L = tryBuild(F.LHS);
        auto const          R = tryBuild(F.RHS);
        if (!L || !R)
            continue;
        Case.Facts.push_back(relation(F.Comparison, *L, *R));
        Case.Texts.push_back(text(F.LHS) + " (" + std::to_string(static_cast<int>(F.Comparison)) + ") " + text(F.RHS));
        GeneratedFacts.push_back(F);
    }
    Case.SatisfyingPoints = satisfyingPoints(GeneratedFacts);
    return Case;
}

std::string text(FactCase const& Case)
{
    std::string Out = "facts: box";
    for (auto const& T : Case.Texts)
        Out += "; " + T;
    return Out;
}

/// \brief The questions asked of one fact case: range, sign, simplify and canonical of expressions, and prove of
///        relations.
struct Question
{
    enum class Kinds : std::uint8_t
    {
        Range,
        Sign,
        Simplify,
        Canonical,
        Prove,
    };

    Kinds          Kind;
    InputExpr      LHS;
    InputExpr      RHS;
    Comparisons    Comparison = Comparisons::Equal;
    Expr           Value;
    RelationResult Relation;
};

std::vector<Question> questions(Generator& G)
{
    std::vector<Question> Result;
    for (int i = 0; i < 6; ++i)
    {
        auto const R = G.expression(2);
        auto const E = tryBuild(R);
        if (!E)
            continue;
        for (auto const Kind : { Question::Kinds::Range, Question::Kinds::Sign, Question::Kinds::Simplify, Question::Kinds::Canonical })
            Result.push_back(Question { Kind, R, R, Comparisons::Equal, *E, false });
    }
    for (int i = 0; i < 4; ++i)
    {
        auto const L = G.expression(2);
        auto const R = G.chance(50) ? InputExpr { musym::core::Kinds::Const, G.draw(-6, 6) } : G.expression(1);
        auto const C = comparison(G);
        auto const A = tryBuild(L);
        auto const B = tryBuild(R);
        if (!A || !B)
            continue;
        auto const Rel = relation(C, *A, *B);
        if (auto const* Normal = std::get_if<Relation>(&Rel); Normal && Normal->Value)
            Result.push_back(Question { Question::Kinds::Prove, L, R, C, *A, Rel });
    }
    return Result;
}

/// \brief The interval a sign class implies.
Interval signInterval(Signs const S)
{
    switch (S)
    {
    case Signs::Negative: return Interval { std::nullopt, -1 };
    case Signs::NonPositive: return Interval { std::nullopt, 0 };
    case Signs::Zero: return Interval { 0, 0 };
    case Signs::NonNegative: return Interval { 0, std::nullopt };
    case Signs::Positive: return Interval { 1, std::nullopt };
    case Signs::Indeterminate: break;
    }
    return Interval {};
}

/// \brief Whether \p Low excludes a value that \p Medium allows.
bool isStronger(Interval const& Low, Interval const& Medium)
{
    return (Low.Lower && (!Medium.Lower || *Medium.Lower < *Low.Lower)) || (Low.Upper && (!Medium.Upper || *Medium.Upper > *Low.Upper));
}

/// \brief The number of min and max arguments in \p E's tree.
std::size_t minMaxArguments(Expr const E)
{
    std::size_t Count = E->kind() == Kinds::Min || E->kind() == Kinds::Max ? E->args().size() : 0;
    for (auto const& T : E->terms())
        Count += minMaxArguments(T.Operand);
    for (auto const A : E->args())
        Count += minMaxArguments(A);
    return Count;
}

/// \brief Whether a weaker \c Medium rewrite of \p Value is the bound loss Reasoner.hpp documents: the \c Medium form
///        drops a min or max argument, and the rewritten value no longer yields a literal at \c Low either.
bool losesBoundByDroppedArgument(Reasoner const& Low, Reasoner const& Medium, Expr const Value)
{
    auto const LowForm    = Low.simplify(Value, Efforts::Low);
    auto const MediumForm = Medium.simplify(Value, Efforts::Medium);
    auto const Reference  = literal(LowForm) ? Value : LowForm;
    return minMaxArguments(MediumForm) < minMaxArguments(Reference) && !literal(Low.canonical(MediumForm, Efforts::Low));
}

/// \brief The answer to \p Q at effort \p E, printed.
std::string answer(Reasoner const& R, Question const& Q, Efforts const E = Efforts::Medium)
{
    switch (Q.Kind)
    {
    case Question::Kinds::Range:
    {
        auto const B = R.range(Q.Value, E);
        return "range " + (B.Lower ? std::to_string(*B.Lower) : "-inf") + ".." + (B.Upper ? std::to_string(*B.Upper) : "inf");
    }
    case Question::Kinds::Sign: return "sign " + std::to_string(static_cast<int>(R.sign(Q.Value, E)));
    case Question::Kinds::Simplify: return "simplify " + toString(R.simplify(Q.Value, E));
    case Question::Kinds::Canonical: return "canonical " + toString(R.canonical(Q.Value, E));
    case Question::Kinds::Prove:
    {
        auto const P = R.prove(Q.Relation, E);
        return "prove " + std::string(P.isIndeterminate() ? "undecided" : (P.isTrue() ? "true" : "false"));
    }
    }
    return {};
}

/// \brief Checks the answer from \p R to \p Q at each satisfying point of \p Case where the question is defined.
///        Skips out-of-range rewrites.
/// \returns True for a bound, a determinate sign or truth value, or a changed expression.
bool checkAnswer(FactCase const& Case, Reasoner const& R, Question const& Q)
{
    Interval            Range;
    Signs               Sign = Signs::Indeterminate;
    std::optional<Expr> Rewritten;
    Tribool             Truth;
    switch (Q.Kind)
    {
    case Question::Kinds::Range: Range = R.range(Q.Value); break;
    case Question::Kinds::Sign: Sign = R.sign(Q.Value); break;
    case Question::Kinds::Simplify: Rewritten = R.simplify(Q.Value); break;
    case Question::Kinds::Canonical: Rewritten = R.canonical(Q.Value); break;
    case Question::Kinds::Prove: Truth = R.prove(Q.Relation); break;
    }
    for (auto const& At : Case.SatisfyingPoints)
    {
        auto const V = evaluate(Q.LHS, At);
        if (!V.isDefined())
            continue;
        auto const N     = V.Number;
        auto const where = [&] { return text(Case) + "; question " + text(Q.LHS) + "; at " + text(At) + ", value " + text(V); };
        switch (Q.Kind)
        {
        case Question::Kinds::Range:
            if ((Range.Lower && N < *Range.Lower) || (Range.Upper && N > *Range.Upper))
                FAIL(where() << ": " << answer(R, Q));
            break;
        case Question::Kinds::Sign:
            if (!(Sign == Signs::Indeterminate || (Sign == Signs::Negative && N < 0) || (Sign == Signs::NonPositive && N <= 0)
                  || (Sign == Signs::Zero && N == 0) || (Sign == Signs::NonNegative && N >= 0) || (Sign == Signs::Positive && N > 0)))
                FAIL(where() << ": " << answer(R, Q));
            break;
        case Question::Kinds::Simplify:
        case Question::Kinds::Canonical:
        {
            auto const W = evaluate(*Rewritten, At);
            if (W.State != Value::States::OutOfRange && (!W.isDefined() || W.Number != N))
                FAIL(where() << ": " << answer(R, Q) << " evaluates to " << text(W));
            break;
        }
        case Question::Kinds::Prove:
        {
            auto const B = evaluate(Q.RHS, At);
            if (!Truth.isIndeterminate() && B.isDefined() && holds(Q.Comparison, N, B.Number) != Truth.isTrue())
                FAIL(
                    where() << " vs " << text(Q.RHS) << " (" << static_cast<int>(Q.Comparison) << ") = " << text(B) << ": " << answer(R, Q)
                );
            break;
        }
        }
    }
    return Range.Lower || Range.Upper || Sign != Signs::Indeterminate || (Rewritten && *Rewritten != Q.Value) || !Truth.isIndeterminate();
}

}    // namespace

TEST_CASE("Reasoner answers hold at every satisfying point within the coordinate limits", "[core][reasoner][property]")
{
    Generator   G(7);
    std::size_t Decided = 0;
    for (int Index = 0; Index < 150; ++Index)
    {
        auto const     Case = factCase(G);
        Reasoner const R(ctx(), Case.Facts);
        for (auto const& Q : questions(G))
            Decided += checkAnswer(Case, R, Q) ? 1 : 0;
    }
    CHECK(Decided >= 600);
}

namespace
{

/// \brief A fact case with a product equality defining one coordinate and questions involving that coordinate.
struct DefinitionCase
{
    FactCase              Case;
    std::vector<Question> Questions;
};

/// \brief Adds an equality such as `z == x*y`, `x == -y*z + 2` or `y == z*x**2 + z` to \c factCase.
///        Extends \c questions with quotients, remainders and products involving the defined coordinate, both
///        on their own and in comparisons with another coordinate, a literal or a generated expression.
DefinitionCase definitionCase(Generator& G)
{
    DefinitionCase Result { factCase(G), questions(G) };
    auto& [Case, Questions] = Result;
    std::vector<std::int64_t> Coordinates { 0, 1, 2 };
    G.shuffle(Coordinates);
    InputExpr const Defined { Kinds::Sym, Coordinates[0] }, A { Kinds::Sym, Coordinates[1] }, B { Kinds::Sym, Coordinates[2] };
    InputExpr const Product { Kinds::Mul, 0, { 1, G.chance(80) ? 1 : 2 }, { A, B } };
    InputExpr       Definition { Kinds::Add, G.chance(60) ? 0 : G.draw(-2, 2), { G.chance(80) ? 1 : -1 }, { Product } };
    if (G.chance(25))
    {
        Definition.Weights.push_back(G.draw(-2, 2));
        Definition.Operands.push_back(G.chance(50) ? A : B);
    }
    Case.Facts.push_back(relation(Comparisons::Equal, build(Defined, nullptr), build(Definition, nullptr)));
    Case.Texts.push_back(text(Defined) + " == " + text(Definition));
    std::erase_if(
        Case.SatisfyingPoints,
        [&](Point const& At)
        {
            auto const V = evaluate(Definition, At);
            return !V.isDefined() || V.Number != evaluate(Defined, At).Number;
        }
    );

    static constexpr Kinds Divisions[] = { Kinds::FloorDiv, Kinds::CeilDiv, Kinds::TruncDiv, Kinds::Mod, Kinds::ExactDiv };
    for (int i = 0; i < 8; ++i)
    {
        InputExpr Dividend { Kinds::Add, G.chance(60) ? 0 : G.draw(-3, 3), { G.chance(80) ? 1 : G.draw(-2, 2) }, { Defined } };
        if (G.chance(30))
        {
            Dividend.Weights.push_back(G.draw(-2, 2));
            Dividend.Operands.push_back(G.expression(1));
        }
        auto const Divisor = G.chance(70) ? (G.chance(50) ? A : B) : G.expression(1);
        auto const Other   = G.expression(1);
        auto const Pick    = G.draw(0, 9);
        auto const E       = Pick < 7   ? InputExpr { Divisions[G.draw(0, 4)], 0, {}, { Dividend, Divisor } }
                             : Pick < 8 ? InputExpr { Divisions[G.draw(0, 4)], 0, {}, { Other, Dividend } }
                                        : InputExpr { Kinds::Mul, 0, { 1, 1 }, { Dividend, Other } };
        auto const Built   = tryBuild(E);
        if (!Built)
            continue;
        for (auto const Kind : { Question::Kinds::Range, Question::Kinds::Sign, Question::Kinds::Simplify, Question::Kinds::Canonical })
            Questions.push_back(Question { Kind, E, E, Comparisons::Equal, *Built, false });
        auto const Compared =
            G.chance(60) ? (G.chance(50) ? A : B) : (G.chance(50) ? InputExpr { Kinds::Const, G.draw(-3, 3) } : G.expression(1));
        auto const Right = tryBuild(Compared);
        if (!Right)
            continue;
        auto const C   = comparison(G);
        auto const Rel = relation(C, *Built, *Right);
        if (auto const* Normal = std::get_if<Relation>(&Rel); Normal && Normal->Value)
            Questions.push_back(Question { Question::Kinds::Prove, E, Compared, C, *Built, Rel });
    }
    return Result;
}

}    // namespace

TEST_CASE(
    "Reasoner answers under an equality that defines a symbol by a product hold at every satisfying point", "[core][reasoner][property]"
)
{
    Generator   G(11);
    std::size_t Decided = 0, Points = 0, Compared = 0;
    for (int Index = 0; Index < 150; ++Index)
    {
        auto const [Case, Questions] = definitionCase(G);
        Points += Case.SatisfyingPoints.size();
        Reasoner const R(ctx(), Case.Facts);
        for (auto const& Q : Questions)
            Decided += checkAnswer(Case, R, Q) ? 1 : 0;
        // Compare the reused reasoner with a fresh one and one with the facts in a different order.
        auto Permuted = Case.Facts;
        G.shuffle(Permuted);
        Reasoner const Other(ctx(), Permuted);
        for (auto const& Q : Questions)
        {
            Reasoner const FreshReasoner(ctx(), Case.Facts);
            auto const     Reused = answer(R, Q);
            auto const     Fresh  = answer(FreshReasoner, Q);
            auto const     Moved  = answer(Other, Q);
            ++Compared;
            if (Fresh != Reused || Moved != Reused)
                FAIL(
                    text(Case) << "; question " << text(Q.LHS) << ": reused " << Reused << ", fresh " << Fresh << ", facts permuted "
                               << Moved
                );
        }
    }
    CHECK(Points >= 1500);
    CHECK(Decided >= 2000);
    CHECK(Compared >= 7500);
}

TEST_CASE("Simplify and canonical are idempotent", "[core][reasoner][property]")
{
    Generator   G(4);
    std::size_t Checked = 0;
    for (int Index = 0; Index < 150; ++Index)
    {
        auto const     Case      = factCase(G);
        auto const     Questions = questions(G);
        Reasoner const R(ctx(), Case.Facts);
        for (auto const& Q : Questions)
        {
            if (Q.Kind != Question::Kinds::Simplify && Q.Kind != Question::Kinds::Canonical)
                continue;
            bool const     Simplify = Q.Kind == Question::Kinds::Simplify;
            auto const     Once     = Simplify ? R.simplify(Q.Value) : R.canonical(Q.Value);
            Reasoner const FreshReasoner(ctx(), Case.Facts);
            auto const     Warm  = Simplify ? R.simplify(Once) : R.canonical(Once);
            auto const     Fresh = Simplify ? FreshReasoner.simplify(Once) : FreshReasoner.canonical(Once);
            ++Checked;
            if (Warm != Once || Fresh != Once)
                FAIL(
                    text(Case) << "; " << (Simplify ? "simplify " : "canonical ") << text(Q.LHS) << ": once " << toString(Once)
                               << ", again " << toString(Warm) << ", again on a fresh reasoner " << toString(Fresh)
                );
        }
    }
    CHECK(Checked >= 1000);
}

TEST_CASE("Reasoner answers do not depend on the query order, the fact order or the cache state", "[core][reasoner][property]")
{
    Generator   G(8);
    std::size_t Compared = 0;
    for (int Index = 0; Index < 150; ++Index)
    {
        auto       Case      = factCase(G);
        auto const Questions = questions(G);
        if (Questions.empty())
            continue;
        std::vector<std::string> InOrder;
        {
            Reasoner const R(ctx(), Case.Facts);
            for (auto const& Q : Questions)
                InOrder.push_back(answer(R, Q));
        }
        std::vector<std::size_t> Order(Questions.size());
        std::iota(Order.begin(), Order.end(), std::size_t(0));
        G.shuffle(Order);
        std::vector<std::string> Shuffled(Questions.size());
        {
            Reasoner const R(ctx(), Case.Facts);
            for (auto const I : Order)
                Shuffled[I] = answer(R, Questions[I]);
        }
        G.shuffle(Case.Facts);
        Reasoner const Permuted(ctx(), Case.Facts);
        for (std::size_t i = 0; i < Questions.size(); ++i)
        {
            Reasoner const FreshReasoner(ctx(), Case.Facts);
            auto const     Fresh = answer(FreshReasoner, Questions[i]);
            auto const     Other = answer(Permuted, Questions[i]);
            ++Compared;
            if (Fresh != InOrder[i] || Shuffled[i] != InOrder[i] || Other != InOrder[i])
                FAIL(
                    text(Case) << "; question " << text(Questions[i].LHS) << ": in order " << InOrder[i] << ", shuffled " << Shuffled[i]
                               << ", fresh " << Fresh << ", facts permuted " << Other
                );
        }
    }
    CHECK(Compared >= 2000);
}

TEST_CASE("Generated queries preserve Low conclusions at Medium and keep effort caches independent", "[core][reasoner][property]")
{
    Generator   G(9);
    std::size_t Compared = 0;
    for (int Index = 0; Index < 150; ++Index)
    {
        auto const     Case      = factCase(G);
        auto const     Questions = questions(G);
        Reasoner const Mixed(ctx(), Case.Facts);
        for (auto const& Q : Questions)
        {
            Reasoner const FreshLow(ctx(), Case.Facts);
            Reasoner const FreshMedium(ctx(), Case.Facts);
            auto const     Low      = answer(FreshLow, Q, Efforts::Low);
            auto const     Medium   = answer(FreshMedium, Q, Efforts::Medium);
            bool const     LowFirst = G.chance(50);
            auto const     First    = answer(Mixed, Q, LowFirst ? Efforts::Low : Efforts::Medium);
            auto const     Second   = answer(Mixed, Q, LowFirst ? Efforts::Medium : Efforts::Low);
            ++Compared;
            if ((LowFirst ? First : Second) != Low || (LowFirst ? Second : First) != Medium)
                FAIL(
                    text(Case) << "; question " << text(Q.LHS) << ": fresh low " << Low << ", fresh medium " << Medium << ", "
                               << (LowFirst ? "low then medium " : "medium then low ") << First << ", " << Second
                );
            if (Low == Medium)
                continue;
            // Check that Medium preserves Low bounds, proof results and literals.
            // Medium may produce a different expression form, so Simplify and Canonical compare only literals.
            bool Weaker = false;
            switch (Q.Kind)
            {
            case Question::Kinds::Range:
                Weaker = isStronger(FreshLow.range(Q.Value, Efforts::Low), FreshMedium.range(Q.Value, Efforts::Medium));
                break;
            case Question::Kinds::Sign:
                Weaker = isStronger(
                    signInterval(FreshLow.sign(Q.Value, Efforts::Low)), signInterval(FreshMedium.sign(Q.Value, Efforts::Medium))
                );
                break;
            case Question::Kinds::Prove: Weaker = !FreshLow.prove(Q.Relation, Efforts::Low).isIndeterminate(); break;
            case Question::Kinds::Canonical: Weaker = literal(FreshLow.canonical(Q.Value, Efforts::Low)).has_value(); break;
            case Question::Kinds::Simplify: Weaker = literal(FreshLow.simplify(Q.Value, Efforts::Low)).has_value(); break;
            }
            // Range, sign and prove simplify at Low before projecting or splitting, so Medium is never weaker there.
            // Simplify and canonical rewrite at Medium, with the one exception Reasoner.hpp documents.
            bool const Rewrites = Q.Kind == Question::Kinds::Simplify || Q.Kind == Question::Kinds::Canonical;
            if (Weaker && !(Rewrites && losesBoundByDroppedArgument(FreshLow, FreshMedium, Q.Value)))
                FAIL(text(Case) << "; question " << text(Q.LHS) << ": low " << Low << " is stronger than medium " << Medium);
        }
    }
    CHECK(Compared >= 2000);
}

TEST_CASE("A reasoner proves each of its satisfiable facts at both efforts", "[core][reasoner][property]")
{
    Generator   G(10);
    std::size_t Proved = 0;    // proofs of generated facts; the coordinate limits come first and are not counted
    for (int Index = 0; Index < 500; ++Index)
    {
        auto const Case = factCase(G);
        // The coordinate limits are facts, so no satisfying point means no satisfying assignment, where every answer holds.
        if (Case.SatisfyingPoints.empty())
            continue;
        Reasoner const R(ctx(), Case.Facts);
        if (R.isContradictory())
            FAIL(text(Case) << ": contradictory, but " << text(Case.SatisfyingPoints.front()) << " satisfies the facts");
        for (std::size_t i = 0; i < Case.Facts.size(); ++i)
        {
            auto const& Fact = Case.Facts[i];
            // A constant fact is true here, since the facts are satisfiable; the reasoner drops it.
            auto const* const FactRelation = std::get_if<Relation>(&Fact);
            if (FactRelation == nullptr || !FactRelation->Value)
                continue;
            // Reasoner.hpp: `exactdiv(e, d)` and `exactdiv(-e, d)` are unrelated atoms, so an equation in an exact
            // division can stay undecided.
            if (FactRelation->Kind == Relations::Equal && FactRelation->Value->hasKindWithin(Kinds::ExactDiv))
                continue;
            for (auto const E : { Efforts::Low, Efforts::Medium })
            {
                auto const P = R.prove(Fact, E);
                if (P != true)
                    FAIL(
                        text(Case) << "; fact " << toString(Fact) << " at " << (E == Efforts::Low ? "Low" : "Medium") << ": "
                                   << (P.isFalse() ? "false" : "undecided")
                    );
                if (i >= 2 * Names.size())
                    ++Proved;
            }
        }
    }
    // The skips above must leave most generated facts checked; otherwise the test passes while checking almost nothing.
    // The bound sits below this seed's count, which INFO prints, with a margin for changes to the generator.
    INFO("proofs of generated facts: " << Proved);
    CHECK(Proved >= 750);
}

namespace
{

/// \brief Two reference trees for one operand. \c Simplified replaces a min or max in \c Original with the argument
///        selected by the facts. Both trees have the same value wherever the facts hold and the operand is defined.
struct OperandForms
{
    InputExpr Original;
    InputExpr Simplified;
};

/// \brief Facts `LHS <= RHS` as reference trees, with the generated division they constrain.
struct DivisionCase
{
    std::vector<GeneratedFact> Facts;
    InputExpr                  Division { Kinds::Const };
};

InputExpr sum(std::vector<std::int64_t> Weights, std::vector<InputExpr> Operands, std::int64_t const Constant = 0)
{
    return InputExpr { Kinds::Add, Constant, std::move(Weights), std::move(Operands) };
}

/// \brief A symbol plus a small constant.
InputExpr shiftedSymbol(Generator& G)
{
    return sum({ 1 }, { InputExpr { Kinds::Sym, G.draw(0, 2) } }, G.draw(-2, 2));
}

/// \brief Generate `max(a, b)` with `b <= a`, or `min(a, b)` with `a <= b`. Both simplify to `a`.
OperandForms minMaxOperand(Generator& G, DivisionCase& Case)
{
    auto const A     = shiftedSymbol(G);
    auto const B     = shiftedSymbol(G);
    bool const IsMax = G.chance(50);
    Case.Facts.push_back(IsMax ? GeneratedFact { B, A, Comparisons::LessEqual } : GeneratedFact { A, B, Comparisons::LessEqual });
    return OperandForms { InputExpr { IsMax ? Kinds::Max : Kinds::Min, 0, {}, { A, B } }, A };
}

/// \brief Generate a sum that gains a common factor, a product, a remainder, or the min or max itself. Scale it by
///        a small, possibly negative weight and optionally add a constant. Simplifying the min or max can let
///        construction rewrite the division.
OperandForms divisionOperand(Generator& G, DivisionCase& Case)
{
    auto const   MinMax = minMaxOperand(G, Case);
    OperandForms Operand { MinMax.Original, MinMax.Simplified };
    switch (G.draw(0, 3))
    {
    case 0:    // Both a + max(a, b) and a + min(a, b) simplify to 2*a under the generated fact.
        Operand = OperandForms { sum({ 1, 1 }, { MinMax.Simplified, MinMax.Original }), sum({ 2 }, { MinMax.Simplified }) };
        break;
    case 1:
    {
        auto const Other = InputExpr { Kinds::Sym, G.draw(0, 2) };
        Operand          = OperandForms { InputExpr { Kinds::Mul, 0, { 1, 1 }, { Other, MinMax.Original } },
                                          InputExpr { Kinds::Mul, 0, { 1, 1 }, { Other, MinMax.Simplified } } };
        break;
    }
    case 2:
    {
        auto const Dividend = InputExpr { Kinds::Sym, G.draw(0, 2) };
        Operand             = OperandForms { InputExpr { Kinds::Mod, 0, {}, { Dividend, MinMax.Original } },
                                             InputExpr { Kinds::Mod, 0, {}, { Dividend, MinMax.Simplified } } };
        break;
    }
    default: break;
    }
    auto const Weight   = G.chance(20) ? -G.draw(1, 3) : G.draw(1, 3);
    auto const Constant = G.chance(50) ? G.draw(-3, 3) : 0;
    return OperandForms { sum({ Weight }, { Operand.Original }, Constant), sum({ Weight }, { Operand.Simplified }, Constant) };
}

/// \brief Generate a floor division or remainder with facts that simplify its operands. The bounds can use the
///        original or simplified forms of those operands, or the first term of either original operand.
DivisionCase divisionCase(Generator& G)
{
    DivisionCase Case;
    auto const   Divisor  = divisionOperand(G, Case);
    auto         Dividend = divisionOperand(G, Case);
    // Add a multiple of the simplified divisor. Construction can separate it once the divisor simplifies.
    if (G.chance(30))
    {
        auto const Multiple = InputExpr { Kinds::Mul, 0, { 1, 1 }, { Divisor.Simplified, InputExpr { Kinds::Sym, G.draw(0, 2) } } };
        Dividend = OperandForms { sum({ 1, 1 }, { Multiple, Dividend.Original }), sum({ 1, 1 }, { Multiple, Dividend.Simplified }) };
    }
    auto const factOperand = [&](OperandForms const& Operand) -> InputExpr const&
    {
        switch (G.draw(0, 3))
        {
        case 0: return Operand.Simplified;
        case 1: return Operand.Original.Operands.front();
        default: return Operand.Original;
        }
    };
    auto const Zero = InputExpr { Kinds::Const, 0 };
    for (auto n = G.draw(1, 3); n > 0; --n)
    {
        switch (G.draw(0, 2))
        {
        case 0: Case.Facts.push_back(GeneratedFact { Zero, factOperand(Dividend), Comparisons::LessEqual }); break;
        case 1:
            Case.Facts.push_back(GeneratedFact { sum({ 1 }, { factOperand(Dividend) }, 1), factOperand(Divisor), Comparisons::LessEqual });
            break;
        default: Case.Facts.push_back(GeneratedFact { InputExpr { Kinds::Const, 1 }, factOperand(Divisor), Comparisons::LessEqual }); break;
        }
    }
    Case.Division = InputExpr { G.chance(50) ? Kinds::FloorDiv : Kinds::Mod, 0, {}, { Dividend.Original, Divisor.Original } };
    return Case;
}

}    // namespace

TEST_CASE("Simplify and canonical preserve division values when facts simplify the operands", "[core][reasoner][property]")
{
    // Construction can change the operands after simplification. Each division needs bounds on its own operands.
    Generator   G(11);
    std::size_t CheckedPoints    = 0;
    std::size_t WithoutInputKind = 0;    // simplify results with no node of the input division's kind
    for (int Index = 0; Index < 600; ++Index)
    {
        auto const Case  = divisionCase(G);
        auto const Input = tryBuild(Case.Division);
        if (!Input || !(*Input)->hasKindWithin(Case.Division.Kind))
            continue;
        auto        Facts = coordinateBounds();
        std::string Texts = "facts: coordinate bounds";
        bool        Built = true;
        for (auto const& F : Case.Facts)
        {
            auto const A = tryBuild(F.LHS);
            auto const B = tryBuild(F.RHS);
            Built        = Built && A && B;
            if (A && B)
                Facts.push_back(relation(F.Comparison, *A, *B));
            Texts += "; " + text(F.LHS) + " <= " + text(F.RHS);
        }
        if (!Built)
            continue;
        // Record the input value at each satisfying point where it is defined.
        std::vector<std::pair<Point, std::int64_t>> Expected;
        for (auto const& At : satisfyingPoints(Case.Facts))
            if (auto const V = evaluate(Case.Division, At); V.isDefined())
                Expected.emplace_back(At, static_cast<std::int64_t>(V.Number));
        CheckedPoints += Expected.size();
        Reasoner const R(ctx(), Facts);
        for (auto const E : { Efforts::Low, Efforts::Medium })
        {
            auto const Simplified = R.simplify(*Input, E);
            WithoutInputKind += Simplified->hasKindWithin(Case.Division.Kind) ? 0 : 1;
            for (auto const Answer : { Simplified, R.canonical(*Input, E) })
                for (auto const& [At, N] : Expected)
                {
                    auto const W = evaluate(Answer, At);
                    if (W.State != Value::States::OutOfRange && (!W.isDefined() || W.Number != N))
                        FAIL(
                            Texts << "; question " << text(Case.Division) << " at " << (E == Efforts::Low ? "Low" : "Medium") << "; at "
                                  << text(At) << ", value " << N << ": " << toString(Answer) << " evaluates to " << text(W)
                        );
                }
        }
    }
    // Leave room between the minimum counts and the counts reported for this seed so the generator can change.
    INFO("points checked: " << CheckedPoints << "; simplify results without the input division's kind: " << WithoutInputKind);
    CHECK(CheckedPoints >= 60000);
    CHECK(WithoutInputKind >= 70);
}
