// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "FuzzModel.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

#include <fmt/format.h>
#include <fmt/ranges.h>

namespace musym::test::fuzz
{

namespace
{

/// \brief 2^Exponent, for Exponent in [0, 62].
constexpr Value powerOfTwo(Value const Exponent)
{
    return static_cast<Value>(1ULL << static_cast<unsigned>(Exponent));
}

// Reject arithmetic results outside this magnitude to limit intermediate values in the int64 evaluator.
constexpr Value MaxIntermediateMagnitude = powerOfTwo(40);

std::optional<Value> checked(Value V)
{
    if (V > MaxIntermediateMagnitude || V < -MaxIntermediateMagnitude)
        return std::nullopt;
    return V;
}

template<typename IntT>
IntT floorDiv(IntT A, IntT B)
{
    IntT const Q = A / B;
    return (A % B != 0 && ((A < 0) != (B < 0))) ? Q - 1 : Q;
}

template<typename IntT>
IntT ceilDiv(IntT A, IntT B)
{
    IntT const Q = A / B;
    return (A % B != 0 && ((A < 0) == (B < 0))) ? Q + 1 : Q;
}

/// \brief Returns true if A * B overflows IntT. Otherwise, stores the product in Result and returns false.
template<typename IntT>
bool mulOverflow(IntT const A, IntT const B, IntT& Result)
{
    if constexpr (sizeof(IntT) <= sizeof(std::int64_t))
        return __builtin_mul_overflow(A, B, &Result);
    else
    {
        // Multiply unsigned magnitudes to avoid a link error on Linux AArch64. For signed 128-bit operands, Clang 19
        // compiles __builtin_mul_overflow to a call to __muloti4, which libgcc does not provide.
        __extension__ using UInt128 = unsigned __int128;
        auto const magnitude        = [](IntT const V) { return V < 0 ? -static_cast<UInt128>(V) : static_cast<UInt128>(V); };
        bool const Negative         = (A < 0) != (B < 0);
        // Signed 128-bit products range from -2^127 to 2^127 - 1, so the magnitude limit depends on the sign.
        UInt128 const Limit   = (UInt128 { 1 } << 127U) - (Negative ? 0U : 1U);
        UInt128       Product = 0;
        if (__builtin_mul_overflow(magnitude(A), magnitude(B), &Product) || Product > Limit)
            return true;
        Result = static_cast<IntT>(Negative ? -Product : Product);
        return false;
    }
}

/// \brief Evaluates \p T in \p IntT at \p At; returns nullopt for undefined values, overflow, or a failed \p Check.
///
/// This reference evaluator uses native integer arithmetic on the original generated tree. Expected values must
/// stay independent of SymInt construction, substitution and evaluateExact(), which the tests compare against it.
/// \p Check bounds every result that can grow past its operands. A symbol outside \p At has no value.
template<typename IntT, typename CheckT>
std::optional<IntT> evaluateAs(Term const& T, Point const& At, CheckT const& Check)
{
    switch (T.Op)
    {
    case Ops::Constant: return IntT { T.Constant };
    case Ops::Symbol: return T.Symbol < At.size() ? std::optional<IntT> { At[T.Symbol] } : std::nullopt;
    default: break;
    }

    std::vector<IntT> Args;
    for (auto const& Operand : T.Operands)
    {
        auto const V = evaluateAs<IntT>(Operand, At, Check);
        if (!V)
            return std::nullopt;
        Args.push_back(*V);
    }

    // Detect overflow before applying the magnitude check; a wrapped result could pass it.
    IntT Result = 0;
    switch (T.Op)
    {
    case Ops::Add: return __builtin_add_overflow(Args[0], Args[1], &Result) ? std::nullopt : Check(Result);
    case Ops::Sub: return __builtin_sub_overflow(Args[0], Args[1], &Result) ? std::nullopt : Check(Result);
    case Ops::Mul: return mulOverflow(Args[0], Args[1], Result) ? std::nullopt : Check(Result);
    case Ops::Neg: return -Args[0];
    case Ops::Abs: return Args[0] < 0 ? -Args[0] : Args[0];
    case Ops::Min: return std::min(Args[0], Args[1]);
    case Ops::Max: return std::max(Args[0], Args[1]);
    case Ops::MinList: return std::ranges::min(Args);
    case Ops::MaxList: return std::ranges::max(Args);
    case Ops::Square: return mulOverflow(Args[0], Args[0], Result) ? std::nullopt : Check(Result);
    default: break;
    }

    IntT const A = Args[0];
    IntT const B = Args[1];
    if (B == 0)
        return std::nullopt;
    switch (T.Op)
    {
    case Ops::DivFloor: return floorDiv(A, B);
    case Ops::DivCeil: return ceilDiv(A, B);
    case Ops::DivTruncate: return A / B;
    case Ops::Modulo: return A % B;
    case Ops::ModuloSize: return A - B * floorDiv(A, B);
    case Ops::RoundUp: return mulOverflow(B, ceilDiv(A, B), Result) ? std::nullopt : Check(Result);
    default: break;
    }
    return std::nullopt;
}

bool holds(Relations R, Value L, Value Rv)
{
    switch (R)
    {
    case Relations::Less: return L < Rv;
    case Relations::LessEqual: return L <= Rv;
    case Relations::Greater: return L > Rv;
    case Relations::GreaterEqual: return L >= Rv;
    case Relations::Equal: return L == Rv;
    case Relations::NotEqual: return L != Rv;
    }
    return false;
}

std::string_view relationText(Relations R)
{
    switch (R)
    {
    case Relations::Less: return "<";
    case Relations::LessEqual: return "<=";
    case Relations::Greater: return ">";
    case Relations::GreaterEqual: return ">=";
    case Relations::Equal: return "==";
    case Relations::NotEqual: return "!=";
    }
    return "?";
}

SymIntSubstitutionMap substitutionAt(Point const& At, SymbolNames const& Names)
{
    SymIntSubstitutionMap Mapping;
    for (std::size_t I = 0; I < Names.size(); ++I)
        Mapping.emplace(SymInt::symbol(Names[I]), SymInt { At[I] });
    return Mapping;
}

}    // namespace

Term constantTerm(Value V)
{
    return Term { .Op = Ops::Constant, .Constant = V };
}

Term symbolTerm(std::size_t Index)
{
    return Term { .Op = Ops::Symbol, .Symbol = Index };
}

Term node(Ops Op, std::vector<Term> Operands)
{
    return Term { .Op = Op, .Operands = std::move(Operands) };
}

std::optional<Value> evaluate(Term const& T, Point const& At)
{
    return evaluateAs<Value>(T, At, checked);
}

std::optional<bool> evaluate(Formula const& F, Point const& At)
{
    if (F.Connective == Connectives::Relation)
    {
        auto const L = evaluate(F.Lhs, At);
        auto const R = evaluate(F.Rhs, At);
        if (!L || !R)
            return std::nullopt;
        return holds(F.Relation, *L, *R);
    }

    auto const V = evaluate(F.Operands[0], At);
    if (!V)
        return std::nullopt;
    return !*V;
}

bool mentions(Term const& T, std::size_t Index)
{
    if (T.Op == Ops::Symbol)
        return T.Symbol == Index;
    return std::ranges::any_of(T.Operands, [&](Term const& Operand) { return mentions(Operand, Index); });
}

SymInt toSymInt(Term const& T, SymbolNames const& Names)
{
    switch (T.Op)
    {
    case Ops::Constant: return SymInt { T.Constant };
    case Ops::Symbol: return SymInt::symbol(Names[T.Symbol]);
    default: break;
    }

    std::vector<SymInt> Args;
    for (auto const& Operand : T.Operands)
        Args.push_back(toSymInt(Operand, Names));

    switch (T.Op)
    {
    case Ops::Add: return Args[0] + Args[1];
    case Ops::Sub: return Args[0] - Args[1];
    case Ops::Mul: return Args[0] * Args[1];
    case Ops::Neg: return -Args[0];
    case Ops::Abs: return abs(Args[0]);
    case Ops::DivFloor: return divFloor(Args[0], Args[1]);
    case Ops::DivCeil: return divCeil(Args[0], Args[1]);
    case Ops::DivTruncate: return divTruncate(Args[0], Args[1]);
    case Ops::Modulo: return modulo(Args[0], Args[1]);
    case Ops::ModuloSize: return moduloSize(Args[0], Args[1]);
    case Ops::RoundUp: return roundUp(Args[0], Args[1]);
    case Ops::Min: return min(Args[0], Args[1]);
    case Ops::Max: return max(Args[0], Args[1]);
    case Ops::MinList: return min(SymIntList { Args.begin(), Args.end() });
    case Ops::MaxList: return max(SymIntList { Args.begin(), Args.end() });
    case Ops::Square: return power(Args[0], 2);
    default: break;
    }
    // Not a Catch2 assertion: the concurrency test builds terms on worker threads.
    throw std::logic_error("unhandled term operation");
}

SymPredicate toSymPredicate(Formula const& F, SymbolNames const& Names)
{
    switch (F.Connective)
    {
    case Connectives::Relation:
    {
        auto const L = toSymInt(F.Lhs, Names);
        auto const R = toSymInt(F.Rhs, Names);
        switch (F.Relation)
        {
        case Relations::Less: return L < R;
        case Relations::LessEqual: return L <= R;
        case Relations::Greater: return L > R;
        case Relations::GreaterEqual: return L >= R;
        case Relations::Equal: return L == R;
        case Relations::NotEqual: return L != R;
        }
        break;
    }
    case Connectives::Not: return !toSymPredicate(F.Operands[0], Names);
    }
    throw std::logic_error("unhandled formula connective");
}

std::string termText(Term const& T, SymbolNames const& Names)
{
    auto const Arg  = [&](std::size_t I) { return termText(T.Operands[I], Names); };
    auto const List = [&]
    {
        std::vector<std::string> Parts;
        for (std::size_t I = 0; I < T.Operands.size(); ++I)
            Parts.push_back(Arg(I));
        return fmt::format("{}", fmt::join(Parts, ", "));
    };
    switch (T.Op)
    {
    case Ops::Constant: return std::to_string(T.Constant);
    case Ops::Symbol: return Names[T.Symbol];
    case Ops::Add: return fmt::format("({} + {})", Arg(0), Arg(1));
    case Ops::Sub: return fmt::format("({} - {})", Arg(0), Arg(1));
    case Ops::Mul: return fmt::format("({} * {})", Arg(0), Arg(1));
    case Ops::Neg: return fmt::format("-{}", Arg(0));
    case Ops::Abs: return fmt::format("abs({})", Arg(0));
    case Ops::DivFloor: return fmt::format("divFloor({}, {})", Arg(0), Arg(1));
    case Ops::DivCeil: return fmt::format("divCeil({}, {})", Arg(0), Arg(1));
    case Ops::DivTruncate: return fmt::format("divTruncate({}, {})", Arg(0), Arg(1));
    case Ops::Modulo: return fmt::format("modulo({}, {})", Arg(0), Arg(1));
    case Ops::ModuloSize: return fmt::format("moduloSize({}, {})", Arg(0), Arg(1));
    case Ops::RoundUp: return fmt::format("roundUp({}, {})", Arg(0), Arg(1));
    case Ops::Min: return fmt::format("min({}, {})", Arg(0), Arg(1));
    case Ops::Max: return fmt::format("max({}, {})", Arg(0), Arg(1));
    case Ops::MinList: return fmt::format("min({{{}}})", List());
    case Ops::MaxList: return fmt::format("max({{{}}})", List());
    case Ops::Square: return fmt::format("power({}, 2)", Arg(0));
    }
    return "?";
}

std::string formulaText(Formula const& F, SymbolNames const& Names)
{
    switch (F.Connective)
    {
    case Connectives::Relation: return fmt::format("{} {} {}", termText(F.Lhs, Names), relationText(F.Relation), termText(F.Rhs, Names));
    case Connectives::Not: return fmt::format("!({})", formulaText(F.Operands[0], Names));
    }
    return "?";
}

std::optional<Value> substitutedValue(SymInt const& Expr, Point const& At, SymbolNames const& Names)
try
{
    auto const Exact = substitute(Expr, substitutionAt(At, Names)).evaluateExact();
    return Exact ? std::optional<Value> { *Exact } : std::nullopt;
}
catch (std::domain_error const&)
{
    return std::nullopt;    // Undefined at this point, such as a zero divisor.
}
catch (std::overflow_error const&)
{
    return std::nullopt;    // An intermediate value beyond int64.
}

std::optional<bool> substitutedTruth(SymPredicate const& Predicate, Point const& At, SymbolNames const& Names)
try
{
    auto const Folded = substitute(Predicate, substitutionAt(At, Names));
    if (structurallyEqual(Folded, SymPredicate::alwaysTrue()))
        return true;
    if (structurallyEqual(Folded, SymPredicate::alwaysFalse()))
        return false;
    return std::nullopt;
}
catch (std::domain_error const&)
{
    return std::nullopt;
}
catch (std::overflow_error const&)
{
    return std::nullopt;
}

std::optional<Int128> evaluateWide(Term const& T)
{
    return evaluateAs<Int128>(T, {}, [](Int128 V) { return std::optional<Int128> { V }; });
}

WideHazards wideHazards(Term const& T)
{
    WideHazards Hazards;
    for (auto const& Operand : T.Operands)
    {
        auto const Inner = wideHazards(Operand);
        Hazards.ZeroDivisor |= Inner.ZeroDivisor;
        Hazards.BeyondLiteralRange |= Inner.BeyondLiteralRange;
    }
    if (T.Op == Ops::Symbol)
        return Hazards;

    switch (T.Op)
    {
    case Ops::DivFloor:
    case Ops::DivCeil:
    case Ops::DivTruncate:
    case Ops::Modulo:
    case Ops::ModuloSize:
    case Ops::RoundUp:
        if (evaluateWide(T.Operands[1]) == std::optional<Int128> { 0 })
            Hazards.ZeroDivisor = true;
        break;
    default: break;
    }

    constexpr Int128 Limit = std::numeric_limits<Value>::max();
    auto const       V     = evaluateWide(T);
    // An undefined value without a zero divisor overflowed 128 bits.
    if (V ? *V < -Limit || *V > Limit : !Hazards.ZeroDivisor)
        Hazards.BeyondLiteralRange = true;
    return Hazards;
}

// --- Generation -------------------------------------------------------------------------------------------------

Value Generator::between(Value Lo, Value Hi)
{
    return Lo + static_cast<Value>(mRng() % static_cast<std::uint64_t>(Hi - Lo + 1));
}

bool Generator::percent(Value Chance)
{
    return between(0, 99) < Chance;
}

Term Generator::wideTerm(int Depth)
{
    if (Depth == 0 || percent(20))
    {
        static constexpr Value Max = std::numeric_limits<Value>::max();
        static constexpr Value Min = std::numeric_limits<Value>::min();
        switch (between(0, 4))
        {
        case 0: return constantTerm(percent(50) ? Max - between(0, 3) : Min + between(0, 3));
        case 1:
        {
            Value const Sign  = percent(50) ? 1 : -1;
            Value const Power = powerOfTwo(between(31, 62));
            return constantTerm(Sign * (Power + between(-2, 2)));
        }
        case 2: return constantTerm(between(-3, 3));
        default:
        {
            Value const Sign = percent(50) ? 1 : -1;
            return constantTerm(Sign * static_cast<Value>(mRng() >> static_cast<unsigned>(between(1, 40))));
        }
        }
    }

    static constexpr Ops Binary[] = { Ops::Add,    Ops::Sub,        Ops::Mul,     Ops::DivFloor, Ops::DivCeil, Ops::DivTruncate,
                                      Ops::Modulo, Ops::ModuloSize, Ops::RoundUp, Ops::Min,      Ops::Max };
    if (percent(15))
    {
        Ops const Op = percent(50) ? Ops::Neg : Ops::Abs;
        return node(Op, { wideTerm(Depth - 1) });
    }
    auto const Op = Binary[between(0, static_cast<Value>(std::size(Binary)) - 1)];
    // One level of products already reaches 126 bits.
    int const Next = Op == Ops::Mul ? 0 : Depth - 1;
    return node(Op, { wideTerm(Next), wideTerm(Next) });
}

Term Generator::symbol(std::size_t Symbols)
{
    return symbolTerm(static_cast<std::size_t>(between(0, static_cast<Value>(Symbols) - 1)));
}

Term Generator::leaf(std::size_t Symbols)
{
    // Favor symbols to exercise symbolic reasoning while retaining constant cases; 65% is a heuristic weight.
    if (percent(65))
        return symbol(Symbols);
    return constant(false);
}

Term Generator::constant(bool AsDivisor)
{
    // Include powers of two for tile and buffer sizes larger than the sampled symbol ranges.
    bool const Large = percent(10);
    if (!AsDivisor)
    {
        if (Large)
        {
            Value const Sign = percent(80) ? 1 : -1;
            return constantTerm(Sign * powerOfTwo(between(4, 16)));
        }
        return constantTerm(between(-9, 9));
    }
    Value const Magnitude = Large ? powerOfTwo(between(4, 12)) : between(1, 8);
    return constantTerm(percent(80) ? Magnitude : -Magnitude);
}

Term Generator::size()
{
    return symbolTerm(static_cast<std::size_t>(between(0, static_cast<Value>(mSizes) - 1)));
}

Term Generator::positiveConstant()
{
    return constantTerm(percent(70) ? between(1, 8) : powerOfTwo(between(4, 10)));
}

Term Generator::indexArithmeticTerm(std::size_t Symbols, int Depth)
{
    if (Depth == 0 || percent(25))
        return percent(70) ? symbol(Symbols) : (percent(50) ? constantTerm(between(0, 8)) : positiveConstant());
    if (percent(30))
        return indexPattern(Symbols, true);

    static constexpr Ops Binary[] = { Ops::Add,     Ops::Add,        Ops::Sub,     Ops::Mul, Ops::DivFloor,
                                      Ops::DivCeil, Ops::ModuloSize, Ops::RoundUp, Ops::Min, Ops::Max };
    auto const           Op       = Binary[between(0, static_cast<Value>(std::size(Binary)) - 1)];
    switch (Op)
    {
    case Ops::Mul: return node(Op, { positiveConstant(), indexArithmeticTerm(Symbols, Depth - 1) });
    case Ops::DivFloor:
    case Ops::DivCeil:
    case Ops::ModuloSize:
    case Ops::RoundUp:
        return node(Op, { indexArithmeticTerm(Symbols, Depth - 1), !mConstantTiles && percent(40) ? size() : positiveConstant() });
    default: return node(Op, { indexArithmeticTerm(Symbols, Depth - 1), indexArithmeticTerm(Symbols, Depth - 1) });
    }
}

Term Generator::term(std::size_t Symbols, int Depth, bool SymbolicDivisors)
{
    if (mSizes != 0)
        return indexArithmeticTerm(Symbols, Depth);
    if (Depth == 0 || percent(25))
        return leaf(Symbols);
    if (Symbols >= 2 && percent(12))
        return indexPattern(Symbols, SymbolicDivisors);

    static constexpr Ops Binary[] = { Ops::Add,         Ops::Add,    Ops::Sub,        Ops::Mul,     Ops::DivFloor, Ops::DivCeil,
                                      Ops::DivTruncate, Ops::Modulo, Ops::ModuloSize, Ops::RoundUp, Ops::Min,      Ops::Max };
    static constexpr Ops Unary[]  = { Ops::Neg, Ops::Abs, Ops::Square };

    if (percent(6))
    {
        Ops const         Op = percent(50) ? Ops::MinList : Ops::MaxList;
        std::vector<Term> Operands;
        for (Value I = between(3, 4); I > 0; --I)
            Operands.push_back(term(Symbols, Depth - 1, SymbolicDivisors));
        return node(Op, std::move(Operands));
    }

    if (percent(15))
    {
        auto const Op = Unary[between(0, static_cast<Value>(std::size(Unary)) - 1)];
        return node(Op, { term(Symbols, Op == Ops::Square ? 0 : Depth - 1, SymbolicDivisors) });
    }

    auto const Op = Binary[between(0, static_cast<Value>(std::size(Binary)) - 1)];
    switch (Op)
    {
    case Ops::Mul:
        // Prefer constant scaling, as in compiler-generated expressions.
        if (percent(70))
            return node(Op, { constant(true), term(Symbols, Depth - 1, SymbolicDivisors) });
        return node(Op, { term(Symbols, Depth - 1, SymbolicDivisors), leaf(Symbols) });
    case Ops::DivFloor:
    case Ops::DivCeil:
    case Ops::DivTruncate:
    case Ops::Modulo:
    case Ops::ModuloSize:
    case Ops::RoundUp:
    {
        Term Divisor = SymbolicDivisors && percent(20) ? term(Symbols, 1, false) : constant(true);
        return node(Op, { term(Symbols, Depth - 1, SymbolicDivisors), std::move(Divisor) });
    }
    default: return node(Op, { term(Symbols, Depth - 1, SymbolicDivisors), term(Symbols, Depth - 1, SymbolicDivisors) });
    }
}

Term Generator::indexPattern(std::size_t Symbols, bool SymbolicDivisors)
{
    // Reuse symbols across size, tile and index positions, as compiler expressions can.
    Term const N = mSizes != 0 ? size() : symbol(Symbols);
    Term const T = mSizes != 0 ? (!mConstantTiles && percent(60) ? size() : positiveConstant())
                               : (SymbolicDivisors && percent(60) ? symbol(Symbols) : constant(true));
    Term const I = symbol(Symbols);
    Term const J = symbol(Symbols);

    Term const Tiled = node(Ops::Add, { node(Ops::Mul, { I, T }), J });
    switch (between(0, 6))
    {
    case 0: return Tiled;
    case 1: return node(Ops::Min, { T, node(Ops::Sub, { N, node(Ops::Mul, { I, T }) }) });
    case 2: return node(percent(50) ? Ops::DivCeil : Ops::DivFloor, { N, T });
    case 3: return node(Ops::ModuloSize, { Tiled, T });
    case 4: return node(Ops::DivFloor, { Tiled, T });
    case 5: return node(Ops::Sub, { node(Ops::RoundUp, { N, T }), N });
    default:
        return node(
            Ops::Sub, { node(Ops::Min, { N, node(Ops::Mul, { node(Ops::Add, { I, constantTerm(1) }), T }) }), node(Ops::Mul, { I, T }) }
        );
    }
}

Formula Generator::relation(std::size_t Symbols, int Depth, bool SymbolicDivisors)
{
    Formula F;
    if (mSizes != 0)
    {
        // Bounds checks, emptiness checks and equalities of extents.
        static constexpr Relations CompilerRelations[] = {
            Relations::Less, Relations::LessEqual, Relations::Equal, Relations::GreaterEqual
        };
        F.Relation = CompilerRelations[between(0, 3)];
        F.Lhs      = term(Symbols, Depth, SymbolicDivisors);
        F.Rhs      = percent(30) ? constantTerm(between(0, 8)) : term(Symbols, Depth, SymbolicDivisors);
        return F;
    }
    F.Relation = static_cast<Relations>(between(0, 5));
    F.Lhs      = term(Symbols, Depth, SymbolicDivisors);
    F.Rhs      = percent(40) ? constant(false) : term(Symbols, Depth, SymbolicDivisors);
    return F;
}

Formula Generator::formula(std::size_t Symbols, int Depth, bool SymbolicDivisors)
{
    if (percent(80))
        return relation(Symbols, Depth, SymbolicDivisors);
    Formula F;
    F.Connective = Connectives::Not;
    F.Operands.push_back(relation(Symbols, Depth - 1, SymbolicDivisors));
    return F;
}

Term Generator::variant(Term const& T, std::size_t Symbols)
{
    if (percent(15))
        return term(Symbols, 3, true);

    switch (between(0, 4))
    {
    case 0:    // Swap operands of a commutative operation.
        if ((T.Op == Ops::Add || T.Op == Ops::Mul || T.Op == Ops::Min || T.Op == Ops::Max) && T.Operands.size() == 2)
            return node(T.Op, { T.Operands[1], T.Operands[0] });
        return node(Ops::Add, { constantTerm(0), T });
    case 1:    // a - b  ->  a + (-1)*b
        if (T.Op == Ops::Sub)
            return node(Ops::Add, { T.Operands[0], node(Ops::Mul, { constantTerm(-1), T.Operands[1] }) });
        return node(Ops::Mul, { constantTerm(1), T });
    case 2:    // add and remove the same term
    {
        Term const Shift = leaf(Symbols);
        return node(Ops::Sub, { node(Ops::Add, { T, Shift }), Shift });
    }
    case 3: return node(Ops::Neg, { node(Ops::Neg, { T }) });
    default:    // regroup a sum
        if (T.Op == Ops::Add && T.Operands[0].Op == Ops::Add)
            return node(Ops::Add, { T.Operands[0].Operands[0], node(Ops::Add, { T.Operands[0].Operands[1], T.Operands[1] }) });
        return node(Ops::Add, { T, constantTerm(0) });
    }
}

}    // namespace musym::test::fuzz
