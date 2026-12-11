// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <algorithm>
#include <concepts>
#include <limits>
#include <numeric>
#include <span>
#include <utility>
#include <variant>

#include "musym/core/CheckedInt.hpp"
#include "musym/core/Fold.hpp"

#include "CoreAccess.hpp"
#include "FactPointsInternal.hpp"

namespace musym::detail
{

/// \brief A sum constrained to equal 0, with the symbols and coefficients (1 or -1) it can be solved for.
struct FactPoints::Equality
{
    core::Expr                 Value;
    std::vector<SymbolInteger> SolvableSymbols;
};

namespace
{

using SymbolInteger      = FactPoints::SymbolInteger;
using SymbolList         = std::vector<core::Node const*>;
using RelationResultSpan = std::span<core::RelationResult const>;
using Point              = FactPoints::Point;
using Steps              = FactPoints::Steps;
using Line               = FactPoints::Line;
using Equality           = FactPoints::Equality;

using core::detail::CheckedInt;

/// \brief The line `Start + k·Slope`, or \c nullopt when \p Start or \p Slope has no value.
std::optional<Line> lineOf(CheckedInt const Start, CheckedInt const Slope)
{
    auto const S = Start.value();
    auto const T = Slope.value();
    return S && T ? std::optional<Line> { Line { *S, *T } } : std::nullopt;
}

/// \brief Evaluate \p Value at \p At using \c core::evaluate, which returns \c nullopt for undefined or out-of-range arithmetic.
core::OptInt valueAt(core::Expr const Value, Point const& At)
{
    return core::evaluate(Value, [&](core::Expr const Symbol) -> core::OptInt { return At.valueOf(Symbol.get()); });
}

/// \brief Whether every fact in \p Facts is true, with \p IsTrue deciding each relation that has a value.
/// \details A relation without a value constrains nothing: the reasoner and ISL both drop it.
template<typename IsTrueT>
    requires std::predicate<IsTrueT const&, core::Relations, core::Expr>
bool isEveryFactTrue(RelationResultSpan const Facts, IsTrueT const& IsTrue)
{
    return std::ranges::all_of(
        Facts,
        [&](core::RelationResult const& Fact)
        {
            if (auto const* Truth = std::get_if<bool>(&Fact))
                return *Truth;
            auto const& [Kind, Value] = std::get<core::Relation>(Fact);
            return !Value || IsTrue(Kind, Value);
        }
    );
}

/// \brief Whether every fact in \p Facts is defined and true at \p At.
bool isEveryFactTrueAt(RelationResultSpan const Facts, Point const& At)
{
    return isEveryFactTrue(
        Facts,
        [&](core::Relations const Kind, core::Expr const Value)
        {
            auto const Literal = valueAt(Value, At);
            return Literal && core::isRelationTrue(Kind, *Literal);
        }
    );
}

/// \brief Whether \p T is a symbol term with coefficient 1 or -1, allowing a sum to be solved for that symbol.
bool isUnitSymbolTerm(core::Term const& T)
{
    return (T.Coefficient == 1 || T.Coefficient == -1) && T.Operand->kind() == core::Kinds::Sym;
}

std::vector<Equality> equalitiesOf(RelationResultSpan const Facts)
{
    std::vector<Equality> Equalities;
    for (auto const& Fact : Facts)
        if (auto const* R = std::get_if<core::Relation>(&Fact);
            R && R->Kind == core::Relations::Equal && R->Value && R->Value->kind() == core::Kinds::Add)
        {
            Equality E { R->Value, {} };
            for (auto const& T : R->Value->terms())
                if (isUnitSymbolTerm(T))
                    E.SolvableSymbols.emplace_back(T.Operand.get(), T.Coefficient);
            if (!E.SolvableSymbols.empty())
                Equalities.push_back(std::move(E));
        }
    return Equalities;
}

/// \brief Solve each violated equality at \p At for the first eligible symbol whose solution is within its range.
/// \details Skip equalities that cannot be evaluated. Keep \p FixedSymbol unchanged; null allows any symbol to change.
void solveEqualities(
    Point& At, std::span<Equality const> const Equalities, std::span<SymbolRange const> const Symbols, core::Node const* const FixedSymbol
)
{
    for (auto const& E : Equalities)
    {
        auto const Value = valueAt(E.Value, At);
        if (!Value || *Value == 0)
            continue;
        for (auto const& [Symbol, Coefficient] : E.SolvableSymbols)
        {
            auto const S = std::ranges::find(Symbols, Symbol, &SymbolRange::Symbol);
            if (Symbol == FixedSymbol || S == Symbols.end())
                continue;
            auto& Current = At.at(Symbol);
            // Coefficient·Solved + (*Value - Coefficient·Current) = 0, as Coefficient is ±1
            auto const Solved = (CheckedInt { Current } - *Value * Coefficient).value();
            if (Solved && S->Range.Lower.value_or(*Solved) <= *Solved && *Solved <= S->Range.Upper.value_or(*Solved))
            {
                Current = *Solved;
                break;
            }
        }
    }
}

/// \brief The points of the \c FactPoints constructor.
std::vector<Point>
samplePoints(RelationResultSpan const Facts, std::span<SymbolRange const> const Symbols, std::span<Equality const> const Equalities)
{
    using Integer                     = std::int64_t;
    constexpr Integer UnboundedOffset = static_cast<Integer>(1ULL << 30U);
    auto const        shifted = [](Integer const From, Integer const By) { return (CheckedInt { From } + By).value().value_or(From); };
    std::vector<std::pair<Integer, Integer>> Bounds;    // each symbol's [l, u]
    for (auto const& S : Symbols)
        Bounds.emplace_back(
            S.Range.Lower ? *S.Range.Lower : shifted(S.Range.Upper.value_or(0), -UnboundedOffset),
            S.Range.Upper ? *S.Range.Upper : shifted(S.Range.Lower.value_or(0), UnboundedOffset)
        );
    std::vector<Point> Points;
    auto const         keep = [&](Point&& Candidate)
    {
        if (std::ranges::none_of(Points, [&](Point const& P) { return P.Values == Candidate.Values; })
            && isEveryFactTrueAt(Facts, Candidate))
            Points.push_back(std::move(Candidate));
    };
    auto const tryPoint = [&](std::invocable<std::size_t, Integer, Integer> auto const& ValueOf)
    {
        Point Candidate { {}, ValueOf(0, -UnboundedOffset, UnboundedOffset) };
        for (std::size_t k = 0; k < Symbols.size(); ++k)
            Candidate.Values.emplace_back(Symbols[k].Symbol, ValueOf(k, Bounds[k].first, Bounds[k].second));
        std::ranges::sort(Candidate.Values, {}, &SymbolInteger::first);
        solveEqualities(Candidate, Equalities, Symbols, nullptr);
        keep(std::move(Candidate));
    };
    tryPoint([](std::size_t, Integer const L, Integer) { return L; });
    tryPoint([](std::size_t, Integer, Integer const U) { return U; });
    tryPoint([](std::size_t, Integer const L, Integer const U) { return L < U ? L + 1 : L; });
    tryPoint([](std::size_t, Integer const L, Integer const U) { return L < U ? U - 1 : U; });
    tryPoint([](std::size_t const k, Integer const L, Integer const U) { return k % 2 == 0 ? L : U; });
    tryPoint([](std::size_t const k, Integer const L, Integer const U) { return k % 2 == 0 ? U : L; });
    tryPoint([](std::size_t, Integer const L, Integer const U) { return std::clamp(Integer { 0 }, L, U); });
    if (Points.empty())
        return Points;
    Point Stepped = Points.front();
    for (int Pass = 0; Pass < 2; ++Pass)
        for (std::size_t k = 0; k < Symbols.size(); ++k)
        {
            if (Stepped.valueOf(Symbols[k].Symbol) >= Bounds[k].second)
                continue;
            Point Next = Stepped;
            ++Next.at(Symbols[k].Symbol);
            solveEqualities(Next, Equalities, Symbols, Symbols[k].Symbol);
            if (isEveryFactTrueAt(Facts, Next))
                Stepped = std::move(Next);
        }
    keep(std::move(Stepped));
    return Points;
}

/// \brief Calls \p Visit on the nodes of \p Value, operands first, and on each operation once.
template<typename VisitT>
    requires std::invocable<VisitT const&, core::Expr>
void forEachNode(core::Expr const Value, VisitT const& Visit)
{
    core::foldPostOrder<std::monostate>(
        Value,
        [&](core::Expr const E, std::span<std::monostate const>) -> std::optional<std::monostate>
        {
            Visit(E);
            return std::monostate {};
        }
    );
}

/// \brief The symbols of \p Value, each once.
SymbolList symbolNodesOf(core::Expr const Value)
{
    SymbolList Symbols;
    forEachNode(
        Value,
        [&](core::Expr const E)
        {
            if (E->kind() == core::Kinds::Sym && std::ranges::find(Symbols, E.get()) == Symbols.end())
                Symbols.push_back(E.get());
        }
    );
    return Symbols;
}

/// \brief Update \p Multiple with the least common multiple of selected literal divisors in \p Value.
/// \details Include a divisor only if it is greater than 1 and both it and the resulting multiple are below
/// \c FactPoints::StepSizeLimit.
void foldDivisorsOf(core::Expr const Value, std::int64_t& Multiple)
{
    constexpr auto Limit = FactPoints::StepSizeLimit;
    static_assert(Limit <= std::numeric_limits<std::int32_t>::max(), "the least common multiple of two values below Limit fits in int64");
    forEachNode(
        Value,
        [&](core::Expr const E)
        {
            if (auto const Divisor = isDivision(E->kind()) ? core::literal(E->args()[1]) : std::nullopt;
                Divisor && *Divisor > 1 && *Divisor < Limit)
                if (auto const Folded = std::lcm(Multiple, *Divisor); Folded < Limit)
                    Multiple = Folded;
        }
    );
}

/// \brief Whether `Value Kind 0` stays true along \p Along, assuming it is true at the start.
bool isRelationKeptAlong(core::Relations const Kind, Line const& Along)
{
    switch (Kind)
    {
    case core::Relations::Equal: return Along.Slope == 0;
    case core::Relations::NotEqual: return Along.Slope == 0 || (Along.Slope > 0) == (Along.Start > 0);
    case core::Relations::LessEqual: return Along.Slope <= 0;
    }
    return false;
}

/// \brief Whether every fact in \p Facts is defined and true at each point `At + k·Step`, k >= 0.
bool isEveryFactTrueAlong(RelationResultSpan const Facts, Point const& At, Steps const& Step)
{
    return isEveryFactTrue(
        Facts,
        [&](core::Relations const Kind, core::Expr const Value)
        {
            auto const Along = lineAlong(Value, At, Step);
            return Along && core::isRelationTrue(Kind, Along->Start) && isRelationKeptAlong(Kind, *Along);
        }
    );
}

/// \brief Try adjusting \p Step to preserve sum relations in \p Facts along the ray from \p At.
/// \details For each violated sum relation, adjust the first stationary symbol with coefficient 1 or -1 to make the
/// sum's slope 0. The caller must check all facts afterward; an adjustment can invalidate an earlier fact.
void keepFactsAlong(RelationResultSpan const Facts, Point const& At, Steps& Step)
{
    for (auto const& Fact : Facts)
    {
        auto const* R = std::get_if<core::Relation>(&Fact);
        if (!R || !R->Value || R->Value->kind() != core::Kinds::Add)
            continue;
        auto const Along = lineAlong(R->Value, At, Step);
        if (!Along || isRelationKeptAlong(R->Kind, *Along))
            continue;
        // c·Δ = -Slope for c = ±1 brings the fact's slope to 0
        auto const canMove = [&](core::Term const& T) { return isUnitSymbolTerm(T) && Step.valueOf(T.Operand.get()) == 0; };
        if (auto const T = std::ranges::find_if(R->Value->terms(), canMove); T != R->Value->terms().end())
            Step.at(T->Operand.get()) = -Along->Slope * T->Coefficient;
    }
}

/// \brief The line of operation \p E from the lines of its operands, terms before arguments, or \c nullopt as for
/// \c lineAlong.
std::optional<Line> lineOfOperation(core::Expr const E, std::span<Line const> const Operands)
{
    switch (E->kind())
    {
    case core::Kinds::Const:
    case core::Kinds::Sym: std::unreachable();    // lineAlong computes the line of a leaf
    case core::Kinds::Add:
    {
        CheckedInt Start = E->value();
        CheckedInt Slope = 0;
        for (std::size_t i = 0; i < Operands.size(); ++i)
        {
            auto const Coefficient = E->terms()[i].Coefficient;
            Start                  = Start + Coefficient * CheckedInt { Operands[i].Start };
            Slope                  = Slope + Coefficient * CheckedInt { Operands[i].Slope };
        }
        return lineOf(Start, Slope);
    }
    case core::Kinds::Mul:
    {
        // (a + k·s)·(b + k·t) is affine in k when s or t is 0
        Line Product { 1, 0 };
        for (std::size_t i = 0; i < Operands.size(); ++i)
        {
            auto const  Exponent = E->terms()[i].Coefficient;
            auto const& Factor   = Operands[i];
            if (Factor.Slope != 0 && (Exponent != 1 || Product.Slope != 0))
                return std::nullopt;
            auto const Start = core::detail::power(Factor.Start, static_cast<std::uint64_t>(Exponent));    // a moving factor has exponent 1
            auto const Next  = lineOf(Start * Product.Start, Start * Product.Slope + CheckedInt { Product.Start } * Factor.Slope);
            if (!Next)
                return std::nullopt;
            Product = *Next;
        }
        return Product;
    }
    case core::Kinds::FloorDiv:
    case core::Kinds::CeilDiv:
    case core::Kinds::Mod:
    case core::Kinds::TruncDiv:
    case core::Kinds::ExactDiv:
    {
        auto const [N, S]  = Operands[0];
        auto const Divisor = Operands[1];
        if (Divisor.Slope != 0 || Divisor.Start < 1 || S % Divisor.Start != 0)
            return std::nullopt;
        auto const D         = Divisor.Start;
        auto const Remainder = N % D;
        switch (E->kind())
        {
        case core::Kinds::FloorDiv: return Line { N / D - (Remainder < 0 ? 1 : 0), S / D };
        case core::Kinds::CeilDiv: return Line { N / D + (Remainder > 0 ? 1 : 0), S / D };
        // Use the remainder directly: D·floordiv(N, D) can overflow int64 when D > INT64_MAX / 2.
        case core::Kinds::Mod: return Line { Remainder < 0 ? Remainder + D : Remainder, 0 };
        case core::Kinds::TruncDiv:
            // Truncation matches floor division for nonnegative dividends and ceiling division for nonpositive
            // dividends, so require a constant sign along the ray.
            if ((N < 0 || S < 0) && (N > 0 || S > 0))
                return std::nullopt;
            return Line { N / D, S / D };
        default:    // ExactDiv
            if (Remainder != 0)
                return std::nullopt;
            return Line { N / D, S / D };
        }
    }
    case core::Kinds::Min:
    case core::Kinds::Max:
    {
        // Select an argument whose start and slope are both least for min, greatest for max.
        auto const Sign       = E->kind() == core::Kinds::Min ? 1 : -1;
        auto const isSelected = [&](Line const& L)
        {
            return std::ranges::all_of(
                Operands, [&](Line const& Other) { return Sign * L.Start <= Sign * Other.Start && Sign * L.Slope <= Sign * Other.Slope; }
            );
        };
        if (auto const It = std::ranges::find_if(Operands, isSelected); It != Operands.end())
            return *It;
        return std::nullopt;
    }
    case core::Kinds::Abs:
    {
        auto const Arg = Operands[0];
        if (Arg.Start >= 0 && Arg.Slope >= 0)
            return Arg;
        if (Arg.Start <= 0 && Arg.Slope <= 0)
            return Line { -Arg.Start, -Arg.Slope };
        return std::nullopt;
    }
    }
    return std::nullopt;
}

}    // namespace

std::optional<FactPoints::Line> lineAlong(core::Expr const Value, FactPoints::Point const& At, FactPoints::Steps const& Step)
{
    // An operation has no line when one of its operands has none, so the first missing line ends the fold.
    return core::foldPostOrder<Line>(
        Value,
        [&](core::Expr const E, std::span<Line const> const Operands) -> std::optional<Line>
        {
            switch (E->kind())
            {
            case core::Kinds::Const: return Line { E->value(), 0 };
            case core::Kinds::Sym: return lineOf(At.valueOf(E.get()), Step.valueOf(E.get()));
            default: return lineOfOperation(E, Operands);
            }
        }
    );
}

FactPoints::FactPoints(std::vector<core::RelationResult> Facts, std::vector<SymbolRange> Symbols) :
    mFacts(std::move(Facts)),
    mSymbols(std::move(Symbols)),
    mEqualities(equalitiesOf(mFacts)),
    mPoints(samplePoints(mFacts, mSymbols, mEqualities))
{
    for (auto const& Fact : mFacts)
        if (auto const* R = std::get_if<core::Relation>(&Fact); R && R->Value)
            foldDivisorsOf(R->Value, mStepSize);
}

FactPoints::~FactPoints() = default;

std::optional<SampledValues> FactPoints::sampledValues(core::Expr const Value) const
{
    std::optional<SampledValues> Result;
    for (auto const& At : mPoints)
        if (auto const V = valueAt(Value, At))
            Result = Result ? SampledValues { std::min(Result->Least, *V), std::max(Result->Greatest, *V), Result->TakesZero || *V == 0 }
                            : SampledValues { *V, *V, *V == 0 };
    return Result;
}

bool FactPoints::hasSatisfyingPoint() const noexcept
{
    return !mPoints.empty();
}

bool FactPoints::isUnboundedAlongARay(core::Expr const Value, Directions const Direction) const
{
    bool const   Upward  = Direction == Directions::Upward;
    Point const* Start   = nullptr;
    std::int64_t Extreme = 0;
    for (auto const& At : mPoints)
        if (auto const V = valueAt(Value, At); V && (!Start || (Upward ? *V > Extreme : *V < Extreme)))
        {
            Start   = &At;
            Extreme = *V;
        }
    if (!Start)
        return false;
    auto const& At       = *Start;
    auto        StepSize = mStepSize;
    foldDivisorsOf(Value, StepSize);
    auto const isGrowing = [&](Steps const& Step)
    {
        auto const Along = lineAlong(Value, At, Step);
        return Along && (Upward ? Along->Slope > 0 : Along->Slope < 0);
    };
    for (auto const Symbol : symbolNodesOf(Value))
        for (auto const Direction : { StepSize, -StepSize })
        {
            Steps Step { { { Symbol, Direction } }, 0 };
            if (!isGrowing(Step))
                continue;
            keepFactsAlong(mFacts, At, Step);
            if (isGrowing(Step) && isEveryFactTrueAlong(mFacts, At, Step))
                return true;
        }
    return false;
}

bool FactPoints::isTakenNearAPoint(core::Expr const Value, std::function<bool(std::int64_t)> const& Wanted) const
{
    std::vector<SymbolRange> Symbols;
    for (auto const Symbol : symbolNodesOf(Value))
    {
        auto const S = std::ranges::find(mSymbols, Symbol, &SymbolRange::Symbol);
        Symbols.push_back({ Symbol, S != mSymbols.end() ? S->Range : core::Interval {} });
    }
    Point Solved { {}, 0 };    // reused, so a copy of a point keeps its capacity
    for (auto const& At : mPoints)
    {
        auto const Current = valueAt(Value, At);
        if (!Current)
            continue;
        for (auto const& [Symbol, Range] : Symbols)
        {
            auto const From = At.valueOf(Symbol);
            for (auto const To : { (CheckedInt { From } - *Current).value(),
                                   (CheckedInt { From } + *Current).value(),
                                   (CheckedInt { From } - 1).value(),
                                   (CheckedInt { From } + 1).value(),
                                   Range.Lower,
                                   Range.Upper })
            {
                // A point satisfying the facts keeps each symbol within its range.
                if (!To || *To == From || *To < Range.Lower.value_or(*To) || *To > Range.Upper.value_or(*To))
                    continue;
                Solved            = At;
                Solved.at(Symbol) = *To;
                solveEqualities(Solved, mEqualities, mSymbols, Symbol);
                if (auto const Taken = valueAt(Value, Solved); Taken && Wanted(*Taken) && isEveryFactTrueAt(mFacts, Solved))
                    return true;
            }
        }
    }
    return false;
}

}    // namespace musym::detail
