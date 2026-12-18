// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/core/Reasoner.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "musym/core/Fold.hpp"

#include "Internal.hpp"

namespace musym::core
{
using namespace detail;

namespace
{

/// Propagation rounds over the linear facts. Each round only narrows intervals, so the limit trades strength for time.
constexpr int MaxPropagationRounds = 8;
/// Maximum linear facts derived from one fact by rewriting rounding, min and max atoms.
constexpr std::size_t MaxDerivedPerFact = 16;
/// Linear facts propagation derives from bounded min and max atoms.
constexpr std::size_t MaxDerivedByPropagation = 64;
/// Linear facts a question combines with its expression; the definitions of its atoms are added without a limit.
constexpr std::size_t MaxCombinedFacts = 64;
/// Nested min/max splits of one relation.
constexpr int MaxProofSplits = 3;
/// Re-simplifications of a rewritten result along one chain of simplify calls; the limit only guarantees termination.
constexpr int MaxResimplifications = 3;
/// Nested min/max splits of one range question.
constexpr int MaxRangeSplits = 2;
/// Maximum Low interval width for canonical to query range at its own effort and check for a single value.
constexpr std::int64_t MaxCanonicalLowBoundsWidth = 256;
/// Maximum atoms and constraints in a Fourier–Motzkin projection; exceeding either limit produces no bound.
constexpr std::size_t MaxProjectedAtoms       = 48;
constexpr std::size_t MaxProjectedConstraints = 512;
/// Atoms a search for a split or enumeration candidate visits.
constexpr std::size_t MaxConnectedAtoms = 48;
/// Maximum atoms visited inside one fact term when indexing facts by contained atoms.
constexpr std::size_t MaxNestedAtomsPerTerm = 64;
/// Atoms scanned for min, max and floor atoms in one indexing pass.
constexpr std::size_t MaxScannedAtoms = 4096;
/// Arguments of a min or max that a case split takes, one case each.
constexpr std::size_t MaxSplitArguments = 4;
/// Maximum distinct values of a floor quotient by a literal that a case split enumerates.
constexpr std::int64_t MaxEnumeratedValues = 8;
/// Nested min/max levels that min/max pruning compares through.
constexpr int MaxPruningDepth = 2;
/// Nested rounding, min, and max operations that propagate congruences.
constexpr int MaxCongruenceDepth = 4;
/// Maximum number of symbols defined by equalities. Substituting each new definition into all earlier ones
/// takes a quadratic number of substitutions.
constexpr std::size_t MaxDefinitions = 16;
/// Maximum nodes checked for duplicates by a linear scan before constructing a hash-set membership index.
/// Measurements show the scan is as fast as the set or faster up to about 256 entries; beyond that, the set is faster.
constexpr std::size_t MaxLinearDuplicateScan = 256;

/// Empty bounds used internally when reasoning finds no satisfying assignment.
constexpr Interval EmptyInterval { 1, 0 };

/// \brief Rounds each finite endpoint of \p Value inward to the nearest value congruent to \p Residue modulo \p Modulus.
/// \details Keeps an endpoint unchanged if rounding overflows.
Interval roundedToResidue(Interval Value, std::int64_t const Modulus, std::int64_t const Residue)
{
    if (Value.Lower)
        Value.Lower = plusOpt(Value.Lower, floorRemainder(Residue - floorRemainder(*Value.Lower, Modulus), Modulus)).value_or(*Value.Lower);
    if (Value.Upper)
        Value.Upper =
            minusOpt(Value.Upper, floorRemainder(floorRemainder(*Value.Upper, Modulus) - Residue, Modulus)).value_or(*Value.Upper);
    return Value;
}

/// \brief Appends \p E to \p Items unless already present; returns whether it was inserted.
/// \details At \c MaxLinearDuplicateScan existing items, initializes \p Index and uses it for membership checks.
/// Reordering \p Items keeps \p Index valid.
bool insertDistinct(std::vector<Expr>& Items, std::unordered_set<Node const*>& Index, Expr const E)
{
    if (Items.size() < MaxLinearDuplicateScan)
    {
        if (std::ranges::find(Items, E) != Items.end())
            return false;
    }
    else
    {
        if (Index.empty())
            for (auto const I : Items)
                Index.insert(I.get());
        if (!Index.insert(E.get()).second)
            return false;
    }
    Items.push_back(E);
    return true;
}

/// The sum of \p L without its term \p Skip.
Expr restOf(Linear const& L, std::size_t const Skip)
{
    auto&             Ctx = L.Terms[Skip].Operand->context();
    std::vector<Term> Terms;
    for (std::size_t i = 0; i < L.Terms.size(); ++i)
        if (i != Skip)
            Terms.push_back(L.Terms[i]);
    return add(Ctx, Terms, L.Constant);
}

/// \brief The linear facts equivalent to `Value <= 0` with one floor or ceiling division by a literal, or one min or
///        max on its bounded side, rewritten; empty when no term allows it.
/// \details With `Value = Rest + c·atom`: `Rest <= floordiv(e, d)` is `d·Rest <= e`; `floordiv(e, d) <= -Rest` is
/// `e <= -d·Rest + d - 1`; the ceiling forms are `d·Rest - d + 1 <= e` and `e <= -d·Rest`. `Rest <= m·min(a, b)` is
/// `Rest <= m·a` and `Rest <= m·b` for m > 0, and `m·max(a, b) <= -Rest` the same way.
std::vector<Expr> rewriteOneAtom(Expr const Value)
{
    auto& Ctx = Value->context();
    // A rewritten fact whose construction fails is dropped, which only weakens the facts.
    auto const kept = [](std::vector<Expr> Facts)
    {
        std::erase_if(Facts, [](Expr const F) { return !F; });
        return Facts;
    };
    auto const L = linearOf(Value);
    for (std::size_t j = 0; j < L.Terms.size(); ++j)
    {
        auto const Coefficient = L.Terms[j].Coefficient;
        auto const Atom        = L.Terms[j].Operand;
        auto const Divisor  = Atom->kind() == Kinds::FloorDiv || Atom->kind() == Kinds::CeilDiv ? literal(Atom->args()[1]).value_or(0) : 0;
        bool const Rounding = Divisor > 0;
        if (Rounding && (Coefficient == 1 || Coefficient == -1))
        {
            auto const Rest     = restOf(L, j);
            auto const Dividend = Atom->args()[0];
            bool const Floor    = Atom->kind() == Kinds::FloorDiv;
            if (Coefficient == -1)
                return kept({ add(sub(scale(Divisor, Rest), Dividend), constant(Ctx, Floor ? 0 : 1 - Divisor)) });
            return kept({ add(add(Dividend, scale(Divisor, Rest)), constant(Ctx, Floor ? 1 - Divisor : 0)) });
        }
        if ((Atom->kind() == Kinds::Min && Coefficient < 0) || (Atom->kind() == Kinds::Max && Coefficient > 0))
        {
            auto const        Rest = restOf(L, j);
            std::vector<Expr> Facts;
            for (auto const A : Atom->args())
                Facts.push_back(add(Rest, scale(Coefficient, A)));
            return kept(std::move(Facts));
        }
    }
    return {};
}

/// \brief The residue class `{modulus, residue}` of the values in both `R1 (mod M1)` and `R2 (mod M2)`, with residues in
///        [0, modulus); nullopt when no value is in both. Its modulus is lcm(M1, M2), or the larger of M1 and M2 when the
///        lcm leaves int64.
std::optional<std::pair<std::int64_t, std::int64_t>>
commonResidueClass(std::int64_t const M1, std::int64_t const R1, std::int64_t const M2, std::int64_t const R2)
{
    auto const Gcd = std::gcd(M1, M2);
    if ((R2 - R1) % Gcd != 0)
        return std::nullopt;
    auto const Lcm = static_cast<Int128>(M1 / Gcd) * M2;
    if (Lcm > std::numeric_limits<std::int64_t>::max())
        return M1 >= M2 ? std::pair { M1, R1 } : std::pair { M2, R2 };
    // x = R1 + M1·t with (M1/Gcd)·t ≡ (R2 - R1)/Gcd (mod M2/Gcd); the inverse of M1/Gcd by the extended Euclid.
    auto const Step = M2 / Gcd;
    Int128     A = M1 / Gcd % Step, B = Step, InverseA = 1, InverseB = 0;
    while (B != 0)
    {
        auto const Q = A / B;
        A            = std::exchange(B, A - Q * B);
        InverseA     = std::exchange(InverseB, InverseA - Q * InverseB);
    }
    auto const T       = ((R2 - R1) / Gcd % Step * InverseA % Step + Step) % Step;
    auto const Residue = static_cast<std::int64_t>((R1 + M1 * T) % Lcm);
    return std::pair { static_cast<std::int64_t>(Lcm), Residue };
}

/// \brief `Value = Scale·Form + Constant` with `Form` a sum with coprime coefficients, the first positive.
struct ScaledForm
{
    std::int64_t Scale;
    Expr         Form;
    std::int64_t Constant;
};

std::optional<ScaledForm> scaledForm(Expr const Value)
{
    auto& Ctx = Value->context();
    if (Value->kind() != Kinds::Add || Value->terms().size() < 2)
        return std::nullopt;
    std::int64_t Gcd = 0;
    for (auto const& T : Value->terms())
        Gcd = std::gcd(Gcd, T.Coefficient);
    if (Value->terms().front().Coefficient < 0)
        Gcd = -Gcd;
    if (Gcd == 1 && Value->value() == 0)    // rebuilding a node returns it
        return ScaledForm { 1, Value, 0 };
    std::vector<Term> Terms(Value->terms().begin(), Value->terms().end());
    for (auto& T : Terms)
        T.Coefficient /= Gcd;
    auto const Form = add(Ctx, Terms);
    if (!Form)
        return std::nullopt;
    return ScaledForm { Gcd, Form, Value->value() };
}

/// \brief \c rebuilt, or \p Value when the rebuild fails.
template<typename MapFn>
Expr withOperands(Expr const Value, MapFn const& Map)
{
    auto const Result = rebuilt(Value, Map);
    return Result ? Result : Value;
}

/// \brief \p Value rewritten by \p Rewrite, which takes a node and the function that rewrites its operands. A subtree
///        with no node of a kind in \p Targets is kept as it is; each other distinct node is rewritten once, so the cost
///        is linear in the nodes of \p Value, not in its paths.
template<typename RewriteFn>
Expr rewrittenOnce(Expr const Value, std::initializer_list<Kinds> const Targets, RewriteFn const& Rewrite)
{
    auto const isKept = [&](Expr const E) { return std::ranges::none_of(Targets, [&](Kinds const K) { return E->hasKindWithin(K); }); };
    if (isKept(Value))    // the common case, without building the memo
        return Value;
    std::unordered_map<Node const*, Expr> Done;
    auto const                            rewrite = [&](this auto const& Self, Expr const E)
    {
        if (isKept(E))
            return E;
        if (auto const It = Done.find(E.get()); It != Done.end())
            return It->second;
        auto const Result = Rewrite(E, Self);
        Done.emplace(E.get(), Result);
        return Result;
    };
    return rewrite(Value);
}

/// \brief Rewrites ceiling divisions by positive literals for reasoning, preserving the value of \p Value.
/// \details When representable, `ceildiv(x, d)` becomes `floordiv(x + d - 1, d)`, so equivalent floor and ceiling
/// divisions share one atom. Canonicalization uses its own form.
Expr valueForm(Expr const Value)
{
    return rewrittenOnce(
        Value,
        { Kinds::CeilDiv },
        [](Expr const E, auto const& Operand)
        {
            if (auto const Divisor = E->kind() == Kinds::CeilDiv ? literal(E->args()[1]).value_or(0) : 0; Divisor > 0)
                if (auto const Floor = floorDiv(add(Operand(E->args()[0]), constant(E->context(), Divisor - 1)), E->args()[1]))
                    return Floor;
            return withOperands(E, Operand);
        }
    );
}

/// \brief The values of an atom `t` with `C·t >= Limit` when \p AtLeast, else `C·t <= Limit`; \p C is not zero.
Interval atomBound(std::int64_t const C, std::int64_t const Limit, bool const AtLeast)
{
    Interval Bound;
    if (AtLeast == (C > 0))
        Bound.Lower = ceilDivide(Limit, C);
    else
        Bound.Upper = floorDivide(Limit, C);
    return Bound;
}

/// \brief The values of a positive divisor d of `q = floordiv(e, d)` with q in \p Quotient and e in \p Dividend.
/// \details For d > 0, `d·q <= e < d·(q + 1)`. So `q >= lo` gives `lo·d <= e`, and `q <= hi` gives `e < (hi + 1)·d`.
/// The caller proves d >= 1.
Interval positiveDivisorBound(Interval const& Quotient, Interval const& Dividend)
{
    Interval Bound;
    if (Quotient.Lower && *Quotient.Lower != 0 && Dividend.Upper)
        Bound = Bound.meet(atomBound(*Quotient.Lower, *Dividend.Upper, false));
    auto const Above = plusOpt(Quotient.Upper, 1);
    auto const Least = plusOpt(Dividend.Lower, 1);
    if (Above && *Above != 0 && Least)
        Bound = Bound.meet(atomBound(*Above, *Least, true));
    return Bound;
}

/// \brief The normal form of `Value != 0`'s value, as the facts store it.
Expr notEqualForm(Expr const Value)
{
    auto const R = relation(Relations::NotEqual, Value);
    if (auto const* Normal = std::get_if<Relation>(&R); Normal && Normal->Value)
        return Normal->Value;
    return Value;
}

/// \brief Return q and d when \p Product is exactly `d·q` and q is a floor, ceiling, or exact quotient with divisor d.
std::optional<std::pair<Expr, Expr>> quotientAndDivisor(Expr const Product)
{
    if (Product->kind() != Kinds::Mul || Product->terms().size() != 2)
        return std::nullopt;
    for (std::size_t i = 0; i < 2; ++i)
    {
        auto const& [QExponent, Q] = Product->terms()[i];
        auto const& [DExponent, D] = Product->terms()[1 - i];
        bool const IsQuotient      = Q->kind() == Kinds::FloorDiv || Q->kind() == Kinds::CeilDiv || Q->kind() == Kinds::ExactDiv;
        if (QExponent == 1 && DExponent == 1 && IsQuotient && Q->args()[1] == D)
            return std::pair { Q, D };
    }
    return std::nullopt;
}

/// \brief The fact `Sign·(Q - e) + Constant <= 0` for a term \p Q and a dividend e with linear form \p E; nullopt
///        when the constant leaves int64.
std::optional<Linear> dividendFact(Linear const& E, std::int64_t const Sign, Term const Q, std::int64_t const Constant)
{
    auto const Sum = plusOpt(Constant, -Sign * E.Constant);
    if (!Sum)
        return std::nullopt;
    Linear L { *Sum, { Term { Sign * Q.Coefficient, Q.Operand } } };
    for (auto const& T : E.Terms)
        L.Terms.push_back(Term { -Sign * T.Coefficient, T.Operand });
    return L;
}

/// \brief The facts `Constant + Σ terms <= 0` that define a min or max by its arguments, or a floor or ceiling
///        division or a remainder by a literal by its dividend: `min(a, b) <= a`; for `q = floordiv(e, d)`,
///        `d·q - e <= 0` and `e - d·q - (d - 1) <= 0`; for `q = ceildiv(e, d)`, `e - d·q <= 0` and
///        `d·q - e - (d - 1) <= 0`; for `r = mod(e, d)`, `r = e - d·floordiv(e, d)`.
std::vector<Linear> definitionsOf(Expr const Atom)
{
    if (Atom->kind() == Kinds::Min || Atom->kind() == Kinds::Max)
    {
        // min(a, b) <= a, b; max(a, b) >= a, b.
        auto const          Sign = Atom->kind() == Kinds::Min ? 1 : -1;
        std::vector<Linear> Facts;
        for (auto const A : Atom->args())
        {
            auto L = linearOf(A);
            for (auto& T : L.Terms)
                T.Coefficient = -Sign * T.Coefficient;
            L.Constant = -Sign * L.Constant;
            L.Terms.push_back(Term { Sign, Atom });
            Facts.push_back(std::move(L));
        }
        return Facts;
    }
    if (Atom->kind() != Kinds::FloorDiv && Atom->kind() != Kinds::CeilDiv && Atom->kind() != Kinds::Mod)
        return {};
    auto const Divisor = literal(Atom->args()[1]).value_or(0);
    if (Divisor <= 0)
        return {};
    auto const E = linearOf(Atom->args()[0]);
    // A definition whose constant leaves int64 is not given.
    auto const both = [](std::optional<Linear> A, std::optional<Linear> B)
    { return A && B ? std::vector { std::move(*A), std::move(*B) } : std::vector<Linear> {}; };
    switch (Atom->kind())
    {
    case Kinds::FloorDiv:
        return both(dividendFact(E, 1, Term { Divisor, Atom }, 0), dividendFact(E, -1, Term { Divisor, Atom }, 1 - Divisor));
    case Kinds::CeilDiv:
        return both(dividendFact(E, -1, Term { Divisor, Atom }, 0), dividendFact(E, 1, Term { Divisor, Atom }, 1 - Divisor));
    default:
    {
        // r - e + d·floordiv(e, d) = 0, as two facts.
        auto const Quotient = floorDiv(Atom->args()[0], Atom->args()[1]);
        if (!Quotient)
            return {};
        auto Upper = dividendFact(E, 1, Term { Divisor, Quotient }, 0);
        auto Lower = dividendFact(E, -1, Term { Divisor, Quotient }, 0);
        if (Upper)
            Upper->Terms.push_back(Term { 1, Atom });
        if (Lower)
            Lower->Terms.push_back(Term { -1, Atom });
        return both(std::move(Upper), std::move(Lower));
    }
    }
}

/// The first min or max in \p Value, pre-order.
std::optional<Expr> firstMinOrMax(Expr const Value)
{
    // Operands without a min or max are not entered, so the walk follows one path to the first one.
    if (!Value->hasKindWithin(Kinds::Min) && !Value->hasKindWithin(Kinds::Max))
        return std::nullopt;
    if (Value->kind() == Kinds::Min || Value->kind() == Kinds::Max)
        return Value;
    for (auto const& T : Value->terms())
        if (auto const Found = firstMinOrMax(T.Operand))
            return Found;
    for (auto const A : Value->args())
        if (auto const Found = firstMinOrMax(A))
            return Found;
    return std::nullopt;
}

/// \brief \p Value with \p From replaced by \p To. A subexpression whose rebuild fails stays as it was, so \p From can
///        remain; callers use it only where \p From equals \p To.
Expr replaced(Expr const Value, Expr const From, Expr const To)
{
    return rewrittenOnce(
        Value, { From->kind() }, [&](Expr const E, auto const& Operand) { return E == From ? To : withOperands(E, Operand); }
    );
}

/// \brief Whether \p Value contains a symbol accepted by \p isNamed. Builds no expressions and visits each
///        compound node at most once.
template<typename MatchFn>
bool namesSymbol(Expr const Value, MatchFn const& isNamed)
{
    // Recursion visits a node once per path to it. At this depth or less, only leaves can be shared.
    if (Value->depth() <= MaxDepthWithoutSharedCompoundNodes)
    {
        auto const names = [&](this auto const& Self, Expr const E) -> bool
        {
            if (E->kind() == Kinds::Sym)
                return isNamed(E);
            return std::ranges::any_of(E->terms(), [&](Term const& T) { return Self(T.Operand); }) || std::ranges::any_of(E->args(), Self);
        };
        return names(Value);
    }
    // Returning std::nullopt stops the traversal at the first matching symbol.
    return !foldPostOrder<std::monostate>(
                Value,
                [&](Expr const E, std::span<std::monostate const>) -> std::optional<std::monostate>
                {
                    if (E->kind() == Kinds::Sym && isNamed(E))
                        return std::nullopt;
                    return std::monostate {};
                }
    ).has_value();
}

/// \brief Linear constraints `Σ a·x + k <= 0` over integers, and the bounds Fourier–Motzkin elimination leaves on one
///        variable.
/// \details Each elimination step combines every constraint with a positive coefficient for the variable with every one
/// with a negative coefficient. The result is divided by the greatest common divisor of its coefficients, with the
/// constant rounded to preserve exactly the integer solutions of that inequality. The projected constraints (the
/// rational shadow) may admit additional solutions because elimination does not preserve all integer restrictions.
/// Their bounds still contain every original integer solution, and an infeasible projection implies that no integer
/// solution exists. The variable eliminated next is the one producing the fewest constraints, ties broken by index:
/// the result depends only on the constraints added and their order.
class Projection final
{
public:
    /// \brief A system over \p Variables variables with room for \p Constraints constraints.
    Projection(std::size_t const Variables, std::size_t const Constraints) : mWidth(Variables + 1) { mRows.reserve(Constraints * mWidth); }

    /// \brief Adds `Σ Constraint[i]·x_i + Constraint.back() <= 0`: a coefficient per variable, then the constant. Drops
    ///        a constraint with INT64_MIN, which only weakens the system (rows stay in the symmetric range of literals).
    void add(std::span<std::int64_t const> const Constraint)
    {
        assert(Constraint.size() == mWidth && "a coefficient per variable, then the constant");
        if (!std::ranges::all_of(Constraint, isRepresentable))
            return;
        mRows.insert(mRows.end(), Constraint.begin(), Constraint.end());
        tightenLast(mRows);
    }

    /// \brief Bounds on variable \p Target after eliminating every other; \c nullopt when the budget runs out.
    /// \details Consumes the constraints. An infeasible system is reported through \p Infeasible.
    std::optional<std::pair<OptInt, OptInt>> boundsOf(std::size_t const Target, bool& Infeasible) &&
    {
        auto const Variables = mWidth - 1;
        Infeasible           = false;
        std::vector<std::int64_t> Positives(Variables), Negatives(Variables);    // per variable, rows with a coefficient of that sign
        std::vector<std::size_t>  PositiveRows, NegativeRows;                    // the starts of the rows with a coefficient of that sign
        std::vector<std::int64_t> Next;                                          // the rows after the elimination, like mRows
        while (true)
        {
            if (mInfeasible)
            {
                Infeasible = true;
                return std::pair<OptInt, OptInt> {};
            }
            // Every column, eliminated ones included (they are zero in every row): a straight loop over each row is faster
            // than skipping them.
            std::ranges::fill(Positives, 0);
            std::ranges::fill(Negatives, 0);
            for (std::size_t Start = 0; Start < mRows.size(); Start += mWidth)
                for (std::size_t v = 0; v < Variables; ++v)
                {
                    Positives[v] += mRows[Start + v] > 0;
                    Negatives[v] += mRows[Start + v] < 0;
                }
            // The variable whose elimination adds the fewest constraints.
            std::optional<std::size_t> Best;
            std::int64_t               BestCost = 0;
            for (std::size_t v = 0; v < Variables; ++v)
            {
                auto const Positive = Positives[v], Negative = Negatives[v];
                if (v == Target || Positive + Negative == 0)
                    continue;
                std::int64_t const Cost = Positive * Negative - Positive - Negative;
                if (!Best || Cost < BestCost)
                {
                    Best     = v;
                    BestCost = Cost;
                }
            }
            if (!Best)
                break;
            // The rows kept plus the pairs combined, before deduplication: the row count grows by BestCost
            if (static_cast<std::int64_t>(mRows.size() / mWidth) + BestCost > static_cast<std::int64_t>(MaxProjectedConstraints))
                return std::nullopt;
            auto const V = *Best;
            PositiveRows.clear();
            NegativeRows.clear();
            Next.clear();
            for (std::size_t Start = 0; Start < mRows.size(); Start += mWidth)
                if (mRows[Start + V] > 0)
                    PositiveRows.push_back(Start);
                else if (mRows[Start + V] < 0)
                    NegativeRows.push_back(Start);
                else
                    Next.insert(Next.end(), mRows.begin() + Start, mRows.begin() + Start + mWidth);
            Next.reserve(Next.size() + PositiveRows.size() * NegativeRows.size() * mWidth);
            for (auto const P : PositiveRows)
                for (auto const N : NegativeRows)
                {
                    // |n_v|·P + p_v·N cancels v.
                    auto const Start = Next.size();
                    Next.resize(Start + mWidth);
                    for (std::size_t i = 0; i < mWidth; ++i)
                    {
                        auto const Entry = plusOpt(timesOpt(-mRows[N + V], mRows[P + i]), timesOpt(mRows[P + V], mRows[N + i]));
                        if (!Entry)
                            return std::nullopt;
                        Next[Start + i] = *Entry;
                    }
                    tightenLast(Next);
                    if (mInfeasible)
                    {
                        Infeasible = true;
                        return std::pair<OptInt, OptInt> {};
                    }
                }
            deduplicate(Next);
            std::swap(mRows, Next);
        }
        std::pair<OptInt, OptInt> Bounds;
        for (std::size_t Start = 0; Start < mRows.size(); Start += mWidth)
        {
            auto const A = mRows[Start + Target], K = mRows[Start + mWidth - 1];
            if (A > 0)    // a·t <= -k
            {
                auto const Upper = floorDivide(-K, A);
                Bounds.second    = Bounds.second ? std::min(*Bounds.second, Upper) : Upper;
            }
            else if (A < 0)    // t >= k / |a|
            {
                auto const Lower = ceilDivide(K, -A);
                Bounds.first     = Bounds.first ? std::max(*Bounds.first, Lower) : Lower;
            }
        }
        return Bounds;
    }

private:
    static constexpr std::size_t MinTableBits = 4;    // deduplicate's table has at least 2^4 slots

    /// \brief A slot of \c deduplicate's table: a kept row's coefficient hash and the end of the row, 0 for none.
    struct KeptRow
    {
        std::uint64_t Hash = 0;
        std::size_t   End  = 0;
    };

    std::size_t               mWidth;    // a coefficient per variable, then the constant
    std::vector<std::int64_t> mRows;     // the constraints one after another, mWidth entries each
    std::vector<KeptRow>      mKept;     // deduplicate's table, kept between rounds for its allocation
    bool                      mInfeasible = false;

    /// \brief Divides the last row of \p Rows by the gcd of its coefficients, the constant rounded up: `Σ a·x <= -k`
    ///        becomes `Σ (a/g)·x <= floor(-k/g)`. A row without coefficients is removed, or marks the system infeasible.
    void tightenLast(std::vector<std::int64_t>& Rows)
    {
        auto const   Row = std::span(Rows).last(mWidth);
        std::int64_t Gcd = 0;
        for (std::size_t i = 0; i + 1 < mWidth; ++i)
            Gcd = std::gcd(Gcd, Row[i]);
        if (Gcd == 0)
        {
            mInfeasible = mInfeasible || Row.back() > 0;
            Rows.resize(Rows.size() - mWidth);
            return;
        }
        if (Gcd > 1)
        {
            for (std::size_t i = 0; i + 1 < mWidth; ++i)
                Row[i] /= Gcd;
            Row.back() = -floorDivide(-Row.back(), Gcd);
        }
    }

    /// \brief Keeps one row per coefficient vector, the tightest (largest constant); order of first occurrence.
    /// \details The kept rows sit in an open-addressing table by the hash of their coefficients, at most half full.
    void deduplicate(std::vector<std::int64_t>& Rows)
    {
        auto const coefficients = [&](std::size_t const Start) { return std::span(Rows).subspan(Start, mWidth - 1); };
        auto const Size         = std::max(std::size_t { 1 } << MinTableBits, std::bit_ceil(2 * (Rows.size() / mWidth)));
        auto const Bits         = static_cast<unsigned>(std::countr_zero(Size));
        mKept.assign(Size, KeptRow {});
        std::size_t Kept = 0;    // the end of the kept rows
        for (std::size_t Start = 0; Start < Rows.size(); Start += mWidth)
        {
            if (Start != Kept)
                std::copy_n(Rows.begin() + Start, mWidth, Rows.begin() + Kept);
            std::uint64_t Hash = 0;
            for (auto const C : coefficients(Kept))
                Hash = (Hash ^ static_cast<std::uint64_t>(C)) * GoldenRatio64;
            auto i = Hash >> (64U - Bits);
            while (mKept[i].End != 0
                   && (mKept[i].Hash != Hash || !std::ranges::equal(coefficients(mKept[i].End - mWidth), coefficients(Kept))))
                i = (i + 1) & (Size - 1);
            if (mKept[i].End != 0)
                Rows[mKept[i].End - 1] = std::max(Rows[mKept[i].End - 1], Rows[Kept + mWidth - 1]);
            else
            {
                Kept += mWidth;
                mKept[i] = KeptRow { Hash, Kept };
            }
        }
        Rows.resize(Kept);
    }
};

}    // namespace

Reasoner::Reasoner(Context& Ctx, std::span<RelationResult const> const Facts) : mContext(Ctx), mFacts(Facts.begin(), Facts.end())
{
    prepare(Facts);
}

void Reasoner::prepare(std::span<RelationResult const> const Facts)
{
    std::vector<Relation> Normals;
    for (auto const& F : Facts)
    {
        if (auto const* Truth = std::get_if<bool>(&F))
        {
            mContradictory = mContradictory || !*Truth;
            continue;
        }
        // A fact with a null value, or whose normalization fails, is dropped, which only weakens the facts.
        auto const& Given = std::get<Relation>(F);
        if (!Given.Value)
            continue;
        assert(&Given.Value->context() == &mContext && "a fact from another context");
        auto const Value  = valueForm(Given.Value);
        auto const Normal = Value == Given.Value ? RelationResult { Given } : relation(Given.Kind, Value);
        if (auto const* Truth = std::get_if<bool>(&Normal))
            mContradictory = mContradictory || !*Truth;
        else if (std::get<Relation>(Normal).Value)
            Normals.push_back(std::get<Relation>(Normal));
    }
    // Derivation budgets and duplicate checks depend on the order facts arrive in, so add them in structural order.
    std::ranges::sort(
        Normals, [](Relation const& A, Relation const& B) { return A.Kind != B.Kind ? A.Kind < B.Kind : compare(A.Value, B.Value) < 0; }
    );
    std::vector<std::pair<Expr, Congruence>> Congruences;
    for (auto const& R : Normals)
    {
        switch (R.Kind)
        {
        case Relations::LessEqual: addFact(R.Value); break;
        case Relations::Equal:
        {
            addFact(R.Value);
            addFact(neg(R.Value));
            // `c·mod(e, d) + k == 0` with e = atom + k2: atom ≡ -k/c - k2 (mod d).
            auto const L = linearOf(R.Value);
            auto const Divisor =
                L.Terms.size() == 1 && L.Terms[0].Operand->kind() == Kinds::Mod ? literal(L.Terms[0].Operand->args()[1]).value_or(0) : 0;
            if (Divisor > 0 && L.Constant % L.Terms[0].Coefficient == 0)
            {
                auto const Remainder = -L.Constant / L.Terms[0].Coefficient;
                auto const E         = linearOf(L.Terms[0].Operand->args()[0]);
                if (Remainder >= 0 && Remainder < Divisor && E.Terms.size() == 1 && E.Terms[0].Coefficient == 1)
                    Congruences.emplace_back(
                        E.Terms[0].Operand, Congruence { Divisor, floorRemainder(Remainder - floorRemainder(E.Constant, Divisor), Divisor) }
                    );
            }
            // `c·t + Σ a·u + k == 0` with c = ±1 and g the gcd of the a: c·t ≡ -k (mod g), so t ≡ -c·k (mod g).
            for (std::size_t j = 0; j < L.Terms.size(); ++j)
            {
                auto const C = L.Terms[j].Coefficient;
                if (C != 1 && C != -1)
                    continue;
                std::int64_t Modulus = 0;
                for (std::size_t i = 0; i < L.Terms.size(); ++i)
                    if (i != j)
                        Modulus = std::gcd(Modulus, L.Terms[i].Coefficient);
                if (Modulus > 1)
                    Congruences.emplace_back(
                        L.Terms[j].Operand, Congruence { Modulus, floorRemainder(-C * floorRemainder(L.Constant, Modulus), Modulus) }
                    );
            }
            defineSymbol(R.Value);
            break;
        }
        case Relations::NotEqual: mNotEqual.push_back(R.Value); break;
        }
    }
    if (mContradictory)
        return;

    // Order-independent choices: facts sorted structurally, the congruences of one atom combined into one.
    std::ranges::sort(mLessEqual, structurallyLess);
    std::ranges::sort(mNotEqual, structurallyLess);
    mNotEqual.erase(std::unique(mNotEqual.begin(), mNotEqual.end()), mNotEqual.end());
    for (auto const& [Atom, C] : Congruences)
    {
        auto const [It, Inserted] = mCongruences.try_emplace(Atom.get(), C);
        if (Inserted)
            continue;
        auto const Common = commonResidueClass(It->second.Modulus, It->second.Residue, C.Modulus, C.Residue);
        if (!Common)
        {
            mContradictory = true;
            return;
        }
        It->second = Congruence { Common->first, Common->second };
    }

    indexFacts(0);
    propagate();
    restateFacts();
}

/// \details For `c·s + Rest == 0` with `c = ±1`, define `s` as `-c·Rest` if `Rest` contains a product and no `s`.
/// Choose the first eligible symbol in structural order. Each symbol can be defined only once.
/// Substitute existing definitions into the equality, then substitute the new definition into all earlier ones.
/// When all substitutions succeed, one pass suffices to expand chains such as `a == b*c`, `b == d*e`.
/// If rebuilding a subexpression fails, it can still contain a defined symbol.
/// In a cycle (`a == b*c`, `b == a*d`), the second equality becomes `b == b*c*d`.
/// Since `b` occurs on both sides, this equality defines nothing.
void Reasoner::defineSymbol(Expr const Equality)
{
    // Most equalities contain no product. Skip them before constructing the definition form.
    if (!Equality->hasKindWithin(Kinds::Mul) || mDefinitions.size() == MaxDefinitions)
        return;
    auto const Form = definitionForm(Equality);
    // The equality requires Form to be zero, so a nonzero literal contradicts it.
    if (auto const Literal = literal(Form))
        mContradictory = mContradictory || *Literal != 0;
    if (!Form->hasKindWithin(Kinds::Mul))
        return;
    Term       Single {};
    auto const Terms = linearTermsOf(Form, Single);
    for (auto const& [C, Symbol] : Terms)
    {
        if ((C != 1 && C != -1) || Symbol->kind() != Kinds::Sym)
            continue;
        // -C·(Form - C·Symbol); the symmetric range makes the negations exact.
        std::vector<Term> Rest;
        for (auto const& T : Terms)
            if (T.Operand != Symbol)
                Rest.push_back(Term { -C * T.Coefficient, T.Operand });
        auto const Value = add(mContext, Rest, -C * linearConstantOf(Form));
        // Skip definitions we cannot construct.
        if (!Value || namesSymbol(Value, [&](Expr const E) { return E == Symbol; })
            || std::ranges::find(mDefinitions, Symbol, &Definition::Symbol) != mDefinitions.end())
            continue;
        for (auto& Earlier : mDefinitions)
            Earlier.Value = replaced(Earlier.Value, Symbol, Value);
        mDefinitions.emplace_back(Symbol, Value);
        return;
    }
}

/// \details Linear facts already relate a symbol to its definition when the symbol is a term of a sum.
/// Only substitute in expressions containing a product, quotient or remainder, where the symbol can occur
/// inside an atom. If rebuilding a subexpression fails, it retains its defined symbols.
Expr Reasoner::definitionForm(Expr const Value) const
{
    constexpr std::array ProductAndDivisionKinds {
        Kinds::Mul, Kinds::FloorDiv, Kinds::CeilDiv, Kinds::Mod, Kinds::TruncDiv, Kinds::ExactDiv
    };
    auto const definitionOf = [&](Expr const Symbol)
    {
        auto const It = std::ranges::find(mDefinitions, Symbol, &Definition::Symbol);
        return It != mDefinitions.end() ? It->Value : Symbol;
    };
    // Most expressions contain no defined symbol. Check before rebuilding.
    if (mDefinitions.empty() || std::ranges::none_of(ProductAndDivisionKinds, [&](Kinds const K) { return Value->hasKindWithin(K); })
        || !namesSymbol(Value, [&](Expr const E) { return definitionOf(E) != E; }))
        return Value;
    return rewrittenOnce(
        Value,
        { Kinds::Sym },
        [&](Expr const E, auto const& Operand) { return E->kind() == Kinds::Sym ? definitionOf(E) : withOperands(E, Operand); }
    );
}

/// \details Queries are simplified before their atoms are bounded. A fact containing `mod(n - m, 128)` with
/// `n - m` in [0, 127] does not bound a query containing `n - m`. Likewise, fixing `len` at 1 does not let a
/// fact containing `floordiv(c + len, 128)` bound `floordiv(c + 1, 128)`, and fixing `x` at 1 does not let
/// `x*y >= 11` bound `y`. Rewriting those facts supplies the matching atoms without changing what the facts imply.
/// Running \c simplify on every fact costs more. A fact with a product but no remainder or floor quotient changes only
/// when a symbol is fixed, so it is rewritten only then. Rewriting can fix another symbol. For example, with `s == 1`
/// and `c` in [0, 2], `mod(c + s, 4) == 2` restates as `c == 1`, and the next round restates `c*y >= 11` as
/// `y >= 11`. Each further round requires a newly fixed symbol, so at most one round runs per symbol.
void Reasoner::restateFacts()
{
    auto&      Ctx                = mContext;
    auto const rewriteKnownValues = [&](Expr const E, auto const& Operand)
    {
        if (E->kind() == Kinds::Sym)
        {
            auto const Single = evaluate(E).singleValue();
            return Single ? constant(Ctx, *Single) : E;
        }
        auto const Rebuilt = withOperands(E, Operand);
        if (Rebuilt->kind() == Kinds::Mod)
            if (auto const Remainder = rewrittenRemainder(Rebuilt))
                return *Remainder;
        return Rebuilt;
    };
    // The rewritten forms of every round, one set per relation: `e <= 0` and `e != 0` are different facts.
    std::unordered_set<Node const*> RestatedLessEqual;
    std::unordered_set<Node const*> RestatedNotEqual;

    auto const rewrittenFacts = [&](std::vector<Expr> const& Facts, std::unordered_set<Node const*>& Restated)
    {
        std::vector<Expr> Forms;
        for (auto const Fact : Facts)
            if (Fact->hasKindWithin(Kinds::Mod) || Fact->hasKindWithin(Kinds::FloorDiv)
                || (mFixedSymbolCount > 0 && Fact->hasKindWithin(Kinds::Mul)))
                if (auto const Rewritten = rewrittenOnce(Fact, { Kinds::Sym, Kinds::Mod }, rewriteKnownValues);
                    Rewritten != Fact && Restated.insert(Rewritten.get()).second)
                    Forms.push_back(Rewritten);
        return Forms;
    };
    while (!mContradictory)
    {
        auto const FixedBefore    = mFixedSymbolCount;
        auto const RewrittenFacts = rewrittenFacts(mLessEqual, RestatedLessEqual);
        // A rewritten disequality that construction decides is dropped when true and contradicts the facts when false.
        std::vector<Expr> NotEqual;
        for (auto const Form : rewrittenFacts(mNotEqual, RestatedNotEqual))
        {
            auto const Normal = relation(Relations::NotEqual, Form);
            if (auto const* Truth = std::get_if<bool>(&Normal))
                mContradictory = mContradictory || !*Truth;
            else if (auto const& R = std::get<Relation>(Normal); R.Value)    // a failed form is dropped, which only weakens the facts
                NotEqual.push_back(R.Value);
        }
        if (mContradictory || (RewrittenFacts.empty() && NotEqual.empty()))
            return;
        mNotEqual.insert(mNotEqual.end(), NotEqual.begin(), NotEqual.end());
        std::ranges::sort(mNotEqual, structurallyLess);
        mNotEqual.erase(std::unique(mNotEqual.begin(), mNotEqual.end()), mNotEqual.end());
        auto const From = mLinear.size();
        for (auto const Fact : RewrittenFacts)
            addFact(Fact);
        indexFacts(From);
        propagate();
        if (mFixedSymbolCount == FixedBefore)
            return;
    }
}

void Reasoner::addFact(Expr const LessEqualZero)
{
    if (!LessEqualZero)    // a failed fact is dropped, which only weakens the facts
        return;
    std::vector<Expr> Pending { LessEqualZero };
    std::size_t       Derived = 0;
    // The fact passed in derives its facts even when known: the fact that derived it may have run out of budget first.
    for (bool IsPassed = true; !Pending.empty() && !mContradictory; IsPassed = false)
    {
        auto const Value = Pending.back();
        Pending.pop_back();
        auto const Normal = relation(Relations::LessEqual, Value);
        if (auto const* Truth = std::get_if<bool>(&Normal))
        {
            mContradictory = mContradictory || !*Truth;
            continue;
        }
        auto const Fact = std::get<Relation>(Normal).Value;
        if (!Fact)
            continue;
        if (!insertDistinct(mLessEqual, mLessEqualIndex, Fact) && !IsPassed)
            continue;
        for (auto const Rewritten : rewriteOneAtom(Fact))
            if (Derived++ < MaxDerivedPerFact)
                Pending.push_back(Rewritten);
    }
}

bool Reasoner::tighten(Expr const Atom, Interval const& Bound)
{
    if (!Bound.Lower && !Bound.Upper)
        return false;
    auto&      Known = mAtoms[Atom.get()];
    auto const Met   = Known.meet(Bound);
    if (Met == Known)
        return false;
    Known = Met;
    ++mGeneration;
    if (auto const It = mCongruences.find(Atom.get()); It != mCongruences.end())
        Known = roundedToResidue(Known, It->second.Modulus, It->second.Residue);
    if (Known.isEmpty())
        mContradictory = true;
    // Counted once per symbol: a single-valued interval can only narrow to empty, which makes the facts contradictory.
    if (Atom->kind() == Kinds::Sym && Known.singleValue())
        ++mFixedSymbolCount;
    return true;
}

void Reasoner::indexFacts(std::size_t const From)
{
    ++mGeneration;    // new facts can narrow the bounds of linear forms
    for (std::size_t i = From; i < mLessEqual.size(); ++i)
    {
        auto const Fact = mLessEqual[i];
        auto       L    = linearOf(Fact);
        // A multi-term fact bounds its sum: `s·Form + k <= 0`.
        if (auto const S = scaledForm(Fact))
        {
            auto& Bound = mLinearForms[S->Form.get()];
            if (S->Scale > 0)
            {
                auto const Upper = floorDivide(-S->Constant, S->Scale);
                Bound.Upper      = Bound.Upper ? std::min(*Bound.Upper, Upper) : Upper;
            }
            else
            {
                auto const Lower = ceilDivide(S->Constant, -S->Scale);
                Bound.Lower      = Bound.Lower ? std::max(*Bound.Lower, Lower) : Lower;
            }
        }
        mLinear.push_back(LinearFact { L.Constant, std::move(L.Terms) });
    }
    // Min, max and floor atoms in the facts, and those nested in their arguments, in fact order: propagation narrows
    // their arguments from their own intervals.
    std::vector<Expr> Pending;
    std::vector<Expr> ContainedAtoms;
    Term              Single {};
    for (std::size_t i = From; i < mLinear.size(); ++i)
        for (auto const& T : mLinear[i].Terms)
        {
            mFactsByAtom[T.Operand.get()].push_back(i);
            Pending.push_back(T.Operand);
            // A fact also concerns the atoms inside its atoms' operands: `mod(n - m, 128) >= 1` bounds n - m.
            ContainedAtoms.assign(1, T.Operand);
            for (std::size_t k = 0; k < ContainedAtoms.size() && k < MaxNestedAtomsPerTerm; ++k)
            {
                auto& FactIndices = mFactsByContainedAtom[ContainedAtoms[k].get()];
                if (FactIndices.empty() || FactIndices.back() != i)
                    FactIndices.push_back(i);
                for (auto const A : ContainedAtoms[k]->args())
                    for (auto const& U : linearTermsOf(A, Single))
                        ContainedAtoms.push_back(U.Operand);
            }
        }
    for (std::size_t i = 0; i < Pending.size() && i < MaxScannedAtoms; ++i)
    {
        auto const Atom    = Pending[i];
        bool const Floor   = Atom->kind() == Kinds::FloorDiv;
        auto const Divisor = Floor ? literal(Atom->args()[1]) : std::nullopt;
        if ((!Floor && Atom->kind() != Kinds::Min && Atom->kind() != Kinds::Max) || (Divisor && *Divisor <= 0))
            continue;
        if (!insertDistinct(mPropagationAtoms, mPropagationAtomsIndex, Atom))
            continue;
        // A floor by a literal narrows its dividend, and a floor by an expression its divisor.
        auto const Narrowed = !Floor ? Atom->args() : Divisor ? Atom->args().first(1) : Atom->args().last(1);
        for (auto const A : Narrowed)
            for (auto const& T : linearTermsOf(A, Single))
                Pending.push_back(T.Operand);
    }
}

void Reasoner::propagate()
{
    auto& Ctx = mContext;
    for (int Round = 0; Round < MaxPropagationRounds && !mContradictory; ++Round)
    {
        bool                Changed = false;
        std::vector<Expr>   Derived;    // linear facts the min/max rules imply, added after the round
        std::vector<OptInt> Least;
        for (auto const& F : mLinear)
        {
            // Σ c·t <= -k: each term's least value, and their sum.
            Least.assign(F.Terms.size(), std::nullopt);
            OptInt Sum     = F.Constant;
            int    Missing = 0;
            for (std::size_t j = 0; j < F.Terms.size() && Sum; ++j)
            {
                auto const [C, Atom] = F.Terms[j];
                auto const Bounds    = evaluate(Atom);
                Least[j]             = timesOpt(C, C > 0 ? Bounds.Lower : Bounds.Upper);
                if (Least[j])
                    Sum = plusOpt(Sum, Least[j]);
                else
                    ++Missing;
            }
            if (!Sum || Missing > 1)
                continue;
            for (std::size_t j = 0; j < F.Terms.size(); ++j)
            {
                if (Missing == 1 && Least[j])
                    continue;
                // c_j·t_j <= -(k + Σ_{i≠j} least_i)
                auto const Others = Missing == 1 ? Sum : minusOpt(Sum, Least[j]);
                auto const Limit  = minusOpt(0, Others);
                if (!Limit)
                    continue;
                auto const [C, Atom] = F.Terms[j];
                Changed              = tighten(Atom, atomBound(C, *Limit, false)) || Changed;
                if (mContradictory)
                    return;
            }
        }
        // An operand of the form c·t + k in Bound narrows t.
        auto const narrowOperand = [&](Expr const Operand, Interval const& Bound)
        {
            auto const L = linearOf(Operand);
            if (L.Terms.size() != 1)
                return;
            auto const [C, T] = L.Terms[0];
            Interval Narrowed;
            if (auto const R = minusOpt(Bound.Lower, L.Constant))
                Narrowed = Narrowed.meet(atomBound(C, *R, true));
            if (auto const R = minusOpt(Bound.Upper, L.Constant))
                Narrowed = Narrowed.meet(atomBound(C, *R, false));
            Changed = tighten(T, Narrowed) || Changed;
        };
        // A max with a lower bound L where every argument but one stays below L: that argument is at least L (and a
        // min with an upper bound the same way). Applies to arguments of the form c·atom + k.
        for (auto const Atom : mPropagationAtoms)
        {
            if (Atom->kind() == Kinds::FloorDiv)
            {
                auto const Own = mAtoms.find(Atom.get());
                if (Own == mAtoms.end())
                    continue;
                auto const Dividend = Atom->args()[0];
                auto const Divisor  = Atom->args()[1];
                if (auto const Literal = literal(Divisor))
                {
                    // q = floordiv(e, d) in [lo, hi]: e in [d·lo, d·hi + d - 1].
                    auto const Lower = timesOpt(Own->second.Lower, Literal);
                    auto const Upper = plusOpt(timesOpt(Own->second.Upper, Literal), *Literal - 1);
                    narrowOperand(Dividend, Interval { Lower, Upper });
                }
                else if (auto const Lower = evaluate(Divisor).Lower; Lower && *Lower >= 1)
                    narrowOperand(Divisor, positiveDivisorBound(Own->second, evaluate(Dividend)));
                if (mContradictory)
                    return;
                continue;
            }
            bool const IsMax = Atom->kind() == Kinds::Max;
            auto const Own   = mAtoms.find(Atom.get());
            if (Own == mAtoms.end() || !(IsMax ? Own->second.Lower : Own->second.Upper))
                continue;
            auto const Bound = *(IsMax ? Own->second.Lower : Own->second.Upper);
            auto const Args  = Atom->args();
            for (std::size_t i = 0; i < Args.size(); ++i)
            {
                bool Others = true;
                for (std::size_t j = 0; j < Args.size() && Others; ++j)
                {
                    if (j == i)
                        continue;
                    auto const O = evaluate(Args[j]);
                    Others       = IsMax ? (O.Upper && *O.Upper < Bound) : (O.Lower && *O.Lower > Bound);
                }
                if (!Others)
                    continue;
                auto const L = linearOf(Args[i]);
                if (L.Terms.size() != 1)
                {
                    // An argument over several atoms becomes a linear fact: `Bound - arg <= 0` for a max.
                    if (auto const F = IsMax ? sub(constant(Ctx, Bound), Args[i]) : sub(Args[i], constant(Ctx, Bound)))
                        Derived.push_back(F);
                    continue;
                }
                // c·t + k >= Bound (max) or <= Bound (min).
                auto const [C, T] = L.Terms[0];
                auto const Rest   = minusOpt(Bound, L.Constant);
                if (!Rest)
                    continue;
                Changed = tighten(T, atomBound(C, *Rest, IsMax)) || Changed;
                if (mContradictory)
                    return;
            }
        }
        // `atom - c != 0` moves an end of the atom's interval off c.
        for (auto const Fact : mNotEqual)
        {
            auto const L = linearOf(Fact);
            if (L.Terms.size() != 1 || L.Terms[0].Coefficient != 1)
                continue;
            auto const Atom     = L.Terms[0].Operand;
            auto const Bounds   = evaluate(Atom);
            auto const Excluded = minusOpt(0, L.Constant);
            Interval   Bound;
            if (Excluded && Bounds.Lower == Excluded)
                Bound.Lower = plusOpt(Excluded, 1);
            if (Excluded && Bounds.Upper == Excluded)
                Bound.Upper = minusOpt(Excluded, 1);
            Changed = tighten(Atom, Bound) || Changed;
            if (mContradictory)
                return;
        }
        // Derived facts join the linear facts (bounded in number), and the next round uses them.
        for (auto const Fact : Derived)
        {
            if (mDerived >= MaxDerivedByPropagation)
                break;
            auto const Before = mLessEqual.size();
            addFact(Fact);
            if (mLessEqual.size() == Before)
                continue;
            ++mDerived;
            indexFacts(mLinear.size());
            Changed = true;
        }
        if (!Changed)
            break;
    }
}

/// \brief Returns the cached interval for \p Key in the current generation, or computes and caches it.
/// \details \p compute can insert into \p Memo and move entries; retain no entry references across the call.
template<typename ComputeT>
Interval Reasoner::memoized(detail::NodeMap<Evaluated>& Memo, Node const* const Key, ComputeT const& compute) const
{
    if (auto const It = Memo.find(Key); It != Memo.end() && It->second.Generation == mGeneration)
        return It->second.Bounds;
    auto const Result = compute();
    Memo.insert_or_assign(Key, Evaluated { Result, mGeneration });
    return Result;
}

Interval Reasoner::evaluate(Expr const Value) const
{
    if (!Value)    // a failed construction
        return Interval {};
    if (Value->kind() == Kinds::Const)
        return Interval { Value->value(), Value->value() };
    return memoized(mCache, Value.get(), [&] { return evaluateUncached(Value); });
}

Interval Reasoner::evaluateUncached(Expr const Value) const
{
    auto&      Ctx = mContext;
    auto const B   = structuralBounds(
        Value->kind(), Value->value(), Value->terms(), Value->args(), [this](Expr const Child) { return evaluate(Child); }
    );
    Interval   Result = B;
    auto const meet   = [&](Interval const& Other) { Result = Result.meet(Other); };
    if (auto const It = mAtoms.find(Value.get()); It != mAtoms.end())
        meet(It->second);
    if (Value->kind() == Kinds::Add && Value->terms().size() >= 2)
    {
        // The factors every summand shares, each to its least exponent: `s0 - s0·s1 = s0·(1 - s1)`. Taking them out in
        // one step leaves a cofactor without a shared factor.
        auto Common = factorsOf(Value->terms().front().Operand);
        for (auto const& T : Value->terms().subspan(1))
        {
            Term       Single {};
            auto const Factors = factorTermsOf(T.Operand, Single);
            for (auto& C : Common)
            {
                auto const It = std::ranges::find(Factors, C.Operand, &Term::Operand);
                C.Coefficient = It == Factors.end() ? 0 : std::min(C.Coefficient, It->Coefficient);
            }
            std::erase_if(Common, [](Term const& C) { return C.Coefficient == 0; });
            if (Common.empty())
                break;
        }
        if (!Common.empty())
        {
            std::vector<Term> Cofactor;
            for (auto const& T : Value->terms())
            {
                auto Factors = factorsOf(T.Operand);
                for (auto const& C : Common)
                    std::ranges::find(Factors, C.Operand, &Term::Operand)->Coefficient -= C.Coefficient;
                std::erase_if(Factors, [](Term const& F) { return F.Coefficient == 0; });
                Cofactor.push_back(Term { T.Coefficient, Factors.empty() ? constant(Ctx, 1) : mul(Ctx, Factors) });
            }
            auto const P = intervalTimes(evaluate(mul(Ctx, Common)), evaluate(add(Ctx, Cofactor)));
            meet(Interval { plusOpt(P.Lower, Value->value()), plusOpt(P.Upper, Value->value()) });
        }
    }
    if (Value->kind() == Kinds::Add)
        Result = rounded(Result, Value->terms(), Value->value());
    // mod(n, d) preserves n's residue modulo gcd(d, n's modulus).
    // If 64 divides n, mod(n, 16) = 0; if 8 divides n, mod(n, 128) is a multiple of 8.
    if (auto const Divisor = Value->kind() == Kinds::Mod ? literal(Value->args()[1]).value_or(0) : 0; Divisor > 0)
    {
        auto const [Modulus, Residue] = congruenceOf(Value->args()[0], MaxCongruenceDepth);
        if (Modulus % Divisor == 0)
            meet(Interval { floorRemainder(Residue, Divisor), floorRemainder(Residue, Divisor) });
        else if (auto const Common = std::gcd(Modulus, Divisor); Common > 1)
            Result = roundedToResidue(Result, Common, floorRemainder(Residue, Common));
    }
    if (!mLinearForms.empty())
        if (auto const S = scaledForm(Value))
            if (auto const It = mLinearForms.find(S->Form.get()); It != mLinearForms.end())
            {
                auto const& F    = It->second;
                auto const  Low  = S->Scale > 0 ? F.Lower : F.Upper;
                auto const  High = S->Scale > 0 ? F.Upper : F.Lower;
                meet(Interval { plusOpt(timesOpt(S->Scale, Low), S->Constant), plusOpt(timesOpt(S->Scale, High), S->Constant) });
            }
    return Result;
}

/// \details Combine congruences inferred from facts and the atom's definition. If they have no common residue class,
/// the facts are inconsistent for this atom; return the congruence inferred from facts.
std::optional<Reasoner::Congruence> Reasoner::atomCongruence(Expr const Atom, int const Depth) const
{
    auto const Structural = structuralCongruence(Atom, Depth);
    auto const It         = mCongruences.find(Atom.get());
    if (It == mCongruences.end())
        return Structural;
    if (!Structural)
        return It->second;
    if (auto const Common = commonResidueClass(It->second.Modulus, It->second.Residue, Structural->Modulus, Structural->Residue))
        return Congruence { Common->first, Common->second };
    return It->second;
}

std::optional<Reasoner::Congruence> Reasoner::structuralCongruence(Expr const Atom, int const Depth) const
{
    auto const of = [&](Expr const E) { return congruenceOf(E, Depth); };
    switch (Atom->kind())
    {
    case Kinds::ExactDiv:
    case Kinds::FloorDiv:
    case Kinds::CeilDiv:
    {
        // x = m·k + r with d | m: x/d = (m/d)·k + r/d, rounded the same way as the division (r/d exact for exactdiv).
        auto const Divisor = literal(Atom->args()[1]).value_or(0);
        if (Divisor <= 0)
            return std::nullopt;
        auto const C = of(Atom->args()[0]);
        if (C.Modulus % Divisor != 0 || C.Modulus / Divisor <= 1)
            return std::nullopt;
        auto const Modulus = C.Modulus / Divisor;
        switch (Atom->kind())
        {
        case Kinds::ExactDiv:
            if (C.Residue % Divisor != 0)
                return std::nullopt;
            return Congruence { Modulus, C.Residue / Divisor };
        case Kinds::FloorDiv: return Congruence { Modulus, floorDivide(C.Residue, Divisor) };
        default: return Congruence { Modulus, floorRemainder(ceilDivide(C.Residue, Divisor), Modulus) };
        }
    }
    case Kinds::Mod:
    {
        // mod(e, d) = e - d·floordiv(e, d) keeps e's residue modulo every common divisor of d and e's modulus.
        auto const Divisor = literal(Atom->args()[1]).value_or(0);
        if (Divisor <= 0)
            return std::nullopt;
        auto const C       = of(Atom->args()[0]);
        auto const Modulus = std::gcd(C.Modulus, Divisor);
        if (Modulus <= 1)
            return std::nullopt;
        return Congruence { Modulus, floorRemainder(C.Residue, Modulus) };
    }
    case Kinds::Min:
    case Kinds::Max:
    {
        // A min or max is one of its arguments: their common congruence. A literal argument is its own residue.
        std::int64_t Modulus = 0, First = 0;
        bool         Any = false;
        for (auto const A : Atom->args())
        {
            auto const Literal = literal(A);
            auto const C       = Literal ? Congruence { 0, *Literal } : of(A);
            if (C.Modulus == 1)
                return std::nullopt;
            Modulus = std::gcd(Modulus, C.Modulus);
            if (!Any)
                First = C.Residue;
            else if (auto const Difference = minusOpt(C.Residue, First))
                Modulus = std::gcd(Modulus, *Difference);
            else
                return std::nullopt;
            Any = true;
        }
        if (Modulus <= 1)
            return std::nullopt;
        return Congruence { Modulus, floorRemainder(First, Modulus) };
    }
    default: return std::nullopt;
    }
}

Reasoner::Congruence Reasoner::congruenceOf(Expr const Value, int const Depth) const
{
    Term Single {};
    return congruenceOf(linearTermsOf(Value, Single), linearConstantOf(Value), Depth);
}

Reasoner::Congruence Reasoner::congruenceOf(std::span<Term const> const Terms, std::int64_t const Constant, int const Depth) const
{
    // Σ c·t + k ≡ k + Σ c·r (mod gcd of c·m), with t ≡ r (mod m) from the facts, m = 1 for other atoms.
    std::int64_t Modulus = 0, Residue = Constant;
    for (auto const& T : Terms)
    {
        auto const Atom = Depth > 0 ? atomCongruence(T.Operand, Depth - 1) : std::nullopt;
        if (!Atom)
        {
            Modulus = std::gcd(Modulus, T.Coefficient);
            continue;
        }
        auto const Sum      = plusOpt(Residue, timesOpt(T.Coefficient, Atom->Residue));
        auto const Multiple = timesOpt(T.Coefficient, Atom->Modulus);
        if (!Sum || !Multiple)
            return Congruence { 1, 0 };
        Residue = *Sum;
        Modulus = std::gcd(Modulus, *Multiple);
    }
    if (Modulus <= 1)
        return Congruence { 1, 0 };
    return Congruence { Modulus, floorRemainder(Residue, Modulus) };
}

Interval Reasoner::rounded(Interval Value, std::span<Term const> const Terms, std::int64_t const Constant) const
{
    auto const [Modulus, Residue] = congruenceOf(Terms, Constant, MaxCongruenceDepth);
    if (Modulus <= 1)
        return Value;
    return roundedToResidue(Value, Modulus, Residue);
}

Expr Reasoner::valueFormOf(Expr const Value) const
{
    if (auto const It = mValueForms.find(Value.get()); It != mValueForms.end())
        return Expr(It->second);
    auto const Result = valueForm(Value);
    mValueForms.try_emplace(Value.get(), Result.get());
    return Result;
}

Interval Reasoner::combined(Expr const Given) const
{
    if (!Given)    // a failed construction
        return Interval {};
    return memoized(
        mCombined,
        Given.get(),
        [&]
        {
            if (mDefinitions.empty())    // most fact lists define no symbol
                return combinedUncached(Given);
            // The definition form has the value of Given wherever the facts hold and Given is defined. A literal
            // needs no other bound.
            auto const Form = definitionForm(Given);
            if (auto const Literal = literal(Form))
                return Interval { Literal, Literal };
            auto const Bounds = combinedUncached(Given);
            return Form == Given || Bounds.singleValue() ? Bounds : Bounds.meet(combinedUncached(Form));
        }
    );
}

Interval Reasoner::combinedUncached(Expr const Given) const
{
    auto&      Ctx    = mContext;
    auto const Value  = valueFormOf(Given);
    auto       Result = evaluate(Value);
    Term       Single {};
    auto const ValueTerms    = linearTermsOf(Value, Single);
    auto const ValueConstant = linearConstantOf(Value);
    if (ValueTerms.empty())
        return Result;

    // The facts that share an atom with the expression, then the definitions of its rounding atoms.
    std::vector<std::size_t> Indices;
    for (auto const& T : ValueTerms)
        if (auto const It = mFactsByAtom.find(T.Operand.get()); It != mFactsByAtom.end())
            Indices.insert(Indices.end(), It->second.begin(), It->second.end());
    std::ranges::sort(Indices);
    Indices.erase(std::unique(Indices.begin(), Indices.end()), Indices.end());
    std::vector<Linear> Definitions;
    for (auto const& T : ValueTerms)
    {
        {
            for (auto& D : definitionsOf(T.Operand))
                Definitions.push_back(std::move(D));
            // A remainder by a symbolic divisor of known sign: 0 <= r <= d - 1 for d >= 1, d + 1 <= r <= 0 for d <= -1.
            if (T.Operand->kind() == Kinds::Mod && T.Operand->args()[1]->kind() != Kinds::Const)
            {
                auto const Divisor     = T.Operand->args()[1];
                auto const DivisorSign = divisorSigns(evaluate(Divisor));
                auto const DivisorForm = linearOf(Divisor);
                auto const bound       = [&](std::int64_t const Sign)    // Sign·(r - d) + 1 <= 0, unless it leaves int64
                {
                    auto const Constant = plusOpt(1, -Sign * DivisorForm.Constant);
                    if (!Constant)
                        return;
                    Linear F { *Constant, { Term { Sign, T.Operand } } };
                    for (auto const& U : DivisorForm.Terms)
                        F.Terms.push_back(Term { -Sign * U.Coefficient, U.Operand });
                    Definitions.push_back(std::move(F));
                };
                // -Sign·r <= 0 and Sign·(r - d) + 1 <= 0
                if (DivisorSign == DivisorSigns::Positive || DivisorSign == DivisorSigns::Negative)
                {
                    std::int64_t const Sign = DivisorSign == DivisorSigns::Positive ? 1 : -1;
                    Definitions.push_back(Linear { 0, { Term { -Sign, T.Operand } } });
                    bound(Sign);
                }
            }
            // A product d·q of a quotient q of e by a positive symbolic d: d·q <= e <= d·q + d - 1 for floor,
            // d·q - d + 1 <= e <= d·q for ceiling, d·q = e for an exact division.
            if (auto const Quotient = quotientAndDivisor(T.Operand);
                Quotient && divisorSigns(evaluate(Quotient->second)) == DivisorSigns::Positive)
            {
                auto const [Q, D] = *Quotient;
                auto const E      = linearOf(Q->args()[0]);
                // Sign·(d·q - e) + DivisorScale·d + Constant <= 0, unless its constant leaves int64
                auto const fact = [&](std::int64_t const Sign, std::int64_t const DivisorScale, std::int64_t const Constant)
                {
                    auto F = dividendFact(E, Sign, Term { 1, T.Operand }, Constant);
                    if (!F)
                        return;
                    if (DivisorScale != 0)
                        F->Terms.push_back(Term { DivisorScale, D });
                    Definitions.push_back(std::move(*F));
                };
                switch (Q->kind())
                {
                case Kinds::FloorDiv:
                    fact(1, 0, 0);
                    fact(-1, -1, 1);
                    break;
                case Kinds::CeilDiv:
                    fact(-1, 0, 0);
                    fact(1, -1, 1);
                    break;
                default:
                    fact(1, 0, 0);
                    fact(-1, 0, 0);
                    break;
                }
            }
        }
    }

    // With f <= 0 sharing atom t (coefficient c in the expression v, a in f): α·v - β·f cancels t for α = |a|/g,
    // β = |c|/g when c and a have the same sign, and α·v = W + β·f <= W bounds v above; with opposite signs,
    // α·v + β·f cancels t and α·v = W - β·f >= W bounds v below.
    std::vector<Term> Terms;
    auto const        combine = [&](std::int64_t const FConstant, std::span<Term const> const FTerms)
    {
        for (auto const& T : ValueTerms)
        {
            auto const It = std::ranges::find_if(FTerms, [&](Term const& U) { return U.Operand == T.Operand; });
            if (It == FTerms.end())
                continue;
            auto const Gcd   = std::gcd(T.Coefficient, It->Coefficient);
            auto const Alpha = (It->Coefficient < 0 ? -It->Coefficient : It->Coefficient) / Gcd;
            auto const Beta  = (T.Coefficient < 0 ? -T.Coefficient : T.Coefficient) / Gcd;
            bool const Above = (T.Coefficient > 0) == (It->Coefficient > 0);
            // A combination whose coefficients leave int64 bounds nothing.
            bool Overflow = false;
            Terms.clear();
            auto const push = [&](OptInt const Coefficient, Expr const Operand)
            {
                Overflow = Overflow || !Coefficient;
                Terms.push_back(Term { Coefficient.value_or(0), Operand });
            };
            for (auto const& U : ValueTerms)
                push(timesOpt(Alpha, U.Coefficient), U.Operand);
            for (auto const& U : FTerms)
                push(timesOpt(Above ? -Beta : Beta, U.Coefficient), U.Operand);
            auto const Constant = plusOpt(timesOpt(Alpha, ValueConstant), timesOpt(Above ? -Beta : Beta, FConstant));
            auto const W        = (Overflow || !Constant) ? Interval {} : evaluate(add(Ctx, Terms, *Constant));
            if (Above && W.Upper)
            {
                auto const Upper = floorDivide(*W.Upper, Alpha);
                Result.Upper     = Result.Upper ? std::min(*Result.Upper, Upper) : Upper;
            }
            if (!Above && W.Lower)
            {
                auto const Lower = ceilDivide(*W.Lower, Alpha);
                Result.Lower     = Result.Lower ? std::max(*Result.Lower, Lower) : Lower;
            }
        }
    };
    // The facts first, then the definitions; facts are read in place, as nothing changes them during the query.
    for (auto const I : std::span(Indices).first(std::min(Indices.size(), MaxCombinedFacts)))
        combine(mLinear[I].Constant, mLinear[I].Terms);
    for (auto const& D : Definitions)
        combine(D.Constant, D.Terms);
    return rounded(Result, ValueTerms, ValueConstant);
}

Expr Reasoner::simplify(Expr const Value, Efforts const E) const
{
    assert(Value && &Value->context() == &mContext && "a question about a null expression or one from another context");
    std::lock_guard const Lock(mMutex);
    return simplifyLocked(Value, E);
}

Expr Reasoner::simplifyLocked(Expr const Value, Efforts const E) const
{
    ResimplificationDepth Reached { 0, true };
    return simplifyAt(Value, E, 0, Reached);
}

detail::NodeMap<Reasoner::Simplified>& Reasoner::simplifiedCache(Efforts const E) const
{
    switch (E)
    {
    case Efforts::Low: return mSimplifiedLow;
    case Efforts::Medium: return mSimplifiedMedium;
    }
    std::unreachable();
}

/// \brief \c simplifyLocked at re-simplification depth \p Depth; adds the depth the computation reaches to \p Reached.
Expr Reasoner::simplifyAt(Expr const Value, Efforts const E, int const Depth, ResimplificationDepth& Reached) const
{
    if (mContradictory)
        return Value;
    // Medium differs from Low only in pruning min and max, so a value without them takes the Low result.
    if (E == Efforts::Medium && !firstMinOrMax(Value))
        return simplifyAt(Value, Efforts::Low, Depth, Reached);
    auto const include = [&](ResimplificationDepth const& Nested)
    {
        Reached.Deepest  = std::max(Reached.Deepest, Nested.Deepest);
        Reached.Complete = Reached.Complete && Nested.Complete;
    };
    // A cached result that needed k re-simplifications is reusable at depth d if d + k <= MaxResimplifications.
    // Otherwise recompute it with the remaining budget.
    auto& Cache = simplifiedCache(E);
    if (auto const It = Cache.find(Value.get()); It != Cache.end() && Depth + It->second.Levels <= MaxResimplifications)
    {
        include({ Depth + It->second.Levels, true });
        return Expr(It->second.Result);
    }
    ResimplificationDepth Own { Depth, true };
    auto const            Rewritten = simplifyUncached(Value, E, Depth, Own);
    auto                  Result    = Rewritten ? Rewritten : Value;    // a rewrite that fails is not made
    // A rewrite builds nodes whose operands were not simplified: simplify the result again, a bounded number of times.
    if (Result != Value && Depth < MaxResimplifications)
        Result = simplifyAt(Result, E, Depth + 1, Own);
    else if (Result != Value)
        Own.Complete = false;
    // A result the limit cut short holds only at this depth, so only complete results are cached.
    if (Own.Complete)
        Cache.try_emplace(Value.get(), Simplified { Result.get(), Own.Deepest - Depth });
    include(Own);
    return Result;
}

bool Reasoner::isLessEqual(Expr const X, Expr const Y, int const Depth) const
{
    auto const Difference = combined(sub(X, Y));
    if (Difference.Upper && *Difference.Upper <= 0)
        return true;
    if (Depth == 0)
        return false;
    // X <= min(ys) iff X <= each y; max(xs) <= Y iff each x <= Y; min(xs) <= Y if some x <= Y; X <= max(ys) if X <= some y.
    auto const every = [&](std::span<Expr const> Args, bool const Left)
    { return std::ranges::all_of(Args, [&](Expr const A) { return Left ? isLessEqual(A, Y, Depth - 1) : isLessEqual(X, A, Depth - 1); }); };
    auto const some = [&](std::span<Expr const> Args, bool const Left)
    { return std::ranges::any_of(Args, [&](Expr const A) { return Left ? isLessEqual(A, Y, Depth - 1) : isLessEqual(X, A, Depth - 1); }); };
    if (Y->kind() == Kinds::Min && every(Y->args(), false))
        return true;
    if (X->kind() == Kinds::Max && every(X->args(), true))
        return true;
    if (X->kind() == Kinds::Min && some(X->args(), true))
        return true;
    return Y->kind() == Kinds::Max && some(Y->args(), false);
}

bool Reasoner::isProvenLessEqual(Expr const X, Expr const Y) const
{
    auto const Question = relation(Comparisons::LessEqual, X, Y);
    if (auto const* Truth = std::get_if<bool>(&Question))
        return *Truth;
    auto const& R = std::get<Relation>(Question);
    // The case splits need a min or max in X - Y to split on.
    if (!R.Value || !firstMinOrMax(valueFormOf(R.Value)))
        return false;
    if (auto const It = mProvenLessEqual.find(R.Value.get()); It != mProvenLessEqual.end())
        return It->second;
    // The proof simplifies from re-simplification depth 0, so its answer does not depend on the simplification that asks.
    auto const Proven = proveBySplitsAtLow(R, MaxProofSplits) == ProofResults::True;
    mProvenLessEqual.try_emplace(R.Value.get(), Proven);
    return Proven;
}

Expr Reasoner::simplifyUncached(Expr const Value, Efforts const E, int const Depth, ResimplificationDepth& Reached) const
{
    auto& Ctx = mContext;
    // Simplify operands at the current depth, then rebuild the expression to normalize the result. For floor division
    // and remainder, reuse the simplified operands in the rebuild and in the check of the original operands below.
    // The cache skips results cut short by the re-simplification limit, so a second lookup can repeat that work.
    bool const          IsDivision = Value->kind() == Kinds::FloorDiv || Value->kind() == Kinds::Mod;
    std::array<Expr, 2> SimplifiedOperands;
    if (IsDivision)
        SimplifiedOperands = { simplifyAt(Value->args()[0], E, Depth, Reached), simplifyAt(Value->args()[1], E, Depth, Reached) };
    auto const simplified = [&](Expr const Operand)
    {
        if (IsDivision)
            return SimplifiedOperands[Operand == Value->args()[0] ? 0 : 1];
        return simplifyAt(Operand, E, Depth, Reached);
    };
    auto const Rebuilt = rebuilt(Value, simplified);
    if (!Rebuilt)    // a rebuild that fails is not made
        return Value;
    if (Rebuilt->kind() == Kinds::Const)
        return Rebuilt;

    // A sum is bounded through the facts and definitions it shares atoms with, an atom by its interval.
    auto const Bounds = Rebuilt->kind() == Kinds::Add ? combined(Rebuilt) : evaluate(Rebuilt);
    if (auto const Single = Bounds.singleValue())
        return constant(Ctx, *Single);
    // A dividend in [0, divisor) for a positive symbolic divisor: the quotient is 0 and the remainder the dividend.
    // Each span contains forms of the same operand, with equal values wherever the facts hold and the division is
    // defined. Use any of those forms to prove divisor >= 1, dividend >= 0 and dividend - divisor <= -1.
    auto const isBelowPositiveDivisor = [&](std::span<Expr const> const Dividends, std::span<Expr const> const Divisors)
    {
        auto const isAtLeast = [&](std::int64_t const Bound)
        {
            return [&, Bound](Expr const X)
            {
                auto const Range = combined(X);
                return Range.Lower && *Range.Lower >= Bound;
            };
        };
        auto const isBelowDivisor = [&](Expr const Dividend)
        {
            auto const isBelow = [&](Expr const Divisor)
            {
                auto const Difference = combined(sub(Dividend, Divisor));
                return Difference.Upper && *Difference.Upper < 0;
            };
            return std::ranges::any_of(Divisors, isBelow);
        };
        // The positivity check usually fails, so run it first. Build the differences once both lower bounds hold.
        return std::ranges::any_of(Divisors, isAtLeast(1)) && std::ranges::any_of(Dividends, isAtLeast(0))
               && std::ranges::any_of(Dividends, isBelowDivisor);
    };
    // Check the rebuilt division using only its own operands.
    if ((Rebuilt->kind() == Kinds::FloorDiv || Rebuilt->kind() == Kinds::Mod) && Rebuilt->args()[1]->kind() != Kinds::Const
        && isBelowPositiveDivisor(Rebuilt->args().first(1), Rebuilt->args().subspan(1)))
        return Rebuilt->kind() == Kinds::FloorDiv ? constant(Ctx, 0) : Rebuilt->args()[0];
    // Check both forms of each input operand. They have the same value wherever the facts hold and the operand
    // is defined. Keep the original form because simplification can remove an atom that a fact bounds. Construction
    // can change the operands after simplification, for example by rewriting floordiv(2*x, 2*d) to floordiv(x, d).
    // Return the simplified input dividend for a remainder.
    if (IsDivision && Value != Rebuilt && Value->args()[1]->kind() != Kinds::Const)
    {
        std::array const Dividends { Value->args()[0], SimplifiedOperands[0] };
        std::array const Divisors { Value->args()[1], SimplifiedOperands[1] };
        auto const       distinct = [](std::array<Expr, 2> const& Forms) { return std::span(Forms).first(Forms[0] == Forms[1] ? 1 : 2); };
        if (isBelowPositiveDivisor(distinct(Dividends), distinct(Divisors)))
            return Value->kind() == Kinds::FloorDiv ? constant(Ctx, 0) : Dividends[1];
    }
    switch (Rebuilt->kind())
    {
    case Kinds::Mod:
        if (auto const Remainder = rewrittenRemainder(Rebuilt))
            return *Remainder;
        break;
    case Kinds::Min:
    case Kinds::Max:
    {
        // Remove an argument when a retained argument is provably <= it (min) or >= it (max).
        // Compare only with retained arguments: isLessEqual is not transitive, so comparisons with removed arguments
        // could remove every argument in a cycle of equal values under the facts. For proven equal arguments, retain
        // the first. At Medium, inconclusive bounds lead to case splits (isProvenLessEqual).
        bool const        IsMin = Rebuilt->kind() == Kinds::Min;
        auto const        Args  = Rebuilt->args();
        std::vector<Expr> Kept;
        auto const        lessEqualAt = [&](Expr const X, Expr const Y)
        { return isLessEqual(X, Y, MaxPruningDepth) || (E == Efforts::Medium && isProvenLessEqual(X, Y)); };
        auto const makesRedundant = [&](Expr const A, Expr const B) { return IsMin ? lessEqualAt(A, B) : lessEqualAt(B, A); };
        for (auto const Arg : Args)
        {
            if (std::ranges::any_of(Kept, [&](Expr const K) { return makesRedundant(K, Arg); }))
                continue;
            std::erase_if(Kept, [&](Expr const K) { return makesRedundant(Arg, K); });
            Kept.push_back(Arg);
        }
        if (Kept.size() < Args.size() && !Kept.empty())
            if (auto const Pruned = IsMin ? min(Kept) : max(Kept))
                return Pruned;
        break;
    }
    case Kinds::TruncDiv:
    {
        // Truncation is a floor for a nonnegative dividend and a ceiling for a nonpositive one.
        auto const Divisor = literal(Rebuilt->args()[1]).value_or(0);
        if (Divisor <= 0)
            break;
        auto const DividendRange = combined(Rebuilt->args()[0]);
        auto const Rounded       = (DividendRange.Lower && *DividendRange.Lower >= 0)   ? floorDiv(Rebuilt->args()[0], Rebuilt->args()[1])
                                   : (DividendRange.Upper && *DividendRange.Upper <= 0) ? ceilDiv(Rebuilt->args()[0], Rebuilt->args()[1])
                                                                                        : Expr {};
        if (Rounded)
            return Rounded;
        break;
    }
    case Kinds::Add:
    {
        // A multiple of a rounded quotient whose dividend has a known remainder r: c·floordiv(e, d) = (c/d)·(e - r) and
        // c·ceildiv(e, d) = (c/d)·(e - r) + c·[r > 0] for d | c. No division remains, so nothing becomes undefined.
        std::vector<Term> Terms;
        OptInt            Constant = Rebuilt->value();
        bool              Changed  = false;
        bool              Overflow = false;
        for (auto const& T : Rebuilt->terms())
        {
            auto const Q       = T.Operand;
            auto const Divisor = Q->kind() == Kinds::FloorDiv || Q->kind() == Kinds::CeilDiv ? literal(Q->args()[1]).value_or(0) : 0;
            if (Divisor > 0 && T.Coefficient % Divisor == 0)
            {
                auto const Dividend = linearOf(Q->args()[0]);
                auto const C        = congruenceOf(Dividend.Terms, Dividend.Constant, MaxCongruenceDepth);
                if (C.Modulus % Divisor == 0)
                {
                    auto const Remainder = floorRemainder(C.Residue, Divisor);
                    auto const Factor    = T.Coefficient / Divisor;
                    for (auto const& U : Dividend.Terms)
                    {
                        auto const Coefficient = timesOpt(Factor, U.Coefficient);
                        Overflow               = Overflow || !Coefficient;
                        Terms.push_back(Term { Coefficient.value_or(0), U.Operand });
                    }
                    Constant = plusOpt(Constant, timesOpt(Factor, minusOpt(Dividend.Constant, Remainder)));
                    if (Q->kind() == Kinds::CeilDiv && Remainder > 0)
                        Constant = plusOpt(Constant, T.Coefficient);
                    Changed = true;
                    continue;
                }
            }
            Terms.push_back(T);
        }
        // A rewrite that fails is not made.
        if (Changed && !Overflow && Constant)
            if (auto const Expanded = add(Ctx, Terms, *Constant))
                return Expanded;
        break;
    }
    case Kinds::Abs:
    {
        auto const ArgumentRange = combined(Rebuilt->args()[0]);
        if (ArgumentRange.Lower && *ArgumentRange.Lower >= 0)
            return Rebuilt->args()[0];
        if (ArgumentRange.Upper && *ArgumentRange.Upper <= 0)
            if (auto const Negated = neg(Rebuilt->args()[0]))
                return Negated;
        break;
    }
    default: break;
    }
    return Rebuilt;
}

/// \details Require a symbolic divisor's interval to exclude 0: the remainder records that its divisor is nonzero, and
/// the rewritten sum would not. Under `0 <= s <= 128`, `mod(-1, s)` stays, so `min(0, mod(-1, s))` is 0; `s - 1`
/// would give -1 at s = 0.
std::optional<Expr> Reasoner::remainderWithFixedQuotient(Expr const Remainder) const
{
    auto const Dividend = Remainder->args()[0];
    auto const Divisor  = Remainder->args()[1];
    if (auto const C = literal(Divisor))
        return *C > 0 ? remainderFromBounds(Dividend, *C, combined(Dividend)) : std::nullopt;
    auto const DivisorRange = combined(Divisor);
    if (!(DivisorRange.Lower && *DivisorRange.Lower > 0) && !(DivisorRange.Upper && *DivisorRange.Upper < 0))
        return std::nullopt;
    auto const Quotient = symbolicDivisorQuotientBounds(Kinds::FloorDiv, combined(Dividend), DivisorRange);
    if (!Quotient.Lower || !Quotient.Upper || *Quotient.Lower != *Quotient.Upper)
        return std::nullopt;
    if (auto const Result = sub(Dividend, scale(*Quotient.Lower, Divisor)))    // null on overflow
        return Result;
    return std::nullopt;
}

/// \details For dividend A + k, let G = gcd(C, m), where C is the positive literal divisor and the facts imply
/// A ≡ 0 (mod m). If 0 < k < G, rewrite `mod(A + k, C)` as `mod(A, C) + k`: mod(A, C) lies in [0, C - G].
/// For example, under `0 == mod(t, 128)`, `mod(t + 127, 512)` becomes `mod(t, 512) + 127`.
/// Keep k >= G unchanged; extracting only part of k would enlarge the expression.
std::optional<Expr> Reasoner::extractRemainderConstant(Expr const Remainder) const
{
    auto const Divisor = literal(Remainder->args()[1]).value_or(0);
    auto const L       = linearOf(Remainder->args()[0]);
    if (Divisor <= 0 || L.Constant <= 0 || L.Terms.empty())
        return std::nullopt;
    auto const [Modulus, Residue] = congruenceOf(L.Terms, 0, MaxCongruenceDepth);
    auto const G                  = std::gcd(Modulus, Divisor);
    if (Residue % G != 0 || L.Constant >= G)
        return std::nullopt;
    auto& Ctx = mContext;
    if (auto const Result = add(mod(add(Ctx, L.Terms), Remainder->args()[1]), constant(Ctx, L.Constant)))
        return Result;
    return std::nullopt;
}

std::optional<Expr> Reasoner::rewrittenRemainder(Expr const Remainder) const
{
    if (auto const Result = remainderWithFixedQuotient(Remainder))
        return Result;
    return extractRemainderConstant(Remainder);
}

Expr Reasoner::canonical(Expr const Value, Efforts const E) const
{
    auto& Ctx = mContext;
    assert(Value && &Value->context() == &mContext && "a question about a null expression or one from another context");
    std::lock_guard const Lock(mMutex);
    auto const            Simplified = simplifyLocked(Value, E);
    if (mContradictory || Simplified->kind() == Kinds::Const)
        return Simplified;
    // Writing ceilings as floors may produce a literal during construction.
    if (auto const Literal = literal(valueFormOf(Simplified)))
        return constant(Ctx, *Literal);
    // Run the projection only when the Low bounds leave a few candidate values, as for static sizes and offsets in a
    // loop that runs once. Case splits are left out: they would take most of canonical's time and rarely give a literal.
    // The candidates are the values of the expression's residue class: `8*min(1, n)` in [-1008, 8] has 128.
    auto const LowBounds = combined(Simplified);
    auto const Width     = minusOpt(LowBounds.Upper, LowBounds.Lower);
    if (!Width)
        return Simplified;
    if (*Width > MaxCanonicalLowBoundsWidth)
    {
        auto const Form    = linearOf(Simplified);
        auto const Modulus = congruenceOf(Form.Terms, Form.Constant, MaxCongruenceDepth).Modulus;
        if (*Width / Modulus > MaxCanonicalLowBoundsWidth)
            return Simplified;
    }
    if (auto const Single = rangeLocked(Simplified, E, 0).singleValue())
        return constant(Ctx, *Single);
    return Simplified;
}

Interval Reasoner::range(Expr const Value, Efforts const E) const
{
    assert(Value && &Value->context() == &mContext && "a question about a null expression or one from another context");
    std::lock_guard const Lock(mMutex);
    return rangeLocked(Value, E, MaxRangeSplits);
}

Interval Reasoner::rangeLocked(Expr const Value, Efforts const E, int const Splits) const
{
    if (mContradictory)
        return Interval {};
    // An empty interval means the facts have no solution, which preparation did not detect. It decides nothing beyond
    // the Low bounds, so a Medium answer is never weaker than the Low answer.
    auto const Simplified = simplifyLocked(Value, Efforts::Low);
    auto const LowBounds  = combined(Simplified);
    if (LowBounds.isEmpty())
        return Interval {};
    if (E == Efforts::Low)
        return LowBounds;
    auto const Bounds = rangeWithSplits(Simplified, Splits);
    return Bounds.isEmpty() ? LowBounds : Bounds;
}

/// The first atom \p isMatch accepts, breadth-first from \p Value's atoms through their operands and the facts near them.
template<typename MatchFn>
std::optional<Expr> Reasoner::firstConnectedAtom(Expr const Value, MatchFn const& isMatch) const
{
    std::vector<Expr>               Atoms;
    std::unordered_set<Node const*> Seen;
    std::vector<bool>               FactUsed(mLinear.size(), false);
    auto const                      push = [&](Expr const A)
    {
        if (Seen.insert(A.get()).second)
            Atoms.push_back(A);
    };
    for (auto const& T : linearOf(Value).Terms)
        push(T.Operand);
    for (std::size_t i = 0; i < Atoms.size() && i < MaxConnectedAtoms; ++i)
    {
        auto const Atom = Atoms[i];
        if (isMatch(Atom))
            return Atom;
        for (auto const Arg : Atom->args())
            for (auto const& T : linearOf(Arg).Terms)
                push(T.Operand);
        for (auto const& T : Atom->terms())
            push(T.Operand);
        if (auto const It = mFactsByContainedAtom.find(Atom.get()); It != mFactsByContainedAtom.end())
            for (auto const F : It->second)
                if (!FactUsed[F])
                {
                    FactUsed[F] = true;
                    for (auto const& T : mLinear[F].Terms)
                        push(T.Operand);
                }
    }
    return std::nullopt;
}

std::optional<Expr> Reasoner::splitCandidate(Expr const Value) const
{
    if (auto const Own = firstMinOrMax(Value))
        return Own;
    return firstConnectedAtom(Value, [](Expr const Atom) { return Atom->kind() == Kinds::Min || Atom->kind() == Kinds::Max; });
}

std::optional<Expr> Reasoner::enumerationCandidate(Expr const Value) const
{
    return firstConnectedAtom(
        Value,
        [&](Expr const Atom)
        {
            if (Atom->kind() != Kinds::FloorDiv || literal(Atom->args()[1]).value_or(0) <= 0)
                return false;
            auto const Bounds = evaluate(Atom);
            auto const Width  = minusOpt(Bounds.Upper, Bounds.Lower);
            return Width && *Width > 0 && *Width < MaxEnumeratedValues;
        }
    );
}

Reasoner const& Reasoner::caseReasoner(Expr const Split, std::int64_t const Choice) const
{
    auto& Ctx = mContext;
    // Cases repeat across the questions asked under one fact list: build each once.
    auto& Case = mCases[{ Split.get(), Choice }];
    if (!Case)
    {
        if (Split->kind() == Kinds::Min || Split->kind() == Kinds::Max)
            Case = std::make_unique<Reasoner>(mContext, caseFacts(Split, static_cast<std::size_t>(Choice)));
        else
        {
            auto Facts = mFacts;
            Facts.push_back(relation(Comparisons::Equal, Split, constant(Ctx, Choice)));
            Case = std::make_unique<Reasoner>(mContext, Facts);
        }
    }
    return *Case;
}

std::vector<RelationResult> Reasoner::caseFacts(Expr const Split, std::size_t const Chosen) const
{
    // Replace the min/max with argument Chosen and add inequalities that make it the selected value.
    bool const                  IsMin = Split->kind() == Kinds::Min;
    auto const                  Args  = Split->args();
    std::vector<RelationResult> Facts;
    for (auto const& F : mFacts)
    {
        auto const* R = std::get_if<Relation>(&F);
        if (R == nullptr || !R->Value)
        {
            Facts.push_back(F);
            continue;
        }
        auto const Value = replaced(valueForm(R->Value), Split, Args[Chosen]);
        Facts.push_back(relation(R->Kind, Value));
    }
    for (std::size_t j = 0; j < Args.size(); ++j)
        if (j != Chosen)
            Facts.push_back(relation(Comparisons::LessEqual, IsMin ? Args[Chosen] : Args[j], IsMin ? Args[j] : Args[Chosen]));
    return Facts;
}

namespace
{

/// \brief The value `Constant + Σ coefficient·term` with each term `c·mod(e, d)` for a positive literal `d` written
///        as `c·e - c·d·floor(e/d)`, or \c nullopt when no term is such a remainder.
/// \details `mod(e, d)` is `e - d·floor(e/d)`. Written out, the multiple of `d` shows in the coefficients:
/// `mod(3 + 3a, 4) + a - 3` becomes `4a - 4·floor((3 + 3a)/4)`, which the projection bounds and rounds as a multiple
/// of 4. Terms with one operand are merged. Only the value's own terms are rewritten, not a remainder inside another
/// operand. A literal divisor of a remainder is positive or 0: construction moves a negative sign out. Also returns
/// \c nullopt when a coefficient or the constant leaves the symmetric int64 range, or when the result collects more
/// operands than the projection's \c MaxProjectedAtoms.
/// The rewritten remainder is a variable of the projection only when a collected fact names it. A fact is indexed
/// under the atoms inside its remainders' dividends, up to \c MaxNestedAtomsPerTerm per term
/// (\c mFactsByContainedAtom), so the dividend's atoms collect it, and the remainder's definition ties it to the
/// dividend and the quotient.
std::optional<Linear> withModsAsQuotients(std::span<Term const> const Terms, std::int64_t const Constant)
{
    auto const divisorOf = [](Term const& T) -> OptInt
    {
        if (T.Operand->kind() != Kinds::Mod)
            return std::nullopt;
        auto const Divisor = literal(T.Operand->args()[1]);
        return Divisor && *Divisor > 0 ? Divisor : std::nullopt;
    };
    if (std::ranges::none_of(Terms, [&](Term const& T) { return divisorOf(T).has_value(); }))
        return std::nullopt;
    Linear Result { Constant, {} };
    // Add Scale·Part to Result. Return false when a sum or a product leaves the symmetric range, or when the operands
    // exceed MaxProjectedAtoms.
    auto const add = [&](std::int64_t const Scale, Linear const& Part)
    {
        auto const Shifted = plusOpt(Result.Constant, timesOpt(Scale, Part.Constant));
        if (!Shifted)
            return false;
        Result.Constant = *Shifted;
        for (auto const& T : Part.Terms)
        {
            auto const It    = std::ranges::find(Result.Terms, T.Operand, &Term::Operand);
            auto const Total = plusOpt(It != Result.Terms.end() ? It->Coefficient : 0, timesOpt(Scale, T.Coefficient));
            if (!Total)
                return false;
            if (It != Result.Terms.end())
                It->Coefficient = *Total;
            else if (Result.Terms.size() == MaxProjectedAtoms)
                return false;
            else
                Result.Terms.push_back(Term { *Total, T.Operand });
        }
        return true;
    };
    for (auto const& T : Terms)
    {
        auto const Divisor = divisorOf(T);
        if (!Divisor)
        {
            if (!add(T.Coefficient, Linear { 0, { Term { 1, T.Operand } } }))
                return std::nullopt;
            continue;
        }
        auto const Dividend = T.Operand->args()[0];
        auto const Quotient = floorDiv(Dividend, T.Operand->args()[1]);
        auto const Scaled   = timesOpt(T.Coefficient, Divisor);
        // The symmetric range makes the negation exact
        if (!Quotient || !Scaled || !add(T.Coefficient, linearOf(Dividend)) || !add(-*Scaled, linearOf(Quotient)))
            return std::nullopt;
    }
    std::erase_if(Result.Terms, [](Term const& T) { return T.Coefficient == 0; });
    return Result;
}

}    // namespace

Interval Reasoner::projected(Expr const Given) const
{
    auto const Value = valueFormOf(Given);
    return memoized(mProjected, Value.get(), [&] { return projectedUncached(Value); });
}

Interval Reasoner::projectedUncached(Expr const Value) const
{
    // Variables: 0 is the question's value t, then the atoms it reaches through facts and definitions.
    Term       Single {};
    auto       LinearTerms    = linearTermsOf(Value, Single);
    auto       LinearConstant = linearConstantOf(Value);
    auto const Rewritten      = withModsAsQuotients(LinearTerms, LinearConstant);
    if (Rewritten)
    {
        LinearTerms    = Rewritten->Terms;
        LinearConstant = Rewritten->Constant;
    }
    std::vector<Expr> Atoms;
    auto const        column = [&](Expr const A)
    {
        if (auto const It = std::ranges::find(Atoms, A); It != Atoms.end())
            return static_cast<std::size_t>(It - Atoms.begin()) + 1;
        Atoms.push_back(A);
        return Atoms.size();
    };

    // A coefficient and the variable it multiplies
    struct ColumnTerm
    {
        std::int64_t Coefficient;
        std::size_t  Column;
    };

    // Σ terms + k <= 0 for each constraint, its terms in ConstraintTerms up to End
    struct Constraint
    {
        std::size_t  End;
        std::int64_t Constant;
    };

    std::vector<ColumnTerm> ConstraintTerms;
    std::vector<Constraint> Constraints;
    auto const              constrain = [&](std::span<Term const> const Terms, std::int64_t const Constant)
    {
        for (auto const& T : Terms)
            ConstraintTerms.push_back(ColumnTerm { T.Coefficient, column(T.Operand) });
        Constraints.push_back(Constraint { ConstraintTerms.size(), Constant });
    };
    std::vector<ColumnTerm> ValueTerms;
    for (auto const& T : LinearTerms)
        ValueTerms.push_back(ColumnTerm { T.Coefficient, column(T.Operand) });
    std::vector<bool> FactUsed(mLinear.size(), false);
    for (std::size_t i = 0; i < Atoms.size(); ++i)
    {
        if (Atoms.size() > MaxProjectedAtoms)
            return Interval {};
        auto const Atom   = Atoms[i];
        auto const Bounds = evaluate(Atom);
        if (Bounds.Lower)    // lo - a <= 0
            constrain(std::array { Term { -1, Atom } }, *Bounds.Lower);
        if (Bounds.Upper)    // a - hi <= 0
            constrain(std::array { Term { 1, Atom } }, -*Bounds.Upper);
        for (auto const& D : definitionsOf(Atom))
            constrain(D.Terms, D.Constant);
        if (auto const It = mFactsByContainedAtom.find(Atom.get()); It != mFactsByContainedAtom.end())
            for (auto const F : It->second)
                if (!FactUsed[F])
                {
                    FactUsed[F] = true;
                    constrain(mLinear[F].Terms, mLinear[F].Constant);
                    // One fact can add many atoms; stop before the linear search in column scans them.
                    if (Atoms.size() > MaxProjectedAtoms)
                        return Interval {};
                }
    }

    // An atom with a congruence a ≡ r (mod m) is m·y + r for an integer y: one more variable each, so that tightening
    // also rounds to the residue class.
    std::vector<std::pair<std::size_t, Congruence>> Residues;
    for (std::size_t i = 0; i < Atoms.size(); ++i)
        if (auto const It = mCongruences.find(Atoms[i].get()); It != mCongruences.end())
            Residues.emplace_back(i + 1, It->second);
    std::size_t const         Variables = Atoms.size() + 1 + Residues.size();
    Projection                P(Variables, Constraints.size() + 2 + 2 * Residues.size());
    std::vector<std::int64_t> Row(Variables + 1);    // a coefficient per variable, then the constant
    for (std::size_t k = 0; k < Residues.size(); ++k)
    {
        auto const [Column, C] = Residues[k];
        std::ranges::fill(Row, 0);    // a - m·y - r <= 0 and -(a - m·y - r) <= 0
        Row[Column]               = 1;
        Row[Atoms.size() + 1 + k] = -C.Modulus;
        Row.back()                = -C.Residue;
        P.add(Row);
        for (auto& X : Row)
            X = -X;
        P.add(Row);
    }
    auto const row =
        [&](std::span<ColumnTerm const> const Terms, std::int64_t const Sign, std::int64_t const Constant, std::int64_t const Target)
    {
        std::ranges::fill(Row, 0);
        Row[0] = Target;
        for (auto const& [Coefficient, Column] : Terms)
            Row[Column] += Sign * Coefficient;
        Row.back() = Constant;
        P.add(Row);
    };
    // t = value: t - L <= 0 and L - t <= 0.
    row(ValueTerms, -1, -LinearConstant, 1);
    row(ValueTerms, 1, LinearConstant, -1);
    std::size_t Begin = 0;
    for (auto const [End, Constant] : Constraints)
    {
        row(std::span(ConstraintTerms).subspan(Begin, End - Begin), 1, Constant, 0);
        Begin = End;
    }
    bool       Infeasible = false;
    auto const Bounds     = std::move(P).boundsOf(0, Infeasible);
    if (Infeasible)
        return EmptyInterval;
    if (!Bounds)
        return Interval {};
    return rounded(Interval { Bounds->first, Bounds->second }, LinearTerms, LinearConstant);
}

Interval Reasoner::rangeWithSplits(Expr const Value, int const Splits) const
{
    auto       Result               = combined(Value);
    auto const isEmptyOrSingleValue = [&] { return Result.isEmpty() || Result.singleValue(); };
    if (!isEmptyOrSingleValue())
        Result = Result.meet(projected(Value));
    if (Splits == 0 || isEmptyOrSingleValue())
        return Result;
    auto const Form  = valueFormOf(Value);
    auto const Split = splitCandidate(Form);
    if (!Split || (*Split)->args().size() > MaxSplitArguments)
        return Result;
    // Bound the union of ranges for each selected min/max argument, intersected with the range before splitting.
    auto const              Args = (*Split)->args();
    std::optional<Interval> Union;
    for (std::size_t i = 0; i < Args.size(); ++i)
    {
        auto const& Case = caseReasoner(*Split, static_cast<std::int64_t>(i));
        if (Case.isContradictory())
            continue;
        auto const C = Case.rangeWithSplits(Case.simplifyLocked(replaced(Form, *Split, Args[i]), Efforts::Low), Splits - 1);
        if (C.isEmpty())
            continue;
        Union = Union ? Union->join(C) : C;
    }
    // The cases cover all satisfying assignments. If every case is infeasible, the facts have no solution.
    if (!Union)
        return EmptyInterval;
    return Result.meet(*Union);
}

Signs Reasoner::sign(Expr const Value, Efforts const E) const
{
    assert(Value && &Value->context() == &mContext && "a question about a null expression or one from another context");
    std::lock_guard const Lock(mMutex);
    auto const            B = rangeLocked(Value, E, MaxRangeSplits);
    if (B.singleValue() == 0)
        return Signs::Zero;
    if (B.Upper && *B.Upper < 0)
        return Signs::Negative;
    if (B.Lower && *B.Lower > 0)
        return Signs::Positive;
    if (B.Upper && *B.Upper <= 0)
        return Signs::NonPositive;
    if (B.Lower && *B.Lower >= 0)
        return Signs::NonNegative;
    return Signs::Indeterminate;
}

Tribool Reasoner::prove(RelationResult const& Question, Efforts const E) const
{
    if (auto const* Truth = std::get_if<bool>(&Question))
        return mContradictory ? Tribool { Indeterminate } : Tribool { *Truth };
    auto const& Given = std::get<Relation>(Question);
    // A relation whose construction failed decides nothing.
    if (!Given.Value)
        return Indeterminate;
    assert(&Given.Value->context() == &mContext && "a question from another context");
    std::lock_guard const Lock(mMutex);
    if (mContradictory)
        return Indeterminate;
    auto const Result = E == Efforts::Low ? decide(Given, E) : proveWithSplits(Given, MaxProofSplits);
    // A Vacuous result yields no conclusion, matching contradictions detected during preparation.
    switch (Result)
    {
    case ProofResults::True: return true;
    case ProofResults::False: return false;
    case ProofResults::Indeterminate:
    case ProofResults::Vacuous: break;
    }
    return Indeterminate;
}

Reasoner::ProofResults Reasoner::proveWithSplits(Relation const& Question, int const Splits) const
{
    if (auto const Decided = decide(Question, Efforts::Medium); Decided != ProofResults::Indeterminate)
        return Decided;
    if (Splits == 0)
        return ProofResults::Indeterminate;
    auto const Value = valueFormOf(Question.Value);
    auto const cases = [&](std::vector<std::pair<Reasoner const*, Expr>> const& Cases)
    { return sameInEveryCase(Cases, Question.Kind, Splits - 1, &Reasoner::proveWithSplits); };
    // Split on a min or max: one case per selected argument.
    auto const Split = splitCandidate(Value);
    if (Split && (*Split)->args().size() <= MaxSplitArguments)
    {
        std::vector<std::pair<Reasoner const*, Expr>> Cases;
        for (std::size_t i = 0; i < (*Split)->args().size(); ++i)
            Cases.emplace_back(&caseReasoner(*Split, static_cast<std::int64_t>(i)), replaced(Value, *Split, (*Split)->args()[i]));
        if (auto const Answer = cases(Cases); Answer != ProofResults::Indeterminate)
            return Answer;
    }
    // Split on the value of a floor that takes few values: `floordiv(n + 127, 128) == k` for each k.
    // Only for relations containing a min or max, where enumerating floor values may identify the selected argument.
    if (auto const Quotient = firstMinOrMax(Value) ? enumerationCandidate(Value) : std::nullopt)
    {
        auto const                                    I = evaluate(*Quotient);
        std::vector<std::pair<Reasoner const*, Expr>> Cases;
        for (auto k = *I.Lower;; ++k)    // stops at the upper end, which may be INT64_MAX
        {
            Cases.emplace_back(&caseReasoner(*Quotient, k), Value);
            if (k == *I.Upper)
                break;
        }
        return cases(Cases);
    }
    return ProofResults::Indeterminate;
}

/// Splits on the relation's first min or max, or on the first one among the atoms the facts connect to it, and bounds
/// each case at Low: the prover behind Medium's min and max pruning.
Reasoner::ProofResults Reasoner::proveBySplitsAtLow(Relation const& Question, int const Splits) const
{
    if (auto const Decided = decide(Question, Efforts::Low); Decided != ProofResults::Indeterminate)
        return Decided;
    if (Splits == 0)
        return ProofResults::Indeterminate;
    auto const Value = valueFormOf(Question.Value);
    auto const Split = splitCandidate(Value);
    if (!Split || (*Split)->args().size() > MaxSplitArguments)
        return ProofResults::Indeterminate;
    std::vector<std::pair<Reasoner const*, Expr>> Cases;
    for (std::size_t i = 0; i < (*Split)->args().size(); ++i)
        Cases.emplace_back(&caseReasoner(*Split, static_cast<std::int64_t>(i)), replaced(Value, *Split, (*Split)->args()[i]));
    return sameInEveryCase(Cases, Question.Kind, Splits - 1, &Reasoner::proveBySplitsAtLow);
}

Reasoner::ProofResults Reasoner::sameInEveryCase(
    std::span<std::pair<Reasoner const*, Expr> const> const Cases, Relations const Kind, int const Splits, Prover const Prove
) const
{
    // Every feasible case must establish the same truth value. If all cases are infeasible, the facts have no
    // satisfying assignment because the cases cover every solution.
    auto Answer = ProofResults::Vacuous;
    for (auto const& [CaseReasoner, CaseValue] : Cases)
    {
        auto const& Case = *CaseReasoner;
        if (Case.isContradictory())
            continue;
        auto const CaseRelation = relation(Kind, CaseValue);
        auto       CaseAnswer   = ProofResults::Indeterminate;
        if (auto const* Truth = std::get_if<bool>(&CaseRelation))
            CaseAnswer = *Truth ? ProofResults::True : ProofResults::False;
        else if (std::get<Relation>(CaseRelation).Value)    // a case whose relation fails decides nothing
            CaseAnswer = (Case.*Prove)(std::get<Relation>(CaseRelation), Splits);
        if (CaseAnswer == ProofResults::Vacuous)
            continue;
        if (CaseAnswer == ProofResults::Indeterminate || (Answer != ProofResults::Vacuous && Answer != CaseAnswer))
            return ProofResults::Indeterminate;
        Answer = CaseAnswer;
    }
    return Answer;
}

Reasoner::ProofResults Reasoner::decide(Relation const& Question, Efforts const E) const
{
    if (mContradictory)
        return ProofResults::Vacuous;
    // Construction can decide the relation on the value form, as preparation decides facts on theirs.
    auto const Form = valueFormOf(Question.Value);
    if (Form && Form != Question.Value)
        if (auto const Normal = relation(Question.Kind, Form); auto const* Truth = std::get_if<bool>(&Normal))
            return *Truth ? ProofResults::True : ProofResults::False;
    // Without range splits: the relation splits on its own min/max (proveWithSplits). The projection runs only at Medium
    // and only when the Low bounds do not decide.
    auto const Value         = simplifyLocked(Question.Value, Efforts::Low);
    auto       I             = combined(Value);
    bool const NonzeroByFact = Question.Kind != Relations::LessEqual && !mNotEqual.empty()
                               && std::ranges::binary_search(mNotEqual, notEqualForm(Form), structurallyLess);
    auto const classify      = [&]
    {
        switch (Question.Kind)
        {
        case Relations::LessEqual:
            if (I.Upper && *I.Upper <= 0)
                return ProofResults::True;
            if (I.Lower && *I.Lower > 0)
                return ProofResults::False;
            return ProofResults::Indeterminate;
        case Relations::Equal:
        case Relations::NotEqual:
        {
            bool const Zero    = I.singleValue() == 0;
            bool const Nonzero = (I.Lower && *I.Lower > 0) || (I.Upper && *I.Upper < 0) || NonzeroByFact;
            if (!Zero && !Nonzero)
                return ProofResults::Indeterminate;
            return (Question.Kind == Relations::Equal) == Zero ? ProofResults::True : ProofResults::False;
        }
        }
        return ProofResults::Indeterminate;
    };
    // Simplification can remove an atom that a fact bounds.
    if (Question.Value != Value && classify() == ProofResults::Indeterminate)
        I = I.meet(combined(Question.Value));
    if (E == Efforts::Medium && classify() == ProofResults::Indeterminate)
        I = I.meet(projected(Value));
    if (I.isEmpty())
        return ProofResults::Vacuous;
    return classify();
}

}    // namespace musym::core
