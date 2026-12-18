// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_set>
#include <vector>

#include "musym/core/Expr.hpp"
#include "musym/core/NodeMap.hpp"
#include "musym/core/Pinned.hpp"
#include "musym/core/Relation.hpp"
#include "musym/core/Tribool.hpp"

namespace musym::core
{

/// \brief Sign classifications returned by a query; \c Indeterminate means no sign was established.
enum class Signs : std::uint8_t
{
    Negative,
    NonPositive,
    Zero,
    NonNegative,
    Positive,
    Indeterminate,
};

/// \brief The reasoning methods available to a query.
enum class Efforts : std::uint8_t
{
    Low,       ///< Bounds over intervals, linear facts, congruences and one-step combination only.
    Medium,    ///< Also Fourier–Motzkin projection and case splits when the \c Low bounds do not decide.
};

/// \brief Answers range, sign and relation queries under a conjunction of facts over integer symbols.
/// \details Preparation represents each fact as a constant plus a linear combination of atoms. An atom is a symbol or
/// a node that the linear form does not decompose, such as `floordiv(n, 32)` or `min(128, n - 128·i)`. Preparation derives
/// equivalent linear facts from floor or ceiling divisions by literals, lower bounds on min, and upper bounds on max.
/// For example, `i + 1 <= floordiv(n, 32)` becomes `32·i + 32 <= n`. It then narrows each atom's interval using the
/// linear facts until the bounds stop changing (a fixed point), or until 8 rounds have run. Rounds visit the facts in
/// structural order (\c compare orders symbols by name), followed by derived and restated facts in insertion order.
/// Renaming symbols can therefore change bounds or proof results.
/// For facts and disequalities containing a remainder, floor quotient or product, preparation also substitutes fixed
/// symbol values and rewrites remainders as \c simplify rewrites a query. Under `len == 1`, the fact
/// `c <= floordiv(i + len, 128)` then also bounds `floordiv(i + 1, 128)`. Under `x == 1`, the fact `x*y >= 11`
/// then also bounds `y`. Symbols that the rewritten facts fix are substituted in turn.
///
/// An equality such as `s == a*b` defines `s` as `a*b`. Replacing each defined symbol in an expression with its
/// definition gives the *definition form*. Both forms have the same value wherever the facts hold and the expression
/// is defined.
///
/// Preparation considers product equalities in structural order until 16 definitions have been recorded.
/// After substitution, a nonzero literal equated to zero signals a contradiction. If a product remains, preparation
/// chooses the first undefined symbol in structural order with coefficient 1 or -1 that occurs in no other term.
/// Definitions can chain. For example, `a == b*c` and `b == d*e` define `a` as `c*d*e`.
///
/// A query uses these steps:
/// 1. \c simplify rewrites its expression under the facts.
/// 2. Interval evaluation bounds the expression using atom intervals, bounds on linear forms, common factors of a
///    sum, and congruences (remainder constraints such as `mod(n, 16) == 0`).
/// 3. A linear expression is combined with each fact or definition of a rounding atom that shares an atom with it, such
///    as `16·q - 15 <= e <= 16·q` for `q = ceildiv(e, 16)`. Adding the multiple that cancels the shared atom leaves an
///    expression whose interval yields a bound on the queried expression.
/// 4. At \c Efforts::Medium, when these bounds do not decide the query, Fourier–Motzkin elimination with integer
///    tightening projects the facts, definitions and intervals connected to it onto its value. A projection with more
///    than 48 atoms, or an elimination step that would build more than 512 constraints, gives no bound, so adding a
///    fact connected to the query can weaken a \c Medium answer. Projection does not add a defining constraint for a
///    remainder by a symbolic divisor: it bounds `mod(y, n)` using its interval, without relating it to `n - 1`.
///    Case splits follow for \c prove and \c range.
///
/// If an expression contains both a defined symbol and a product, quotient or remainder, steps 2 and 3 bound
/// both forms and intersect their intervals. Linear facts relate a symbol to its definition only as terms of a
/// sum. For example, `s == a*b` alone gives no linear relation between the atom `floordiv(s, a)` and `b`, but
/// the definition form of `floordiv(s, a) - b` is 0. Step 4 projects the original expression.
///
/// Atoms are matched as nodes, and `exactdiv(e, d)` and `exactdiv(-e, d)` are unrelated atoms. Under the fact
/// `exactdiv(y, 2) == 1`, `exactdiv(y, 2)` has the range `[-inf, 1]` and `exactdiv(y, 2) == 1` is undecided.
///
/// At \c Low, step 4 is skipped and \c simplify makes no case splits.
/// \c Medium preserves \c Low range, sign and proof conclusions. However, \c simplify and \c canonical can lose a
/// bound when a Medium-only min/max rewrite changes an expression whose original form is bounded by a fact.
/// Argument removal at either effort can similarly lose bounds: under `x <= 4` and `c + min(4, x) == 5`,
/// `c + min(4, x)` simplifies to `c + x` at both efforts, without retaining the single-value bound of 5.
/// Queries at one effort do not change answers at the other.
///
/// Every answer holds at each assignment where all facts are defined and true: a range contains every value the
/// expression takes there, and a relation is decided only when its truth value is the same at every such assignment.
/// Answers depend on the set of facts, the query, and the effort, independently of fact order and earlier queries.
/// Caches contain only results that a fresh computation would produce.
/// \c simplify and \c canonical are idempotent unless the limit of 3 re-simplifications cuts a result short.
/// A rewrite or a derived fact whose construction fails is not made, which only weakens answers. Queries take
/// non-null expressions; a fact with a null value is dropped.
///
/// When preparation finds the facts contradictory, \c isContradictory() is true and no query is decided: \c prove
/// gives \c Indeterminate, \c range is unbounded, \c sign is \c Indeterminate, \c simplify and \c canonical return their input.
/// If preparation misses a contradiction, queries may still return conclusions. Those conclusions hold vacuously:
/// there is no satisfying assignment that could violate them.
///
/// Threads may query one reasoner concurrently. A mutex per reasoner serializes queries because they populate caches
/// and create reasoners for individual cases. Separate reasoners can answer in parallel even when they share a
/// \c Context, because interning locks only the shard of the new node.
class Reasoner final : detail::Pinned
{
public:
    /// \param Ctx The context of the facts and queries; they must belong to it (Debug builds assert).
    /// \param Facts Relations assumed to hold together. Constant true facts are dropped; a constant false fact marks
    ///              the conjunction contradictory.
    Reasoner(Context& Ctx, std::span<RelationResult const> Facts);

    /// \brief True if preparation detected a contradiction. In that case queries return the inconclusive results listed above.
    bool isContradictory() const noexcept { return mContradictory; }

    /// \brief Returns an interval containing every value of \p Value where the facts hold.
    ///        At \c Medium, also combine the ranges for each possible selected argument of a min or max, with at most
    ///        two nested splits.
    Interval range(Expr Value, Efforts E = Efforts::Medium) const;

    /// \brief Classifies the bounds returned by \c range as negative, nonpositive, zero, nonnegative or positive;
    ///        returns \c Signs::Indeterminate if none applies.
    Signs sign(Expr Value, Efforts E = Efforts::Medium) const;

    /// \brief Returns true if \p Question holds wherever the facts hold, false if its negation holds, or
    ///        \c Indeterminate if the reasoner cannot decide it or \p Question is a relation with a null value.
    /// \details Rewrite ceiling divisions by positive literals as floors where representable. If expression construction
    /// then decides \p Question, return that truth value.
    /// When the bounds on the simplified value do not decide the relation, steps 2 and 3 also bound the value
    /// before simplification. Under `9 <= s <= 10`, simplification rewrites `floordiv(s, 3)*(s - 6)` to `3*s - 18`, and
    /// only the product shares an atom with the fact `floordiv(s, 3)*(s - 6) > s`.
    /// At \c Medium, when the bounds do not decide it, the relation is split on its first min or max
    /// (pre-order), or else on the first min or max among the facts connected to it: each case replaces it by one
    /// argument in the facts and the relation, and adds inequalities that make this argument the selected value.
    /// Every satisfiable case must establish the same truth value. Cases found infeasible are skipped, including
    /// contradictions detected during preparation and empty intervals for the relation's value. If this is
    /// inconclusive and the relation itself contains a min or max, it splits on a floor division by a literal whose
    /// quotient takes 2 to 8 values.
    /// Splits nest at most three deep.
    Tribool prove(RelationResult const& Question, Efforts E = Efforts::Medium) const;

    /// \brief \p Value rewritten into an expression with the same value where the facts hold and defined wherever
    ///        \p Value is.
    /// \details The rewrites:
    /// - a subexpression with a single-value bound becomes that literal;
    /// - with a symbolic divisor, the floor quotient becomes 0 and the remainder becomes the dividend if bounds prove
    ///   `divisor >= 1`, `dividend >= 0` and `dividend - divisor <= -1`. The rebuilt division is checked using only
    ///   its own operands. For the input division, each bound can use the original or simplified form of each
    ///   operand, and the remainder becomes the simplified input dividend;
    /// - a remainder with a fixed floor quotient becomes the dividend minus that quotient times the divisor (a symbolic
    ///   divisor's interval must exclude 0);
    /// - `mod(A + k, C)` becomes `mod(A, C) + k` when C is a positive literal, the facts imply A ≡ 0 (mod m),
    ///   and the constant k satisfies 0 < k < gcd(C, m);
    /// - min and max remove redundant arguments using proven comparisons;
    /// - abs becomes its argument or its negation when the sign is known;
    /// - a truncating division with a positive literal divisor and a known dividend sign becomes a floor or ceiling
    ///   division;
    /// - a multiple `c·floordiv(e, d)` becomes a sum without division when d divides c and e has a known remainder.
    ///
    /// A rounded quotient never becomes an exact division. At \c Medium, min and max also remove arguments proved
    /// redundant by case splits. These splits examine the difference of two arguments when that difference contains a
    /// min or max; each case is bounded at \c Low.
    /// \return Never null.
    Expr simplify(Expr Value, Efforts E = Efforts::Medium) const;

    /// \brief The canonical form of \p Value under the facts.
    /// \details
    /// 1. \c simplify at effort \p E.
    /// 2. Return a literal if writing ceiling divisions by positive literals as floors produces one.
    /// 3. Otherwise, if the \c Low bounds allow at most 257 values, compute bounds at effort \p E without case splits.
    ///    Return a literal if those bounds identify a single value.
    ///
    /// This procedure does not guarantee a unique representation for all expressions equivalent under the facts.
    /// \return Never null.
    Expr canonical(Expr Value, Efforts E = Efforts::Medium) const;

private:
    /// \brief Prepares the facts, without those whose value is null or whose normalization fails.
    void prepare(std::span<RelationResult const> Facts);
    /// \brief Adds facts containing a remainder, floor quotient or product with known subexpressions substituted, until
    ///        propagating them fixes no further symbol.
    void restateFacts();
    /// \brief Records the symbol definition, if any, from `Equality == 0`. Marks the facts contradictory if
    ///        \p Equality contains a product, the definition limit has not been reached and the definition form
    ///        is a nonzero literal.
    void defineSymbol(Expr Equality);
    /// \brief Substitutes definitions into \p Value. Returns \p Value unchanged if it contains no defined symbol
    ///        or no product, quotient or remainder.
    Expr definitionForm(Expr Value) const;

    /// `Constant + Σ coefficient·atom <= 0`.
    struct LinearFact
    {
        std::int64_t      Constant = 0;
        std::vector<Term> Terms;
    };

    /// `Atom ≡ Residue (mod Modulus)`.
    struct Congruence
    {
        std::int64_t Modulus;
        std::int64_t Residue;
    };

    /// The deepest re-simplification level a simplify computation reached, and whether the limit cut one short.
    struct ResimplificationDepth
    {
        int  Deepest;
        bool Complete;    // no re-simplification was skipped at the limit
    };

    /// Internal proof results. Vacuous means reasoning established that the facts have no satisfying assignment.
    /// Case splits skip infeasible cases; if all cases are infeasible, the result is Vacuous and prove returns
    /// Indeterminate. An Indeterminate case prevents the split from establishing a truth value.
    enum class ProofResults : std::uint8_t
    {
        True,
        False,
        Indeterminate,
        Vacuous,
    };

    void addFact(Expr LessEqualZero);
    void propagate();
    void indexFacts(std::size_t From);
    bool tighten(Expr Atom, Interval const& Bound);
    // Query helpers run with mMutex held, or on a case reasoner accessed only while its parent's mutex is held.
    Expr                        simplifyLocked(Expr Value, Efforts E) const;
    Expr                        simplifyAt(Expr Value, Efforts E, int Depth, ResimplificationDepth& Reached) const;
    Interval                    rangeLocked(Expr Value, Efforts E, int Splits) const;
    Interval                    evaluate(Expr Value) const;
    Interval                    evaluateUncached(Expr Value) const;
    Interval                    combined(Expr Value) const;
    Interval                    combinedUncached(Expr Value) const;
    Interval                    rounded(Interval Value, std::span<Term const> Terms, std::int64_t Constant) const;
    Congruence                  congruenceOf(std::span<Term const> Terms, std::int64_t Constant, int Depth) const;
    Congruence                  congruenceOf(Expr Value, int Depth) const;
    std::optional<Congruence>   atomCongruence(Expr Atom, int Depth) const;
    std::optional<Congruence>   structuralCongruence(Expr Atom, int Depth) const;
    Interval                    rangeWithSplits(Expr Value, int Splits) const;
    Interval                    projected(Expr Value) const;
    Interval                    projectedUncached(Expr Value) const;
    std::optional<Expr>         splitCandidate(Expr Value) const;
    std::optional<Expr>         enumerationCandidate(Expr Value) const;
    std::vector<RelationResult> caseFacts(Expr Split, std::size_t Chosen) const;
    Reasoner const&             caseReasoner(Expr Split, std::int64_t Choice) const;
    std::optional<Expr>         remainderWithFixedQuotient(Expr Remainder) const;
    std::optional<Expr>         extractRemainderConstant(Expr Remainder) const;
    std::optional<Expr>         rewrittenRemainder(Expr Remainder) const;
    Expr                        valueFormOf(Expr Value) const;
    Expr                        simplifyUncached(Expr Value, Efforts E, int Depth, ResimplificationDepth& Reached) const;
    ProofResults                decide(Relation const& Question, Efforts E) const;
    bool                        isLessEqual(Expr X, Expr Y, int Depth) const;
    bool                        isProvenLessEqual(Expr X, Expr Y) const;
    ProofResults                proveBySplitsAtLow(Relation const& Question, int Splits) const;
    /// Proof method called recursively for each case of a split.
    using Prover = ProofResults (Reasoner::*)(Relation const&, int) const;
    ProofResults sameInEveryCase(std::span<std::pair<Reasoner const*, Expr> const> Cases, Relations Kind, int Splits, Prover Prove) const;
    ProofResults proveWithSplits(Relation const& Question, int Splits) const;
    template<typename MatchFn>
    std::optional<Expr> firstConnectedAtom(Expr Value, MatchFn const& isMatch) const;

    struct Definition
    {
        Expr Symbol;
        Expr Value;
    };

    Context&                                  mContext;
    std::vector<RelationResult>               mFacts;    // original facts used to construct case reasoners
    bool                                      mContradictory    = false;
    std::size_t                               mFixedSymbolCount = 0;
    std::vector<Expr>                         mLessEqual;         // facts `e <= 0`, distinct
    std::unordered_set<Node const*>           mLessEqualIndex;    // the nodes of a long mLessEqual (insertDistinct)
    std::vector<Expr>                         mNotEqual;          // facts `e != 0`
    std::vector<LinearFact>                   mLinear;
    detail::NodeMap<Interval>                 mAtoms;
    detail::NodeMap<Congruence>               mCongruences;
    std::vector<Definition>                   mDefinitions;              // in the order the equalities define the symbols
    detail::NodeMap<Interval>                 mLinearForms;              // primitive sums with constant 0
    detail::NodeMap<std::vector<std::size_t>> mFactsByAtom;              // indices into mLinear
    detail::NodeMap<std::vector<std::size_t>> mFactsByContainedAtom;     // fact indices, including atoms nested in operands
    std::vector<Expr>                         mPropagationAtoms;         // min, max and floor atoms in fact order
    std::unordered_set<Node const*>           mPropagationAtomsIndex;    // membership index once insertDistinct switches to hashing
    mutable std::mutex                        mMutex;                    // held by each public query

    /// An interval and the fact-preparation generation in which it was computed.
    struct Evaluated
    {
        Interval    Bounds;
        std::size_t Generation;
    };

    template<typename ComputeT>
    Interval memoized(detail::NodeMap<Evaluated>& Memo, Node const* Key, ComputeT const& compute) const;

    std::size_t                        mGeneration = 0;    // advances when preparation narrows an interval or adds facts
    mutable detail::NodeMap<Evaluated> mCache;             // evaluate's results, valid at their generation
    mutable detail::NodeMap<Evaluated> mCombined;          // combined's results, valid at their generation
    mutable detail::NodeMap<Evaluated> mProjected;         // projected's results by value form, valid at their generation

    /// A simplified form and the levels of re-simplification its computation needed.
    struct Simplified
    {
        Node const* Result;
        int         Levels;
    };

    /// \brief The simplified forms computed at effort \p E.
    detail::NodeMap<Simplified>& simplifiedCache(Efforts E) const;

    mutable detail::NodeMap<Simplified> mSimplifiedLow;
    mutable detail::NodeMap<Simplified> mSimplifiedMedium;

    mutable detail::NodeMap<Node const*> mValueForms;
    mutable detail::NodeMap<bool>        mProvenLessEqual;    // Medium min and max pruning, by `X - Y`
    /// Case reasoners of splits: (min/max, argument index) or (floor, value).
    mutable std::map<std::pair<Node const*, std::int64_t>, std::unique_ptr<Reasoner>> mCases;
    std::size_t                                                                       mDerived = 0;
};

}    // namespace musym::core
