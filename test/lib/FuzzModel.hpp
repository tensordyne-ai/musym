// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"

// Generate integer term trees, evaluate them independently, and construct them through the public musym API.

namespace musym::test::fuzz
{

using Value       = std::int64_t;
using Point       = std::vector<Value>;
using SymbolNames = std::vector<std::string>;

/// \brief Operations generated through the public musym API.
///
/// These describe the input before construction rewrites it: subtraction, division and squaring can produce
/// different core expressions. musym has no corresponding public operation enum.
enum class Ops : std::uint8_t
{
    Constant,
    Symbol,
    Add,
    Sub,
    Mul,
    Neg,
    Abs,
    DivFloor,
    DivCeil,
    DivTruncate,
    Modulo,
    ModuloSize,
    RoundUp,
    Min,
    Max,
    Square,
    MinList,
    MaxList,
};

/// \brief Original generated expression, retained independently of musym's construction and simplification.
///
/// evaluate() supplies the expected value; toSymInt() builds the expression whose value is checked against it.
/// Evaluating only the constructed SymInt could hide a bug in a construction rewrite.
struct Term
{
    Ops               Op       = Ops::Constant;
    Value             Constant = 0;
    std::size_t       Symbol   = 0;
    std::vector<Term> Operands = {};
};

Term constantTerm(Value V);
Term symbolTerm(std::size_t Index);
Term node(Ops Op, std::vector<Term> Operands);

/// \brief Generated comparisons, including both operand orientations.
///
/// Construction normalizes every comparison to `v == 0`, `v != 0` or `v <= 0`. Keeping all six here exercises the
/// normalization of each.
enum class Relations : std::uint8_t
{
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Equal,
    NotEqual,
};

/// \brief A relation, or the negation of one. Predicates have no conjunction or disjunction.
enum class Connectives : std::uint8_t
{
    Relation,
    Not,
};

struct Formula
{
    Connectives          Connective = Connectives::Relation;
    Relations            Relation   = Relations::Less;
    Term                 Lhs;
    Term                 Rhs;
    std::vector<Formula> Operands;
};

/// \brief Evaluates \p T at \p At; returns nullopt for undefined values or arithmetic exceeding the model's limits.
std::optional<Value> evaluate(Term const& T, Point const& At);

/// \brief Evaluates \p F at \p At; returns nullopt if any term cannot be evaluated.
std::optional<bool> evaluate(Formula const& F, Point const& At);

/// \brief Whether \p T contains the symbol at \p Index.
bool mentions(Term const& T, std::size_t Index);

SymInt       toSymInt(Term const& T, SymbolNames const& Names);
SymPredicate toSymPredicate(Formula const& F, SymbolNames const& Names);

/// \brief \p T as generated, before musym rewrites it.
std::string termText(Term const& T, SymbolNames const& Names);
std::string formulaText(Formula const& F, SymbolNames const& Names);

/// \brief Evaluates \p Expr by substitution at \p At; returns nullopt if it does not evaluate to an int64_t value.
std::optional<Value> substitutedValue(SymInt const& Expr, Point const& At, SymbolNames const& Names);

/// \brief Evaluates \p Predicate by substitution at \p At; returns nullopt if it does not reduce to true or false.
std::optional<bool> substitutedTruth(SymPredicate const& Predicate, Point const& At, SymbolNames const& Names);

/// \brief A 128-bit integer, wide enough to evaluate products of two int64 values exactly.
__extension__ using Int128 = __int128;

/// \brief Evaluates \p T exactly; returns nullopt for undefined values, 128-bit overflow, or terms containing symbols.
std::optional<Int128> evaluateWide(Term const& T);

/// \brief Why building a symbol-free term through the public API may throw.
struct WideHazards
{
    /// \brief Some division divides by zero, for which construction throws \c std::domain_error.
    bool ZeroDivisor = false;

    /// \brief Some subterm's value lies outside [-INT64_MAX, INT64_MAX], the core's literal range, for which
    ///        construction may throw \c std::overflow_error.
    bool BeyondLiteralRange = false;
};

/// \brief The hazards of building the symbol-free term \p T.
WideHazards wideHazards(Term const& T);

/// \brief Random terms and formulas over a fixed number of symbols.
class Generator
{
public:
    explicit Generator(std::uint64_t Seed) : mRng(Seed) {}

    /// \brief Restarts the random sequence from \p Seed, keeping the compiler-shape restriction.
    void reseed(std::uint64_t Seed) { mRng.seed(Seed); }

    /// \brief Restricts generation to compiler index arithmetic. The first \p Sizes symbols represent positive sizes
    /// and are the only symbolic divisors; the rest represent indices.
    /// With \p ConstantTiles, tile sizes and divisors are constants; size symbols still bound loops.
    void restrictToIndexArithmetic(std::size_t Sizes, bool ConstantTiles)
    {
        mSizes         = Sizes;
        mConstantTiles = ConstantTiles;
    }

    Value between(Value Lo, Value Hi);

    /// \brief Returns true with \p Chance percent probability; \p Chance must be in [0, 100].
    bool percent(Value Chance);

    /// \brief Generates a term with recursion limited by \p Depth over \p Symbols symbols.
    ///
    /// Divisors are nonzero constants unless \p SymbolicDivisors is true.
    Term term(std::size_t Symbols, int Depth, bool SymbolicDivisors);

    /// \brief Generates a tiled offset, clamped extent, or tile count.
    ///
    /// Tile sizes may be symbols if \p SymbolicDivisors is true or index arithmetic mode supplies positive size symbols.
    Term indexPattern(std::size_t Symbols, bool SymbolicDivisors);

    Formula relation(std::size_t Symbols, int Depth, bool SymbolicDivisors);
    Formula formula(std::size_t Symbols, int Depth, bool SymbolicDivisors);

    /// \brief Usually generates a term equal to \p T wherever both are defined; sometimes generates an unrelated term.
    Term variant(Term const& T, std::size_t Symbols);

    /// \brief A symbol-free term over constants near the int64 limits, where inline arithmetic must widen.
    Term wideTerm(int Depth);

    Term leaf(std::size_t Symbols);
    Term symbol(std::size_t Symbols);

    /// \brief Generates a small constant or a power of two; nonzero and usually positive if \p AsDivisor.
    Term constant(bool AsDivisor);

private:
    Term indexArithmeticTerm(std::size_t Symbols, int Depth);
    Term size();
    Term positiveConstant();

    std::mt19937_64 mRng;
    // Number of positive size symbols; zero enables general arithmetic.
    std::size_t mSizes         = 0;
    bool        mConstantTiles = false;
};

}    // namespace musym::test::fuzz
