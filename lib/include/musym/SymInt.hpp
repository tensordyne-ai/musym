// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include <fmt/format.h>

#include "musym/Declarations.hpp"
#include "musym/Errors.hpp"
#include "musym/ReasoningPolicy.hpp"
#include "musym/RelationKinds.hpp"
#include "musym/SymPredicate.hpp"

namespace musym
{

namespace detail
{

/// \brief A signed or unsigned integer type, which \c std::in_range accepts: not \c bool or a character type.
template<typename T>
concept IntegerType = std::integral<T> && !std::same_as<T, bool> && !std::same_as<T, char> && !std::same_as<T, wchar_t>
                      && !std::same_as<T, char8_t> && !std::same_as<T, char16_t> && !std::same_as<T, char32_t>;

}    // namespace detail

struct SymIntHash
{
    std::size_t operator()(SymInt const& Value) const noexcept;
};

struct SymIntEqual
{
    bool operator()(SymInt const& LHS, SymInt const& RHS) const noexcept;
};

/// \brief Integer-valued symbolic expression.
///
/// Arithmetic returns \c SymInt and comparisons return \c SymPredicate. musym normalizes expressions during
/// construction and interns their nodes in a process-wide core context (see musym/core/Expr.hpp).
///
/// A value is an integer wherever it is defined. It is undefined where a divisor is zero or an exact division leaves a
/// remainder: `exactdiv(x, 2)`, from \c divExact or from \c parse of `x/2`, is a valid \c SymInt wherever `x` is even.
///
/// A literal is stored inline. Literals and coefficients are int64 in the symmetric range [-INT64_MAX, INT64_MAX]. An
/// operation whose result needs a literal outside that range, or a node deeper than the core's depth limit, throws
/// \c std::overflow_error. A node-backed value is never a literal, so the two representations cannot contain equal
/// values.
class SymInt final
{
public:
    /// \brief The additive identity.
    ///
    /// Value initialization produces zero, including in containers such as \c std::valarray and \c std::pair.
    SymInt() noexcept = default;

    /// \brief An integer literal.
    ///
    /// Integer values convert implicitly to symbolic integer literals. The deleted overload for Booleans and characters
    /// prevents predicates from silently becoming 0 or 1.
    /// \throws std::overflow_error for INT64_MIN, outside the range of literals.
    SymInt(std::int64_t Value) : mValue(Value)
    {
        if (Value == std::numeric_limits<std::int64_t>::min())
            throwOutOfRange();
    }

    /// \copydoc SymInt(std::int64_t)
    /// \throws std::overflow_error for a value outside [-INT64_MAX, INT64_MAX].
    template<detail::IntegerType T>
        requires(!std::same_as<T, std::int64_t>)
    SymInt(T Value) : SymInt(checkedLiteral(Value))
    {
    }

    template<std::integral T>
        requires(!detail::IntegerType<T>)
    SymInt(T) = delete;

    /// \brief Deleted: a floating-point value would convert to \c std::int64_t and lose its fraction, so that
    ///        `x < 0.5` would state `x < 0`. Round the value explicitly.
    template<std::floating_point T>
    SymInt(T Value) = delete;

    /// \brief A named integer-valued symbol.
    /// \throws std::invalid_argument when \p Name is not an identifier `[A-Za-z_][A-Za-z0-9_]*`.
    static SymInt symbol(std::string const& Name);

    /// \brief Parse \p Text and reject a relational root expression.
    /// \return the \c SymInt, a \c ParseError when the text does not parse, or a \c SortError on a relational root.
    static std::expected<SymInt, ParseFailure> parse(std::string const& Text);

    SymbolSet freeSymbols() const;

    /// \brief Prints the expression in the syntax accepted by \c parse.
    /// \details Division appears only as named calls such as `floordiv(x, 3)` and `exactdiv(x, 3)`, never as a rational
    ///          coefficient. Terms print in a deterministic order.
    /// \throws std::length_error if the text exceeds \c MaxTextLength bytes.
    std::string toString() const;

    /// \brief Prints the expression as \c toString() does, with each symbol's name rendered by \p RenderSymbol.
    /// \details \p RenderSymbol must not throw.
    /// \throws std::length_error if the text exceeds \c MaxTextLength bytes.
    std::string toString(SymbolRenderer const& RenderSymbol) const;

    /// \brief Prints the expression as \c toString() does for an error message, cutting text beyond 1 MiB
    ///        off and marking it `<truncated>`.
    /// \details Truncated text cannot be parsed. Unlike \c toString(), never throws \c std::length_error.
    std::string toDiagnosticString() const;

    /// \brief Whether the expression contains no free symbols.
    bool isStatic() const;

    /// \brief Whether the expression is already an integer literal.
    ///
    /// Unlike \c isStatic() this does not recognize a symbol-free expression that is undefined, such as `mod(1, 0)`.
    bool isIntegerLiteral() const noexcept { return isInline(); }

    /// \brief Returns the integer literal value.
    std::optional<std::int64_t> literalInt64() const noexcept
    {
        if (!isInline())
            return std::nullopt;
        return mValue;
    }

    /// \brief Whether the expression is a single symbol.
    bool isSymbol() const;

    /// \brief Whether the expression contains no exact division. Such expressions are defined wherever their
    /// divisors are nonzero. An exact quotient such as `exactdiv(x, 2)` also requires divisibility.
    bool isIntegerValued() const;

    /// \brief Evaluates a static integer expression.
    /// \return the value, \c NotStatic for an expression with free symbols, \c Undefined for a static expression that
    ///         divides by zero, such as `mod(1, 0)`, or \c NotInteger for one whose exact division leaves a remainder,
    ///         such as `exactdiv(1, 2)`.
    std::expected<std::int64_t, EvaluationError> evaluateExact() const;

    // These methods call the reasoning functions declared in Canonicalize.hpp and Prove.hpp. The reasoning layer
    // owns the algorithms and caches and provides range analysis.

    /// \brief Canonicalizes under the facts visible from \p Scope.
    /// \see canonicalize(SymInt const&, ScopeId const&, ReasoningPolicy const&)
    SymInt simplify(ScopeId const& Scope, ReasoningPolicy const& Policy = currentReasoningPolicy()) const;

    /// \brief Canonicalizes using facts visible from \p Scope and caller-supplied \p Preconditions.
    /// \see canonicalize(SymInt const&, ScopeId const&, SymPredicateList const&, ReasoningPolicy const&)
    SymInt
    simplify(ScopeId const& Scope, SymPredicateList const& Preconditions, ReasoningPolicy const& Policy = currentReasoningPolicy()) const;

    /// \brief Canonicalizes under \p Facts.
    SymInt simplify(QueryFacts const& Facts, ReasoningPolicy const& Policy = currentReasoningPolicy()) const;

    // Arithmetic is closed over the integer sort.
    friend SymInt operator+(SymInt const& LHS, SymInt const& RHS);
    friend SymInt operator-(SymInt const& LHS, SymInt const& RHS);
    friend SymInt operator*(SymInt const& LHS, SymInt const& RHS);
    friend SymInt operator-(SymInt const& Value);

    // Compound assignment mirrors the binary operators so accumulation loops read like integer code.
    SymInt& operator+=(SymInt const& RHS);
    SymInt& operator-=(SymInt const& RHS);
    SymInt& operator*=(SymInt const& RHS);

    friend SymInt abs(SymInt const& Value);
    friend SymInt divFloor(SymInt const& LHS, SymInt const& RHS);
    friend SymInt divCeil(SymInt const& LHS, SymInt const& RHS);
    friend SymInt divTruncate(SymInt const& LHS, SymInt const& RHS);
    friend SymInt modulo(SymInt const& LHS, SymInt const& RHS);
    friend SymInt moduloSize(SymInt const& LHS, SymInt const& RHS);
    friend SymInt min(SymInt const& LHS, SymInt const& RHS);
    friend SymInt max(SymInt const& LHS, SymInt const& RHS);
    friend SymInt min(SymIntList const& Operands);
    friend SymInt max(SymIntList const& Operands);
    friend SymInt power(SymInt const& Base, std::uint64_t Exponent);

    /// \brief Rejects floating-point exponents. The integer overload would truncate `0.5` to zero and return 1.
    template<std::floating_point T>
    friend SymInt power(SymInt const& Base, T Exponent) = delete;
    friend SymInt roundUp(SymInt const& LHS, SymInt const& RHS);

    // Choose division and remainder functions by rounding rule. A literal zero divisor throws std::domain_error.
    // divFloor, divCeil and divTruncate round toward negative infinity, positive infinity and zero, respectively.
    // modulo(a, b) = a - b*truncate(a/b).
    // moduloSize(a, b) = a - b*floor(a/b), represented as `mod(a, b)`.
    // roundUp(a, b) = b*ceiling(a/b).
    // There is no operator/ or operator% because there is no implicit rounding rule.

    // Comparisons cross into the predicate sort.
    friend SymPredicate operator<(SymInt const& LHS, SymInt const& RHS);
    friend SymPredicate operator<=(SymInt const& LHS, SymInt const& RHS);
    friend SymPredicate operator>(SymInt const& LHS, SymInt const& RHS);
    friend SymPredicate operator>=(SymInt const& LHS, SymInt const& RHS);
    friend SymPredicate operator==(SymInt const& LHS, SymInt const& RHS);
    friend SymPredicate operator!=(SymInt const& LHS, SymInt const& RHS);

    /// \brief Whether two integer expressions have the same structure.
    ///        \c operator== creates a \c SymPredicate instead.
    friend bool structurallyEqual(SymInt const& LHS, SymInt const& RHS);

    /// \brief Whether \p LHS is the integer literal \p RHS.
    ///
    /// Equivalent to comparing against \c SymInt{RHS}, without constructing a temporary \c SymInt.
    friend bool structurallyEqual(SymInt const& LHS, std::int64_t RHS);

    /// \brief Whether integer literal \p LHS is structurally equal to \p RHS.
    ///
    /// This is the symmetric form of the overload above.
    friend bool structurallyEqual(std::int64_t LHS, SymInt const& RHS);

    /// \brief Whether \p LHS is structurally equal to unsigned integer literal \p RHS.
    ///
    /// This compares the full \c std::uint64_t range without converting \p RHS to \c SymInt.
    friend bool structurallyEqual(SymInt const& LHS, std::uint64_t RHS);

    /// \brief Whether unsigned integer literal \p LHS is structurally equal to \p RHS.
    ///
    /// This is the symmetric form of the overload above.
    friend bool structurallyEqual(std::uint64_t LHS, SymInt const& RHS);

private:
    friend struct SymIntHash;
    friend struct detail::Access;

    /// \brief Whether the value is the inline integer \c mValue.
    bool isInline() const noexcept { return mNode == nullptr; }

    [[noreturn]] static void throwOutOfRange();

    /// \brief \p Value as an int64 literal; throws for a value outside [-INT64_MAX, INT64_MAX].
    template<detail::IntegerType T>
    static std::int64_t checkedLiteral(T const Value)
    {
        if (!std::in_range<std::int64_t>(Value))
            throwOutOfRange();
        return static_cast<std::int64_t>(Value);
    }

    // Canonical state: mNode null <=> the value is exactly mValue.
    //                  mNode set  =>  a core node that is not a literal.
    std::int64_t      mValue = 0;
    core::Node const* mNode  = nullptr;
};

/// \brief Namespace-scope redeclaration of the hidden friend above.
///
/// A hidden friend is ADL-only; this declaration also permits qualified calls and using-declarations.
bool structurallyEqual(SymInt const& LHS, SymInt const& RHS);

/// \copydoc SymInt::structurallyEqual(SymInt const&, std::int64_t)
bool structurallyEqual(SymInt const& LHS, std::int64_t RHS);

/// \copydoc SymInt::structurallyEqual(std::int64_t, SymInt const&)
bool structurallyEqual(std::int64_t LHS, SymInt const& RHS);

/// \copydoc SymInt::structurallyEqual(SymInt const&, std::uint64_t)
bool structurallyEqual(SymInt const& LHS, std::uint64_t RHS);

/// \copydoc SymInt::structurallyEqual(std::uint64_t, SymInt const&)
bool structurallyEqual(std::uint64_t LHS, SymInt const& RHS);

/// \brief Whether \p LHS is structurally equal to an integral value.
///
/// Uses the signed or unsigned 64-bit overload according to \p T.
template<std::integral T>
    requires(!std::same_as<T, bool> && !std::same_as<T, std::int64_t> && !std::same_as<T, std::uint64_t>)
bool structurallyEqual(SymInt const& LHS, T RHS)
{
    if constexpr (std::is_unsigned_v<T>)
        return structurallyEqual(LHS, static_cast<std::uint64_t>(RHS));
    else
        return structurallyEqual(LHS, static_cast<std::int64_t>(RHS));
}

/// \brief Whether an integral value is structurally equal to \p RHS.
///
/// Uses the signed or unsigned 64-bit overload according to \p T.
template<std::integral T>
    requires(!std::same_as<T, bool> && !std::same_as<T, std::int64_t> && !std::same_as<T, std::uint64_t>)
bool structurallyEqual(T LHS, SymInt const& RHS)
{
    return structurallyEqual(RHS, LHS);
}

/// \brief The exact quotient <tt>Dividend / Divisor</tt>, for a \p Divisor that divides \p Dividend.
///
/// Precondition: \p Divisor divides \p Dividend on the valid input domain. A static \p Dividend is checked. A
/// symbolic one gives the exact division, such as `exactdiv(x, 2)`, which is defined only where the precondition
/// holds; the caller establishes it with a guard or a proof.
/// \return the quotient, or an \c EvaluationError: \c Undefined for a zero \p Divisor, \c NotInteger for a static
///         \p Dividend it does not divide, and the \c evaluateExact error for a static \p Dividend that has no integer value.
/// \throws std::overflow_error for a \p Divisor of INT64_MIN, which is outside the range of a literal, unless a static
///         \p Dividend has no integer value, which returns its error.
std::expected<SymInt, EvaluationError> divExact(SymInt const& Dividend, std::int64_t Divisor);

/// \brief Rejects floating-point divisors. The integer overload would truncate `2.5` and divide by 2.
template<std::floating_point T>
std::expected<SymInt, EvaluationError> divExact(SymInt const& Dividend, T Divisor) = delete;

/// \brief An exact rational <tt>Numerator / Denominator</tt> in lowest terms, with a positive denominator.
struct ExactRational
{
    std::int64_t Numerator;
    std::int64_t Denominator;
};

/// \brief The coefficients of <tt>Slope*Symbol + Offset</tt>.
struct AffineCoefficients
{
    ExactRational Slope;
    ExactRational Offset;
};

/// \brief Reads \p Value as <tt>Slope*Symbol + Offset</tt> with exact rational coefficients.
///
/// Reads the sum and its exact divisions by literals without evaluating them. For `exactdiv(s, 2)`, the slope is 1/2.
/// \return the coefficients, or \c std::nullopt when \p Symbol is not a symbol, \p Value has another free symbol, or
///         \p Value is not affine in \p Symbol (`floordiv(s, 2)`, `s*s`).
std::optional<AffineCoefficients> affineCoefficients(SymInt const& Value, SymInt const& Symbol);

/// \brief Namespace-scope declarations for the min/max list overloads.
/// \throws std::logic_error for an empty \p Operands.
SymInt min(SymIntList const& Operands);
SymInt max(SymIntList const& Operands);

/// \brief A hash map keyed by \c SymInt.
template<typename V>
using SymIntMap = std::unordered_map<SymInt, V, SymIntHash, SymIntEqual>;

using SymIntSubstitutionMap = SymIntMap<SymInt>;
std::string toString(SymIntSubstitutionMap const&);

/// \brief Replaces integer symbols with integer expressions while preserving the sort.
///
/// Substitution is simultaneous, so a mapping that swaps two symbols does not collapse them onto one.
/// \throws std::domain_error when the mapping makes the value undefined everywhere, and std::overflow_error when the
///         result needs a literal outside [-INT64_MAX, INT64_MAX] or a node deeper than the core's depth limit.
/// \see substituteChecked.
SymInt substitute(SymInt const& Expr, SymIntSubstitutionMap const& Mapping);

/// \brief Simultaneously replaces integer symbols in the operands of a predicate.
/// \throws std::domain_error and std::overflow_error as the \c SymInt overload does.
SymPredicate substitute(SymPredicate const& Predicate, SymIntSubstitutionMap const& Mapping);

/// \brief Maps source symbol names to replacement symbol names.
using SymbolRenaming = std::unordered_map<std::string, std::string>;

/// \brief Renames symbols in \p Expr simultaneously using \p Renaming.
///
/// Equivalent to \c substitute with a symbol-to-symbol map. Work scales with \p Expr rather than the size of
/// \p Renaming, so a large map can be reused for many small expressions.
/// \throws std::domain_error if renaming makes the value undefined everywhere, as \c substitute does, and
///         std::invalid_argument if a replacement is not a symbol name.
SymInt rename(SymInt const& Expr, SymbolRenaming const& Renaming);

/// \brief Renames symbols in \p Predicate simultaneously using \p Renaming.
/// \throws std::domain_error and std::invalid_argument as the \c SymInt overload does.
SymPredicate rename(SymPredicate const& Predicate, SymbolRenaming const& Renaming);

/// \brief Substitute with error reporting for undefined results, such as <tt>x = 0</tt> in <tt>floor(64/x)</tt>.
/// \return the substituted \c SymInt or \c SymPredicate, or an \c EvaluationError when the result is undefined
///         everywhere: \c Undefined for a zero divisor, \c NotInteger for an exact division that leaves a remainder,
///         such as `exactdiv(x, 2)` at x = 3. A static \p Value, such as `mod(8, 0)`, is returned unchanged.
/// \throws std::overflow_error as \c substitute does.
template<typename T>
    requires std::same_as<T, SymInt> || std::same_as<T, SymPredicate>
std::expected<T, EvaluationError> substituteChecked(T const& Value, SymIntSubstitutionMap const& Mapping);

/// \brief A single comparison `LHS Kind RHS` between integer operands.
///
/// A predicate is stored normalized as a comparison of one expression with 0: `x < 5` is `x - 4 <= 0`, so \c LHS is
/// that expression, \c RHS is 0 and \c Kind is never \c Less.
struct Comparison
{
    RelationKinds Kind;
    SymInt        LHS;
    SymInt        RHS;
};

/// \brief Decomposes \p Predicate when it is a single comparison.
/// \return \c nullopt for a Boolean constant.
std::optional<Comparison> comparisonOf(SymPredicate const& Predicate);

template<typename T>
concept SymIntAssignable = requires(SymInt& Value, T Scalar) { Value = Scalar; };

template<typename T>
concept SymIntCompoundAssignable = requires(SymInt& Value, T Scalar) { Value += Scalar; };

template<typename T>
concept SymIntArithmetic = requires(SymInt Value, T Scalar) {
    Value + Scalar;
    Scalar + Value;
};

template<typename T>
concept SymIntNamedOperation = requires(SymInt Value, T Scalar) {
    divFloor(Value, Scalar);
    max(Scalar, Value);
};

template<typename T>
concept SymIntComparable = requires(SymInt Value, T Scalar) { Value < Scalar; };

// Compile-time proof that the sorts are closed under their operators: arithmetic and named operations
// on SymInt yield SymInt, comparison yields SymPredicate, negating a SymPredicate yields SymPredicate,
// and integer values (bool and characters excluded) enter the integer sort.
static_assert(std::is_same_v<decltype(SymInt { 0 } + SymInt { 0 }), SymInt>);
static_assert(std::is_same_v<decltype(SymInt { 0 } - SymInt { 0 }), SymInt>);
static_assert(std::is_same_v<decltype(SymInt { 0 } * SymInt { 0 }), SymInt>);
static_assert(std::is_same_v<decltype(-SymInt { 0 }), SymInt>);
static_assert(std::is_same_v<decltype(SymInt { 0 } + std::int64_t { 1 }), SymInt>);
static_assert(std::is_same_v<decltype(divFloor(SymInt { 0 }, SymInt { 0 })), SymInt>);
static_assert(std::is_same_v<decltype(SymInt { 0 } < SymInt { 0 }), SymPredicate>);
static_assert(std::is_same_v<decltype(SymInt { 0 } == SymInt { 0 }), SymPredicate>);
static_assert(std::is_same_v<decltype(!SymPredicate::alwaysTrue()), SymPredicate>);
static_assert(std::is_convertible_v<int, SymInt>);
static_assert(std::is_convertible_v<std::uint8_t, SymInt>);
static_assert(std::is_convertible_v<std::size_t, SymInt>);
static_assert(std::is_constructible_v<SymInt, std::uint64_t>);
static_assert(!std::is_constructible_v<SymInt, bool>);
static_assert(!std::is_convertible_v<bool, SymInt>);
static_assert(!std::is_constructible_v<SymInt, char>);
static_assert(!std::is_convertible_v<char8_t, SymInt>);
static_assert(std::is_convertible_v<signed char, SymInt>);
static_assert(SymIntAssignable<int>);
static_assert(SymIntCompoundAssignable<int>);
static_assert(SymIntArithmetic<int>);
static_assert(SymIntNamedOperation<int>);
static_assert(SymIntComparable<int>);
static_assert(SymIntAssignable<std::size_t>);
static_assert(SymIntArithmetic<std::size_t>);
static_assert(!SymIntAssignable<bool>);
static_assert(!SymIntCompoundAssignable<bool>);
static_assert(!SymIntArithmetic<bool>);
static_assert(!SymIntNamedOperation<bool>);
static_assert(!SymIntComparable<bool>);

}    // namespace musym

template<>
struct std::hash<musym::SymInt>
{
    std::size_t operator()(musym::SymInt const& Value) const noexcept { return musym::SymIntHash {}(Value); }
};

template<>
struct fmt::formatter<musym::SymInt> : fmt::formatter<std::string>
{
    auto format(musym::SymInt const& Value, fmt::format_context& Ctx) const
    {
        return fmt::formatter<std::string>::format(Value.toString(), Ctx);
    }
};
