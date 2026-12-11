// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/core/Parse.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "Internal.hpp"

namespace musym::core
{
namespace
{

/// \brief Whether \p C is whitespace in the C locale: space, tab, newline, vertical tab, form feed or carriage return.
/// \details Checks these characters directly instead of using the locale-dependent std::isspace, so the process
/// locale cannot change which characters the parser treats as whitespace.
bool isSpace(char const C)
{
    return C == ' ' || (C >= '\t' && C <= '\r');
}

bool isOne(Expr const Value)
{
    return Value && literal(Value) == 1;
}

/// \brief A temporary parsed fraction `Numerator / (Denominator·SymbolicDenominator)`.
/// \details Fractions exist only within the parser. Rounding functions convert them to rounded integer divisions;
/// \c asInteger converts them to exact division. A null numerator or symbolic denominator marks failed construction.
struct Fraction
{
    Expr         Numerator;
    std::int64_t Denominator = 1;        // positive
    Expr         SymbolicDenominator;    // the symbolic part of the denominator; 1 when there is none

    bool hasFailed() const { return !Numerator || !SymbolicDenominator; }

    bool isInteger() const { return Denominator == 1 && isOne(SymbolicDenominator); }
};

Fraction overflowed()
{
    return Fraction { Expr {}, 1, Expr {} };
}

Fraction integer(Expr const Value)
{
    if (!Value)
        return Fraction { Expr {}, 1, Expr {} };
    return Fraction { Value, 1, constant(Value->context(), 1) };
}

/// \brief The greatest common divisor of \p Value's constant and term coefficients.
std::int64_t coefficientGcd(Expr const Value)
{
    if (Value->kind() == Kinds::Const)
        return Value->value() < 0 ? -Value->value() : Value->value();
    if (Value->kind() != Kinds::Add)
        return 1;
    auto Gcd = Value->value() < 0 ? -Value->value() : Value->value();
    for (auto const& T : Value->terms())
        Gcd = std::gcd(Gcd, T.Coefficient);
    return Gcd;
}

Expr divideExactly(Expr const Value, std::int64_t const Divisor)
{
    if (Value->kind() == Kinds::Const)
        return constant(Value->context(), Value->value() / Divisor);
    std::vector<Term> Terms(Value->terms().begin(), Value->terms().end());
    for (auto& T : Terms)
        T.Coefficient /= Divisor;
    return add(Value->context(), Terms, Value->value() / Divisor);
}

Fraction reduce(Fraction F)
{
    if (F.hasFailed() || !isOne(F.SymbolicDenominator) || F.Denominator == 1)
        return F;
    auto const Gcd = std::gcd(F.Denominator, coefficientGcd(F.Numerator));
    if (Gcd > 1)
    {
        F.Numerator = divideExactly(F.Numerator, Gcd);
        F.Denominator /= Gcd;
    }
    return F;
}

Fraction plus(Fraction const& A, Fraction const& B)
{
    if (A.hasFailed() || B.hasFailed())
        return overflowed();
    if (A.SymbolicDenominator == B.SymbolicDenominator)
    {
        auto const Lcm = detail::timesOpt(A.Denominator / std::gcd(A.Denominator, B.Denominator), B.Denominator);
        if (!Lcm)
            return overflowed();
        Term const Terms[] = { Term { *Lcm / A.Denominator, A.Numerator }, Term { *Lcm / B.Denominator, B.Numerator } };
        return reduce(Fraction { add(A.Numerator->context(), Terms), *Lcm, A.SymbolicDenominator });
    }
    auto const Numerator =
        add(mul(scale(B.Denominator, A.Numerator), B.SymbolicDenominator), mul(scale(A.Denominator, B.Numerator), A.SymbolicDenominator));
    auto const Denominator = detail::timesOpt(A.Denominator, B.Denominator);
    if (!Denominator)
        return overflowed();
    return reduce(Fraction { Numerator, *Denominator, mul(A.SymbolicDenominator, B.SymbolicDenominator) });
}

Fraction negate(Fraction F)
{
    F.Numerator = neg(F.Numerator);
    return F;
}

/// \brief A factor `±Base^Exponent` of a product, kept unevaluated for an integer base so that the product builds all
///        its factors in one \c mul call: a product's form can depend on how its factors are grouped. A sign negates
///        the whole product, as `-a*b` is printed for `-(a·b)`.
struct Factor
{
    Fraction     Base;
    std::int64_t Exponent = 1;
    bool         Negated  = false;
};

Fraction divide(Fraction const& A, Fraction const& B)
{
    if (A.hasFailed() || B.hasFailed())
        return overflowed();
    // (a / (b·c)) / (n / (d·p)) = (a·d·p) / (b·c·n).
    if (auto const Divisor = literal(B.Numerator))
    {
        auto const Literal = *Divisor;
        // A divisor that is the literal 0 stays in the node it ends up in (floor, ceiling, truncate or exact division),
        // which is undefined.
        if (Literal == 0)
            return Fraction { mul(scale(B.Denominator, A.Numerator), B.SymbolicDenominator),
                              A.Denominator,
                              mul(A.SymbolicDenominator, constant(A.Numerator->context(), 0)) };
        auto const Numerator   = mul(scale(Literal < 0 ? -B.Denominator : B.Denominator, A.Numerator), B.SymbolicDenominator);
        auto const Denominator = detail::timesOpt(A.Denominator, Literal < 0 ? -Literal : Literal);
        if (!Denominator)
            return overflowed();
        return reduce(Fraction { Numerator, *Denominator, A.SymbolicDenominator });
    }
    return reduce(
        Fraction { mul(scale(B.Denominator, A.Numerator), B.SymbolicDenominator), A.Denominator, mul(A.SymbolicDenominator, B.Numerator) }
    );
}

Fraction power(Fraction const& Base, std::int64_t const Exponent)
{
    if (Base.hasFailed())
        return overflowed();
    if (Exponent < 0)
        return divide(integer(constant(Base.Numerator->context(), 1)), power(Base, -Exponent));
    // A denominator of at least 2 overflows within 63 factors, so the loop is short.
    OptInt Denominator = 1;
    for (std::int64_t i = 0; i < Exponent && Base.Denominator != 1 && Denominator; ++i)
        Denominator = detail::timesOpt(Denominator, Base.Denominator);
    if (!Denominator)
        return overflowed();
    return reduce(Fraction { pow(Base.Numerator, Exponent), *Denominator, pow(Base.SymbolicDenominator, Exponent) });
}

Fraction evaluated(Factor const& F)
{
    auto const Value = F.Exponent == 1 ? F.Base : power(F.Base, F.Exponent);
    return F.Negated ? negate(Value) : Value;
}

/// \brief The product of \p Factors in one \c mul call. A factor with an exponent other than 1 has an integer base.
Fraction times(std::span<Factor const> const Factors)
{
    if (Factors.size() == 1)
        return evaluated(Factors.front());
    std::vector<Term> Numerators, SymbolicDenominators;
    OptInt            Denominator = 1;
    bool              Negated     = false;
    for (auto const& F : Factors)
    {
        if (F.Base.hasFailed())
            return overflowed();
        Numerators.push_back(Term { F.Exponent, F.Base.Numerator });
        SymbolicDenominators.push_back(Term { 1, F.Base.SymbolicDenominator });
        Denominator = detail::timesOpt(Denominator, F.Base.Denominator);
        Negated ^= F.Negated;
    }
    if (!Denominator)
        return overflowed();
    auto&      Ctx     = Factors.front().Base.Numerator->context();
    auto const Product = reduce(Fraction { mul(Ctx, Numerators), *Denominator, mul(Ctx, SymbolicDenominators) });
    return Negated ? negate(Product) : Product;
}

class Parser final
{
public:
    Parser(Context& Ctx, std::string_view const Text) : mCtx(Ctx), mText(Text) {}

    std::expected<Expr, ParseError> expression()
    {
        auto const Value = sum();
        expectEnd();
        auto const Result = asInteger(Value);
        return finish(Result, static_cast<bool>(Result));
    }

    std::expected<RelationResult, ParseError> comparison()
    {
        auto const LHS = sum();
        auto const Op  = comparisonOperator();
        if (!Op.has_value())
        {
            fail(ParseErrors::Syntax, "expected a comparison");
            return std::unexpected(*mError);
        }
        auto const RHS = sum();
        expectEnd();
        // (n / d) ⋈ 0 with a literal d > 0 is n ⋈ 0. A symbolic denominator has an unknown sign, so the quotient stays an
        // exact division.
        auto const Difference = plus(LHS, negate(RHS));
        if (Difference.hasFailed())
            return finish(RelationResult { false }, false);
        auto const Result =
            relation(*Op, !isOne(Difference.SymbolicDenominator) ? asInteger(Difference) : Difference.Numerator, constant(mCtx, 0));
        auto const* Rel = std::get_if<Relation>(&Result);
        return finish(Result, !Rel || static_cast<bool>(Rel->Value));
    }

private:
    Context&                  mCtx;
    std::string_view          mText;
    std::size_t               mPos     = 0;
    std::uint32_t             mNesting = 0;    // the unary calls in progress
    std::optional<ParseError> mError;          // the first error; parsing goes on to the end without reporting more

    void fail(ParseErrors const Kind, std::string Detail)
    {
        if (!mError)
            mError = ParseError { Kind, std::move(Detail) };
    }

    /// \brief \p Value, or the first error, or an overflow when \p Valid is false.
    template<typename T>
    std::expected<T, ParseError> finish(T Value, bool const Valid) const
    {
        if (mError)
            return std::unexpected(*mError);
        if (!Valid)
            return std::unexpected(
                ParseError { ParseErrors::Overflow, "a value leaves the int64 range or a node is deeper than MaxDepth" }
            );
        return Value;
    }

    /// \brief Skips whitespace.
    void skipSpace()
    {
        while (mPos < mText.size() && isSpace(mText[mPos]))
            ++mPos;
    }

    bool accept(std::string_view const Token)
    {
        skipSpace();
        if (mText.substr(mPos).starts_with(Token))
        {
            mPos += Token.size();
            return true;
        }
        return false;
    }

    void expect(char const C)
    {
        if (!accept(std::string_view(&C, 1)))
            fail(ParseErrors::Syntax, std::string("expected '") + C + "' at " + std::to_string(mPos));
    }

    void expectEnd()
    {
        skipSpace();
        if (mPos != mText.size())
            fail(ParseErrors::Syntax, "trailing text at " + std::to_string(mPos));
    }

    std::string_view name()
    {
        skipSpace();
        auto const Start = mPos;
        // Accept the characters symbol() accepts. std::isalnum depends on the process locale.
        auto const isNameCharacter = [](char const C)
        { return (C >= 'a' && C <= 'z') || (C >= 'A' && C <= 'Z') || (C >= '0' && C <= '9') || C == '_'; };
        while (mPos < mText.size() && isNameCharacter(mText[mPos]))
            ++mPos;
        if (Start == mPos || std::isdigit(static_cast<unsigned char>(mText[Start])))
        {
            fail(ParseErrors::Syntax, "expected a name at " + std::to_string(Start));
            return {};
        }
        return mText.substr(Start, mPos - Start);
    }

    std::optional<Comparisons> comparisonOperator()
    {
        if (accept("=="))
            return Comparisons::Equal;
        if (accept("!="))
            return Comparisons::NotEqual;
        if (accept("<="))
            return Comparisons::LessEqual;
        if (accept(">="))
            return Comparisons::GreaterEqual;
        if (accept("<"))
            return Comparisons::Less;
        if (accept(">"))
            return Comparisons::Greater;
        return std::nullopt;
    }

    /// \brief A division outside floor, ceiling and truncate is exact: `n / (d·p)` is `exactdiv(n, d·p)`.
    static Expr asInteger(Fraction const& F)
    {
        if (F.hasFailed())
            return Expr {};
        if (F.isInteger())
            return F.Numerator;
        auto& Ctx = F.Numerator->context();
        return exactDiv(
            F.Numerator, isOne(F.SymbolicDenominator) ? constant(Ctx, F.Denominator) : scale(F.Denominator, F.SymbolicDenominator)
        );
    }

    Fraction sum()
    {
        std::vector<Fraction> Summands { product() };
        while (!mError)
        {
            skipSpace();
            if (accept("+"))
                Summands.push_back(product());
            else if (mPos < mText.size() && mText[mPos] == '-')
            {
                ++mPos;
                Summands.push_back(negate(product()));
            }
            else
                break;
        }
        if (Summands.size() == 1)
            return Summands.front();
        // A pairwise rewrite of a printed integer sum can overflow before a later summand would have prevented it.
        if (std::ranges::all_of(Summands, [](Fraction const& F) { return !F.hasFailed() && F.isInteger(); }))
        {
            std::vector<Term> Terms;
            for (auto const& F : Summands)
                Terms.push_back(Term { 1, F.Numerator });
            return integer(add(mCtx, Terms));
        }
        auto Value = Summands.front();
        for (std::size_t i = 1; i < Summands.size(); ++i)
            Value = plus(Value, Summands[i]);
        return Value;
    }

    Fraction product()
    {
        std::vector<Factor> Factors { unary() };
        while (!mError)
        {
            skipSpace();
            if (mText.substr(mPos).starts_with("**"))
            {
                fail(ParseErrors::Syntax, "unexpected '**'");
                break;
            }
            if (accept("*"))
                Factors.push_back(unary());
            else if (accept("/"))
                Factors = { Factor { divide(times(Factors), evaluated(unary())) } };
            else
                return times(Factors);
        }
        return overflowed();
    }

    /// \brief A signed power. Every recursive path of the parser passes through here, so its nesting bounds the
    ///        recursion depth.
    Factor unary()
    {
        if (mNesting == MaxDepth)
        {
            fail(ParseErrors::Overflow, "nesting deeper than MaxDepth at " + std::to_string(mPos));
            return Factor { overflowed() };
        }
        ++mNesting;
        auto Result = signedPower();
        --mNesting;
        return Result;
    }

    /// \brief A power after any number of signs. Signs do not count toward the nesting limit.
    Factor signedPower()
    {
        bool Negated = false;
        for (;;)
            if (accept("-"))
                Negated = !Negated;
            else if (!accept("+"))
                break;
        auto F    = powerExpr();
        F.Negated = Negated;
        return F;
    }

    Factor powerExpr()
    {
        auto const Base = atom();
        if (!accept("**"))
            return Factor { Base };
        auto const Exponent = evaluated(unary());
        if (Exponent.hasFailed())
            return Factor { overflowed() };
        auto const Literal = Exponent.isInteger() ? literal(Exponent.Numerator) : std::nullopt;
        if (!Literal)
        {
            fail(ParseErrors::Syntax, "exponent must be an integer literal");
            return Factor { overflowed() };
        }
        if (*Literal < 0 || !Base.isInteger())
            return Factor { power(Base, *Literal) };
        return Factor { Base, *Literal };
    }

    Fraction atom()
    {
        skipSpace();
        if (mPos >= mText.size())
        {
            fail(ParseErrors::Syntax, "unexpected end");
            return overflowed();
        }
        if (accept("("))
        {
            auto const Value = sum();
            expect(')');
            return Value;
        }
        if (std::isdigit(static_cast<unsigned char>(mText[mPos])))
        {
            auto const Start = mPos;
            while (mPos < mText.size() && std::isdigit(static_cast<unsigned char>(mText[mPos])))
                ++mPos;
            if (mPos < mText.size() && mText[mPos] == '.')
            {
                fail(ParseErrors::NonIntegerLiteral, "decimal literals are not supported; expected an integer");
                return overflowed();
            }
            std::int64_t Value   = 0;
            auto const [Ptr, Ec] = std::from_chars(mText.data() + Start, mText.data() + mPos, Value);
            if (Ec != std::errc {})
            {
                fail(ParseErrors::Overflow, "integer literal exceeds the supported range [-INT64_MAX, INT64_MAX]");
                return overflowed();
            }
            return integer(constant(mCtx, Value));
        }
        auto const Name = name();
        if (mError)
            return overflowed();
        if (!accept("("))
            return integer(symbol(mCtx, Name));
        std::vector<Fraction> Args;
        if (!accept(")"))
        {
            do
                Args.push_back(sum());
            while (!mError && accept(","));
            expect(')');
        }
        if (mError)
            return overflowed();
        return call(Name, Args);
    }

    Fraction call(std::string_view const Name, std::vector<Fraction> const& Args)
    {
        auto const arity = [&](std::size_t const N)
        {
            if (Args.size() != N)
                fail(ParseErrors::Syntax, std::string(Name) + " takes " + std::to_string(N) + " arguments");
            return Args.size() == N;
        };
        // floor, ceiling and truncate turn a fraction n/(d·p) into an integer division.
        auto const divisorOf = [&](Fraction const& F)
        { return isOne(F.SymbolicDenominator) ? constant(mCtx, F.Denominator) : scale(F.Denominator, F.SymbolicDenominator); };
        if (Name == "floor")
        {
            if (!arity(1))
                return overflowed();
            return integer(floorDiv(Args[0].Numerator, divisorOf(Args[0])));
        }
        if (Name == "ceiling")
        {
            if (!arity(1))
                return overflowed();
            return integer(ceilDiv(Args[0].Numerator, divisorOf(Args[0])));
        }
        if (Name == "truncate")
        {
            if (!arity(1))
                return overflowed();
            return integer(truncDiv(Args[0].Numerator, divisorOf(Args[0])));
        }
        std::vector<Expr> Integers;
        for (auto const& A : Args)
            Integers.push_back(asInteger(A));
        if (Name == "mod" || Name == "Mod")
        {
            if (!arity(2))
                return overflowed();
            return integer(mod(Integers[0], Integers[1]));
        }
        // The division names that toString prints.
        if (Name == "floordiv" || Name == "ceildiv" || Name == "truncdiv")
        {
            if (!arity(2))
                return overflowed();
            auto const Divide = Name == "floordiv" ? floorDiv : (Name == "ceildiv" ? ceilDiv : truncDiv);
            return integer(Divide(Integers[0], Integers[1]));
        }
        if (Name == "exactdiv")
        {
            if (!arity(2))
                return overflowed();
            return integer(exactDiv(Integers[0], Integers[1]));
        }
        if ((Name == "min" || Name == "Min" || Name == "max" || Name == "Max") && Integers.empty())
        {
            fail(ParseErrors::Syntax, std::string(Name) + " takes at least 1 argument");
            return overflowed();
        }
        if (Name == "min" || Name == "Min")
            return integer(min(Integers));
        if (Name == "max" || Name == "Max")
            return integer(max(Integers));
        if (Name == "abs" || Name == "Abs")
        {
            if (!arity(1))
                return overflowed();
            return integer(abs(Integers[0]));
        }
        fail(ParseErrors::UnknownFunction, std::string(Name));
        return overflowed();
    }
};

}    // namespace

std::expected<Expr, ParseError> parseExpr(Context& Ctx, std::string_view const Text)
{
    return Parser(Ctx, Text).expression();
}

std::expected<RelationResult, ParseError> parseRelation(Context& Ctx, std::string_view const Text)
{
    auto Trimmed = Text;
    while (!Trimmed.empty() && isSpace(Trimmed.front()))
        Trimmed.remove_prefix(1);
    while (!Trimmed.empty() && isSpace(Trimmed.back()))
        Trimmed.remove_suffix(1);
    if (Trimmed == "True" || Trimmed == "False")
        return RelationResult { Trimmed == "True" };
    return Parser(Ctx, Text).comparison();
}

}    // namespace musym::core
