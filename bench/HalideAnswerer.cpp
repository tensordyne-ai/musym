// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "HalideAnswerer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <Halide.h>

namespace musym::bench
{

namespace
{

using Halide::Expr;
using Halide::Internal::as_const_int;
using Halide::Internal::ConstantInterval;
using Halide::Internal::Interval;
using Halide::Internal::ModulusRemainder;
using Halide::Internal::Scope;
using Halide::Internal::simplify;

using OptInt = std::optional<std::int64_t>;

/// \brief A query or fact that Halide's integer IR cannot express.
struct Unsupported : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

/// \brief A text outside SymEngine's syntax and the core printer's.
struct SyntaxError : Unsupported
{
    SyntaxError() : Unsupported("a syntax error") {}
};

/// \brief `-Value`; throws \c Unsupported for the one int64 without a negation.
std::int64_t checkedNegation(std::int64_t Value)
{
    if (Value == std::numeric_limits<std::int64_t>::min())
        throw Unsupported { "a literal beyond int64" };
    return -Value;
}

Halide::Type int64()
{
    return Halide::Int(64);
}

Expr literal(std::int64_t Value)
{
    return Halide::Internal::make_const(int64(), Value);
}

std::int64_t checkedProduct(std::int64_t A, std::int64_t B)
{
    std::int64_t Product = 0;
    if (__builtin_mul_overflow(A, B, &Product))
        throw Unsupported { "a literal beyond int64" };
    return Product;
}

/// \brief Floor division as musym defines it. Halide's `/` and `%` are Euclidean, which is floor division for a
/// positive divisor.
Expr floorDiv(Expr const& A, Expr const& B)
{
    if (auto const Divisor = as_const_int(B))
    {
        if (*Divisor == 0)
            throw Unsupported { "a division by zero" };
        return *Divisor > 0 ? A / B : (literal(0) - A) / literal(checkedNegation(*Divisor));
    }
    return Halide::select(B < 0, (literal(0) - A) / (literal(0) - B), A / B);
}

/// \brief The remainder of \c floorDiv, with the sign of the divisor.
Expr floorMod(Expr const& A, Expr const& B)
{
    if (auto const Divisor = as_const_int(B))
    {
        if (*Divisor == 0)
            throw Unsupported { "a division by zero" };
        return *Divisor > 0 ? A % B : literal(0) - ((literal(0) - A) % literal(checkedNegation(*Divisor)));
    }
    return Halide::select(B < 0, literal(0) - ((literal(0) - A) % (literal(0) - B)), A % B);
}

/// \brief A parsed value: \c Numerator divided by \c Denominator, which is the literal 1 for an integer.
struct Value
{
    Expr Numerator;
    Expr Denominator = literal(1);

    bool isInteger() const
    {
        auto const Literal = as_const_int(Denominator);
        return Literal && *Literal == 1;
    }

    Expr integer() const
    {
        if (!isInteger())
            throw Unsupported { "a non-integer argument" };
        return Numerator;
    }
};

Expr times(Expr const& A, Expr const& B)
{
    auto const isOne = [](Expr const& E)
    {
        auto const Literal = as_const_int(E);
        return Literal && *Literal == 1;
    };
    return isOne(A) ? B : isOne(B) ? A : A * B;
}

Value sum(Value const& A, Value const& B)
{
    if (A.isInteger() && B.isInteger())
        return { A.Numerator + B.Numerator };
    auto const Left = as_const_int(A.Denominator), Right = as_const_int(B.Denominator);
    if (Left && Right)
    {
        // The least common multiple; std::lcm is undefined when it does not fit.
        auto const Common = checkedProduct(*Left / std::gcd(*Left, *Right), *Right);
        return { times(A.Numerator, literal(Common / *Left)) + times(B.Numerator, literal(Common / *Right)), literal(Common) };
    }
    if (Halide::Internal::equal(A.Denominator, B.Denominator))
        return { A.Numerator + B.Numerator, A.Denominator };
    return { times(A.Numerator, B.Denominator) + times(B.Numerator, A.Denominator), times(A.Denominator, B.Denominator) };
}

Value negated(Value const& A)
{
    return { literal(0) - A.Numerator, A.Denominator };
}

Value product(Value const& A, Value const& B)
{
    auto const Left = as_const_int(A.Denominator), Right = as_const_int(B.Denominator);
    if (Left && Right)
        return { times(A.Numerator, B.Numerator), literal(checkedProduct(*Left, *Right)) };
    return { times(A.Numerator, B.Numerator), times(A.Denominator, B.Denominator) };
}

Value quotient(Value const& A, Value const& B)
{
    Value Result = product(A, { B.Denominator, B.Numerator });
    if (auto const Denominator = as_const_int(Result.Denominator))
    {
        if (*Denominator == 0)
            throw Unsupported { "a division by zero" };
        if (*Denominator < 0)
            Result = { literal(0) - Result.Numerator, literal(checkedNegation(*Denominator)) };
    }
    return Result;
}

Expr floorOf(Value const& A)
{
    return A.isInteger() ? A.Numerator : floorDiv(A.Numerator, A.Denominator);
}

Expr ceilingOf(Value const& A)
{
    return literal(0) - floorOf(negated(A));
}

/// \brief \p A rounded toward zero.
Expr truncateOf(Value const& A)
{
    if (A.isInteger())
        return A.Numerator;
    auto const Positive = (A.Numerator >= 0 && A.Denominator > 0) || (A.Numerator <= 0 && A.Denominator < 0);
    return Halide::select(Positive, floorOf(A), ceilingOf(A));
}

/// \brief Parses SymEngine's syntax and the core printer's into Halide's IR, with no rewrite beyond the translation.
class Parser final
{
public:
    explicit Parser(std::string_view Text) : mText(Text) {}

    Expr expression()
    {
        auto const Result = sumOf().integer();
        expectEnd();
        return Result;
    }

    Expr relation()
    {
        skip();
        for (auto const& [Text, Truth] : { std::pair { "True", true }, std::pair { "False", false } })
            if (mText.substr(mPosition) == Text)
                return Halide::Internal::make_bool(Truth);
        auto const Left = sumOf();
        skip();
        std::string_view Operator;
        for (std::string_view const Candidate : { "==", "!=", "<=", ">=", "<", ">" })
            if (mText.substr(mPosition).starts_with(Candidate))
            {
                Operator = Candidate;
                break;
            }
        if (Operator.empty())
            throw SyntaxError {};
        mPosition += Operator.size();
        auto const Right = sumOf();
        expectEnd();
        Expr A = Left.Numerator, B = Right.Numerator;
        if (!Left.isInteger() || !Right.isInteger())
        {
            // A positive literal denominator scales a side without changing the comparison.
            auto const LeftDenominator = as_const_int(Left.Denominator), RightDenominator = as_const_int(Right.Denominator);
            if (!LeftDenominator || !RightDenominator)
                throw Unsupported { "a comparison of symbolic quotients" };
            A = times(Left.Numerator, literal(*RightDenominator));
            B = times(Right.Numerator, literal(*LeftDenominator));
        }
        if (Operator == "==")
            return A == B;
        if (Operator == "!=")
            return A != B;
        if (Operator == "<=")
            return A <= B;
        if (Operator == ">=")
            return A >= B;
        return Operator == "<" ? A < B : A > B;
    }

private:
    void skip()
    {
        while (mPosition < mText.size() && mText[mPosition] == ' ')
            ++mPosition;
    }

    bool accept(std::string_view Token)
    {
        skip();
        if (!mText.substr(mPosition).starts_with(Token))
            return false;
        mPosition += Token.size();
        return true;
    }

    void expect(std::string_view Token)
    {
        if (!accept(Token))
            throw SyntaxError {};
    }

    void expectEnd()
    {
        skip();
        if (mPosition != mText.size())
            throw SyntaxError {};
    }

    Value sumOf()
    {
        Value Result = accept("-") ? negated(termOf()) : termOf();
        while (true)
            if (accept("+"))
                Result = sum(Result, termOf());
            else if (accept("-"))
                Result = sum(Result, negated(termOf()));
            else
                return Result;
    }

    Value termOf()
    {
        Value Result = powerOf();
        while (true)
            if (accept("*"))
                Result = product(Result, powerOf());
            else if (accept("/"))
                Result = quotient(Result, powerOf());
            else
                return Result;
    }

    Value powerOf()
    {
        if (accept("-"))
            return negated(powerOf());
        Value const Base = atom();
        if (!accept("**"))
            return Base;
        // SymEngine prints a negative exponent in parentheses: `x**(-1)`.
        bool const Parenthesized = accept("(");
        bool const Negative      = accept("-");
        auto const Exponent      = integerLiteral();
        if (Parenthesized)
            expect(")");
        // The power is built as a product of `Exponent` factors, and a base other than 0, 1 or -1 overflows int64
        // beyond an exponent of 63.
        constexpr std::int64_t MaxExponent = 64;
        if (Exponent > MaxExponent)
            throw Unsupported { "an exponent above 64" };
        Value Result { literal(1) };
        for (std::int64_t i = 0; i < Exponent; ++i)
            Result = product(Result, Base);
        return Negative ? quotient({ literal(1) }, Result) : Result;
    }

    std::int64_t integerLiteral()
    {
        skip();
        std::int64_t Value  = 0;
        auto const   Parsed = std::from_chars(mText.data() + mPosition, mText.data() + mText.size(), Value);
        if (Parsed.ec != std::errc {})
        {
            if (Parsed.ec == std::errc::result_out_of_range)
                throw Unsupported { "a literal beyond int64" };
            throw SyntaxError {};
        }
        mPosition = static_cast<std::size_t>(Parsed.ptr - mText.data());
        return Value;
    }

    Value atom()
    {
        skip();
        if (mPosition >= mText.size())
            throw SyntaxError {};
        if (std::isdigit(static_cast<unsigned char>(mText[mPosition])) != 0)
            return { literal(integerLiteral()) };
        if (accept("("))
        {
            auto const Inner = sumOf();
            expect(")");
            return Inner;
        }
        auto const Start = mPosition;
        while (mPosition < mText.size() && (std::isalnum(static_cast<unsigned char>(mText[mPosition])) != 0 || mText[mPosition] == '_'))
            ++mPosition;
        std::string const Name(mText.substr(Start, mPosition - Start));
        if (Name.empty())
            throw SyntaxError {};
        if (!accept("("))
            return { Halide::Internal::Variable::make(int64(), Name) };
        std::vector<Value> Arguments { sumOf() };
        while (accept(","))
            Arguments.push_back(sumOf());
        expect(")");
        return call(Name, Arguments);
    }

    static Value call(std::string const& Name, std::vector<Value> const& Arguments)
    {
        auto const arity = [&](std::size_t Count)
        {
            if (Arguments.size() != Count)
                throw Unsupported { Name + " with " + std::to_string(Arguments.size()) + " arguments" };
        };
        if (Name == "floor" || Name == "ceiling" || Name == "truncate" || Name == "abs")
            arity(1);
        if (Name == "mod" || Name == "floordiv" || Name == "ceildiv" || Name == "truncdiv" || Name == "exactdiv")
            arity(2);
        if (Name == "floor")
            return { floorOf(Arguments[0]) };
        if (Name == "ceiling")
            return { ceilingOf(Arguments[0]) };
        if (Name == "truncate")
            return { truncateOf(Arguments[0]) };
        if (Name == "floordiv")
            return { floorOf(quotient(Arguments[0], Arguments[1])) };
        if (Name == "ceildiv")
            return { ceilingOf(quotient(Arguments[0], Arguments[1])) };
        if (Name == "truncdiv")
            return { truncateOf(quotient(Arguments[0], Arguments[1])) };
        if (Name == "exactdiv")
            return quotient(Arguments[0], Arguments[1]);
        if (Name == "mod")
            return { floorMod(Arguments[0].integer(), Arguments[1].integer()) };
        if (Name == "abs")
        {
            auto const A = Arguments[0].integer();
            return { Halide::max(A, literal(0) - A) };
        }
        if (Name == "min" || Name == "max")
        {
            Expr Result = Arguments[0].integer();
            for (std::size_t i = 1; i < Arguments.size(); ++i)
                Result = Name == "min" ? Halide::min(Result, Arguments[i].integer()) : Halide::max(Result, Arguments[i].integer());
            return { Result };
        }
        throw Unsupported { "the function " + Name };
    }

    std::string_view mText;
    std::size_t      mPosition = 0;
};

/// \brief The names of the variables in an expression.
class VariableNames final : public Halide::Internal::IRVisitor
{
public:
    std::set<std::string> Names;

private:
    using IRVisitor::visit;

    void visit(Halide::Internal::Variable const* Node) override { Names.insert(Node->name); }
};

std::set<std::string> variablesOf(Expr const& E)
{
    VariableNames Visitor;
    E.accept(&Visitor);
    return std::move(Visitor.Names);
}

/// \brief The literal coefficient and the rest of \p E as `c*x + rest`, with the rest free of \p X; nullopt when \p E
/// does not have that form. Halide's simplifier proves that the rest is free of \p X.
std::optional<std::pair<std::int64_t, Expr>> linearIn(Expr const& E, std::string const& X)
{
    auto const Variable    = Halide::Internal::Variable::make(int64(), X);
    auto const Coefficient = as_const_int(simplify(Halide::Internal::substitute(X, Variable + 1, E) - E));
    if (!Coefficient || *Coefficient == 0)
        return std::nullopt;
    auto Rest = simplify(E - literal(*Coefficient) * Variable);
    if (Halide::Internal::expr_uses_var(Rest, X))
        return std::nullopt;
    return std::pair { *Coefficient, std::move(Rest) };
}

std::int64_t floorDivide(std::int64_t A, std::int64_t B)
{
    return A / B - ((A % B != 0) && ((A < 0) != (B < 0)) ? 1 : 0);
}

/// \brief A comparison `D <= 0` or `D == 0` for a relation fact; nullopt for `!=` and anything else.
std::optional<std::pair<Expr, bool>> asDifference(Expr const& Fact)
{
    using namespace Halide::Internal;
    if (auto const* Node = Fact.as<LE>())
        return std::pair { Node->a - Node->b, false };
    if (auto const* Node = Fact.as<LT>())
        return std::pair { Node->a - Node->b + 1, false };
    if (auto const* Node = Fact.as<GE>())
        return std::pair { Node->b - Node->a, false };
    if (auto const* Node = Fact.as<GT>())
        return std::pair { Node->b - Node->a + 1, false };
    if (auto const* Node = Fact.as<EQ>())
        return std::pair { Node->a - Node->b, true };
    return std::nullopt;
}

/// \brief The literal ends of each bounded symbol.
using LiteralBounds = std::map<std::string, std::pair<OptInt, OptInt>>;

/// \brief A fact list in Halide's channels: equalities with a unit-coefficient symbol are substituted, single-symbol
/// bounds go to the bounds scopes, one `mod(x, c) == r` per symbol goes to the alignment scope, and every other fact is
/// an assumption.
struct EncodedFacts
{
    std::vector<std::pair<std::string, Expr>> Substitutions;    ///< in the order to apply them
    std::vector<Expr>                         Assumptions;
    Scope<Interval>                           Bounds;            ///< the literal ends
    Scope<ConstantInterval>                   ConstantBounds;    ///< the literal ends
    Scope<Interval>                           SymbolicBounds;    ///< the ends that assumptions give, and the literal ones
    Scope<ModulusRemainder>                   Alignment;
    bool                                      HasSymbolicBounds = false;
};

bool isAlignment(Expr const& Fact, EncodedFacts& Facts)
{
    using namespace Halide::Internal;
    auto const* Equal = Fact.as<EQ>();
    if (Equal == nullptr)
        return false;
    for (auto const& [Side, Other] : { std::pair { Equal->a, Equal->b }, std::pair { Equal->b, Equal->a } })
    {
        auto const* Remainder = Side.as<Mod>();
        auto const  Value     = as_const_int(Other);
        if (Remainder == nullptr || !Value || Remainder->a.as<Variable>() == nullptr)
            continue;
        auto const Modulus = as_const_int(Remainder->b);
        auto const Name    = Remainder->a.as<Variable>()->name;
        // ModulusRemainder::intersect keeps only one of two moduli, so a second fact about a symbol is an assumption.
        if (!Modulus || *Modulus <= 0 || Facts.Alignment.contains(Name))
            continue;
        auto const Residue = *Value % *Modulus;
        Facts.Alignment.push(Name, ModulusRemainder(*Modulus, Residue < 0 ? Residue + *Modulus : Residue));
        return true;
    }
    return false;
}

bool isBound(Expr const& Fact, LiteralBounds& Literals)
{
    auto const Names      = variablesOf(Fact);
    auto const Difference = asDifference(Fact);
    if (Names.size() != 1 || !Difference)
        return false;
    auto const& Name   = *Names.begin();
    auto const  Linear = linearIn(Difference->first, Name);
    auto const  Rest   = Linear ? as_const_int(Linear->second) : std::nullopt;
    // c*x + r <= 0, or == 0. Negating c or r must not overflow.
    auto const Coefficient = Linear ? Linear->first : 0;
    if (!Rest || *Rest == std::numeric_limits<std::int64_t>::min() || Coefficient == std::numeric_limits<std::int64_t>::min())
        return false;
    auto& [Low, High]      = Literals[Name];
    auto const tightenLow  = [&](std::int64_t V) { Low = Low ? std::max(*Low, V) : V; };
    auto const tightenHigh = [&](std::int64_t V) { High = High ? std::min(*High, V) : V; };
    if (Difference->second)
    {
        if (*Rest % Coefficient != 0)
            return false;
        tightenLow(-*Rest / Coefficient);
        tightenHigh(-*Rest / Coefficient);
    }
    else if (Coefficient > 0)
        tightenHigh(floorDivide(-*Rest, Coefficient));
    else
        tightenLow(-floorDivide(-*Rest, -Coefficient));
    return true;
}

bool isSelfReferential(Expr const& Fact)
{
    using namespace Halide::Internal;
    auto const* Equal = Fact.as<EQ>();
    if (Equal == nullptr)
        return false;
    auto const refersTo = [](Expr const& Side, Expr const& Other)
    { return Side.as<Variable>() != nullptr && expr_uses_var(Other, Side.as<Variable>()->name); };
    return refersTo(Equal->a, Equal->b) || refersTo(Equal->b, Equal->a);
}

/// \brief The names of both sides of an equality between two variables; nullopt for any other fact.
std::optional<std::pair<std::string, std::string>> equatedVariables(Expr const& Fact)
{
    using namespace Halide::Internal;
    auto const* Equal = Fact.as<EQ>();
    if (Equal == nullptr || Equal->a.as<Variable>() == nullptr || Equal->b.as<Variable>() == nullptr)
        return std::nullopt;
    return std::pair { Equal->a.as<Variable>()->name, Equal->b.as<Variable>()->name };
}

Interval intervalOf(std::pair<OptInt, OptInt> const& Ends)
{
    return { Ends.first ? literal(*Ends.first) : Interval::neg_inf(), Ends.second ? literal(*Ends.second) : Interval::pos_inf() };
}

/// \brief Fills the bounds scopes. Halide relaxes a symbol over an interval whose ends can hold other symbols, as its
/// bounds inference does for loop variables. Each assumption such as `2*i <= n - 1` gives such an end to the first symbol
/// by name whose end it can be. The assumptions are taken in the order of their text, so that the ends do not depend on
/// the order of the facts. A symbol inside an end keeps its literal bounds out of that scope, so that the end stays
/// comparable with the rest of the query.
void fillBounds(EncodedFacts& Facts, LiteralBounds const& Literals)
{
    std::map<std::string, Interval>           Ends;
    std::set<std::string>                     InsideEnds;
    std::vector<std::pair<std::string, Expr>> Ordered;
    for (auto const& Fact : Facts.Assumptions)
    {
        std::ostringstream Text;
        Text << Fact;
        Ordered.emplace_back(Text.str(), Fact);
    }
    std::ranges::sort(Ordered, {}, &std::pair<std::string, Expr>::first);
    for (auto const& [Text, Fact] : Ordered)
    {
        auto const Difference = asDifference(Fact);
        if (!Difference || Difference->second)
            continue;
        for (auto const& Name : variablesOf(Fact))
        {
            auto const Linear = InsideEnds.contains(Name) ? std::nullopt : linearIn(Difference->first, Name);
            if (!Linear || Linear->first == std::numeric_limits<std::int64_t>::min())
                continue;
            auto const Others = variablesOf(Linear->second);
            if (Others.empty() || std::ranges::any_of(Others, [&](auto const& Other) { return Ends.contains(Other); }))
                continue;
            // c*x + rest <= 0 gives the upper end floor(-rest/c), and -c*x + rest <= 0 the lower end ceil(rest/c).
            auto const Known = Literals.find(Name);
            auto&      Range =
                Ends.try_emplace(Name, Known == Literals.end() ? Interval::everything() : intervalOf(Known->second)).first->second;
            Expr const Negated = literal(0) - Linear->second;
            if (Linear->first > 0)
                Range.max = Interval::make_min(Range.max, simplify(Negated / literal(Linear->first)));
            else
                Range.min = Interval::make_max(Range.min, simplify(literal(0) - Negated / literal(-Linear->first)));
            InsideEnds.insert(Others.begin(), Others.end());
            break;
        }
    }
    Facts.HasSymbolicBounds = !Ends.empty();
    for (auto const& [Name, Range] : Ends)
        Facts.SymbolicBounds.push(Name, Range);
    for (auto const& [Name, Range] : Literals)
    {
        if (!Range.first && !Range.second)
            continue;
        Facts.Bounds.push(Name, intervalOf(Range));
        ConstantInterval Constant;
        Constant.min_defined = Range.first.has_value();
        Constant.min         = Range.first.value_or(0);
        Constant.max_defined = Range.second.has_value();
        Constant.max         = Range.second.value_or(0);
        Facts.ConstantBounds.push(Name, Constant);
        if (!Ends.contains(Name) && !InsideEnds.contains(Name))
            Facts.SymbolicBounds.push(Name, intervalOf(Range));
    }
}

EncodedFacts encode(std::vector<Expr> Facts)
{
    EncodedFacts  Result;
    LiteralBounds Literals;
    // 1.) Substitute each equality that has a unit-coefficient symbol, the first such symbol by name, in order.
    for (std::size_t i = 0; i < Facts.size();)
    {
        auto const                                  Difference = asDifference(Facts[i]);
        std::optional<std::pair<std::string, Expr>> Substitution;
        if (Difference && Difference->second)
            for (auto const& Name : variablesOf(Facts[i]))
                if (auto const Linear = linearIn(Difference->first, Name); Linear && (Linear->first == 1 || Linear->first == -1))
                {
                    Substitution = { Name, Linear->first == 1 ? simplify(literal(0) - Linear->second) : Linear->second };
                    break;
                }
        if (!Substitution)
        {
            ++i;
            continue;
        }
        Facts.erase(Facts.begin() + static_cast<std::ptrdiff_t>(i));
        for (auto& Fact : Facts)
            Fact = Halide::Internal::substitute(Substitution->first, Substitution->second, Fact);
        Result.Substitutions.push_back(std::move(*Substitution));
    }
    // 2.) Split the rest into the channels. Halide's simplifier rewrites a variable with an equality assumption
    // about it, and recurses forever on one such as `x == x`, or on a cycle of equalities between two variables such as
    // `x == y` and `y == x`. So facts it simplifies to true are dropped, as is an equality whose variable side appears
    // on its other side, and an equality between two variables that the earlier ones already equate.
    std::map<std::string, std::string> Equated;    // each variable of an equality assumption to the next one it equals
    auto const                         representative = [&](std::string Name)
    {
        for (auto Next = Equated.find(Name); Next != Equated.end(); Next = Equated.find(Name))
            Name = Next->second;
        return Name;
    };
    for (auto const& Fact : Facts)
    {
        auto const Simplified = simplify(Fact);
        if (Halide::Internal::is_const_one(Simplified) || isSelfReferential(Simplified))
            continue;
        if (auto const Variables = equatedVariables(Simplified))
        {
            auto const Left = representative(Variables->first), Right = representative(Variables->second);
            if (Left == Right)
                continue;
            Equated[Left] = Right;
        }
        if (isAlignment(Simplified, Result) || isBound(Simplified, Literals))
            continue;
        // The simplifier learns from `!(a == b)`, and nothing from `a != b`. From `a < b` it can learn too much: with 1
        // as the lower bound of b, it concludes 2 <= b even if nothing bounds a.
        auto const* Unequal = Simplified.as<Halide::Internal::NE>();
        auto const* Less    = Simplified.as<Halide::Internal::LT>();
        Result.Assumptions.push_back(
            Unequal != nullptr ? !(Unequal->a == Unequal->b)
            : Less != nullptr  ? simplify(Less->a + 1) <= Less->b
                               : Simplified
        );
    }
    fillBounds(Result, Literals);
    return Result;
}

/// \brief Prints \p E in the core's syntax, which the core's parser reads (`normalize`).
std::string print(Expr const& E)
{
    using namespace Halide::Internal;
    auto const binary = [](char const* Name, Expr const& A, Expr const& B)
    { return std::string(Name) + "(" + print(A) + ", " + print(B) + ")"; };
    if (auto const Literal = as_const_int(E))
        return *Literal < 0 ? "(" + std::to_string(*Literal) + ")" : std::to_string(*Literal);
    if (auto const* Node = E.as<Variable>())
        return Node->name;
    if (auto const* Node = E.as<Add>())
        return "(" + print(Node->a) + " + " + print(Node->b) + ")";
    if (auto const* Node = E.as<Sub>())
        return "(" + print(Node->a) + " - " + print(Node->b) + ")";
    if (auto const* Node = E.as<Mul>())
        return "(" + print(Node->a) + "*" + print(Node->b) + ")";
    if (auto const* Node = E.as<Min>())
        return binary("min", Node->a, Node->b);
    if (auto const* Node = E.as<Max>())
        return binary("max", Node->a, Node->b);
    if (auto const* Node = E.as<Div>())
    {
        auto const Divisor = as_const_int(Node->b);
        if (!Divisor)
            return binary("ediv", Node->a, Node->b);
        return *Divisor > 0 ? binary("floordiv", Node->a, Node->b)
                            : "(-" + binary("floordiv", Node->a, literal(checkedNegation(*Divisor))) + ")";
    }
    if (auto const* Node = E.as<Mod>())
    {
        auto const Divisor = as_const_int(Node->b);
        return Divisor ? binary("mod", Node->a, literal(*Divisor < 0 ? checkedNegation(*Divisor) : *Divisor))
                       : binary("emod", Node->a, Node->b);
    }
    if (auto const* Node = E.as<Cast>(); Node != nullptr && Node->type == Node->value.type())
        return print(Node->value);
    throw Unsupported { "a form the core does not print" };
}

/// \brief Narrows \p Range to \p Low and \p High where they are tighter.
void tighten(std::pair<OptInt, OptInt>& Range, OptInt Low, OptInt High)
{
    if (Low && (!Range.first || *Low > *Range.first))
        Range.first = Low;
    if (High && (!Range.second || *High < *Range.second))
        Range.second = High;
}

class HalideAnswerer final : public Answerer
{
public:
    explicit HalideAnswerer(std::vector<CorpusQuery> const& Queries)
    {
        mQueries.reserve(Queries.size());
        std::map<std::vector<std::string>, std::optional<std::size_t>> FactLists;
        for (auto const& Query : Queries)
        {
            auto [Entry, Created] = FactLists.try_emplace(Query.Facts);
            if (Created)
                if (auto Facts = translateFacts(Query.Facts))
                {
                    Entry->second = mFactLists.size();
                    mFactLists.push_back(std::move(*Facts));
                }
            mQueries.push_back(Entry->second ? translate(Query, *Entry->second) : std::nullopt);
        }
        reset();
    }

    bool isParsed(std::size_t Index) const override { return mQueries[Index].has_value(); }

    /// \brief The time covers the one call a user makes for the query: simplify for a canonical form, find_constant_bounds
    /// for a range or sign, and for a proof the step that decides it (\ref proved): up to two simplify calls, or taking
    /// and comparing bounds. The full time covers every Halide call used to compute the answer, and for the first query
    /// with a fact list also encoding the facts. An isolated query encodes its own. Neither time covers printing.
    Answer answer(std::size_t Index, bool Isolated) override
    {
        if (!mQueries[Index])
            return { "!unparsed", 0 };
        auto const& Query = *mQueries[Index];
        if (!Query.Question)
            return { "!unsupported", 0 };
        if (Isolated)
        {
            auto const Start  = std::chrono::steady_clock::now();
            auto const Facts  = encoded(mFactLists[Query.FactList]);
            auto const Encode = nanosecondsSince(Start);
            auto       Result = timed(Query, Facts);
            Result.FullNanoseconds += Encode;
            return Result;
        }
        auto& Slot = mEncoded[Query.FactList];
        std::call_once(
            Slot.Once,
            [&]
            {
                auto const Start = std::chrono::steady_clock::now();
                Slot.Facts       = encoded(mFactLists[Query.FactList]);
                Slot.Encode      = { SetupKinds::Encode, Index, nanosecondsSince(Start) };
            }
        );
        // Another thread can wait above for the encoding, so only the query that ran it adds its time.
        auto Result = timed(Query, Slot.Facts);
        if (Slot.Encode.Payer == Index)
            Result.FullNanoseconds += Slot.Encode.Nanoseconds;
        Result.Setups.push_back(Slot.Encode);
        return Result;
    }

    void reset() override { mEncoded = std::vector<EncodedSlot>(mFactLists.size()); }

private:
    /// \brief A query in Halide's IR.
    struct TranslatedQuery
    {
        QueryKinds          Kind;
        std::optional<Expr> Question;    ///< nullopt when Halide cannot express it
        std::size_t         FactList;
    };

    /// \brief A fact list encoded by the first query that uses it; no facts when Halide fails on them.
    struct EncodedSlot
    {
        std::once_flag              Once;
        std::optional<EncodedFacts> Facts;
        Setup                       Encode;
    };

    static std::optional<EncodedFacts> encoded(std::vector<Expr> const& Facts)
    {
        try
        {
            return encode(Facts);
        }
        catch (Halide::Error const&)
        {
            return std::nullopt;
        }
        catch (Unsupported const&)
        {
            return std::nullopt;
        }
    }

    /// \brief The answer to \p Query with its call and full times, neither of which covers encoding \p Encoded.
    static Answer timed(TranslatedQuery const& Query, std::optional<EncodedFacts> const& Encoded)
    {
        if (!Encoded)
            return { "!unsupported", 0 };
        auto const&                 Facts     = *Encoded;
        auto const                  FullStart = std::chrono::steady_clock::now();
        auto                        CallStart = FullStart;
        std::optional<std::int64_t> Nanoseconds;
        auto const                  stop = [&]
        {
            if (!Nanoseconds)
                Nanoseconds = nanosecondsSince(CallStart);
        };
        std::string Text;
        try
        {
            Expr Question = *Query.Question;
            for (auto const& [Name, Value] : Facts.Substitutions)
                Question = Halide::Internal::substitute(Name, Value, Question);
            CallStart = std::chrono::steady_clock::now();
            if (Query.Kind == QueryKinds::Prove)
            {
                auto Proof            = proved(Question, Facts);
                Proof.FullNanoseconds = nanosecondsSince(FullStart);
                return Proof;
            }
            Expr     Simplified;
            Interval OfQuestion;
            if (Query.Kind == QueryKinds::Canon)
            {
                Simplified = simplified(Question, Facts);
                stop();
                OfQuestion = Halide::Internal::find_constant_bounds(Question, Facts.Bounds);
            }
            else
            {
                OfQuestion = Halide::Internal::find_constant_bounds(Question, Facts.Bounds);
                stop();
                Simplified = simplified(Question, Facts);
            }
            std::pair<OptInt, OptInt> Range;
            tightenByBounds(Range, Question, Facts, OfQuestion);
            tightenByBounds(Range, Simplified, Facts, Halide::Internal::find_constant_bounds(Simplified, Facts.Bounds));
            auto const FullNanoseconds = nanosecondsSince(FullStart);
            if (Query.Kind != QueryKinds::Canon)
                Text = rangeText(Query.Kind, Range);
            else if (Range.first && Range.second && *Range.first == *Range.second)
                Text = std::to_string(*Range.first);
            else
                Text = printed(Simplified);
            return { std::move(Text), *Nanoseconds, FullNanoseconds };
        }
        catch (Halide::Error const&)
        {
            Text = "!unsupported";
        }
        catch (Unsupported const&)
        {
            Text = "!unsupported";
        }
        stop();
        return { std::move(Text), *Nanoseconds, nanosecondsSince(FullStart) };
    }

    /// \brief The result of \p parse, or nullopt when Halide cannot express the text. A syntax error propagates.
    template<typename Parse>
    static std::optional<Expr> expressed(Parse const& parse)
    {
        try
        {
            return parse();
        }
        catch (SyntaxError const&)
        {
            throw;
        }
        catch (Unsupported const&)
        {
            return std::nullopt;
        }
        catch (Halide::Error const&)
        {
            return std::nullopt;
        }
    }

    /// \brief \p Texts in Halide's IR; nullopt when one is outside musym's printed syntax.
    static std::optional<std::vector<Expr>> translateFacts(std::vector<std::string> const& Texts)
    {
        try
        {
            std::vector<Expr> Facts;
            for (auto const& Text : Texts)
            {
                if (declaredSymbol(Text))
                    continue;
                // Dropping a fact keeps every answer sound.
                if (auto Fact = expressed([&] { return Parser(Text).relation(); }))
                    Facts.push_back(std::move(*Fact));
            }
            return Facts;
        }
        catch (SyntaxError const&)
        {
            return std::nullopt;
        }
    }

    /// \brief \p Query in Halide's IR; nullopt when its text is outside musym's printed syntax.
    static std::optional<TranslatedQuery> translate(CorpusQuery const& Query, std::size_t FactList)
    {
        try
        {
            auto Question =
                expressed([&]
                          { return Query.Kind == QueryKinds::Prove ? Parser(Query.Text).relation() : Parser(Query.Text).expression(); });
            return TranslatedQuery { Query.Kind, std::move(Question), FactList };
        }
        catch (SyntaxError const&)
        {
            return std::nullopt;
        }
    }

    static Expr simplified(Expr const& E, EncodedFacts const& Facts)
    {
        return simplify(E, Facts.Bounds, Facts.Alignment, Facts.Assumptions);
    }

    /// \brief Rewrites `a OP b` as `a - b OP 0`. Returns nullopt if \p Relation is not a comparison or already
    /// compares against literal zero.
    static std::optional<Expr> differenceForm(Expr const& Relation)
    {
        using namespace Halide::Internal;
        auto const form = [](auto const* Node) -> std::optional<Expr>
        {
            if (Node == nullptr || is_const_zero(Node->b))
                return std::nullopt;
            return std::remove_cvref_t<decltype(*Node)>::make(Node->a - Node->b, literal(0));
        };
        for (auto const& Form : { form(Relation.as<EQ>()),
                                  form(Relation.as<NE>()),
                                  form(Relation.as<LT>()),
                                  form(Relation.as<LE>()),
                                  form(Relation.as<GT>()),
                                  form(Relation.as<GE>()) })
            if (Form)
                return Form;
        return std::nullopt;
    }

    /// \brief Simplifies the comparison, then its difference form: Halide can decide `a - b <= 0` even when it leaves
    /// `a <= b` undecided. If neither folds, compares the bounds of the difference with zero. Reports the time of the step
    /// that decides the proof, or of the first simplify call if none does.
    static Answer proved(Expr const& Question, EncodedFacts const& Facts)
    {
        std::optional<std::int64_t> First;
        auto const                  Difference = differenceForm(Question);
        for (auto const* Form : { &Question, Difference ? &*Difference : nullptr })
        {
            if (Form == nullptr)
                continue;
            auto const Start      = std::chrono::steady_clock::now();
            Expr       Simplified = simplified(*Form, Facts);
            First                 = First.value_or(nanosecondsSince(Start));
            // An assumption can match the simplified form only.
            if (!Halide::Internal::is_const(Simplified))
                Simplified = simplified(Simplified, Facts);
            auto const Nanoseconds = nanosecondsSince(Start);
            if (Halide::Internal::is_const_one(Simplified) || Halide::Internal::is_const_zero(Simplified))
                return { Halide::Internal::is_const_one(Simplified) ? "True" : "False", Nanoseconds };
        }
        for (auto const* Bounds : { Facts.HasSymbolicBounds ? &Facts.SymbolicBounds : nullptr, &Facts.Bounds })
        {
            if (Bounds == nullptr)
                continue;
            auto const Start = std::chrono::steady_clock::now();
            if (auto const Truth = provedByBounds(Difference ? *Difference : Question, Facts, *Bounds))
                return { *Truth ? "True" : "False", nanosecondsSince(Start) };
        }
        return { "Indeterminate", *First };
    }

    /// \brief Decides `d OP 0` from the bounds of `d` over \p Scope, or returns nullopt.
    static std::optional<bool> provedByBounds(Expr const& Comparison, EncodedFacts const& Facts, Scope<Interval> const& Scope)
    {
        using namespace Halide::Internal;
        auto const left   = [](auto const* Node) { return Node == nullptr ? Expr {} : Node->a; };
        bool const IsLess = Comparison.as<LT>() != nullptr, IsAtMost = Comparison.as<LE>() != nullptr;
        bool const IsMore = Comparison.as<GT>() != nullptr, IsAtLeast = Comparison.as<GE>() != nullptr;
        bool const IsEqual = Comparison.as<EQ>() != nullptr;
        Expr       Side;
        for (auto const& Candidate : { left(Comparison.as<LT>()),
                                       left(Comparison.as<LE>()),
                                       left(Comparison.as<GT>()),
                                       left(Comparison.as<GE>()),
                                       left(Comparison.as<EQ>()),
                                       left(Comparison.as<NE>()) })
            if (Candidate.defined())
                Side = Candidate;
        if (!Side.defined())
            return std::nullopt;
        auto const Range = bounds_of_expr_in_scope(simplified(Side, Facts), Scope);
        // An end can hold the symbols that stay symbolic. The simplifier can still know its sign.
        auto const holds = [&](Expr const& E) { return is_const_one(simplified(E, Facts)); };
        auto const below = [&](int End) { return Range.has_upper_bound() && holds(Range.max <= End); };
        auto const above = [&](int End) { return Range.has_lower_bound() && holds(Range.min >= End); };
        if (IsLess || IsAtLeast)
            return below(-1) ? std::optional { IsLess } : above(0) ? std::optional { IsAtLeast } : std::nullopt;
        if (IsAtMost || IsMore)
            return below(0) ? std::optional { IsAtMost } : above(1) ? std::optional { IsMore } : std::nullopt;
        if (below(-1) || above(1))
            return !IsEqual;
        return below(0) && above(0) ? std::optional { IsEqual } : std::nullopt;
    }

    /// \brief Narrows \p Range to the bounds of \p E from Halide's bounds functions: \p Constant, its
    /// find_constant_bounds, bounds_of_expr_in_scope and constant_integer_bounds. The last one clamps every subexpression
    /// to int64, so its bounds count only when no subexpression reaches those limits. The others never clamp.
    static void tightenByBounds(std::pair<OptInt, OptInt>& Range, Expr const& E, EncodedFacts const& Facts, Interval const& Constant)
    {
        using namespace Halide::Internal;
        auto const tightenBy = [&](Interval const& I)
        {
            tighten(
                Range,
                I.has_lower_bound() ? as_const_int(simplify(I.min)) : std::nullopt,
                I.has_upper_bound() ? as_const_int(simplify(I.max)) : std::nullopt
            );
        };
        tightenBy(Constant);
        tightenBy(bounds_of_expr_in_scope(E, Facts.Bounds));
        if (Facts.HasSymbolicBounds)
        {
            // The ends can hold the symbols that stay symbolic, which have literal bounds of their own.
            auto const Symbolic = bounds_of_expr_in_scope(E, Facts.SymbolicBounds);
            if (Symbolic.has_lower_bound())
                tightenBy({ find_constant_bounds(simplified(Symbolic.min, Facts), Facts.Bounds).min, Interval::pos_inf() });
            if (Symbolic.has_upper_bound())
                tightenBy({ Interval::neg_inf(), find_constant_bounds(simplified(Symbolic.max, Facts), Facts.Bounds).max });
        }
        if (auto const Bounds = integerBounds(E, Facts.ConstantBounds))
            tighten(Range, Bounds->min, Bounds->max);
    }

    /// \brief constant_integer_bounds of \p E, or nullopt when a subexpression is unbounded or reaches int64's limits.
    static std::optional<ConstantInterval> integerBounds(Expr const& E, Scope<ConstantInterval> const& ConstantBounds)
    {
        std::map<Expr, ConstantInterval, Halide::ExprCompare> Subexpressions;
        ConstantInterval                                      Result;
        try
        {
            Result = Halide::Internal::constant_integer_bounds(E, ConstantBounds, &Subexpressions);
        }
        catch (Halide::Error const&)
        {
            return std::nullopt;
        }
        auto const reachesLimit = [](auto const& Entry)
        {
            auto const& Bounds = Entry.second;
            return !Bounds.min_defined || !Bounds.max_defined || Bounds.min == std::numeric_limits<std::int64_t>::min()
                   || Bounds.max == std::numeric_limits<std::int64_t>::max();
        };
        return std::ranges::none_of(Subexpressions, reachesLimit) ? std::optional { Result } : std::nullopt;
    }

    static std::string rangeText(QueryKinds Kind, std::pair<OptInt, OptInt> const& Range)
    {
        auto const end = [](OptInt V, char const* Infinity) { return V ? std::to_string(*V) : std::string(Infinity); };
        if (Kind == QueryKinds::Range)
            return end(Range.first, "-inf") + "," + end(Range.second, "inf");
        auto const [Low, High] = Range;
        if (Low && *Low > 0)
            return "Positive";
        if (High && *High < 0)
            return "Negative";
        if (Low && High && *Low == 0 && *High == 0)
            return "Zero";
        if (Low && *Low == 0)
            return "NonNegative";
        return High && *High == 0 ? "NonPositive" : "Indeterminate";
    }

    static std::string printed(Expr const& E)
    {
        try
        {
            return print(E);
        }
        catch (Unsupported const&)
        {
            return "!unsupported";
        }
    }

    std::vector<std::vector<Expr>>              mFactLists;
    std::vector<std::optional<TranslatedQuery>> mQueries;
    std::vector<EncodedSlot>                    mEncoded;
};

}    // namespace

std::unique_ptr<Answerer> makeHalideAnswerer(std::vector<CorpusQuery> const& Queries)
{
    return std::make_unique<HalideAnswerer>(Queries);
}

}    // namespace musym::bench
