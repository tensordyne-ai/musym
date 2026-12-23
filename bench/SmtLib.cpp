// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "SmtLib.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <sys/resource.h>

#include "musym/SymInt.hpp"

namespace musym::bench
{

namespace
{

/// Maximum number of cases in an integer term that contains `ite`.
constexpr std::size_t MaxCases = 64;

// Stack budget per translation level. The optimized budget is four times the maximum measured for nested `+`,
// `let`, `and`, `or`, `ite` and `not`. With Apple Clang 21, nested `+` used 0.6 KiB per level with optimization and
// 2.7 KiB without it. Unoptimized builds used 3.2 KiB with ThreadSanitizer and 9.4 KiB with AddressSanitizer.
// The unoptimized and AddressSanitizer budgets are about five times the corresponding sanitizer measurements.
// GCC before 14 has no __has_feature, so test that it exists in a separate #if.
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define MUSYM_BENCH_ASAN 1
#endif
#endif
#if defined(MUSYM_BENCH_ASAN) || defined(__SANITIZE_ADDRESS__)
constexpr rlim_t StackBytesPerLevel = rlim_t { 48 } << 10U;
#elif defined(__OPTIMIZE__)
constexpr rlim_t StackBytesPerLevel = rlim_t { 4 } << 10U;
#else
constexpr rlim_t StackBytesPerLevel = rlim_t { 16 } << 10U;
#endif

/// \brief Maximum translation depth for terms and definitions. An optimized build allows 2048 levels with an 8 MiB
/// soft stack limit. Use 1 GiB if the soft limit is unavailable or unlimited.
std::size_t maxDepth()
{
    rlimit     Stack {};
    auto const Bytes = getrlimit(RLIMIT_STACK, &Stack) != 0 || Stack.rlim_cur == RLIM_INFINITY ? rlim_t { 1 } << 30U : Stack.rlim_cur;
    return static_cast<std::size_t>(Bytes / StackBytesPerLevel);
}

struct Unsupported : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

/// \brief An S-expression. \c IsList distinguishes an empty list from an atom.
struct SExpr
{
    bool               IsList = false;
    std::string        Atom;
    std::vector<SExpr> Items;

    static SExpr list() { return SExpr { .IsList = true, .Atom = {}, .Items = {} }; }

    static SExpr atom(std::string_view Text) { return SExpr { .IsList = false, .Atom = std::string(Text), .Items = {} }; }
};

/// \brief Whether \p Text is an SMT-LIB simple symbol: a nonempty sequence of letters, digits and `~!@$%^&*_-+=<>.?/`
///        that does not start with a digit.
bool isSimpleSymbol(std::string_view Text)
{
    auto const isSymbolChar = [](char C)
    { return std::isalnum(static_cast<unsigned char>(C)) || std::string_view("~!@$%^&*_-+=<>.?/").contains(C); };
    return !Text.empty() && !std::isdigit(static_cast<unsigned char>(Text.front())) && std::ranges::all_of(Text, isSymbolChar);
}

std::vector<SExpr> readSExprs(std::string_view Text)
{
    // Parsing is iterative, but destruction recurses. Allow one level for the command and up to three per
    // translated level to include the `let` binding list, the binding and its term.
    auto const         MaxNesting = 3 * maxDepth() + 1;
    std::vector<SExpr> Top;
    std::vector<SExpr> Open;
    auto const         push = [&](SExpr Value)
    {
        if (Open.empty())
            Top.push_back(std::move(Value));
        else
            Open.back().Items.push_back(std::move(Value));
    };
    std::size_t i = 0;
    while (i < Text.size())
    {
        char const C = Text[i];
        if (C == ';')
            while (i < Text.size() && Text[i] != '\n')
                ++i;
        else if (C == ' ' || C == '\t' || C == '\n' || C == '\r')
            ++i;
        else if (C == '(')
        {
            if (Open.size() == MaxNesting)
                throw Unsupported("lists nested deeper than " + std::to_string(MaxNesting));
            Open.push_back(SExpr::list());
            ++i;
        }
        else if (C == ')')
        {
            if (Open.empty())
                throw Unsupported("unbalanced ')'");
            auto Closed = std::move(Open.back());
            Open.pop_back();
            push(std::move(Closed));
            ++i;
        }
        else if (C == '|' || C == '"')
        {
            auto const End = Text.find(C, i + 1);
            if (End == std::string_view::npos)
                throw Unsupported("unterminated quoted token");
            // Remove bars only from valid simple symbols, so `|50088|` stays distinct from the numeral 50088.
            // String literals also keep their quotes.
            auto const Inner = Text.substr(i + 1, End - i - 1);
            push(SExpr::atom(C == '|' && isSimpleSymbol(Inner) ? Inner : Text.substr(i, End - i + 1)));
            i = End + 1;
        }
        else
        {
            auto const Start = i;
            while (i < Text.size() && Text[i] != ' ' && Text[i] != '\t' && Text[i] != '\n' && Text[i] != '\r' && Text[i] != '('
                   && Text[i] != ')' && Text[i] != ';')
                ++i;
            push(SExpr::atom(Text.substr(Start, i - Start)));
        }
    }
    if (!Open.empty())
        throw Unsupported("unbalanced '('");
    return Top;
}

struct Formula;
using FormulaPtr = std::shared_ptr<Formula const>;

/// \brief A Boolean formula in negation normal form. Its comparisons relate an integer to zero.
struct Formula
{
    enum class Kinds
    {
        True,
        False,
        LessEqual,    ///< `Value <= 0`
        Equal,        ///< `Value == 0`
        NotEqual,     ///< `Value != 0`
        And,
        Or,
    };

    Kinds                   Kind;
    SymInt                  Value;
    std::vector<FormulaPtr> Operands;
};

FormulaPtr constant(bool Truth)
{
    static FormulaPtr const True  = std::make_shared<Formula const>(Formula { Formula::Kinds::True, {}, {} });
    static FormulaPtr const False = std::make_shared<Formula const>(Formula { Formula::Kinds::False, {}, {} });
    return Truth ? True : False;
}

FormulaPtr comparison(Formula::Kinds Kind, SymInt const& Value)
{
    if (auto const Literal = Value.literalInt64())
    {
        switch (Kind)
        {
        case Formula::Kinds::LessEqual: return constant(*Literal <= 0);
        case Formula::Kinds::Equal: return constant(*Literal == 0);
        case Formula::Kinds::NotEqual: return constant(*Literal != 0);
        default: break;
        }
    }
    return std::make_shared<Formula const>(Formula { Kind, Value, {} });
}

FormulaPtr junction(bool IsAnd, std::span<FormulaPtr const> Operands)
{
    auto const              Kind         = IsAnd ? Formula::Kinds::And : Formula::Kinds::Or;
    auto const              Identity     = IsAnd ? Formula::Kinds::True : Formula::Kinds::False;
    auto const              ShortCircuit = IsAnd ? Formula::Kinds::False : Formula::Kinds::True;
    std::vector<FormulaPtr> Flat;
    // Keep each operand once so repeated terms such as `(and a a)` cannot double in size at every level.
    std::unordered_set<Formula const*> Seen;
    auto const                         add = [&](FormulaPtr const& Operand)
    {
        if (Seen.insert(Operand.get()).second)
            Flat.push_back(Operand);
    };
    for (auto const& Operand : Operands)
    {
        if (Operand->Kind == ShortCircuit)
            return Operand;
        if (Operand->Kind == Identity)
            continue;
        if (Operand->Kind == Kind)
            std::ranges::for_each(Operand->Operands, add);
        else
            add(Operand);
    }
    if (Flat.empty())
        return constant(IsAnd);
    if (Flat.size() == 1)
        return Flat.front();
    return std::make_shared<Formula const>(Formula { Kind, {}, std::move(Flat) });
}

FormulaPtr both(FormulaPtr const& A, FormulaPtr const& B)
{
    FormulaPtr const Operands[] = { A, B };
    return junction(true, Operands);
}

FormulaPtr either(FormulaPtr const& A, FormulaPtr const& B)
{
    FormulaPtr const Operands[] = { A, B };
    return junction(false, Operands);
}

/// \brief An integer term takes the value of the case whose guard holds. Exactly one guard holds at each point.
/// A term without `ite` has one case with a null guard.
struct Term
{
    struct Case
    {
        FormulaPtr Guard;    ///< null for true
        SymInt     Value;
    };

    std::vector<Case> Cases;

    static Term plain(SymInt Value) { return Term { { Case { nullptr, std::move(Value) } } }; }

    std::optional<SymInt> unconditional() const
    {
        if (Cases.size() == 1 && !Cases.front().Guard)
            return Cases.front().Value;
        return std::nullopt;
    }
};

using Value = std::variant<Term, FormulaPtr>;

using Scope = std::unordered_map<std::string, Value>;

void checkCaseLimit(std::size_t Cases)
{
    if (Cases > MaxCases)
        throw Unsupported("more than " + std::to_string(MaxCases) + " cases of ite terms");
}

/// \brief Hashes a call's argument values. Formulas count by identity, as in the negation and encoding caches.
struct ArgumentsHash
{
    std::size_t operator()(std::vector<Value> const& Arguments) const
    {
        std::size_t Hash = Arguments.size();
        auto const  mix  = [&](std::size_t const Part) { Hash = Hash * 31 + Part; };
        for (auto const& Argument : Arguments)
        {
            mix(Argument.index());
            if (auto const* F = std::get_if<FormulaPtr>(&Argument))
                mix(std::hash<FormulaPtr> {}(*F));
            else
                for (auto const& Case : std::get<Term>(Argument).Cases)
                {
                    mix(std::hash<FormulaPtr> {}(Case.Guard));
                    mix(SymIntHash {}(Case.Value));
                }
        }
        return Hash;
    }
};

struct ArgumentsEqual
{
    bool operator()(std::vector<Value> const& A, std::vector<Value> const& B) const
    {
        auto const sameCase = [](Term::Case const& X, Term::Case const& Y)
        { return X.Guard == Y.Guard && structurallyEqual(X.Value, Y.Value); };
        auto const sameValue = [&](Value const& X, Value const& Y)
        {
            if (X.index() != Y.index())
                return false;
            if (auto const* F = std::get_if<FormulaPtr>(&X))
                return *F == std::get<FormulaPtr>(Y);
            return std::ranges::equal(std::get<Term>(X).Cases, std::get<Term>(Y).Cases, sameCase);
        };
        return std::ranges::equal(A, B, sameValue);
    }
};

/// \brief A translated call: its value, and the additional depth needed to expand it.
struct Expansion
{
    Value       Result;
    std::size_t Depth = 0;
};

struct Definition
{
    std::vector<std::string>                                                         Parameters;
    SExpr const*                                                                     Body;
    std::unordered_map<std::vector<Value>, Expansion, ArgumentsHash, ArgumentsEqual> Calls;    ///< by argument values
};

class Translator final
{
public:
    explicit Translator(SmtProblem& Problem) : mProblem(Problem) {}

    void command(SExpr const& Command);

    std::size_t checkSatCount() const { return mCheckSatCount; }

private:
    Value      evaluate(SExpr const& Expr);
    Value      application(SExpr const& Expr);
    Term       term(SExpr const& Expr);
    FormulaPtr formula(SExpr const& Expr);
    FormulaPtr negate(FormulaPtr const& F);
    SymInt     encode(FormulaPtr const& F);
    Value      lookup(std::string const& Name);
    /// \brief Evaluates the body with its parameters and global symbols in scope.
    Value evaluateBody(Definition const& Def, Scope Parameters);
    /// \brief The value of \p Def applied to \p Arguments, translated once per distinct argument values.
    Value call(Definition& Def, std::vector<Value> Arguments);
    void  assertFormula(FormulaPtr const& F);
    void  requireUndeclared(std::string const& Name) const;
    void  requireDepth(std::size_t Levels) const;

    /// \brief Applies \p combine to each combination of operand cases. The new guard is the conjunction of their guards.
    template<typename Terms, typename CombineFn>
    Term combined(Terms const& Operands, CombineFn const& combine);
    /// \brief Compares \p LHS minus \p RHS to zero using \p Kind. \p Swap reverses the subtraction and \p Offset
    /// handles strict integer inequalities. The result is a disjunction over the operand cases.
    FormulaPtr compare(Formula::Kinds Kind, Term const& LHS, Term const& RHS, std::int64_t Offset, bool Swap);
    Term       ite(FormulaPtr const& Condition, Term Then, Term Else);
    FormulaPtr ite(FormulaPtr const& Condition, FormulaPtr const& Then, FormulaPtr const& Else);

    SmtProblem&                                 mProblem;
    Scope                                       mConstants;
    std::unordered_map<std::string, Definition> mDefinitions;
    std::vector<Scope>                          mScopes;
    std::unordered_map<FormulaPtr, FormulaPtr>  mNegations;
    std::unordered_map<FormulaPtr, SymInt>      mEncodings;
    std::size_t                                 mCheckSatCount = 0;
    std::size_t const                           mMaxDepth      = maxDepth();
    std::size_t                                 mDepth         = 0;    ///< current recursion depth of evaluate()
    std::size_t                                 mPeakDepth     = 0;    ///< maximum depth, including cached expansions
};

void Translator::requireUndeclared(std::string const& Name) const
{
    if (mConstants.contains(Name) || mDefinitions.contains(Name))
        throw Unsupported("symbol declared twice");
}

void Translator::requireDepth(std::size_t Levels) const
{
    // The limit prevents stack overflow from deep terms or recursive definitions.
    if (Levels > mMaxDepth)
        throw Unsupported("terms nested deeper than " + std::to_string(mMaxDepth));
}

void Translator::command(SExpr const& Command)
{
    if (!Command.IsList || Command.Items.empty() || Command.Items.front().IsList)
        throw Unsupported("malformed command");
    auto const& Name = Command.Items.front().Atom;
    auto const& Args = Command.Items;
    if (Name == "set-info" || Name == "set-option" || Name == "exit" || Name == "get-model" || Name == "get-info" || Name == "get-value"
        || Name == "get-unsat-core" || Name == "get-proof")
        return;
    if (Name == "set-logic" && Args.size() == 2)
    {
        mProblem.Logic = Args[1].Atom;
        return;
    }
    if (Name == "check-sat")
    {
        ++mCheckSatCount;
        return;
    }
    if (Name == "assert" && Args.size() == 2)
    {
        if (mCheckSatCount != 0)
            throw Unsupported("assert after check-sat");
        assertFormula(formula(Args[1]));
        return;
    }
    bool const IsConst = Name == "declare-const" && Args.size() == 3;
    bool const IsFun   = Name == "declare-fun" && Args.size() == 4;
    if (IsConst || IsFun)
    {
        if (IsFun && (!Args[2].IsList || !Args[2].Items.empty()))
            throw Unsupported("uninterpreted function");
        auto const& Sort = Args.back();
        if (Sort.IsList || (Sort.Atom != "Int" && Sort.Atom != "Bool"))
            throw Unsupported("sort other than Int and Bool");
        requireUndeclared(Args[1].Atom);
        // Number declarations because SMT-LIB symbols can contain characters that musym identifiers disallow.
        auto const Symbol = SymInt::symbol("v" + std::to_string(mConstants.size()));
        if (Sort.Atom == "Int")
            mConstants.insert_or_assign(Args[1].Atom, Term::plain(Symbol));
        else
        {
            mProblem.BooleanBounds.push_back(Symbol >= 0);
            mProblem.BooleanBounds.push_back(Symbol <= 1);
            mConstants.insert_or_assign(Args[1].Atom, comparison(Formula::Kinds::LessEqual, 1 - Symbol));
        }
        return;
    }
    if (Name == "define-fun" && Args.size() == 5 && Args[2].IsList)
    {
        requireUndeclared(Args[1].Atom);
        Definition Def { {}, &Args[4], {} };
        for (auto const& Parameter : Args[2].Items)
        {
            if (!Parameter.IsList || Parameter.Items.size() != 2)
                throw Unsupported("malformed define-fun");
            Def.Parameters.push_back(Parameter.Items[0].Atom);
        }
        mDefinitions.emplace(Args[1].Atom, std::move(Def));
        return;
    }
    throw Unsupported("command " + Name);
}

void Translator::assertFormula(FormulaPtr const& F)
{
    // A predicate can simplify to a constant when it is built, such as `2x - 3 != 0`: treat it as the constant.
    auto const push = [&](SymPredicate const& Predicate, std::size_t& Count)
    {
        if (structurallyEqual(Predicate, SymPredicate::alwaysTrue()))
            return;
        if (structurallyEqual(Predicate, SymPredicate::alwaysFalse()))
            mProblem.HasFalseAssertion = true;
        else
            ++Count;
        mProblem.Assertions.push_back(Predicate);
    };
    auto const add = [&](FormulaPtr const& Conjunct)
    {
        switch (Conjunct->Kind)
        {
        case Formula::Kinds::True: return;
        case Formula::Kinds::False:
            mProblem.HasFalseAssertion = true;
            mProblem.Assertions.push_back(SymPredicate::alwaysFalse());
            return;
        case Formula::Kinds::LessEqual: push(Conjunct->Value <= 0, mProblem.ComparisonAssertions); return;
        case Formula::Kinds::Equal: push(Conjunct->Value == 0, mProblem.ComparisonAssertions); return;
        case Formula::Kinds::NotEqual: push(Conjunct->Value != 0, mProblem.ComparisonAssertions); return;
        case Formula::Kinds::And:
        case Formula::Kinds::Or: push(encode(Conjunct) <= 0, mProblem.EncodedAssertions); return;
        }
    };
    if (F->Kind == Formula::Kinds::And)
        for (auto const& Conjunct : F->Operands)
            add(Conjunct);
    else
        add(F);
}

FormulaPtr Translator::negate(FormulaPtr const& F)
{
    if (auto const Found = mNegations.find(F); Found != mNegations.end())
        return Found->second;
    FormulaPtr Negation;
    switch (F->Kind)
    {
    case Formula::Kinds::True: Negation = constant(false); break;
    case Formula::Kinds::False: Negation = constant(true); break;
    // Over the integers, `!(v <= 0)` is `1 - v <= 0`.
    case Formula::Kinds::LessEqual: Negation = comparison(Formula::Kinds::LessEqual, 1 - F->Value); break;
    case Formula::Kinds::Equal: Negation = comparison(Formula::Kinds::NotEqual, F->Value); break;
    case Formula::Kinds::NotEqual: Negation = comparison(Formula::Kinds::Equal, F->Value); break;
    case Formula::Kinds::And:
    case Formula::Kinds::Or:
    {
        std::vector<FormulaPtr> Operands;
        for (auto const& Operand : F->Operands)
            Operands.push_back(negate(Operand));
        Negation = junction(F->Kind == Formula::Kinds::Or, Operands);
        break;
    }
    }
    mNegations.emplace(F, Negation);
    return Negation;
}

/// \brief Returns an integer expression that is nonpositive exactly when \p F is true.
SymInt Translator::encode(FormulaPtr const& F)
{
    if (auto const Found = mEncodings.find(F); Found != mEncodings.end())
        return Found->second;
    SymInt Encoding;
    switch (F->Kind)
    {
    case Formula::Kinds::True: Encoding = 0; break;
    case Formula::Kinds::False: Encoding = 1; break;
    case Formula::Kinds::LessEqual: Encoding = F->Value; break;
    case Formula::Kinds::Equal: Encoding = abs(F->Value); break;
    case Formula::Kinds::NotEqual: Encoding = 1 - abs(F->Value); break;
    case Formula::Kinds::And:
    case Formula::Kinds::Or:
    {
        SymIntList Operands;
        for (auto const& Operand : F->Operands)
            Operands.push_back(encode(Operand));
        Encoding = F->Kind == Formula::Kinds::And ? max(Operands) : min(Operands);
        break;
    }
    }
    mEncodings.emplace(F, Encoding);
    return Encoding;
}

Value Translator::lookup(std::string const& Name)
{
    for (auto Scope = mScopes.rbegin(); Scope != mScopes.rend(); ++Scope)
        if (auto const Found = Scope->find(Name); Found != Scope->end())
            return Found->second;
    if (auto const Found = mConstants.find(Name); Found != mConstants.end())
        return Found->second;
    if (Name == "true" || Name == "false")
        return constant(Name == "true");
    if (auto const Found = mDefinitions.find(Name); Found != mDefinitions.end() && Found->second.Parameters.empty())
        return call(Found->second, {});
    if (!Name.empty() && Name.find_first_not_of("0123456789") == std::string::npos)
    {
        std::int64_t Literal = 0;
        auto const   Parsed  = std::from_chars(Name.data(), Name.data() + Name.size(), Literal);
        if (Parsed.ec != std::errc {})
            throw Unsupported("integer literal outside int64");
        return Term::plain(SymInt(Literal));
    }
    throw Unsupported("symbol or literal " + Name);
}

Value Translator::evaluateBody(Definition const& Def, Scope Parameters)
{
    auto Saved = std::exchange(mScopes, {});
    mScopes.push_back(std::move(Parameters));
    auto Result = evaluate(*Def.Body);
    mScopes     = std::move(Saved);
    return Result;
}

Value Translator::call(Definition& Def, std::vector<Value> Arguments)
{
    // Evaluate each call once to avoid exponential expansion, as in chains of definitions that each use the previous
    // one twice, and to reuse its formula in the negation and encoding caches. Count its full expansion depth on each
    // use to bound later recursion.
    auto Found = Def.Calls.find(Arguments);
    if (Found == Def.Calls.end())
    {
        Scope Bindings;
        for (std::size_t i = 0; i < Arguments.size(); ++i)
            Bindings.insert_or_assign(Def.Parameters[i], Arguments[i]);
        auto const OuterPeakDepth = std::exchange(mPeakDepth, mDepth);
        auto       Result         = evaluateBody(Def, std::move(Bindings));
        Found                     = Def.Calls.emplace(std::move(Arguments), Expansion { std::move(Result), mPeakDepth - mDepth }).first;
        mPeakDepth                = std::max(OuterPeakDepth, mPeakDepth);
    }
    requireDepth(mDepth + Found->second.Depth);
    mPeakDepth = std::max(mPeakDepth, mDepth + Found->second.Depth);
    return Found->second.Result;
}

Value Translator::evaluate(SExpr const& Expr)
{
    requireDepth(mDepth + 1);
    ++mDepth;
    mPeakDepth  = std::max(mPeakDepth, mDepth);
    auto Result = Expr.IsList ? application(Expr) : lookup(Expr.Atom);
    --mDepth;
    return Result;
}

Term Translator::term(SExpr const& Expr)
{
    auto Result = evaluate(Expr);
    if (auto* T = std::get_if<Term>(&Result))
        return std::move(*T);
    throw Unsupported("Boolean argument where Int is expected");
}

FormulaPtr Translator::formula(SExpr const& Expr)
{
    auto Result = evaluate(Expr);
    if (auto* F = std::get_if<FormulaPtr>(&Result))
        return std::move(*F);
    throw Unsupported("Int argument where Boolean is expected");
}

template<typename Terms, typename CombineFn>
Term Translator::combined(Terms const& Operands, CombineFn const& combine)
{
    std::vector<std::pair<FormulaPtr, SymIntList>> Partial { { nullptr, {} } };
    for (Term const& Operand : Operands)
    {
        std::vector<std::pair<FormulaPtr, SymIntList>> Next;
        Next.reserve(Partial.size() * Operand.Cases.size());
        for (auto& [Guard, Values] : Partial)
            for (auto const& Case : Operand.Cases)
            {
                auto const Joined = !Guard ? Case.Guard : !Case.Guard ? Guard : both(Guard, Case.Guard);
                if (Joined && Joined->Kind == Formula::Kinds::False)
                    continue;
                // NOLINTNEXTLINE(bugprone-use-after-move): with one case, the loop reads Values once.
                auto Extended = Operand.Cases.size() == 1 ? std::move(Values) : Values;
                Extended.push_back(Case.Value);
                Next.emplace_back(Joined, std::move(Extended));
            }
        checkCaseLimit(Next.size());
        Partial = std::move(Next);
    }
    Term Result;
    for (auto& [Guard, Values] : Partial)
        Result.Cases.push_back(Term::Case { Guard, combine(Values) });
    return Result;
}

FormulaPtr Translator::compare(Formula::Kinds Kind, Term const& LHS, Term const& RHS, std::int64_t Offset, bool Swap)
{
    std::array<std::reference_wrapper<Term const>, 2> const Operands { LHS, RHS };
    auto const                                              Difference =
        combined(Operands, [&](SymIntList const& Values) { return (Swap ? Values[1] - Values[0] : Values[0] - Values[1]) + Offset; });
    std::vector<FormulaPtr> Cases;
    for (auto const& Case : Difference.Cases)
    {
        auto const Atom = comparison(Kind, Case.Value);
        Cases.push_back(Case.Guard ? both(Case.Guard, Atom) : Atom);
    }
    return junction(false, Cases);
}

Term Translator::ite(FormulaPtr const& Condition, Term Then, Term Else)
{
    if (Condition->Kind == Formula::Kinds::True)
        return Then;
    if (Condition->Kind == Formula::Kinds::False)
        return Else;
    auto const T = Then.unconditional();
    auto const E = Else.unconditional();
    if (T && E && Condition->Kind == Formula::Kinds::LessEqual)
    {
        // Selecting the larger branch gives `max(t, e)`, and selecting the smaller gives `min(t, e)`.
        // Ties give the same value either way. A strict integer comparison adds 1 to the difference.
        auto const& Value         = Condition->Value;
        auto const  ElseMinusThen = *E - *T;
        if (structurallyEqual(Value, ElseMinusThen) || structurallyEqual(Value, ElseMinusThen + 1))
        {
            ++mProblem.MinMaxIteTerms;
            return Term::plain(max(*T, *E));
        }
        auto const ThenMinusElse = *T - *E;
        if (structurallyEqual(Value, ThenMinusElse) || structurallyEqual(Value, ThenMinusElse + 1))
        {
            ++mProblem.MinMaxIteTerms;
            return Term::plain(min(*T, *E));
        }
    }
    ++mProblem.SplitIteTerms;
    auto const Negation = negate(Condition);
    Term       Result;
    for (auto const& [Branch, Guard] : { std::pair { &Then, Condition }, std::pair { &Else, Negation } })
        for (auto const& Case : Branch->Cases)
        {
            auto const Joined = Case.Guard ? both(Guard, Case.Guard) : Guard;
            if (Joined->Kind != Formula::Kinds::False)
                Result.Cases.push_back(Term::Case { Joined, Case.Value });
        }
    checkCaseLimit(Result.Cases.size());
    return Result;
}

FormulaPtr Translator::ite(FormulaPtr const& Condition, FormulaPtr const& Then, FormulaPtr const& Else)
{
    return either(both(Condition, Then), both(negate(Condition), Else));
}

Value Translator::application(SExpr const& Expr)
{
    if (Expr.Items.empty())
        throw Unsupported("empty application");
    auto const& HeadExpr = Expr.Items.front();
    if (HeadExpr.IsList)
        throw Unsupported("indexed or qualified identifier");
    auto const&                  Head = HeadExpr.Atom;
    std::span<SExpr const> const Args(Expr.Items.data() + 1, Expr.Items.size() - 1);

    if (Head == "let")
    {
        if (Args.size() != 2 || !Args[0].IsList)
            throw Unsupported("malformed let");
        Scope Bindings;
        for (auto const& Binding : Args[0].Items)
        {
            if (!Binding.IsList || Binding.Items.size() != 2 || Binding.Items[0].IsList)
                throw Unsupported("malformed let binding");
            Bindings.insert_or_assign(Binding.Items[0].Atom, evaluate(Binding.Items[1]));
        }
        mScopes.push_back(std::move(Bindings));
        auto Result = evaluate(Args[1]);
        mScopes.pop_back();
        return Result;
    }
    if (Head == "!")
    {
        if (Args.empty())
            throw Unsupported("malformed annotation");
        return evaluate(Args[0]);
    }
    if (Head == "forall" || Head == "exists")
        throw Unsupported("quantifier");

    if (Head == "not" && Args.size() == 1)
        return negate(formula(Args[0]));
    if (Head == "and" || Head == "or")
    {
        std::vector<FormulaPtr> Operands;
        for (auto const& Arg : Args)
            Operands.push_back(formula(Arg));
        return junction(Head == "and", Operands);
    }
    if (Head == "=>" && Args.size() >= 2)
    {
        // SMT-LIB parses `(=> a b c)` as `(=> a (=> b c))`.
        auto Result = formula(Args.back());
        for (auto i = Args.size() - 1; i-- > 0;)
            Result = either(negate(formula(Args[i])), Result);
        return Result;
    }
    if (Head == "xor" && Args.size() >= 2)
    {
        // Pair adjacent `xor` operands so `negate` and `encode` recurse only logarithmically in the operand count.
        // `xor` is associative, and each pair adds at most two levels to the formula.
        std::vector<FormulaPtr> Operands;
        for (auto const& Arg : Args)
            Operands.push_back(formula(Arg));
        while (Operands.size() > 1)
        {
            std::vector<FormulaPtr> Combined;
            for (std::size_t i = 0; i + 1 < Operands.size(); i += 2)
            {
                auto const& B = Operands[i + 1];
                Combined.push_back(ite(Operands[i], negate(B), B));
            }
            if (Operands.size() % 2 == 1)
                Combined.push_back(Operands.back());
            Operands = std::move(Combined);
        }
        return Operands.front();
    }
    if (Head == "ite" && Args.size() == 3)
    {
        auto const Condition = formula(Args[0]);
        auto       Then      = evaluate(Args[1]);
        auto       Else      = evaluate(Args[2]);
        if (Then.index() != Else.index())
            throw Unsupported("ite branches of different sorts");
        if (auto* T = std::get_if<Term>(&Then))
            return ite(Condition, std::move(*T), std::move(std::get<Term>(Else)));
        return ite(Condition, std::get<FormulaPtr>(Then), std::get<FormulaPtr>(Else));
    }

    bool const IsComparison = Head == "<=" || Head == "<" || Head == ">=" || Head == ">" || Head == "=" || Head == "distinct";
    if (IsComparison && Args.size() >= 2)
    {
        std::vector<Value> Operands;
        for (auto const& Arg : Args)
            Operands.push_back(evaluate(Arg));
        bool const IsBoolean = std::holds_alternative<FormulaPtr>(Operands.front());
        for (auto const& Operand : Operands)
            if (std::holds_alternative<FormulaPtr>(Operand) != IsBoolean)
                throw Unsupported("comparison of different sorts");
        if (IsBoolean)
        {
            if (Head != "=" && Head != "distinct")
                throw Unsupported("ordering of Booleans");
            std::vector<FormulaPtr> Pairs;
            for (std::size_t i = 0; i < Operands.size(); ++i)
                for (std::size_t j = i + 1; j < (Head == "=" ? std::min(i + 2, Operands.size()) : Operands.size()); ++j)
                {
                    auto const& B    = std::get<FormulaPtr>(Operands[j]);
                    auto const  Same = ite(std::get<FormulaPtr>(Operands[i]), B, negate(B));
                    Pairs.push_back(Head == "=" ? Same : negate(Same));
                }
            return junction(true, Pairs);
        }
        std::vector<FormulaPtr> Pairs;
        for (std::size_t i = 0; i < Operands.size(); ++i)
        {
            auto const& A = std::get<Term>(Operands[i]);
            if (Head == "distinct")
            {
                for (std::size_t j = i + 1; j < Operands.size(); ++j)
                    Pairs.push_back(compare(Formula::Kinds::NotEqual, A, std::get<Term>(Operands[j]), 0, false));
                continue;
            }
            if (i + 1 == Operands.size())
                break;
            auto const& B = std::get<Term>(Operands[i + 1]);
            if (Head == "<=")
                Pairs.push_back(compare(Formula::Kinds::LessEqual, A, B, 0, false));
            else if (Head == "<")
                Pairs.push_back(compare(Formula::Kinds::LessEqual, A, B, 1, false));
            else if (Head == ">=")
                Pairs.push_back(compare(Formula::Kinds::LessEqual, A, B, 0, true));
            else if (Head == ">")
                Pairs.push_back(compare(Formula::Kinds::LessEqual, A, B, 1, true));
            else
                Pairs.push_back(compare(Formula::Kinds::Equal, A, B, 0, false));
        }
        return junction(true, Pairs);
    }

    if (Head == "+" || Head == "-" || Head == "*" || Head == "abs" || Head == "div" || Head == "mod")
    {
        std::vector<Term> Operands;
        for (auto const& Arg : Args)
            Operands.push_back(term(Arg));
        if (Operands.empty() || ((Head == "div" || Head == "mod") && Operands.size() != 2) || (Head == "abs" && Operands.size() != 1))
            throw Unsupported("arity of " + Head);
        if (Head == "div" || Head == "mod")
        {
            // SMT-LIB defines `div` and `mod` even at zero, where musym leaves both undefined.
            // For a nonzero literal `k`, use `floor(x / |k|)` and negate the quotient if `k` is negative.
            // The remainder is nonnegative for either sign of `k`.
            auto const Divisor = Operands[1].unconditional();
            auto const Literal = Divisor ? Divisor->literalInt64() : std::nullopt;
            if (!Literal || *Literal == 0)
                throw Unsupported(Head + " by a divisor other than a nonzero literal");
            auto const Magnitude = *Literal < 0 ? -*Literal : *Literal;
            bool const IsDiv     = Head == "div";
            return combined(
                std::span(Operands).first(1),
                [&](SymIntList const& Values)
                {
                    if (!IsDiv)
                        return moduloSize(Values[0], Magnitude);
                    auto const Quotient = divFloor(Values[0], Magnitude);
                    return *Literal < 0 ? -Quotient : Quotient;
                }
            );
        }
        return combined(
            Operands,
            [&](SymIntList const& Values)
            {
                if (Head == "abs")
                    return abs(Values[0]);
                if (Head == "-" && Values.size() == 1)
                    return -Values[0];
                SymInt Result = Values[0];
                for (std::size_t i = 1; i < Values.size(); ++i)
                    Result = Head == "+" ? Result + Values[i] : Head == "-" ? Result - Values[i] : Result * Values[i];
                return Result;
            }
        );
    }

    if (auto const Found = mDefinitions.find(Head); Found != mDefinitions.end())
    {
        auto& Def = Found->second;
        if (Def.Parameters.size() != Args.size())
            throw Unsupported("arity of " + Head);
        std::vector<Value> Arguments;
        Arguments.reserve(Args.size());
        for (auto const& Arg : Args)
            Arguments.push_back(evaluate(Arg));
        return call(Def, std::move(Arguments));
    }
    throw Unsupported("function " + Head);
}

}    // namespace

std::expected<SmtProblem, std::string> readSmtLib(std::string_view Text)
{
    SmtProblem Problem;
    try
    {
        auto const Commands = readSExprs(Text);
        Translator Translate(Problem);
        for (auto const& Command : Commands)
            Translate.command(Command);
        if (Translate.checkSatCount() != 1)
            return std::unexpected("not exactly one check-sat");
    }
    catch (Unsupported const& Error)
    {
        return std::unexpected(Error.what());
    }
    catch (std::overflow_error const&)
    {
        return std::unexpected("int64 overflow");
    }
    catch (std::bad_alloc const&)
    {
        throw;
    }
    catch (std::exception const& Error)
    {
        return std::unexpected(std::string("musym construction: ") + Error.what());
    }
    return Problem;
}

}    // namespace musym::bench
