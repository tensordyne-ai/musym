// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "Reasoning.hpp"

#include <concepts>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <variant>

#include "musym/Canonicalize.hpp"
#include "musym/core/Fold.hpp"
#include "musym/core/Reasoner.hpp"

#include "AnswerTable.hpp"
#include "CoreAccess.hpp"
#include "FactPoints.hpp"
#include "IslBridge.hpp"
#include "PreparedFacts.hpp"
#include "QueryRecorder.hpp"

namespace musym::detail
{
namespace
{

/// \brief The core effort that answers a question at \c Efforts::High before ISL is asked.
/// \details Medium, since its case splits decide nonlinear questions that ISL cannot translate.
constexpr core::Efforts HighBaseEffort = core::Efforts::Medium;

core::Efforts effortOf(ReasoningPolicy const& Policy)
{
    switch (Policy.Effort)
    {
    case Efforts::Low: return core::Efforts::Low;
    case Efforts::Medium: return core::Efforts::Medium;
    case Efforts::High: return HighBaseEffort;
    }
    return core::Efforts::Medium;
}

struct Tables
{
    AnswerTable<Tribool>           Proofs;
    AnswerTable<Signs>             SignAnswers;
    AnswerTable<core::Interval>    Ranges;
    AnswerTable<core::Node const*> Canonical;

    static Tables& instance()
    {
        static Tables* const All = new Tables;    // NOLINT(cppcoreguidelines-owning-memory): never destroyed
        return *All;
    }
};

QuestionKey keyOf(core::Expr const Value, QueryFacts const& Facts, ReasoningPolicy const& Policy, std::uint8_t const Kind = 0)
{
    return QuestionKey { Value.get(), Access::identity(Facts), Kind, static_cast<std::uint8_t>(Policy.Effort) };
}

/// \brief Whether \p Symbols contains every symbol in \p Value.
/// \details Stops at the first missing symbol without building a set.
bool namesOnly(core::Expr const Value, SymbolSet const& Symbols)
{
    return core::foldPostOrder<std::monostate>(
               Value,
               [&](core::Expr const E, std::span<std::monostate const>) -> std::optional<std::monostate>
               {
                   if (E->kind() == core::Kinds::Sym && !Symbols.contains(E->name()))
                       return std::nullopt;
                   return std::monostate {};
               }
    ).has_value();
}

/// \brief Which expression to pass to ISL.
enum class IslReads : std::uint8_t
{
    Value,         ///< the supplied expression
    Simplified,    ///< the expression returned by \c PreparedFacts::islForm
};

/// \brief The base domain's sampled points, or null if \c allowsIsl is false or the predicates have no free symbols.
FactPoints const* basePoints(PreparedFacts const& Prepared, ReasoningPolicy const& Policy)
{
    if (!Prepared.allowsIsl(Policy) || Prepared.domain().symbols().empty())
        return nullptr;
    return &Prepared.domain().points(Prepared);
}

/// \brief The ISL domain for a query about \p Value that the core leaves undecided, or null if ISL cannot improve
///        the core's answer.
/// \details \p isSettledAt checks whether sample points rule out a better answer from ISL, whose domain includes
/// those points. Test the base domain's points first. They supply defaults for symbols absent from the predicates.
/// If \p Value contains such a symbol and the expression passed to ISL contains no product, extend the domain and test
/// its points next.
template<std::predicate<FactPoints const&> SettledT>
std::shared_ptr<FactDomain const> islDomainFor(
    core::Expr const                            Value,
    std::shared_ptr<PreparedFacts const> const& Prepared,
    ReasoningPolicy const&                      Policy,
    SettledT const&                             isSettledAt,
    IslReads const                              Reads = IslReads::Simplified
)
{
    if (!Prepared->allowsIsl(Policy))
        return nullptr;
    if (auto const* Points = basePoints(*Prepared, Policy); Points && isSettledAt(*Points))
        return nullptr;
    auto const& Base = Prepared->domain();
    if (namesOnly(Value, Base.symbols()))
        return Base.symbols().empty() ? nullptr : std::shared_ptr<FactDomain const> { Prepared, &Base };
    if (Value->hasKindWithin(core::Kinds::Mul)
        && (Reads == IslReads::Value || Prepared->islForm(Value, effortOf(Policy))->hasKindWithin(core::Kinds::Mul)))
        return nullptr;
    auto const Extended = Prepared->extendedDomain(Value);
    return isSettledAt(Extended->points(*Prepared)) ? nullptr : Extended;
}

Signs signOfLiteral(std::int64_t const Value)
{
    return Value > 0 ? Signs::Positive : Value < 0 ? Signs::Negative : Signs::Zero;
}

Signs fromCore(core::Signs const Sign)
{
    switch (Sign)
    {
    case core::Signs::Negative: return Signs::Negative;
    case core::Signs::NonPositive: return Signs::NonPositive;
    case core::Signs::Zero: return Signs::Zero;
    case core::Signs::NonNegative: return Signs::NonNegative;
    case core::Signs::Positive: return Signs::Positive;
    case core::Signs::Indeterminate: return Signs::Indeterminate;
    }
    return Signs::Indeterminate;
}

/// \brief ISL's decision of \p Relation: `==` holds where its value is zero on the domain and fails where it is
///        nonzero at every point, `!=` the converse.
Tribool provedByIsl(core::Relation const& Relation, isl_bridge::Oracle const& Isl)
{
    if (Relation.Kind == core::Relations::LessEqual)
        return Isl.provesLessEqual(Relation.Value, core::constant(context(), 0));
    bool const Equal = Relation.Kind == core::Relations::Equal;
    if (Isl.isZeroOnDomain(Relation.Value))
        return Equal;
    // A value ISL cannot translate or a domain it cannot build leaves the second query undecided too
    if (Isl.lastOutcome() != isl_bridge::QueryOutcomes::Answered)
        return Indeterminate;
    if (Isl.isNonzeroOnDomain(Relation.Value))
        return !Equal;
    return Indeterminate;
}

/// \brief The values \p Sign allows, as bits: 1 negative, 2 zero, 4 positive.
unsigned signBits(Signs const Sign)
{
    switch (Sign)
    {
    case Signs::Negative: return 1U;
    case Signs::NonPositive: return 3U;
    case Signs::Zero: return 2U;
    case Signs::NonNegative: return 6U;
    case Signs::Positive: return 4U;
    case Signs::Indeterminate: return 7U;
    }
    return 7U;
}

/// \brief The tightest sign that allows every value in \p Bits.
Signs signOfBits(unsigned const Bits)
{
    switch (Bits)
    {
    case 1U: return Signs::Negative;
    case 2U: return Signs::Zero;
    case 3U: return Signs::NonPositive;
    case 4U: return Signs::Positive;
    case 6U: return Signs::NonNegative;
    default: return Signs::Indeterminate;
    }
}

/// \brief The sign that both \p Core and \p Isl allow; \p Core when they share no value, as for a value defined
///        nowhere on the facts.
Signs meet(Signs const Core, Signs const Isl)
{
    auto const Common = signBits(Core) & signBits(Isl);
    return Common == 0U ? Core : signOfBits(Common);
}

/// \brief The signs that \p Values take, as bits like \c signBits.
unsigned signBits(SampledValues const& Values)
{
    return (Values.Least < 0 ? 1U : 0U) | (Values.TakesZero ? 2U : 0U) | (Values.Greatest > 0 ? 4U : 0U);
}

/// \brief Whether `Value Kind 0` is true at one sampled point and false at another.
bool hasMixedTruthValues(core::Relations const Kind, SampledValues const& Values)
{
    if (Kind == core::Relations::LessEqual)
        return Values.Least <= 0 && Values.Greatest > 0;
    return Values.TakesZero && Values.Least != Values.Greatest;
}

bool isDefinite(Signs const Sign)
{
    return Sign == Signs::Negative || Sign == Signs::Zero || Sign == Signs::Positive;
}

}    // namespace

Tribool prove(core::RelationResult const& Question, QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    if (auto const* Truth = std::get_if<bool>(&Question))
        return Tribool { *Truth };
    auto const&         Relation = std::get<core::Relation>(Question);
    RecordedQuery const Record { Relation, Facts };
    auto const          Key = keyOf(Relation.Value, Facts, Policy, static_cast<std::uint8_t>(Relation.Kind) + 1);
    return answered(
        Tables::instance().Proofs,
        Key,
        [&]
        {
            auto const Prepared = preparedFor(Facts);
            // Opposite truth values at points satisfying the facts rule out a definite answer from the core or ISL,
            // whose domain contains both points. Check before the core search, which would end undecided.
            auto const isMixedAt = [&](FactPoints const& Points)
            {
                auto const Values = Points.sampledValues(Relation.Value);
                return Values && hasMixedTruthValues(Relation.Kind, *Values);
            };
            if (auto const* Points = basePoints(*Prepared, Policy); Points && isMixedAt(*Points))
                return Tribool { Indeterminate };
            if (auto const Answer = Prepared->leaseReasoner()->prove(Relation, effortOf(Policy)); !Answer.isIndeterminate())
                return Answer;
            auto const Isl = islDomainFor(Relation.Value, Prepared, Policy, isMixedAt);
            if (!Isl)
                return Tribool { Indeterminate };
            // Searching nearby points for the opposite truth value costs more than checking the sampled points.
            // Search only the domain ISL would use.
            auto const& Points = Isl->points(*Prepared);
            if (auto const Values = Points.sampledValues(Relation.Value);
                Values
                && Points.isTakenNearAPoint(
                    Relation.Value,
                    [&](std::int64_t const Taken)
                    { return core::isRelationTrue(Relation.Kind, Taken) != core::isRelationTrue(Relation.Kind, Values->Least); }
                ))
                return Tribool { Indeterminate };
            auto const Simplified = core::Relation { Relation.Kind, Prepared->islForm(Relation.Value, effortOf(Policy)) };
            return provedByIsl(Simplified, *Isl->leaseOracle(Facts));
        }
    );
}

Signs signOf(core::Expr const Value, QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    if (auto const Literal = core::literal(Value))
        return signOfLiteral(*Literal);
    RecordedQuery const Record { "sign", Value, Facts };
    return answered(
        Tables::instance().SignAnswers,
        keyOf(Value, Facts, Policy),
        [&]
        {
            auto const Prepared = preparedFor(Facts);
            auto const Sign     = fromCore(Prepared->leaseReasoner()->sign(Value, effortOf(Policy)));
            if (isDefinite(Sign))
                return Sign;
            // ISL's sign allows every value at points satisfying the facts, so it cannot narrow a core sign that is already
            // the tightest sign of those values.
            auto const isTightAt = [&](FactPoints const& Points)
            {
                auto const Values = Points.sampledValues(Value);
                return Values && signOfBits(signBits(*Values)) == Sign;
            };
            auto const Isl = islDomainFor(Value, Prepared, Policy, isTightAt);
            if (!Isl)
                return Sign;
            auto const Simplified = Prepared->islForm(Value, effortOf(Policy));
            return meet(Sign, Isl->leaseOracle(Facts)->signOf(Simplified));
        }
    );
}

core::Interval rangeOf(core::Expr const Value, QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    if (auto const Literal = core::literal(Value))
        return core::Interval { Literal, Literal };
    RecordedQuery const Record { "range", Value, Facts };
    return answered(
        Tables::instance().Ranges,
        keyOf(Value, Facts, Policy),
        [&]
        {
            auto const Prepared = preparedFor(Facts);
            auto const Range    = Prepared->leaseReasoner()->range(Value, effortOf(Policy));
            if (Range.singleValue())
                return Range;
            // ISL cannot tighten an attained finite bound or bound a direction proved unbounded by a ray.
            // Its domain contains every point satisfying the facts, including these points and rays.
            auto const isExactAt = [&](FactPoints const& Points)
            {
                auto const cannotTighten = [&](core::OptInt const End, std::int64_t const AtPoints, Directions const Direction)
                {
                    if (!End)
                        return Points.isUnboundedAlongARay(Value, Direction);
                    return *End == AtPoints || Points.isTakenNearAPoint(Value, [&](std::int64_t const V) { return V == *End; });
                };
                auto const Values = Points.sampledValues(Value);
                return Values && cannotTighten(Range.Lower, Values->Least, Directions::Downward)
                       && cannotTighten(Range.Upper, Values->Greatest, Directions::Upward);
            };
            auto const Isl = islDomainFor(Value, Prepared, Policy, isExactAt);
            if (!Isl)
                return Range;
            auto const Simplified = Prepared->islForm(Value, effortOf(Policy));
            auto const Exact      = Isl->leaseOracle(Facts)->rangeOf(Simplified);
            if (!Exact)
                return Range;
            // An empty meet leaves a value defined nowhere on the facts, which no interval describes better
            auto const Met = Range.meet(*Exact);
            return Met.isEmpty() ? Range : Met;
        }
    );
}

core::Expr canonical(core::Expr const Value, QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    if (core::literal(Value))
        return Value;
    RecordedQuery const Record { "canon", Value, Facts };
    return core::Expr { answered(
        Tables::instance().Canonical,
        keyOf(Value, Facts, Policy),
        [&]
        {
            // Facts under which the value is undefined, as `mod(8, a)` under `a == 0`, leave the form as it was: a static
            // form without a value would read as a literal.
            auto const Prepared = preparedFor(Facts);
            auto const Form     = Prepared->leaseReasoner()->canonical(Value, effortOf(Policy));
            if (isUndefinedEverywhere(Form) && !isUndefinedEverywhere(Value))
                return Value.get();
            if (core::literal(Form))
                return Form.get();
            // Two distinct values at points satisfying the facts rule out a constant on ISL's domain, which contains both points.
            auto const isVariedAt = [&](FactPoints const& Points)
            {
                auto const Values = Points.sampledValues(Form);
                return Values
                       && (Values->Least != Values->Greatest
                           || Points.isTakenNearAPoint(Form, [&](std::int64_t const Taken) { return Taken != Values->Least; }));
            };
            auto const Isl = islDomainFor(Form, Prepared, Policy, isVariedAt, IslReads::Value);
            if (!Isl)
                return Form.get();
            // A form that takes one value wherever it is defined becomes that literal, which is defined everywhere
            auto const Range = Isl->leaseOracle(Facts)->rangeOf(Form);
            if (auto const Single = Range ? Range->singleValue() : std::nullopt)
                return core::constant(context(), *Single).get();
            return Form.get();
        }
    ) };
}

AnswerTableSizes answerTableSizes()
{
    auto const& All = Tables::instance();
    return AnswerTableSizes { All.Proofs.size(), All.SignAnswers.size(), All.Ranges.size(), All.Canonical.size() };
}

void clearReasoningTables()
{
    auto& All = Tables::instance();
    All.Proofs.clear();
    All.SignAnswers.clear();
    All.Ranges.clear();
    All.Canonical.clear();
    clearPreparedFacts();
}

Tribool isSatisfiable(QueryFacts const& Facts, ReasoningPolicy const& Policy)
{
    auto const Prepared = preparedFor(Facts);
    if (Prepared->isContradictory())
        return Tribool { false };
    if (Facts.predicates().empty())
        return Tribool { true };
    if (!Prepared->allowsIsl(Policy))
        return Tribool { Indeterminate };
    auto const& Domain = Prepared->domain();
    if (Domain.symbols().empty())
        return Tribool { Indeterminate };
    if (Domain.leaseOracle(Facts)->isDomainEmpty())
        return Tribool { false };
    if (Domain.points(*Prepared).hasSatisfyingPoint())
        return Tribool { true };
    return Tribool { Indeterminate };
}

}    // namespace musym::detail
