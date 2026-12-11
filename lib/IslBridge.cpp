// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "IslBridge.hpp"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <isl/aff.h>
#include <isl/ctx.h>
#include <isl/options.h>
#include <isl/val.h>

#include "IslBridgeInternal.hpp"

namespace musym::detail::isl_bridge
{

namespace
{

/// \brief Resets and sets ISL's operation limit for one query.
class QueryBudget final
{
public:
    QueryBudget(Context const& Context, unsigned long MaxOperations) : mContext(Context)
    {
        isl_ctx_reset_operations(mContext.raw());
        isl_ctx_set_max_operations(mContext.raw(), MaxOperations);
    }

    ~QueryBudget()
    {
        isl_ctx_set_max_operations(mContext.raw(), 0);
        isl_ctx_reset_operations(mContext.raw());
    }

    QueryBudget(QueryBudget const&)            = delete;
    QueryBudget& operator=(QueryBudget const&) = delete;

private:
    Context const& mContext;
};

/// \brief \p Value as a bound of a core interval: absent when it is unbounded, undefined or outside
///        [-INT64_MAX, INT64_MAX], the range of core literals.
core::OptInt boundOf(isl::val const& Value)
{
    if (!Value.is_int())
        return std::nullopt;
    auto const Max = isl::val { Value.ctx(), std::numeric_limits<long>::max() };
    if (Value.gt(Max) || Value.lt(Max.neg()))
        return std::nullopt;
    return static_cast<std::int64_t>(Value.get_num_si());
}

/// \brief Exact minimum and maximum of a restricted \c pw_aff.
///
/// ISL rewrites a quotient on a piece where it divides as a rational affine expression, as `floor(x/2)` on even x as
/// `x/2`, and its extrema require an integer-valued expression. So scale by the pieces' denominator LCM and divide the
/// results back, rounding inward to the integers every translated expression takes. Both endpoints share that scan and
/// scaling, but ISL still solves each extremum separately (no public API to get both at once).
core::Interval solveExtrema(isl::pw_aff const& Restricted)
{
    isl::val Lcm { Restricted.ctx(), 1 };
    Restricted.foreach_piece(
        [&](isl::set const& /*Piece*/, isl::multi_aff const& Aff)
        {
            auto const Den = isl::manage(isl_aff_get_denominator_val(Aff.get_at(0).get()));
            Lcm            = Lcm.mul(Den).div(Lcm.gcd(Den));
        }
    );

    isl::pw_aff const Scaled   = isl::manage(isl_pw_aff_scale_val(Restricted.copy(), Lcm.copy()));
    auto const        endpoint = [&](isl::val const& Value, bool const Lower)
    {
        if (Value.is_nan() || Value.is_infty() || Value.is_neginfty())
            return core::OptInt {};
        auto const Exact = Value.div(Lcm);
        return boundOf(Lower ? Exact.ceil() : Exact.floor());
    };
    return core::Interval { endpoint(Scaled.min_val(), true), endpoint(Scaled.max_val(), false) };
}

}    // namespace

Context::Context() : mPtr(isl_ctx_alloc())
{
    if (mPtr == nullptr)
        throw std::bad_alloc {};
    isl_options_set_on_error(mPtr.get(), ISL_ON_ERROR_CONTINUE);
}

/// \brief The base space and its constraint set, built once and shared by every query.
class Oracle::Impl
{
public:
    Impl(DomainFacts Facts, QueryLimits Limits) : mContext(), mFacts(std::move(Facts)), mLimits(Limits)
    {
        // Facts that cannot constrain a domain are ignored during translation anyway. Drop them before the
        // quota check so they cannot exhaust the predicate budget and unsupport a space that would hold.
        std::erase_if(mFacts.Relations, [](core::RelationResult const& Fact) { return !constrainsDomain(Fact); });
        if (mFacts.Symbols.size() > mLimits.MaxDimensions || mFacts.Relations.size() > mLimits.MaxPredicates)
        {
            mUnavailableOutcome = QueryOutcomes::QuotaExhausted;
            return;
        }
        mSpace.emplace(mContext, mFacts, mLimits);
    }

    /// \brief Whether the space has at least one source dimension.
    bool hasSupportedSpace() const { return mSpace.has_value() && !mSpace->isEmpty(); }

    QueryOutcomes unavailableOutcome() const { return mUnavailableOutcome; }

    QueryOutcomes lastOutcome() const { return mLastOutcome; }

    void finish(QueryOutcomes Outcome) const
    {
        mLastOutcome = Outcome;
        Backend::current().recordOutcome(Outcome);
    }

    QueryBudget queryBudget() const { return QueryBudget { mContext, mLimits.MaxOperations }; }

    /// \brief Run \p Query on \p Values translated to ISL, returning \p Fallback if no answer is available.
    /// \details Report cached domain failures before translating. Otherwise translate before building the domain, so
    /// unsupported expressions avoid domain construction. Translation, domain construction and query execution have
    /// separate operation budgets; building the domain does not reduce a query's budget or make its answer depend on
    /// whether a previous query built the domain.
    template<typename ResultT, typename QueryT>
    ResultT runQuery(ResultT Fallback, std::initializer_list<core::Expr> const Values, QueryT const& Query) const
    {
        if (!hasSupportedSpace())
        {
            finish(unavailableOutcome());
            return Fallback;
        }

        Backend::current().beginQuery();
        if (mDomainState != DomainStates::Unbuilt && mDomainState != DomainStates::Ready)
        {
            finish(domainOutcome());
            return Fallback;
        }
        try
        {
            std::vector<isl::pw_aff> Translated;
            Translated.reserve(Values.size());
            {
                auto const TranslationBudget = queryBudget();
                for (auto const Value : Values)
                {
                    auto Pw = mSpace->pwAff(Value);
                    if (!Pw)
                    {
                        finish(mSpace->translationOutcome());
                        return Fallback;
                    }
                    Translated.push_back(std::move(*Pw));
                }
            }
            if (mDomainState == DomainStates::Unbuilt)
            {
                auto const DomainBudget = queryBudget();
                buildDomain();
            }
            if (mDomainState != DomainStates::Ready)
            {
                finish(domainOutcome());
                return Fallback;
            }
            auto const Budget = queryBudget();
            return Query(std::span<isl::pw_aff const> { Translated });
        }
        catch (isl::exception_alloc const&)
        {
            throw std::bad_alloc {};
        }
        catch (isl::exception_quota const&)
        {
            finish(QueryOutcomes::QuotaExhausted);
        }
        catch (isl::exception_unsupported const&)
        {
            finish(QueryOutcomes::Unsupported);
        }
        catch (isl::exception const&)
        {
            finish(QueryOutcomes::BackendFailure);
        }
        return Fallback;
    }

    bool isDomainEmpty() const
    {
        if (!hasSupportedSpace())
        {
            finish(unavailableOutcome());
            return false;
        }
        Backend::current().beginQuery();
        if (mDomainState == DomainStates::Unbuilt)
        {
            try
            {
                auto const DomainBudget = queryBudget();
                buildDomain();
            }
            catch (isl::exception_alloc const&)
            {
                throw std::bad_alloc {};
            }
        }
        finish(mDomainState == DomainStates::Ready ? QueryOutcomes::Answered : domainOutcome());
        return mDomainState == DomainStates::Contradictory;
    }

    /// \brief Constraint set cached per Oracle, including construction failures.
    /// runQuery calls query functions only when this set is ready.
    isl::set const& domain() const { return *mDomain; }

    QueryOutcomes domainOutcome() const
    {
        switch (mDomainState)
        {
        case DomainStates::Contradictory: return QueryOutcomes::ContradictoryDomain;
        case DomainStates::QuotaExhausted: return QueryOutcomes::QuotaExhausted;
        case DomainStates::Failed: return QueryOutcomes::BackendFailure;
        case DomainStates::Unbuilt:
        case DomainStates::Ready: return QueryOutcomes::Undecided;
        }
        return QueryOutcomes::Undecided;
    }

    /// \brief The constant 0 over the base space.
    isl::pw_aff zero() const { return mSpace->zero(); }

private:
    enum class DomainStates : std::uint8_t
    {
        Unbuilt,
        Ready,
        Contradictory,
        QuotaExhausted,
        Failed,
    };

    /// \brief Builds the constraint set once and caches the result.
    void buildDomain() const
    {
        mDomainState = DomainStates::Failed;
        try
        {
            auto const Built = mSpace->domain();
            // Contradictory facts make every statement vacuously true, so refuse to conclude from them.
            if (Built.is_empty())
            {
                mDomainState = DomainStates::Contradictory;
                return;
            }
            mDomain      = std::move(Built);
            mDomainState = DomainStates::Ready;
        }
        catch (isl::exception_alloc const&)
        {
            // Retry domain construction on the next query after an allocation failure.
            mDomainState = DomainStates::Unbuilt;
            throw;
        }
        catch (isl::exception_quota const&)
        {
            mDomainState = DomainStates::QuotaExhausted;
        }
        catch (isl::exception const&)
        {
            mDomainState = DomainStates::Failed;
        }
    }

    Context              mContext;
    DomainFacts          mFacts;
    QueryLimits          mLimits;
    std::optional<Space> mSpace;
    QueryOutcomes        mUnavailableOutcome = QueryOutcomes::Unsupported;
    // ISL handles have no empty state, so retain the optional and a separate state.
    mutable std::optional<isl::set> mDomain;
    mutable DomainStates            mDomainState = DomainStates::Unbuilt;
    mutable QueryOutcomes           mLastOutcome = QueryOutcomes::Undecided;
};

Oracle::Oracle(DomainFacts Facts, QueryLimits Limits)
{
    try
    {
        mImpl = std::make_unique<Impl>(std::move(Facts), Limits);
    }
    catch (isl::exception_alloc const&)
    {
        throw std::bad_alloc {};
    }
    Backend::current().recordOracleConstruction();
}

Oracle::~Oracle() = default;

Oracle::Oracle(Oracle&&) noexcept = default;

Oracle& Oracle::operator=(Oracle&&) noexcept = default;

bool Oracle::hasSupportedSpace() const
{
    return mImpl->hasSupportedSpace();
}

QueryOutcomes Oracle::lastOutcome() const
{
    return mImpl->lastOutcome();
}

std::optional<core::Interval> Oracle::rangeOf(core::Expr const Value) const
{
    auto const runQuery = [&](std::span<isl::pw_aff const> const Translated) -> std::optional<core::Interval>
    {
        auto const& Pw         = Translated[0];
        auto const  Restricted = Pw.intersect_domain(mImpl->domain());
        auto const  Result     = solveExtrema(Restricted);
        mImpl->finish(QueryOutcomes::Answered);
        return Result;
    };
    return mImpl->runQuery(std::optional<core::Interval> {}, { Value }, runQuery);
}

Signs Oracle::signOf(core::Expr const Value) const
{
    // Subset tests decide the sign with set operations alone, without solving for the extrema.
    auto const runQuery = [&](std::span<isl::pw_aff const> const Translated)
    {
        auto const& Pw          = Translated[0];
        auto const& Domain      = mImpl->domain();
        auto const  Zero        = mImpl->zero();
        bool const  NonNegative = Domain.is_subset(Pw.ge_set(Zero));
        bool const  NonPositive = Domain.is_subset(Pw.le_set(Zero));
        auto        Result      = Signs::Indeterminate;
        if (NonNegative && NonPositive)
            Result = Signs::Zero;
        else if (NonNegative)
            Result = Domain.is_subset(Pw.gt_set(Zero)) ? Signs::Positive : Signs::NonNegative;
        else if (NonPositive)
            Result = Domain.is_subset(Pw.lt_set(Zero)) ? Signs::Negative : Signs::NonPositive;
        mImpl->finish(Result == Signs::Indeterminate ? QueryOutcomes::Undecided : QueryOutcomes::Answered);
        return Result;
    };
    return mImpl->runQuery(Signs::Indeterminate, { Value }, runQuery);
}

Tribool Oracle::provesLessEqual(core::Expr const Lhs, core::Expr const Rhs) const
{
    auto const runQuery = [&](std::span<isl::pw_aff const> const Translated) -> Tribool
    {
        auto const& LhsPw  = Translated[0];
        auto const& RhsPw  = Translated[1];
        auto const& Domain = mImpl->domain();
        if (Domain.is_subset(LhsPw.le_set(RhsPw)))
        {
            mImpl->finish(QueryOutcomes::Answered);
            return true;
        }
        if (Domain.is_subset(LhsPw.gt_set(RhsPw)))
        {
            mImpl->finish(QueryOutcomes::Answered);
            return false;
        }
        mImpl->finish(QueryOutcomes::Undecided);
        return Indeterminate;
    };
    return mImpl->runQuery(Tribool { Indeterminate }, { Lhs, Rhs }, runQuery);
}

bool Oracle::isZeroOnDomain(core::Expr const Value) const
{
    auto const runQuery = [&](std::span<isl::pw_aff const> const Translated)
    {
        auto const& Pw     = Translated[0];
        bool const  Result = mImpl->domain().is_subset(Pw.eq_set(mImpl->zero()));
        mImpl->finish(QueryOutcomes::Answered);
        return Result;
    };
    return mImpl->runQuery(false, { Value }, runQuery);
}

bool Oracle::isNonzeroOnDomain(core::Expr const Value) const
{
    auto const runQuery = [&](std::span<isl::pw_aff const> const Translated)
    {
        auto const& Pw = Translated[0];
        // A point outside the expression's domain has no value to compare with zero, so the expression must be
        // defined on the whole domain before an empty zero set proves anything.
        auto const& Domain = mImpl->domain();
        bool const  Result = Domain.is_subset(Pw.domain()) && Domain.intersect(Pw.eq_set(mImpl->zero())).is_empty();
        mImpl->finish(Result ? QueryOutcomes::Answered : QueryOutcomes::Undecided);
        return Result;
    };
    return mImpl->runQuery(false, { Value }, runQuery);
}

bool Oracle::isDomainEmpty() const
{
    return mImpl->isDomainEmpty();
}

}    // namespace musym::detail::isl_bridge
