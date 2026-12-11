// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// NOTE(include): <isl/cpp.h> names std::exception_ptr by value without including <exception>, so it is
// not self-contained. Keep <exception> above it rather than relying on an includer's order or the PCH.
#include <isl/cpp.h>
#include <isl/ctx.h>

#include "IslBridge.hpp"

namespace musym::detail::isl_bridge
{

static_assert(sizeof(long) == sizeof(std::int64_t), "the ISL bridge needs a 64-bit long");

/// \brief Whether \p Fact is anything but the constant true, which constrains nothing.
bool constrainsDomain(core::RelationResult const& Fact);

/// \brief Frees the ISL context a \c Context owns.
struct CtxDeleter
{
    void operator()(isl_ctx* Ptr) const { isl_ctx_free(Ptr); }
};

/// \brief ISL context owned by one Oracle.
///
/// \c isl::ctx does not own the pointer and does not count references, so \c ctx() returns it by value.
///
/// NOTE(linkage): neither this class nor \c Space is polymorphic, which is what makes them safe to declare
/// in a header here. When musym's objects are linked into both a shared library and an executable that loads it, a
/// class with a strong external vtable (one with an out-of-line virtual function) trips an ASan odr-violation.
class Context final
{
public:
    Context();

    Context(Context const&)            = delete;
    Context& operator=(Context const&) = delete;

    isl::ctx ctx() const { return isl::ctx { mPtr.get() }; }

    /// \brief The owned context as a borrowed C pointer, for the ISL calls with no C++ binding.
    isl_ctx* raw() const { return mPtr.get(); }

private:
    std::unique_ptr<isl_ctx, CtxDeleter> mPtr;
};

/// \brief Fixed ISL coordinate space and core expression translator.
///
/// Expressions that name a symbol outside the fixed space are not representable. Every translated expression takes an
/// integer value wherever it is defined, so ISL's strict comparisons, which read `a < b` as `a + 1 <= b`, are exact on
/// it.
class Space
{
public:
    Space(Context const& Context, DomainFacts const& Facts, QueryLimits const& Limits);

    /// \brief Whether the space has no source dimensions, so nothing is representable in it.
    bool isEmpty() const;

    isl::ctx ctx() const;

    /// \brief Translates \p Value into an ISL pw_aff over this space, or nullopt if not representable.
    /// \details The pw_aff is defined where every exact division in \p Value divides.
    std::optional<isl::pw_aff> pwAff(core::Expr Value) const;

    /// \brief Why the most recent \c pwAff call failed.
    ///
    /// \return \c Unsupported when the expression holds a product or a division by anything other than a positive
    ///         literal. Otherwise \c QuotaExhausted when its depth exceeds \c MaxExpressionDepth or its estimated or
    ///         translated piece count exceeds \c MaxPieces, and \c Unsupported for any other failure.
    /// \details The outcome is valid until the next \c pwAff call.
    /// \c domain() also calls \c pwAff to translate facts, so \c runQuery reads the outcome immediately after translating
    /// each query expression, before constructing the domain.
    QueryOutcomes translationOutcome() const;

    /// \brief The constant 0 over this space.
    isl::pw_aff zero() const;

    /// \brief Constraint set implied by the representable facts.
    ///
    /// Unsupported facts are omitted, preserving conservative results.
    isl::set domain() const;

private:
    isl::val value(std::int64_t Value) const;

    isl::pw_aff constant(std::int64_t Value) const;

    /// \brief The set where an `==` or `<=` fact or the constant false holds, or nullopt for other facts and
    /// untranslatable values.
    std::optional<isl::set> relationSet(core::RelationResult const& Fact) const;

    /// \brief The value `e` of an `e != 0` fact, or nullopt for other facts and untranslatable values.
    std::optional<isl::pw_aff> notEqualValue(core::RelationResult const& Fact) const;

    /// \brief Build a \c pw_aff for \p Value, or return \c nullopt for a symbol outside this space.
    /// \pre \p Value passed \c pwAff's checks: it contains no product and divides only by positive literals.
    std::optional<isl::pw_aff> translateExpression(core::Expr Value) const;

    /// \brief Apply \p Division to its translated \p Dividend, using its positive literal divisor.
    isl::pw_aff translateDivision(core::Node const& Division, isl::pw_aff const& Dividend) const;

    /// \brief Emit \c truncate(arg) as \c floor(arg) for \c arg >= 0 and \c ceil(arg) otherwise.
    isl::pw_aff truncate(isl::pw_aff const& Arg) const;

    Context const&                     mContext;
    DomainFacts const&                 mFacts;
    QueryLimits const&                 mLimits;
    std::map<std::string, std::size_t> mSourceDimensions;
    isl::space                         mSetSpace;
    isl::set                           mUniverse;
    isl::pw_aff                        mZero;
    std::vector<isl::pw_aff>           mDimensions;
    mutable bool                       mTranslationQuotaExhausted = false;
};

}    // namespace musym::detail::isl_bridge
