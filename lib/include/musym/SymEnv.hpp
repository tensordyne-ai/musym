// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "musym/Declarations.hpp"
#include "musym/Pinned.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/SymPredicate.hpp"

template<>
struct std::hash<musym::FactProvenance>
{
    std::size_t operator()(musym::FactProvenance const& Provenance) const noexcept;
};

template<>
struct std::hash<musym::ScopeId>
{
    std::size_t operator()(musym::ScopeId const& Scope) const noexcept;
};

namespace musym
{

class SymEnv;

/// \brief Opaque, environment-bound handle to one scope in a \c SymEnv.
///
/// The \c SymEnv owns and mutates the scope and its facts.
/// The handle remains valid when the scope is reparented or other scopes are created or destroyed.
/// A handle must not outlive the environment or the scope it names. \c SymEnv rejects a handle of another environment or of a destroyed
/// scope with \c std::invalid_argument.
class ScopeId final
{
public:
    /// \brief Names the root scope of \p Env.
    ///
    /// Explicit so callers must opt into querying the root scope.
    explicit ScopeId(SymEnv const& Env);

    /// \brief The environment that owns the named scope.
    SymEnv const& env() const { return *mOwner; }

    friend bool operator==(ScopeId const& LHS, ScopeId const& RHS) { return LHS.mOwner == RHS.mOwner && LHS.mValue == RHS.mValue; }

private:
    ScopeId(SymEnv const* Owner, std::uint64_t Value) : mOwner(Owner), mValue(Value) {}

    SymEnv const* mOwner;
    std::uint64_t mValue;

    friend class SymEnv;
    friend class FactProvenance;
    friend struct std::hash<ScopeId>;
};

/// \brief Token that groups the facts one caller registers in a scope, so the caller can remove them together.
///
/// \c SymEnv::addPredicate() associates facts with the token. \c SymEnv::removeFactsOf() removes
/// each fact whose last source is the token. Destroying the scope also removes its facts.
///
/// A token must not outlive its environment. \c SymEnv rejects a token of another environment with \c std::invalid_argument.
class FactProvenance final
{
public:
    friend bool operator==(FactProvenance const& LHS, FactProvenance const& RHS)
    {
        return &LHS.mOwner == &RHS.mOwner && LHS.mValue == RHS.mValue;
    }

    /// \brief The scope the token registers facts into.
    ///
    /// The token can outlive that scope. After \c SymEnv::destroyScope(), use the handle only for comparison.
    ScopeId scope() const { return ScopeId { &mOwner, mScope }; }

private:
    FactProvenance(SymEnv const& Owner, std::uint64_t Scope, std::uint64_t Value) : mOwner(Owner), mScope(Scope), mValue(Value) {}

    SymEnv const& mOwner;
    std::uint64_t mScope;
    std::uint64_t mValue;

    friend class SymEnv;
    friend struct std::hash<FactProvenance>;
};

/// \brief Stores predicates in a tree of scopes and indexes them by free symbol.
///
/// The environment owns every scope and its facts. Methods that create, move, destroy, or fill a
/// scope take it as their first argument. Overloads without a scope operate on the root scope.
///
/// Every environment starts with a root scope. A scope stores its own predicates and a link to its
/// parent. Creation is O(1). A query from a scope sees the facts of that scope and of all its
/// ancestors, including facts added after the scope was created. Predicates are accepted as
/// \c SymPredicate values and stored as expressions. \c snapshot() copies them into immutable query facts.
///
/// \b Threading: a \c SymEnv does no locking. Many threads can read one \c SymEnv at the same time.
/// Only one thread may mutate it, and no thread may read it during a mutation. In debug builds,
/// readers assert when they detect a concurrent mutation.
class SymEnv final : detail::Pinned
{
public:
    SymEnv();

    /// \brief The scope every environment starts with. It cannot be destroyed or reparented.
    ScopeId rootScope() const { return ScopeId { this, RootScopeValue }; }

    /// \brief Creates an empty child scope of \p Parent in O(1).
    ScopeId createScope(ScopeId const& Parent);

    /// \brief Destroys \p Scope with its local facts and provenance registrations.
    ///
    /// Ancestors and siblings do not change.
    /// \throws std::invalid_argument for the root scope, a scope of another environment, an unknown
    /// scope, or a scope that still has children.
    void destroyScope(ScopeId const& Scope);

    /// \brief Moves \p Scope under \p NewParent. The identity of \p Scope does not change.
    ///
    /// \throws std::invalid_argument for the root scope, or if the move creates a cycle.
    void reparentScope(ScopeId const& Scope, ScopeId const& NewParent);

    /// \brief Creates a token for the facts that one caller registers in \p Scope and removes together.
    /// \throws std::invalid_argument for the root scope once it is sealed.
    FactProvenance createProvenance(ScopeId const& Scope);

    /// \brief Prevents further registrations in the root scope. Descendants can still register facts.
    /// \details For an environment whose root scope is shared by scopes that must not see each other's facts.
    void sealRootScope() { mRootSealed = true; }

    /// \brief Registers \p Predicate in the root scope.
    ///
    /// Repeating a registration has no effect. Skips predicates that simplify to the constant true.
    /// \throws std::invalid_argument if the predicate names no symbol and is false or undefined, or the root scope is
    /// sealed.
    void addPredicate(SymPredicate Predicate);

    /// \brief Registers \p Predicate in \p Scope. See \c addPredicate(SymPredicate).
    /// \throws std::invalid_argument if the predicate names no symbol and is false or undefined, or if \p Scope
    /// belongs to another environment, names a destroyed or unknown scope, or is the sealed root scope.
    void addPredicate(ScopeId const& Scope, SymPredicate Predicate);

    /// \brief Registers \p Predicate in the scope of \p Provenance and associates it with \p Provenance.
    ///
    /// Repeating a registration has no effect. Uses the same predicate rules as \c addPredicate(SymPredicate).
    /// \throws std::invalid_argument if the predicate names no symbol and is false or undefined, or if \p Provenance
    /// was created by another environment, or its scope has been destroyed or is the sealed root scope.
    void addPredicate(FactProvenance const& Provenance, SymPredicate Predicate);

    /// \brief Removes every fact whose last remaining source is \p Provenance.
    ///
    /// A predicate registered by several provenances, or also registered without provenance, stays
    /// until its last source is removed.
    void removeFactsOf(FactProvenance const& Provenance);

    /// \brief Builds an immutable snapshot of the facts visible from \p Scope that are transitively
    /// relevant to \p Symbols.
    ///
    /// The visible facts are those in the scope chain from \p Scope to the root. Relevance starts from
    /// \p Symbols and closes over the free symbols of every collected fact. For example, a bound
    /// `c <= End` also collects the visible facts about `End`. A predicate visible through several
    /// scopes appears once.
    QueryFacts snapshot(ScopeId const& Scope, SymbolSet const& Symbols) const;

    /// \brief Returns an immutable snapshot of all facts in \p Scope and its ancestors.
    QueryFacts snapshot(ScopeId const& Scope) const;

    /// \brief Whether a predicate visible from \p Scope names \p Symbol.
    ///
    /// The visible predicates are those in the scope chain from \p Scope to the root. The result does not say
    /// whether \p Symbol has been declared: a `SymEnv` records no declarations, so an unconstrained symbol has no
    /// facts.
    bool hasFactsAbout(ScopeId const& Scope, std::string const& Symbol) const;

    /// \brief Removes all facts and provenance registrations in every scope.
    ///
    /// Scopes stay. Only the facts are removed.
    void clearPredicates();

    /// \brief Returns all registered predicates in a stable order.
    /// \throws std::length_error if a predicate's text exceeds \c MaxTextLength bytes.
    std::string toString() const;

    /// \brief Identity of this environment, unique for the lifetime of the process.
    ///
    /// Use this ID when caching derived facts. An environment address can be reused after destruction, but each new
    /// environment gets a new ID.
    std::uint64_t id() const noexcept { return mId; }

    /// \brief Returns the version of the facts and the ancestor chain visible from \p Scope.
    ///
    /// The version stays the same when only unrelated scopes change, and on these operations, which add or erase no
    /// fact: registering a fact the scope already holds, removing one of several registrations of the same fact,
    /// creating an empty scope, and reparenting a scope to its current parent. Cached results keyed by this version
    /// remain valid across those operations. A different version means the visible state may have changed.
    std::uint64_t version(ScopeId const& Scope) const;

private:
    static constexpr std::uint64_t RootScopeValue = 0;

    using PredicatePtrSet = std::unordered_set<SymPredicate const*>;
    using PredicateIndex  = std::unordered_map<std::string, PredicatePtrSet>;

    /// \brief Free symbols and registrations for a predicate stored in this scope.
    ///
    /// A registration without provenance lasts for the lifetime of the scope.
    struct FactEntry
    {
        SymbolSet     FreeSymbols;
        bool          HasUntrackedRegistration = false;
        std::uint64_t ProvenanceCount          = 0;
    };

    /// \brief Stores one scope, indexed by the numeric value of its \c ScopeId.
    struct ScopeData
    {
        std::uint64_t Parent;
        // Track children so that destroying a scope with live children can fail without scanning every scope.
        std::unordered_set<std::uint64_t>                                                Children;
        std::unordered_map<SymPredicate, FactEntry, SymPredicateHash, SymPredicateEqual> Facts;
        PredicateIndex                                                                   PredicatesBySymbol;
        // Each provenance token belongs to one scope. Destroying the scope removes its registrations.
        std::unordered_map<FactProvenance, PredicatePtrSet> Provenances;
        // The version of the last change to what this scope adds to its own and its descendants' view: a fact
        // added or erased here, or this scope moved under another parent. Clearing every fact stamps the root.
        std::uint64_t Stamp = 0;
    };

    /// \brief Validates \p Scope and returns its data.
    ///
    /// Callers keep the reference across insertions into \c mScopes. Rehashing an \c unordered_map preserves
    /// element references but invalidates iterators.
    /// \throws std::invalid_argument for a handle of another environment or a destroyed scope.
    ScopeData&       scopeDataOf(ScopeId const& Scope);
    ScopeData const& scopeDataOf(ScopeId const& Scope) const;

    /// \brief Validates \p Provenance and returns the data for its scope.
    /// \throws std::invalid_argument for a token of another environment or of a destroyed scope.
    ScopeData& scopeDataOf(FactProvenance const& Provenance);

    /// \brief The data of the scope numbered \p Value.
    /// \throws std::invalid_argument if no such scope exists.
    ScopeData&       scopeDataAt(std::uint64_t Value);
    ScopeData const& scopeDataAt(std::uint64_t Value) const;

    void registerPredicate(ScopeData& Data, SymPredicate Predicate, FactProvenance const* Provenance);
    void erasePredicate(ScopeData& Data, SymPredicate const* Predicate);

    /// \brief Visits \p Scope and then each of its ancestors, stopping as soon as \p Visit returns
    /// false.
    ///
    /// \return true if \p Visit returned true for every scope up to and including the root. A search that stops on
    /// a match can use this result to detect a miss.
    template<typename F>
        requires std::predicate<F, std::uint64_t, ScopeData const&>
    bool forEachAncestor(std::uint64_t Scope, F&& Visit) const
    {
        for (auto Current = Scope;;)
        {
            auto const& Data = scopeDataAt(Current);
            if (!Visit(Current, Data))
                return false;
            if (Data.Parent == Current)
                return true;
            Current = Data.Parent;
        }
    }

    /// \brief Whether \p Ancestor is \p Scope or one of its ancestors.
    bool isAncestorOf(std::uint64_t Ancestor, std::uint64_t Scope) const;

    static std::uint64_t nextId() noexcept;

    std::uint64_t                                mId      = nextId();
    std::uint64_t                                mVersion = 0;
    std::unordered_map<std::uint64_t, ScopeData> mScopes;
    std::uint64_t                                mNextScopeId    = RootScopeValue + 1;
    std::uint64_t                                mNextProvenance = 0;
    bool                                         mRootSealed     = false;

    /// \brief True while a mutation is in progress. See the class threading note.
    ///
    /// Debug readers check this flag for concurrent mutations. It does not synchronize access.
    std::atomic<bool> mMutationInProgress { false };
};

/// \brief The immutable symbolic environment containing no registered predicates.
SymEnv const& emptyEnv();

/// \brief The root scope of \c emptyEnv(), naming a context that states no facts.
///
/// Returned by value, so a default argument \c ScopeId const& Scope = noScope() binds the temporary
/// for the duration of the call.
ScopeId noScope();

}    // namespace musym
