// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/SymEnv.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "CoreAccess.hpp"
#include "Hashing.hpp"
#include "QueryFactsInternal.hpp"

std::size_t std::hash<musym::FactProvenance>::operator()(musym::FactProvenance const& Provenance) const noexcept
{
    // Owner and value alone, matching what `operator==` compares; the value is already unique per
    // environment.
    auto const OwnerHash = std::hash<musym::SymEnv const*> {}(&Provenance.mOwner);
    auto const ValueHash = std::hash<std::uint64_t> {}(Provenance.mValue);
    return musym::detail::hashCombine(OwnerHash, ValueHash);
}

std::size_t std::hash<musym::ScopeId>::operator()(musym::ScopeId const& Scope) const noexcept
{
    return musym::detail::hashCombine(std::hash<musym::SymEnv const*> {}(Scope.mOwner), std::hash<std::uint64_t> {}(Scope.mValue));
}

namespace musym
{

std::uint64_t SymEnv::nextId() noexcept
{
    static std::atomic<std::uint64_t> Next { 1 };
    return Next.fetch_add(1, std::memory_order_relaxed);
}

namespace
{

/// \brief Whether \p Predicate states a fact an environment can hold: it names a symbol.
/// \return false for the constant true, which states nothing.
/// \throws std::invalid_argument for the constant false, or a predicate that names no symbol and is undefined.
bool isRegistrable(SymPredicate const& Predicate)
{
    if (!Predicate.isStatic())
        return true;
    if (structurallyEqual(Predicate, SymPredicate::alwaysTrue()))
        return false;
    throw std::invalid_argument { "SymEnv predicates must contain a free symbol, and this one is false or undefined everywhere" };
}

/// \brief Marks a mutation so concurrent reads can detect it in debug builds.
class MutationScope final
{
public:
    /// \brief The caller bumps the version itself, and only if what a query can see changes.
    explicit MutationScope(std::atomic<bool>& MutationInProgress) : mMutationInProgress(MutationInProgress)
    {
        assert(!mMutationInProgress.load(std::memory_order_relaxed) && "concurrent SymEnv mutations");
        mMutationInProgress.store(true, std::memory_order_relaxed);
    }

    ~MutationScope() { mMutationInProgress.store(false, std::memory_order_relaxed); }

    MutationScope(MutationScope const&)            = delete;
    MutationScope& operator=(MutationScope const&) = delete;

private:
    std::atomic<bool>& mMutationInProgress;
};

}    // namespace

SymEnv const& emptyEnv()
{
    static SymEnv const Empty;
    return Empty;
}

ScopeId noScope()
{
    return emptyEnv().rootScope();
}

ScopeId::ScopeId(SymEnv const& Env) : ScopeId(Env.rootScope())
{
}

SymEnv::SymEnv()
{
    mScopes[RootScopeValue].Parent = RootScopeValue;
}

SymEnv::ScopeData& SymEnv::scopeDataAt(std::uint64_t const Value)
{
    auto const It = mScopes.find(Value);
    if (It == mScopes.end())
        throw std::invalid_argument { "ScopeId names a destroyed or unknown scope" };
    return It->second;
}

SymEnv::ScopeData const& SymEnv::scopeDataAt(std::uint64_t const Value) const
{
    auto const It = mScopes.find(Value);
    if (It == mScopes.end())
        throw std::invalid_argument { "ScopeId names a destroyed or unknown scope" };
    return It->second;
}

SymEnv::ScopeData& SymEnv::scopeDataOf(ScopeId const& Scope)
{
    if (Scope.mOwner != this)
        throw std::invalid_argument { "ScopeId belongs to a different SymEnv" };
    return scopeDataAt(Scope.mValue);
}

SymEnv::ScopeData const& SymEnv::scopeDataOf(ScopeId const& Scope) const
{
    if (Scope.mOwner != this)
        throw std::invalid_argument { "ScopeId belongs to a different SymEnv" };
    return scopeDataAt(Scope.mValue);
}

SymEnv::ScopeData& SymEnv::scopeDataOf(FactProvenance const& Provenance)
{
    if (&Provenance.mOwner != this)
        throw std::invalid_argument { "FactProvenance belongs to a different SymEnv" };
    return scopeDataAt(Provenance.mScope);
}

ScopeId SymEnv::createScope(ScopeId const& Parent)
{
    auto& ParentData = scopeDataOf(Parent);

    // A new scope is empty and has no children, so no existing scope sees anything new; ids are never reused.
    MutationScope const Mutation { mMutationInProgress };
    auto const          Value = mNextScopeId++;
    // The insert can rehash `mScopes`, which leaves `ParentData` valid.
    mScopes[Value].Parent = Parent.mValue;
    ParentData.Children.insert(Value);
    return ScopeId { this, Value };
}

void SymEnv::destroyScope(ScopeId const& Scope)
{
    auto const& Data = scopeDataOf(Scope);
    if (Scope.mValue == RootScopeValue)
        throw std::invalid_argument { "the root scope cannot be destroyed" };
    if (!Data.Children.empty())
        throw std::invalid_argument { "cannot destroy a scope that still has children" };

    // Destroying a scope without children cannot change facts visible to any remaining scope.
    MutationScope const Mutation { mMutationInProgress };
    scopeDataAt(Data.Parent).Children.erase(Scope.mValue);
    mScopes.erase(Scope.mValue);
}

bool SymEnv::isAncestorOf(std::uint64_t const Ancestor, std::uint64_t const Scope) const
{
    // A walk that reached the root without stopping never saw the ancestor.
    return !forEachAncestor(Scope, [&](std::uint64_t const Current, ScopeData const&) { return Current != Ancestor; });
}

void SymEnv::reparentScope(ScopeId const& Scope, ScopeId const& NewParent)
{
    auto& Data          = scopeDataOf(Scope);
    auto& NewParentData = scopeDataOf(NewParent);
    if (Scope.mValue == RootScopeValue)
        throw std::invalid_argument { "the root scope cannot be reparented" };
    // Keeping the parent changes nothing, so it must not invalidate what was derived from the current state.
    if (Data.Parent == NewParent.mValue)
        return;
    if (isAncestorOf(Scope.mValue, NewParent.mValue))
        throw std::invalid_argument { "reparenting a scope under its own descendant would create a cycle" };

    MutationScope const Mutation { mMutationInProgress };
    scopeDataAt(Data.Parent).Children.erase(Scope.mValue);
    Data.Parent = NewParent.mValue;
    NewParentData.Children.insert(Scope.mValue);
    // Every scope whose chain changed has this one on its new chain.
    Data.Stamp = ++mVersion;
}

FactProvenance SymEnv::createProvenance(ScopeId const& Scope)
{
    scopeDataOf(Scope);    // rejects a handle this environment cannot register facts in
    if (mRootSealed && Scope.mValue == RootScopeValue)
        throw std::invalid_argument { "The root scope of this SymEnv is sealed" };
    return FactProvenance { *this, Scope.mValue, mNextProvenance++ };
}

void SymEnv::addPredicate(SymPredicate Predicate)
{
    addPredicate(rootScope(), std::move(Predicate));
}

void SymEnv::addPredicate(ScopeId const& Scope, SymPredicate Predicate)
{
    auto& Data = scopeDataOf(Scope);
    if (mRootSealed && Scope.mValue == RootScopeValue)
        throw std::invalid_argument { "The root scope of this SymEnv is sealed" };
    registerPredicate(Data, std::move(Predicate), nullptr);
}

void SymEnv::addPredicate(FactProvenance const& Provenance, SymPredicate Predicate)
{
    auto& Data = scopeDataOf(Provenance);
    if (mRootSealed && Provenance.mScope == RootScopeValue)
        throw std::invalid_argument { "The root scope of this SymEnv is sealed" };
    registerPredicate(Data, std::move(Predicate), &Provenance);
}

void SymEnv::removeFactsOf(FactProvenance const& Provenance)
{
    if (&Provenance.mOwner != this)
        throw std::invalid_argument { "FactProvenance belongs to a different SymEnv" };

    // A destroyed scope took the token's facts with it, so there is nothing left to remove.
    auto const ScopeIt = mScopes.find(Provenance.mScope);
    if (ScopeIt == mScopes.end())
        return;
    auto&      Data     = ScopeIt->second;
    auto const BucketIt = Data.Provenances.find(Provenance);
    if (BucketIt == Data.Provenances.end())
        return;

    // Only erasing a fact bumps the version: a fact another registration still holds stays visible.
    MutationScope const Mutation { mMutationInProgress };

    for (auto const* Predicate : BucketIt->second)
    {
        auto& Entry = Data.Facts.at(*Predicate);
        assert(Entry.ProvenanceCount > 0);
        --Entry.ProvenanceCount;
        if (Entry.ProvenanceCount == 0 && !Entry.HasUntrackedRegistration)
        {
            erasePredicate(Data, Predicate);
            Data.Stamp = ++mVersion;
        }
    }
    Data.Provenances.erase(BucketIt);
}

void SymEnv::erasePredicate(ScopeData& Data, SymPredicate const* Predicate)
{
    auto const It = Data.Facts.find(*Predicate);
    assert(It != Data.Facts.end() && &It->first == Predicate);

    for (auto const& Symbol : It->second.FreeSymbols)
    {
        auto const IndexIt = Data.PredicatesBySymbol.find(Symbol);
        IndexIt->second.erase(Predicate);
        if (IndexIt->second.empty())
            Data.PredicatesBySymbol.erase(IndexIt);
    }
    Data.Facts.erase(It);
}

QueryFacts SymEnv::snapshot(ScopeId const& Scope) const
{
    assert(!mMutationInProgress.load(std::memory_order_relaxed) && "SymEnv read during a concurrent mutation");
    scopeDataOf(Scope);    // Validate the scope before reading its ancestors.
    SymbolSet Symbols;
    forEachAncestor(
        Scope.mValue,
        [&](std::uint64_t, ScopeData const& Data)
        {
            for (auto const& [Symbol, Predicates] : Data.PredicatesBySymbol)
                if (!Predicates.empty())
                    Symbols.insert(Symbol);
            return true;
        }
    );
    return snapshot(Scope, Symbols);
}

QueryFacts SymEnv::snapshot(ScopeId const& Scope, SymbolSet const& Symbols) const
{
    assert(!mMutationInProgress.load(std::memory_order_relaxed) && "SymEnv read during a concurrent mutation");

    scopeDataOf(Scope);    // rejects a foreign or destroyed handle before the walk
    std::vector<ScopeData const*> Chain;
    forEachAncestor(
        Scope.mValue,
        [&](std::uint64_t, ScopeData const& Data)
        {
            Chain.push_back(&Data);
            return true;
        }
    );

    // Close over the free symbols of every collected fact, so a bound that references an outer
    // symbol also collects the visible facts about that symbol. The worklist points into `Seen`,
    // whose elements a node-based set keeps at a fixed address across later inserts.
    SymPredicateList                Predicates;
    PredicatePtrSet                 Collected;
    SymbolSet                       Seen = Symbols;
    std::vector<std::string const*> Worklist;
    Worklist.reserve(Seen.size());
    for (auto const& Symbol : Seen)
        Worklist.push_back(&Symbol);

    while (!Worklist.empty())
    {
        auto const& Symbol = *Worklist.back();
        Worklist.pop_back();

        for (auto const* Data : Chain)
        {
            auto const It = Data->PredicatesBySymbol.find(Symbol);
            if (It == Data->PredicatesBySymbol.end())
                continue;

            for (auto const* Predicate : It->second)
            {
                if (!Collected.insert(Predicate).second)
                    continue;

                // Copy the expression so the snapshot stays valid after the environment changes.
                Predicates.push_back(*Predicate);
                for (auto const& FreeSymbol : Data->Facts.at(*Predicate).FreeSymbols)
                {
                    auto const [SeenIt, Inserted] = Seen.insert(FreeSymbol);
                    if (Inserted)
                        Worklist.push_back(&*SeenIt);
                }
            }
        }
    }

    // Canonicalization removes duplicates of a predicate visible through several scopes.
    return makeQueryFacts(std::move(Predicates));
}

std::uint64_t SymEnv::version(ScopeId const& Scope) const
{
    assert(!mMutationInProgress.load(std::memory_order_relaxed) && "SymEnv read during a concurrent mutation");

    // The ancestor traversal rejects a destroyed scope. Check ownership before looking up its ID.
    if (Scope.mOwner != this)
        throw std::invalid_argument { "ScopeId belongs to a different SymEnv" };
    std::uint64_t Visible = 0;
    forEachAncestor(
        Scope.mValue,
        [&](std::uint64_t, ScopeData const& Data)
        {
            Visible = std::max(Visible, Data.Stamp);
            return true;
        }
    );
    return Visible;
}

bool SymEnv::hasFactsAbout(ScopeId const& Scope, std::string const& Symbol) const
{
    assert(!mMutationInProgress.load(std::memory_order_relaxed) && "SymEnv read during a concurrent mutation");

    scopeDataOf(Scope);
    auto Named = false;
    forEachAncestor(
        Scope.mValue,
        [&](std::uint64_t, ScopeData const& Data)
        {
            Named = Data.PredicatesBySymbol.contains(Symbol);
            return !Named;
        }
    );
    return Named;
}

void SymEnv::clearPredicates()
{
    MutationScope const Mutation { mMutationInProgress };
    // The root is on every scope's chain.
    scopeDataAt(RootScopeValue).Stamp = ++mVersion;
    for (auto& [Value, Data] : mScopes)
    {
        Data.Facts.clear();
        Data.PredicatesBySymbol.clear();
        Data.Provenances.clear();
    }
}

std::string SymEnv::toString() const
{
    assert(!mMutationInProgress.load(std::memory_order_relaxed) && "SymEnv read during a concurrent mutation");

    std::vector<std::string> Predicates;
    for (auto const& Scope : mScopes)
        for (auto const& Entry : Scope.second.Facts)
            Predicates.push_back(Entry.first.toString());
    std::ranges::sort(Predicates);
    return fmt::format("{{ {} }}", fmt::join(Predicates, ", "));
}

void SymEnv::registerPredicate(ScopeData& Data, SymPredicate Predicate, FactProvenance const* Provenance)
{
    // Registering a fact the scope already holds changes no query's answer, so only a new fact bumps the version.
    MutationScope const Mutation { mMutationInProgress };
    if (!isRegistrable(Predicate))
        return;

    auto const [It, Inserted] = Data.Facts.try_emplace(std::move(Predicate));
    auto& Entry               = It->second;
    if (Inserted)
    {
        Data.Stamp        = ++mVersion;
        Entry.FreeSymbols = It->first.freeSymbols();
        for (auto const& Symbol : Entry.FreeSymbols)
            Data.PredicatesBySymbol[Symbol].insert(&It->first);
    }

    if (Provenance)
    {
        // Count each provenance once even when it re-registers the same fact.
        if (Data.Provenances[*Provenance].insert(&It->first).second)
            ++Entry.ProvenanceCount;
    }
    else
        Entry.HasUntrackedRegistration = true;
}

}    // namespace musym
