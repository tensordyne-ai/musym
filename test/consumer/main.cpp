// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <unordered_set>

// Every installed header: building this checks that the install holds everything they include.
#include <musym/Canonicalize.hpp>
#include <musym/Declarations.hpp>
#include <musym/Difference.hpp>
#include <musym/Errors.hpp>
#include <musym/Pinned.hpp>
#include <musym/Prove.hpp>
#include <musym/QueryFacts.hpp>
#include <musym/RangeAnalysis.hpp>
#include <musym/ReasoningPolicy.hpp>
#include <musym/RelationKinds.hpp>
#include <musym/SymEnv.hpp>
#include <musym/SymInt.hpp>
#include <musym/SymIntNode.hpp>
#include <musym/SymPredicate.hpp>
#include <musym/Tribool.hpp>
#include <musym/core/Errors.hpp>
#include <musym/core/Expr.hpp>
#include <musym/core/Fold.hpp>
#include <musym/core/Hashing.hpp>
#include <musym/core/Kinds.hpp>
#include <musym/core/NodeMap.hpp>
#include <musym/core/Parse.hpp>
#include <musym/core/Pinned.hpp>
#include <musym/core/Print.hpp>
#include <musym/core/Reasoner.hpp>
#include <musym/core/Relation.hpp>
#include <musym/core/Tribool.hpp>

int main()
{
    auto const N     = musym::SymInt::symbol("n");
    auto const Facts = musym::makeQueryFacts({ N >= 1 });
    // libmusym defines the std::hash operators for scopes and provenance tokens, so this links only if it exports them.
    musym::SymEnv                                   Env;
    auto const                                      Scope = Env.createScope(Env.rootScope());
    std::unordered_set<musym::ScopeId> const        Scopes { Env.rootScope(), Scope };
    std::unordered_set<musym::FactProvenance> const Provenances { Env.createProvenance(Scope) };
    bool const                                      Hashed = Scopes.contains(Scope) && Provenances.size() == 1;
    return Hashed && (roundUp(N, 4) >= N).prove(Facts).isTrue() ? 0 : 1;
}
