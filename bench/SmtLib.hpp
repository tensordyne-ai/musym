// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstddef>
#include <expected>
#include <string>
#include <string_view>

#include "musym/Declarations.hpp"
#include "musym/SymPredicate.hpp"

namespace musym::bench
{

/// \brief Translation of an SMT-LIB script in an integer logic. The Boolean bounds and assertions together preserve
/// satisfiability.
struct SmtProblem
{
    std::string      Logic;
    SymPredicateList Assertions;                      ///< top-level conjuncts in script order
    SymPredicateList BooleanBounds;                   ///< `0 <= b` and `b <= 1` for each Boolean constant `b`
    std::size_t      ComparisonAssertions = 0;        ///< conjuncts that are single comparisons
    std::size_t      EncodedAssertions    = 0;        ///< conjuncts that use min and max to encode Boolean operations
    std::size_t      SplitIteTerms        = 0;        ///< integer `ite` terms translated into cases
    std::size_t      MinMaxIteTerms       = 0;        ///< integer `ite` terms translated into min or max
    bool             HasFalseAssertion    = false;    ///< at least one assertion simplifies to false
};

/// \brief Translates the SMT-LIB script \p Text.
/// \return the translated problem or the reason translation failed.
std::expected<SmtProblem, std::string> readSmtLib(std::string_view Text);

}    // namespace musym::bench
