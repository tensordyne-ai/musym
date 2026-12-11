// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

// Test inputs: expressions and predicates parsed from text, and fact sets that bound one symbol.

#include <cstdint>
#include <string>

#include <catch2/catch_all.hpp>

#include "musym/QueryFacts.hpp"
#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"

namespace musym::test
{

/// \brief Parses \p Text as an integer expression. Fails the test on a parse error.
inline SymInt integer(std::string const& Text)
{
    auto const Value = SymInt::parse(Text);
    REQUIRE(Value.has_value());
    return *Value;
}

/// \brief Parses \p Text as a predicate. Fails the test on a parse error.
inline SymPredicate predicate(std::string const& Text)
{
    auto const Value = SymPredicate::parse(Text);
    REQUIRE(Value.has_value());
    return *Value;
}

/// \brief The facts `Lower <= Symbol` and `Symbol <= Upper`.
inline QueryFacts bounded(std::string const& Symbol, std::int64_t const Lower, std::int64_t const Upper)
{
    auto const Value = SymInt::symbol(Symbol);
    return makeQueryFacts({ Value >= SymInt { Lower }, Value <= SymInt { Upper } });
}

}    // namespace musym::test
