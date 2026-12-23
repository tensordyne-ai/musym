// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

// Unit tests of the SMT-LIB translation on scripts too large to keep in the repository.

#include "SmtLib.hpp"

#include <algorithm>
#include <cstddef>
#include <expected>
#include <format>
#include <string>
#include <string_view>

#include <catch2/catch_test_macros.hpp>
#include <sys/resource.h>

namespace
{

/// \brief Translates \p Text with the stack's soft limit at most 8 MiB, so that the translation's depth limit does not
/// depend on the test runner: ctest raises the soft limit to the hard limit on macOS. Lowering the soft limit is safe,
/// since the stack is at least that large.
std::expected<musym::bench::SmtProblem, std::string> readSmtLib(std::string_view Text)
{
    rlimit Saved {};
    REQUIRE(getrlimit(RLIMIT_STACK, &Saved) == 0);
    rlimit           Capped   = Saved;
    constexpr rlim_t EightMiB = rlim_t { 8 } << 20U;
    Capped.rlim_cur           = Saved.rlim_cur == RLIM_INFINITY ? EightMiB : std::min(EightMiB, Saved.rlim_cur);
    REQUIRE(setrlimit(RLIMIT_STACK, &Capped) == 0);
    auto Problem = musym::bench::readSmtLib(Text);
    REQUIRE(setrlimit(RLIMIT_STACK, &Saved) == 0);
    return Problem;
}

std::string repeated(std::string_view Piece, std::size_t Count)
{
    std::string Result;
    Result.reserve(Piece.size() * Count);
    for (std::size_t i = 0; i < Count; ++i)
        Result += Piece;
    return Result;
}

/// \brief Why readSmtLib rejects \p Text, or "accepted".
std::string rejection(std::string const& Text)
{
    auto const Problem = readSmtLib(Text);
    return Problem ? "accepted" : Problem.error();
}

TEST_CASE("readSmtLib rejects lists nested deeper than freeing them can recurse")
{
    // Freeing a parsed list recurses once per nesting level, so a million levels once overflowed the stack.
    auto const Text =
        "(declare-fun x () Int)\n(assert (= x " + repeated("(- ", 1'000'000) + "x" + repeated(")", 1'000'000) + "))\n(check-sat)\n";
    CHECK(rejection(Text).starts_with("lists nested deeper than "));
}

TEST_CASE("readSmtLib translates a long xor quickly")
{
    // A chained xor of 8001 arguments once took minutes to translate.
    auto const Problem = readSmtLib("(declare-fun b () Bool)\n(assert (not b))\n(assert (xor" + repeated(" b", 8001) + "))\n(check-sat)\n");
    REQUIRE(Problem);
    CHECK(Problem->Assertions.size() == 2);
}

TEST_CASE("readSmtLib counts a cached definition's depth at each use")
{
    // The `or` evaluates each definition before the next one uses it. Without counting the depth of cached values,
    // the formula of d3000 grew deeper than the depth limit allows.
    std::string Text = "(declare-fun a () Bool)\n(declare-fun b () Bool)\n(define-fun d0 () Bool a)\n";
    std::string Uses;
    for (int i = 1; i <= 3000; ++i)
    {
        Text += std::format("(define-fun d{} () Bool (and a (or b d{})))\n", i, i - 1);
        Uses += std::format(" d{}", i);
    }
    Text += "(assert (or true" + Uses + "))\n(assert (not d3000))\n(check-sat)\n";
    CHECK(rejection(Text).starts_with("terms nested deeper than "));
}

}    // namespace
