// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <iostream>
#include <string>

#include <catch2/catch_all.hpp>

#include "musym/ReasoningPolicy.hpp"

/// \brief Runs the suite under a startup-selected reasoning effort.
int main(int argc, char* argv[])
{
    using namespace Catch::Clara;

    std::string    Effort = "high";
    Catch::Session Session;
    auto const     Cli = Session.cli() | Opt(Effort, "effort")["--reasoning-effort"]("Reasoning effort: low, medium or high.");
    Session.cli(Cli);

    auto const ParseResult = Session.applyCommandLine(argc, argv);
    if (ParseResult != 0)
        return ParseResult;

    if (Effort == "low")
        musym::ReasoningPolicy::selectDefaultEffort(musym::Efforts::Low);
    else if (Effort == "medium")
        musym::ReasoningPolicy::selectDefaultEffort(musym::Efforts::Medium);
    else if (Effort == "high")
        musym::ReasoningPolicy::selectDefaultEffort(musym::Efforts::High);
    else
    {
        std::cerr << "Unknown reasoning effort '" << Effort << "'. Expected 'low', 'medium' or 'high'.\n";
        return 2;
    }

    return Session.run();
}
