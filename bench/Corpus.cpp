// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "Corpus.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <iostream>
#include <string_view>
#include <utility>

namespace musym::bench
{

namespace
{

std::vector<std::string> split(std::string_view Text, char Separator)
{
    std::vector<std::string> Parts;
    std::size_t              Start = 0;
    while (true)
    {
        auto const End = Text.find(Separator, Start);
        Parts.emplace_back(Text.substr(Start, End - Start));
        if (End == std::string_view::npos)
            return Parts;
        Start = End + 1;
    }
}

std::optional<QueryKinds> parseKind(std::string_view Text)
{
    for (auto const Kind : { QueryKinds::Canon, QueryKinds::Prove, QueryKinds::Range, QueryKinds::Sign })
        if (Text == toString(Kind))
            return Kind;
    return std::nullopt;
}

/// \brief Whether \p Text is a positive integer and nothing else.
bool isCallCount(std::string_view Text)
{
    long       Calls  = 0;
    auto const Parsed = std::from_chars(Text.data(), Text.data() + Text.size(), Calls);
    return Parsed.ec == std::errc {} && Parsed.ptr == Text.data() + Text.size() && Calls > 0;
}

}    // namespace

std::optional<std::string_view> declaredSymbol(std::string_view Fact)
{
    constexpr std::string_view Prefix = "Contains(";
    constexpr std::string_view Suffix = ", Integers)";
    if (Fact.size() <= Prefix.size() + Suffix.size() || !Fact.starts_with(Prefix) || !Fact.ends_with(Suffix))
        return std::nullopt;
    return Fact.substr(Prefix.size(), Fact.size() - Prefix.size() - Suffix.size());
}

std::string_view toString(QueryKinds Kind)
{
    switch (Kind)
    {
    case QueryKinds::Canon: return "canon";
    case QueryKinds::Prove: return "prove";
    case QueryKinds::Range: return "range";
    case QueryKinds::Sign: return "sign";
    }
    std::unreachable();
}

std::string_view toString(SetupKinds Kind)
{
    switch (Kind)
    {
    case SetupKinds::Parse: return "parse";
    case SetupKinds::Encode: return "encode";
    case SetupKinds::Prepare: return "prepare";
    }
    std::unreachable();
}

bool onlyFullTimeCovers(SetupKinds Kind)
{
    return Kind != SetupKinds::Prepare;
}

std::optional<std::vector<CorpusQuery>> readCorpus(std::filesystem::path const& Path)
{
    std::ifstream In(Path);
    if (!In)
    {
        std::cerr << Path.string() << ": cannot be read\n";
        return std::nullopt;
    }
    std::vector<CorpusQuery> Queries;
    std::string              Line;
    while (std::getline(In, Line))
    {
        auto       Columns = split(Line, '\t');
        auto const Kind    = Columns.size() == 4 ? parseKind(Columns[0]) : std::nullopt;
        if (!Kind || !isCallCount(Columns[1]))
        {
            std::cerr << Path.string() << ':' << Queries.size() + 1 << ": not `kind calls text facts`\n";
            return std::nullopt;
        }
        Queries.push_back({ *Kind, std::move(Columns[2]), Columns[3].empty() ? std::vector<std::string> {} : split(Columns[3], '\x1f') });
    }
    // A directory or an unreadable file ends the loop like an empty file does.
    if (In.bad() || Queries.empty())
    {
        std::cerr << Path.string() << ": holds no query\n";
        return std::nullopt;
    }
    return Queries;
}

bool keepFastest(Answer& Best, Answer const& Current, std::size_t Index)
{
    auto const sameSetup = [](Setup const& A, Setup const& B) { return A.Kind == B.Kind && A.Payer == B.Payer; };
    if (Best.Text != Current.Text || !std::ranges::equal(Best.Setups, Current.Setups, sameSetup))
        return false;
    // Compare the query work separately from the setups included in each time.
    auto const fastest = [&](bool Full)
    {
        auto         BestQuery    = Full ? Best.FullNanoseconds : Best.Nanoseconds;
        auto         CurrentQuery = Full ? Current.FullNanoseconds : Current.Nanoseconds;
        std::int64_t Shared       = 0;
        for (std::size_t i = 0; i < Best.Setups.size(); ++i)
        {
            auto const& Setup = Best.Setups[i];
            if (Setup.Payer != Index || (!Full && onlyFullTimeCovers(Setup.Kind)))
                continue;
            BestQuery -= Setup.Nanoseconds;
            CurrentQuery -= Current.Setups[i].Nanoseconds;
            Shared += std::min(Setup.Nanoseconds, Current.Setups[i].Nanoseconds);
        }
        return std::min(BestQuery, CurrentQuery) + Shared;
    };
    Best.Nanoseconds     = fastest(false);
    Best.FullNanoseconds = fastest(true);
    for (std::size_t i = 0; i < Best.Setups.size(); ++i)
        Best.Setups[i].Nanoseconds = std::min(Best.Setups[i].Nanoseconds, Current.Setups[i].Nanoseconds);
    return true;
}

bool writeAnswers(
    std::filesystem::path const&    Path,
    std::string const&              Header,
    std::vector<CorpusQuery> const& Queries,
    std::vector<Answer> const&      Answers,
    bool                            Full
)
{
    std::ofstream Out(Path);
    Out << "# " << Header << '\n';
    for (std::size_t i = 0; i < Queries.size(); ++i)
    {
        auto const Nanoseconds = Full ? Answers[i].FullNanoseconds : Answers[i].Nanoseconds;
        Out << i + 1 << '\t' << toString(Queries[i].Kind) << '\t' << Nanoseconds << '\t' << Answers[i].Text;
        char Separator = '\t';
        for (auto const& Setup : Answers[i].Setups)
        {
            if (!Full && onlyFullTimeCovers(Setup.Kind))
                continue;
            Out << Separator << toString(Setup.Kind) << '@' << Setup.Payer + 1 << ':' << Setup.Nanoseconds;
            Separator = ',';
        }
        Out << '\n';
    }
    return static_cast<bool>(Out.flush());
}

}    // namespace musym::bench
