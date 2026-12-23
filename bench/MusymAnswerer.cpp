// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "MusymAnswerer.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "musym/Canonicalize.hpp"
#include "musym/Prove.hpp"
#include "musym/RangeAnalysis.hpp"

namespace musym::bench
{

namespace
{

/// \brief Parses predicates in \p Texts, skipping integer symbol declarations. Returns \c std::nullopt if a
///        predicate fails to parse.
std::optional<SymPredicateList> parseFacts(std::vector<std::string> const& Texts)
{
    SymPredicateList Facts;
    for (auto const& Text : Texts)
    {
        if (declaredSymbol(Text))
            continue;
        auto Fact = SymPredicate::parse(Text);
        if (!Fact)
            return std::nullopt;
        Facts.push_back(std::move(*Fact));
    }
    return Facts;
}

/// \brief Formats a range end as an integer, or infinity when a finite bound cannot be proved.
std::string toText(std::optional<std::int64_t> const End, char const* Infinity)
{
    return End ? std::to_string(*End) : Infinity;
}

}    // namespace

MusymAnswerer::MusymAnswerer(std::vector<CorpusQuery> const& Queries)
{
    mQueries.reserve(Queries.size());
    mParseNanoseconds.reserve(Queries.size());
    // Reuse parsed facts across queries; nullopt marks a fact list that failed to parse.
    std::map<std::vector<std::string>, std::optional<std::size_t>> FactLists;
    for (auto const& Query : Queries)
    {
        // The first query with this fact list includes its parse time even if the query itself fails to parse.
        auto const Start      = std::chrono::steady_clock::now();
        auto [Entry, Created] = FactLists.try_emplace(Query.Facts);
        if (Created)
            if (auto Facts = parseFacts(Query.Facts))
            {
                Entry->second = mFactLists.size();
                mFactLists.push_back({ std::move(*Facts), { SetupKinds::Parse, mQueries.size(), nanosecondsSince(Start) } });
            }
        mQueries.push_back(Entry->second ? parse(Query, *Entry->second) : std::nullopt);
        mParseNanoseconds.push_back(nanosecondsSince(Start));
    }
    reset();
}

std::optional<MusymAnswerer::ParsedQuery> MusymAnswerer::parse(CorpusQuery const& Query, std::size_t FactList)
{
    if (Query.Kind == QueryKinds::Prove)
    {
        auto Predicate = SymPredicate::parse(Query.Text);
        if (!Predicate)
            return std::nullopt;
        return ParsedQuery { Query.Kind, std::move(*Predicate), FactList };
    }
    auto Value = SymInt::parse(Query.Text);
    if (!Value)
        return std::nullopt;
    return ParsedQuery { Query.Kind, std::move(*Value), FactList };
}

Answer MusymAnswerer::answer(std::size_t Index, bool Isolated)
{
    // Full time includes the failed parse attempt and any time spent parsing the facts.
    if (!mQueries[Index])
        return { "!unparsed", 0, mParseNanoseconds[Index] };
    auto const&        Query = *mQueries[Index];
    std::vector<Setup> Setups { mFactLists[Query.FactList].Parse };
    if (Isolated)
        clearReasoningCaches();
    auto const                  Start = std::chrono::steady_clock::now();
    std::optional<std::int64_t> Nanoseconds;
    auto const                  stop = [&]
    {
        if (!Nanoseconds)
            Nanoseconds = nanosecondsSince(Start);
    };
    std::string Text;
    try
    {
        if (Isolated)
            Text = answerText(Query, makeQueryFacts(mFactLists[Query.FactList].Facts), stop);
        else
        {
            auto& Slot = mPrepared[Query.FactList];
            std::call_once(
                Slot.Once,
                [&]
                {
                    Slot.Facts   = makeQueryFacts(mFactLists[Query.FactList].Facts);
                    Slot.Prepare = { SetupKinds::Prepare, Index, nanosecondsSince(Start) };
                }
            );
            Text = answerText(Query, *Slot.Facts, stop);
            Setups.push_back(Slot.Prepare);
        }
    }
    catch (std::exception const&)
    {
        Text = "!error";
    }
    stop();
    return { std::move(Text), *Nanoseconds, *Nanoseconds + mParseNanoseconds[Index], std::move(Setups) };
}

void MusymAnswerer::reset()
{
    clearReasoningCaches();
    mPrepared = std::vector<Prepared>(mFactLists.size());
}

std::string MusymAnswerer::answerText(ParsedQuery const& Query, QueryFacts const& Facts, std::function<void()> const& stop)
{
    ReasoningPolicy const Policy {};
    if (auto const* Predicate = std::get_if<SymPredicate>(&Query.Question))
    {
        auto const Truth = prove(*Predicate, Facts, Policy);
        stop();
        return std::string(Truth.toString());
    }
    auto const& Value = std::get<SymInt>(Query.Question);
    if (Query.Kind == QueryKinds::Canon)
    {
        auto const Canonical = canonicalize(Value, Facts, Policy);
        stop();
        return Canonical.toString();
    }
    if (Query.Kind == QueryKinds::Sign)
    {
        auto const Sign = signOf(Value, Facts, Policy);
        stop();
        return signText(Sign);
    }
    auto const Range = rangeOf(Value, Facts, Policy);
    stop();
    return toText(Range.Lower, "-inf") + "," + toText(Range.Upper, "inf");
}

}    // namespace musym::bench
