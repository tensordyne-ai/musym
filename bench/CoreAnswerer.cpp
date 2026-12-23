// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "CoreAnswerer.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>

#include "musym/core/Parse.hpp"
#include "musym/core/Print.hpp"

namespace musym::bench
{

namespace
{

std::string toText(core::OptInt End, char const* Infinity)
{
    return End ? std::to_string(*End) : Infinity;
}

}    // namespace

CoreAnswerer::CoreAnswerer(std::vector<CorpusQuery> const& Queries, core::Efforts Effort) : mCorpus(Queries), mEffort(Effort)
{
    mQueries.reserve(Queries.size());
    mParseNanoseconds.reserve(Queries.size());
    mFactLists.reserve(Queries.size());
    std::map<std::vector<std::string>, std::size_t> FactLists;
    for (auto const& Query : Queries)
    {
        auto const Start = std::chrono::steady_clock::now();
        mQueries.push_back(parse(mContext, Query));
        mParseNanoseconds.push_back(nanosecondsSince(Start));
        mFactLists.push_back(FactLists.try_emplace(Query.Facts, FactLists.size()).first->second);
    }
    mPrepared = std::vector<Prepared>(FactLists.size());
}

std::optional<CoreAnswerer::ParsedQuery> CoreAnswerer::parse(core::Context& Ctx, CorpusQuery const& Query)
{
    ParsedQuery Parsed { Query.Kind, core::Expr {}, {} };
    for (auto const& Text : Query.Facts)
    {
        // The core's reasoner takes no symbol set.
        if (declaredSymbol(Text))
            continue;
        auto const Fact = core::parseRelation(Ctx, Text);
        if (!Fact)
            return std::nullopt;
        Parsed.Facts.push_back(*Fact);
    }
    if (Query.Kind == QueryKinds::Prove)
    {
        auto const Relation = core::parseRelation(Ctx, Query.Text);
        if (!Relation)
            return std::nullopt;
        Parsed.Question = *Relation;
    }
    else
    {
        auto const Value = core::parseExpr(Ctx, Query.Text);
        if (!Value)
            return std::nullopt;
        Parsed.Question = *Value;
    }
    return Parsed;
}

Answer CoreAnswerer::answer(std::size_t Index, bool Isolated)
{
    std::optional<std::chrono::steady_clock::time_point> Start;
    std::optional<std::int64_t>                          Nanoseconds;
    auto const                                           stop = [&]
    {
        if (Start && !Nanoseconds)
            Nanoseconds = nanosecondsSince(*Start);
    };
    if (!mQueries[Index])
        return { "!unparsed", 0 };
    if (Isolated)
    {
        core::Context Fresh;
        auto const    ParseStart       = std::chrono::steady_clock::now();
        auto const    Query            = parse(Fresh, mCorpus[Index]);
        auto const    ParseNanoseconds = nanosecondsSince(ParseStart);
        if (!Query)
            return { "!unparsed", 0 };
        Start = std::chrono::steady_clock::now();
        core::Reasoner const Reasoner(Fresh, Query->Facts);
        auto                 Text = answerText(Reasoner, *Query, stop);
        return { std::move(Text), *Nanoseconds, *Nanoseconds + ParseNanoseconds };
    }
    auto const& Query = *mQueries[Index];
    auto&       Slot  = mPrepared[mFactLists[Index]];
    Start             = std::chrono::steady_clock::now();
    std::call_once(
        Slot.Once,
        [&]
        {
            Slot.Reasoner = std::make_unique<core::Reasoner const>(mContext, Query.Facts);
            Slot.Prepare  = { SetupKinds::Prepare, Index, nanosecondsSince(*Start) };
        }
    );
    auto Text = answerText(*Slot.Reasoner, Query, stop);
    return { std::move(Text), *Nanoseconds, *Nanoseconds + mParseNanoseconds[Index], { Slot.Prepare } };
}

void CoreAnswerer::reset()
{
    mPrepared = std::vector<Prepared>(mPrepared.size());
}

std::string CoreAnswerer::answerText(core::Reasoner const& Reasoner, ParsedQuery const& Query, std::function<void()> const& stop) const
{
    if (auto const* Relation = std::get_if<core::RelationResult>(&Query.Question))
    {
        auto const Truth = Reasoner.prove(*Relation, mEffort);
        stop();
        return std::string { Truth.toString() };
    }
    auto const Value = std::get<core::Expr>(Query.Question);
    if (Query.Kind == QueryKinds::Canon)
    {
        auto const Canonical = Reasoner.canonical(Value, mEffort);
        stop();
        return core::toString(Canonical);
    }
    if (Query.Kind == QueryKinds::Sign)
    {
        auto const Sign = Reasoner.sign(Value, mEffort);
        stop();
        return signText(Sign);
    }
    auto const Range = Reasoner.range(Value, mEffort);
    stop();
    return toText(Range.Lower, "-inf") + "," + toText(Range.Upper, "inf");
}

}    // namespace musym::bench
