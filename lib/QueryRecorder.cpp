// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "QueryRecorder.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include <pthread.h>
#include <unistd.h>

#include "CoreAccess.hpp"
#include "Print.hpp"

namespace musym::detail
{
namespace
{

thread_local int QueryDepth = 0;

/// \brief The files of one recording process.
///
/// The recorder is never destroyed: another thread may ask a query while the process exits.
class Recorder final
{
public:
    /// \brief The recorder, or null when \c MUSYM_RECORD is not set or its file cannot be written.
    static Recorder* instance()
    {
        static Recorder* const Instance = create();
        return Instance;
    }

    Recorder(Recorder const&)            = delete;
    Recorder& operator=(Recorder const&) = delete;

    /// \brief Writes \p Query when it is new, and counts it.
    void record(std::string const& Query)
    {
        std::scoped_lock const Lock { mMutex };
        if (mIsForked)
            open();
        if (mQueries == nullptr)
            return;
        auto const [It, Inserted] = mLines.try_emplace(Query, mCalls.size());
        if (!Inserted)
        {
            ++mCalls[It->second];
            return;
        }
        if (std::fputs(Query.c_str(), mQueries) == EOF || std::fputc('\n', mQueries) == EOF || std::fflush(mQueries) != 0)
        {
            // Stop here because the line may be incomplete; exclude it from the counts.
            std::fprintf(stderr, "musym: MUSYM_RECORD: %s.tsv cannot be written; recording stops\n", mPath.c_str());
            mLines.erase(It);
            std::fclose(mQueries);
            mQueries = nullptr;
            return;
        }
        mCalls.push_back(1);
    }

private:
    explicit Recorder(std::string Prefix) : mPrefix(std::move(Prefix)) { open(); }

    static Recorder* create()
    {
        char const* const Prefix = std::getenv("MUSYM_RECORD");
        if (Prefix == nullptr || *Prefix == '\0')
            return nullptr;
        // The counts are written at exit, when the working directory may be another one.
        std::error_code           Ignored;
        auto const                Absolute = std::filesystem::absolute(Prefix, Ignored);
        std::unique_ptr<Recorder> Instance { new Recorder(Absolute.empty() ? Prefix : Absolute.string()) };
        if (Instance->mQueries == nullptr)
            return nullptr;
        std::atexit([] { instance()->writeCalls(); });
        // A fork while another thread records would leave the child's mutex locked forever.
        ::pthread_atfork([] { instance()->mMutex.lock(); }, [] { instance()->mMutex.unlock(); }, [] { instance()->forked(); });
        return Instance.release();
    }

    /// \brief Starts the files of this process, without the queries and counts of a parent process.
    void open()
    {
        // Every line of the parent's file is flushed, so closing the child's copy writes nothing.
        if (mQueries != nullptr)
            std::fclose(mQueries);
        mIsForked = false;
        mLines.clear();
        mCalls.clear();
        mPath = mPrefix + "." + std::to_string(::getpid());
        // An earlier process with this id may have left counts of other queries.
        std::remove((mPath + ".calls").c_str());
        mQueries = std::fopen((mPath + ".tsv").c_str(), "w");
        if (mQueries == nullptr)
        {
            std::fprintf(stderr, "musym: MUSYM_RECORD: %s.tsv cannot be written; nothing is recorded\n", mPath.c_str());
            mPath.clear();
        }
    }

    /// \brief Marks the child for new files on its next query and releases the mutex held across the fork.
    void forked()
    {
        mIsForked = true;
        mMutex.unlock();
    }

    /// \brief Writes how often each query was asked, and stops recording.
    ///
    /// Rename the file to `.calls` only after a successful write and close so readers never see partial counts.
    void writeCalls()
    {
        std::scoped_lock const Lock { mMutex };
        if (mIsForked || mPath.empty())
            return;
        if (mQueries != nullptr)
            std::fclose(mQueries);
        mQueries = nullptr;

        auto const       Partial = mPath + ".calls.partial";
        std::FILE* const Calls   = std::fopen(Partial.c_str(), "w");
        bool             Written = Calls != nullptr;
        for (std::size_t i = 0; Written && i < mCalls.size(); ++i)
            Written = std::fprintf(Calls, "%zu\t%zu\n", i + 1, mCalls[i]) > 0;
        if (Calls != nullptr)
            Written = std::fclose(Calls) == 0 && Written;
        if (Written && std::rename(Partial.c_str(), (mPath + ".calls").c_str()) == 0)
            return;
        std::remove(Partial.c_str());
        std::fprintf(stderr, "musym: MUSYM_RECORD: %s.calls cannot be written; the call counts are lost\n", mPath.c_str());
    }

    std::string                                  mPrefix;
    std::string                                  mPath;    ///< the prefix and the process id
    std::FILE*                                   mQueries  = nullptr;
    bool                                         mIsForked = false;    ///< whether the files are a parent process's
    std::mutex                                   mMutex;
    std::unordered_map<std::string, std::size_t> mLines;    ///< query to its index in mCalls
    std::vector<std::size_t>                     mCalls;
};

/// \brief Formats a tab-separated line with the query kind, a count of 1, the query text and the predicates.
///        `\x1f` separates predicates. The `.calls` file holds the total count for each line.
/// \return \c nullopt if the printed query or any individual predicate exceeds \c MaxTextLength bytes.
template<typename Print>
std::optional<std::string> recordLine(char const* Kind, Print const& print, QueryFacts const& Facts)
{
    try
    {
        std::string Line  = std::string(Kind) + "\t1\t" + print() + "\t";
        bool        First = true;
        for (auto const& Predicate : Facts.predicates())
        {
            Line += First ? "" : "\x1f";
            Line += Predicate.toString();
            First = false;
        }
        return Line;
    }
    catch (std::length_error const&)
    {
        return std::nullopt;
    }
}

/// \brief Records a query when recording is enabled and this thread is not answering another query.
/// \param print prints the query's value; called only when the query is recorded.
/// \return whether the guard of the query counts toward the thread's query depth.
template<typename Print>
bool recordOutermost(char const* Kind, Print const& print, QueryFacts const& Facts)
{
    auto* const Instance = Recorder::instance();
    if (Instance == nullptr)
        return false;
    if (QueryDepth == 0)
        if (std::optional<std::string> const Line = recordLine(Kind, print, Facts))
            Instance->record(*Line);
    // Increment after recording so that an exception leaves the depth unchanged.
    ++QueryDepth;
    return true;
}

}    // namespace

RecordedQuery::RecordedQuery(char const* Kind, core::Expr const Value, QueryFacts const& Facts) :
    mCountsDepth(recordOutermost(Kind, [&] { return print(Value); }, Facts))
{
}

RecordedQuery::RecordedQuery(core::Relation const& Question, QueryFacts const& Facts) :
    mCountsDepth(recordOutermost("prove", [&] { return Access::predicate(Question).toString(); }, Facts))
{
}

RecordedQuery::~RecordedQuery()
{
    if (mCountsDepth)
        --QueryDepth;
}

}    // namespace musym::detail
