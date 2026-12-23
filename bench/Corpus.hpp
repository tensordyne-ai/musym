// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace musym::bench
{

/// \brief Kinds of reasoning queries in a corpus.
enum class QueryKinds
{
    Canon,
    Prove,
    Range,
    Sign,
};

/// \brief The corpus spelling of \p Kind: `canon`, `prove`, `range` or `sign`.
std::string_view toString(QueryKinds Kind);

/// \brief One line of a query corpus: `kind \t calls \t text \t facts`, with the facts joined by `\x1f`. The calls
/// column is checked but not kept.
struct CorpusQuery
{
    QueryKinds               Kind = QueryKinds::Canon;
    std::string              Text;     ///< an expression, or a relation for `prove`
    std::vector<std::string> Facts;    ///< relations and symbol declarations
};

/// \brief The symbol that \p Fact declares, or \c nullopt when \p Fact is not of the form `Contains(x, Integers)`.
/// \details A corpus lists the symbols of a recorded fact set in this form. A declaration is not a relation.
std::optional<std::string_view> declaredSymbol(std::string_view Fact);

/// \brief Kinds of setup that queries with one fact list share.
enum class SetupKinds
{
    Parse,      ///< parsing the facts; only the full time covers it
    Encode,     ///< encoding the facts for another library; only the full time covers it
    Prepare,    ///< preparing the parsed facts for reasoning
};

/// \brief The answer file's spelling of \p Kind: `parse`, `encode` or `prepare`.
std::string_view toString(SetupKinds Kind);

/// \brief Whether only the full time covers setup of \p Kind, so that call times and their files leave it out.
bool onlyFullTimeCovers(SetupKinds Kind);

/// \brief Setup shared by queries with the same fact list.
struct Setup
{
    SetupKinds   Kind        = SetupKinds::Prepare;
    std::size_t  Payer       = 0;    ///< index of the query whose time includes this setup
    std::int64_t Nanoseconds = 0;
};

/// \brief An answer to one query, in the answer file's encoding (TOOLS.md, Answers), with its two times.
///
/// For musym and its core, the full time adds parsing to \c Nanoseconds, which already covers preparing the facts.
/// Halide measures its full time separately, over every call and encoding the facts for the first query that uses them.
struct Answer
{
    std::string        Text;
    std::int64_t       Nanoseconds     = 0;     ///< the time `--timing call` records
    std::int64_t       FullNanoseconds = 0;     ///< the time `--timing full` records
    std::vector<Setup> Setups          = {};    ///< all shared setup used by this query
};

/// \brief Keep the fastest query and shared setup times independently for both timing modes.
/// \return false if the answer or its shared setups changed between passes.
bool keepFastest(Answer& Best, Answer const& Current, std::size_t Index);

/// \brief Reads a nonempty corpus. Returns \c nullopt on failure and reports the error to stderr.
std::optional<std::vector<CorpusQuery>> readCorpus(std::filesystem::path const& Path);

/// \brief Writes `# Header`, then `line \t kind \t ns \t answer` per query, with 1-based corpus line numbers. An answer
/// with shared setup gets a fifth column that lists it as `kind@line:ns`, where `line` identifies the query
/// whose time includes the setup. Only the full file includes parsing times and shared parse and encode entries.
/// \return false when the file cannot be written.
bool writeAnswers(
    std::filesystem::path const&    Path,
    std::string const&              Header,
    std::vector<CorpusQuery> const& Queries,
    std::vector<Answer> const&      Answers,
    bool                            Full
);

}    // namespace musym::bench
