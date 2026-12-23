// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

// musym-bench checks answer determinism and expected answers for musym, its core and Halide (TOOLS.md).

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "musym/Prove.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/ReasoningPolicy.hpp"
#include "musym/core/Parse.hpp"
#include "musym/core/Print.hpp"

#include "CoreAnswerer.hpp"
#include "Corpus.hpp"
#include "HalideAnswerer.hpp"
#include "Json.hpp"
#include "MusymAnswerer.hpp"
#include "SmtLib.hpp"

namespace
{

using Clock = std::chrono::steady_clock;

constexpr char const* Usage = "usage: musym-bench answer ANSWERER CORPUS ANSWERS [--isolated] [--repeat N] [--compiles FILE]\n"
                              "                          [--timing call|full] [--full-answers FILE]\n"
                              "       musym-bench check CORPUS [--answerer ANSWERER] [--expected FILE] [--shuffles N] [--threads N]\n"
                              "       musym-bench normalize ANSWERS OUT\n"
                              "       musym-bench smt ANSWERER SCRIPT [--print-facts] [--satisfiable]\n"
                              "ANSWERER is musym-low, musym-medium, musym-high, musym-core-low, musym-core-medium or halide.\n"
                              "For smt, use musym-low, musym-medium or musym-high.\n";

double secondsSince(Clock::time_point Start)
{
    return std::chrono::duration<double>(Clock::now() - Start).count();
}

/// \brief Returns the value after \p Name, \p Default if absent, or nullopt if the value is missing.
std::optional<std::string_view> option(std::span<char* const> Options, std::string_view Name, std::string_view Default)
{
    for (std::size_t i = 0; i < Options.size(); ++i)
        if (Options[i] == Name)
            return i + 1 < Options.size() ? std::optional<std::string_view> { Options[i + 1] } : std::nullopt;
    return Default;
}

/// \brief The positive integer after option \p Name, \p Default when the option is absent, or nullopt when malformed.
std::optional<int> intOption(std::span<char* const> Options, std::string_view Name, int Default)
{
    auto const Text = option(Options, Name, {});
    if (!Text)
        return std::nullopt;
    if (Text->empty())
        return Default;
    int        Value  = 0;
    auto const Parsed = std::from_chars(Text->data(), Text->data() + Text->size(), Value);
    if (Parsed.ec != std::errc {} || Parsed.ptr != Text->data() + Text->size() || Value <= 0)
        return std::nullopt;
    return Value;
}

bool hasFlag(std::span<char* const> Options, std::string_view Name)
{
    return std::ranges::find(Options, Name) != Options.end();
}

/// \brief Whether each of \p Options is one of \p Valued, followed by its value, or one of \p Flags. Prints the first
/// unknown option.
bool knownOptions(
    std::span<char* const> Options, std::initializer_list<std::string_view> Valued, std::initializer_list<std::string_view> Flags
)
{
    for (std::size_t i = 0; i < Options.size(); ++i)
    {
        std::string_view const Name = Options[i];
        if (std::ranges::find(Valued, Name) != Valued.end())
            ++i;
        else if (std::ranges::find(Flags, Name) == Flags.end())
        {
            std::fprintf(stderr, "unknown option %s\n", Options[i]);
            return false;
        }
    }
    return true;
}

/// \brief The effort of the public-API answerer named \p Name, or nullopt for another name.
std::optional<musym::Efforts> publicEffort(std::string_view Name)
{
    if (Name == "musym-low")
        return musym::Efforts::Low;
    if (Name == "musym-medium")
        return musym::Efforts::Medium;
    if (Name == "musym-high")
        return musym::Efforts::High;
    return std::nullopt;
}

/// \brief The answerer named \p Name over \p Queries, or null for an unknown name.
/// \details A \c musym-* answerer selects its effort as the process default before it parses the corpus, as a program
///          that runs musym at one effort does.
std::unique_ptr<musym::bench::Answerer> makeAnswerer(std::string_view Name, std::vector<musym::bench::CorpusQuery> const& Queries)
{
    if (auto const Effort = publicEffort(Name))
    {
        musym::ReasoningPolicy::selectDefaultEffort(*Effort);
        return std::make_unique<musym::bench::MusymAnswerer>(Queries);
    }
    if (Name == "musym-core-low")
        return std::make_unique<musym::bench::CoreAnswerer>(Queries, musym::core::Efforts::Low);
    if (Name == "musym-core-medium")
        return std::make_unique<musym::bench::CoreAnswerer>(Queries, musym::core::Efforts::Medium);
    if (Name == "halide")
    {
        auto Halide = musym::bench::makeHalideAnswerer(Queries);
        if (!Halide)
            std::fputs("musym-bench was built without Halide (MUSYM_HALIDE_DIR)\n", stderr);
        return Halide;
    }
    return nullptr;
}

/// \brief A corpus and an answerer that parsed it.
struct Parsed
{
    std::vector<musym::bench::CorpusQuery>  Queries;
    std::unique_ptr<musym::bench::Answerer> Answerer;
    double                                  Seconds  = 0;
    std::size_t                             Unparsed = 0;
};

/// \brief Reads \p CorpusPath and parses it for the answerer named \p Name. The queries must outlive the answerer, so
/// they are returned with it.
std::unique_ptr<Parsed> parseCorpus(std::string_view Name, std::string const& CorpusPath)
{
    auto Queries = musym::bench::readCorpus(CorpusPath);
    if (!Queries)
        return nullptr;
    auto Result      = std::make_unique<Parsed>();
    Result->Queries  = std::move(*Queries);
    auto const Start = Clock::now();
    Result->Answerer = makeAnswerer(Name, Result->Queries);
    Result->Seconds  = secondsSince(Start);
    if (!Result->Answerer)
        return nullptr;
    for (std::size_t i = 0; i < Result->Queries.size(); ++i)
        Result->Unparsed += Result->Answerer->isParsed(i) ? 0 : 1;
    return Result;
}

/// \brief Marks the queries that start a compile: the first column of each line of \p Path, a 1-based corpus line.
/// \return nullopt, after reporting to stderr, when the file cannot be read, is empty, or its lines do not ascend from
///         1 within \p Size queries.
std::optional<std::vector<bool>> compileStarts(std::string const& Path, std::size_t Size)
{
    std::ifstream In(Path);
    if (!In)
    {
        std::fprintf(stderr, "--compiles %s: cannot be read\n", Path.c_str());
        return std::nullopt;
    }
    std::vector<bool> Starts(Size, false);
    std::size_t       Previous = 0;
    std::size_t       Number   = 0;
    for (std::string Line; std::getline(In, Line);)
    {
        ++Number;
        std::size_t Start  = 0;
        auto const  Parsed = std::from_chars(Line.data(), Line.data() + Line.size(), Start);
        bool const  Ends   = Parsed.ptr == Line.data() + Line.size() || *Parsed.ptr == '\t';
        if (Parsed.ec != std::errc {} || !Ends || Start <= Previous || Start > Size || (Previous == 0 && Start != 1))
        {
            std::fprintf(stderr, "%s:%zu: not a corpus line after line %zu\n", Path.c_str(), Number, Previous);
            return std::nullopt;
        }
        Starts[Start - 1] = true;
        Previous          = Start;
    }
    if (Previous == 0)
    {
        std::fprintf(stderr, "%s: lists no compile\n", Path.c_str());
        return std::nullopt;
    }
    return Starts;
}

/// \brief Writes file-order answers and the fastest time per query. Repeated passes must agree (TOOLS.md).
int answer(std::string_view Name, std::string const& CorpusPath, std::string const& AnswersPath, std::span<char* const> Options)
{
    auto const Repeat   = intOption(Options, "--repeat", 1);
    bool const Isolated = hasFlag(Options, "--isolated");
    auto const Timing   = option(Options, "--timing", "call");
    if (!Timing || (*Timing != "call" && *Timing != "full"))
    {
        std::fputs("--timing takes call or full\n", stderr);
        std::fputs(Usage, stderr);
        return 2;
    }
    bool const Full     = *Timing == "full";
    auto const FullPath = option(Options, "--full-answers", "");
    if (!FullPath || (hasFlag(Options, "--full-answers") && FullPath->empty()))
    {
        std::fputs("--full-answers requires an output path\n", stderr);
        return 2;
    }
    if (!FullPath->empty())
    {
        std::error_code Error;
        if (Full || std::filesystem::absolute(AnswersPath).lexically_normal() == std::filesystem::absolute(*FullPath).lexically_normal()
            || std::filesystem::equivalent(AnswersPath, *FullPath, Error))
        {
            std::fputs("--full-answers requires call timing and a separate output file\n", stderr);
            return 2;
        }
    }
    auto const Corpus = parseCorpus(Name, CorpusPath);
    if (!Repeat || !Corpus)
    {
        std::fputs(Usage, stderr);
        return 2;
    }
    auto const& Queries      = Corpus->Queries;
    auto&       Answerer     = *Corpus->Answerer;
    auto const  CompilesPath = option(Options, "--compiles", "");
    auto const Starts = CompilesPath && !CompilesPath->empty() ? compileStarts(std::string(*CompilesPath), Queries.size())
                                                               : std::optional<std::vector<bool>>(std::vector<bool>(Queries.size(), false));
    if (!CompilesPath || !Starts)
    {
        std::fputs(Usage, stderr);
        return 2;
    }
    std::vector<musym::bench::Answer> Answers(Queries.size());
    long                              Differences = 0;
    for (int p = 0; p < *Repeat; ++p)
    {
        Answerer.reset();
        for (std::size_t i = 0; i < Queries.size(); ++i)
        {
            // A recorded compile starts without the reasoning state of earlier compiles.
            if (i > 0 && (*Starts)[i])
                Answerer.reset();
            auto Answer = Answerer.answer(i, Isolated);
            if (p == 0)
                Answers[i] = std::move(Answer);
            else if (!musym::bench::keepFastest(Answers[i], Answer, i))
                ++Differences;
        }
    }
    auto const Header = "musym-bench answer " + std::string(Name) + (Isolated ? " --isolated" : "") + " --repeat " + std::to_string(*Repeat)
                        + (CompilesPath->empty() ? "" : " --compiles");
    auto const write  = [&](std::string const& Path, bool FullTiming)
    {
        if (musym::bench::writeAnswers(Path, Header + (FullTiming ? " --timing full" : ""), Queries, Answers, FullTiming))
            return true;
        std::fprintf(stderr, "%s: cannot be written\n", Path.c_str());
        return false;
    };
    if (!write(AnswersPath, Full) || (!FullPath->empty() && !write(std::string(*FullPath), true)))
        return 2;
    std::map<musym::bench::QueryKinds, std::pair<long, double>> ByKind;
    for (std::size_t i = 0; i < Queries.size(); ++i)
        if (Answerer.isParsed(i))
        {
            auto& [Count, Seconds] = ByKind[Queries[i].Kind];
            ++Count;
            Seconds += static_cast<double>(Full ? Answers[i].FullNanoseconds : Answers[i].Nanoseconds) * 1e-9;
        }
    std::printf("queries %zu, unparsed %zu, parse %.3f s\n", Queries.size(), Corpus->Unparsed, Corpus->Seconds);
    for (auto const& [Kind, Totals] : ByKind)
        std::printf("  %-6s %7ld queries %9.3f s\n", std::string(toString(Kind)).c_str(), Totals.first, Totals.second);
    if (Differences != 0)
        std::printf("%ld answers differ between passes\n", Differences);
    return Differences != 0 ? 1 : 0;
}

/// \brief The lines of \p Path, or nullopt when it cannot be read.
std::optional<std::vector<std::string>> readLines(std::string const& Path)
{
    std::ifstream In(Path);
    if (!In)
        return std::nullopt;
    std::vector<std::string> Lines;
    for (std::string Line; std::getline(In, Line);)
        Lines.push_back(std::move(Line));
    // Reading a directory fails only here.
    if (In.bad())
        return std::nullopt;
    return Lines;
}

/// \brief Counts differences from \p Expected (one answer per line) and prints up to ten when lengths match.
long expectedDifferences(std::vector<std::string> const& Answers, std::vector<std::string> const& Expected)
{
    if (Answers.size() != Expected.size())
    {
        std::printf("%zu expected answers for %zu queries\n", Expected.size(), Answers.size());
        return static_cast<long>(std::max(Answers.size(), Expected.size()));
    }
    long Count = 0;
    for (std::size_t i = 0; i < Answers.size(); ++i)
        if (Answers[i] != Expected[i] && ++Count <= 10)
            std::printf("line %zu: expected %s, answered %s\n", i + 1, Expected[i].c_str(), Answers[i].c_str());
    return Count;
}

/// \brief Checks that isolated, shuffled and concurrent answers match file order and optional expected answers.
/// See TOOLS.md for options and defaults.
int check(std::string const& CorpusPath, std::span<char* const> Options)
{
    auto const Name            = option(Options, "--answerer", "musym-high");
    auto const Shuffles        = intOption(Options, "--shuffles", 1);
    auto const Threads         = intOption(Options, "--threads", 4);
    auto const ExpectedPath    = option(Options, "--expected", "");
    auto const Corpus          = Name ? parseCorpus(*Name, CorpusPath) : nullptr;
    auto const ExpectedAnswers = ExpectedPath && !ExpectedPath->empty() ? readLines(std::string(*ExpectedPath)) : std::nullopt;
    bool const ExpectedMissing = ExpectedPath && (ExpectedPath->empty() ? hasFlag(Options, "--expected") : !ExpectedAnswers);
    if (ExpectedMissing)
        std::fprintf(stderr, "--expected %s: cannot be read\n", std::string(*ExpectedPath).c_str());
    if (!Shuffles || !Threads || !Corpus || !ExpectedPath || ExpectedMissing)
    {
        std::fputs(Usage, stderr);
        return 2;
    }
    auto const&              Queries  = Corpus->Queries;
    auto&                    Answerer = *Corpus->Answerer;
    std::vector<std::size_t> FileOrder(Queries.size());
    std::iota(FileOrder.begin(), FileOrder.end(), 0);
    std::vector<std::string> Expected(Queries.size());
    auto const               differences = [&](std::vector<std::size_t> const& Order, bool Isolated)
    {
        long Count = 0;
        for (auto const i : Order)
            Count += Answerer.answer(i, Isolated).Text != Expected[i];
        return Count;
    };
    auto const shuffled = [&](unsigned Seed)
    {
        auto         Order = FileOrder;
        std::mt19937 Random(Seed);
        std::ranges::shuffle(Order, Random);
        return Order;
    };
    auto const timed = [](char const* Stage, auto const& CountDifferences)
    {
        auto const Start = Clock::now();
        long const Count = CountDifferences();
        std::printf("%-32s %8.3f s  %ld answers differ\n", Stage, secondsSince(Start), Count);
        return Count;
    };

    Answerer.reset();
    long Total = timed(
        "file order, against expected",
        [&]
        {
            for (auto const i : FileOrder)
                Expected[i] = Answerer.answer(i, false).Text;
            return ExpectedAnswers ? expectedDifferences(Expected, *ExpectedAnswers) : 0;
        }
    );
    Total += timed("isolated, against file order", [&] { return differences(FileOrder, true); });
    for (int s = 1; s <= *Shuffles; ++s)
    {
        auto const Order = shuffled(static_cast<unsigned>(s));
        Answerer.reset();
        Total += timed("shuffled, against file order", [&] { return differences(Order, false); });
    }
    Answerer.reset();
    Total += timed(
        "threads, against file order",
        [&]
        {
            std::atomic<long> Concurrent { 0 };
            {
                std::vector<std::jthread> Workers;
                for (int t = 0; t < *Threads; ++t)
                    Workers.emplace_back([&, t] { Concurrent += differences(shuffled(static_cast<unsigned>(100 + t)), false); });
            }
            return Concurrent.load();
        }
    );
    std::printf("queries %zu, unparsed %zu, %ld answers differ\n", Queries.size(), Corpus->Unparsed, Total);
    return Total != 0 ? 1 : 0;
}

/// \brief Rewrites canonical forms into the core's normal form, using `!unrepresentable` for forms it cannot parse.
int normalize(std::string const& AnswersPath, std::string const& OutPath)
{
    // Read first because opening the output truncates it, and both paths may name the same file.
    auto const Lines = readLines(AnswersPath);
    if (!Lines)
    {
        std::fprintf(stderr, "%s: cannot be read\n", AnswersPath.c_str());
        return 2;
    }
    std::ofstream Out(OutPath);
    if (!Out)
    {
        std::fprintf(stderr, "%s: cannot be written\n", OutPath.c_str());
        return 2;
    }
    constexpr std::string_view Canon = "\tcanon\t";
    musym::core::Context       Ctx;
    for (std::string_view const Line : *Lines)
    {
        auto const Kind = Line.find(Canon);
        auto const Tab  = Kind == std::string_view::npos ? std::string_view::npos : Line.find('\t', Kind + Canon.size());
        if (Line.starts_with('#'))
            Out << Line << ", normalized\n";
        else if (Tab == std::string_view::npos || Line.substr(Tab + 1).starts_with('!'))
            Out << Line << '\n';
        else
        {
            // A column with shared setup may follow the form.
            auto const Text = Line.substr(Tab + 1, Line.find('\t', Tab + 1) - Tab - 1);
            auto const Form = musym::core::parseExpr(Ctx, Text);
            Out << Line.substr(0, Tab + 1) << (Form ? musym::core::toString(*Form) : "!unrepresentable")
                << Line.substr(Tab + 1 + Text.size()) << '\n';
        }
    }
    return Out.flush() ? 0 : 2;
}

/// \brief Translates \p ScriptPath and prints one JSON result. By default, calls \c prove on each assertion with the
/// Boolean bounds and the other assertions as facts. A false result proves the script unsatisfiable.
/// With \p CheckSatisfiability, passes all facts to \c isSatisfiable. With \p PrintFacts, prints each translated fact as
/// `fact<TAB>predicate` before the JSON result and skips reasoning queries.
int smt(std::string_view Name, std::string const& ScriptPath, bool PrintFacts, bool CheckSatisfiability)
{
    auto const    Effort = publicEffort(Name);
    std::ifstream In(ScriptPath, std::ios::binary);
    if (!Effort || !In)
    {
        std::fputs(Usage, stderr);
        return 2;
    }
    musym::ReasoningPolicy::selectDefaultEffort(*Effort);
    std::string const Text { std::istreambuf_iterator<char>(In), std::istreambuf_iterator<char>() };
    auto const        ParseStart   = Clock::now();
    auto const        Problem      = musym::bench::readSmtLib(Text);
    double const      ParseSeconds = secondsSince(ParseStart);
    if (!Problem)
    {
        std::printf(
            "{\"answer\": \"unsupported\", \"reason\": %s, \"parse_s\": %.6f}\n", quoteJsonString(Problem.error()).c_str(), ParseSeconds
        );
        return 0;
    }
    auto const& Assertions = Problem->Assertions;
    if (PrintFacts)
        for (auto const* List : { &Problem->BooleanBounds, &Assertions })
            for (auto const& Fact : *List)
                std::printf("fact\t%s\n", Fact.toString().c_str());
    std::string Answer   = "unknown";
    std::string Decisive = "null";
    long        Queries = 0, TrueAnswers = 0, IndeterminateAnswers = 0, Errors = 0;
    auto const  ReasonStart = Clock::now();
    if (Problem->HasFalseAssertion)
    {
        Answer   = "unsat";
        Decisive = "\"construction\"";
    }
    else if (Assertions.empty())
    {
        Answer   = "sat";
        Decisive = "\"construction\"";
    }
    else if (PrintFacts)
    {
        // `smtcomp fidelity` checks the printed facts with Z3 without using a musym answer.
    }
    else if (CheckSatisfiability)
        try
        {
            auto Facts = Problem->BooleanBounds;
            Facts.insert(Facts.end(), Assertions.begin(), Assertions.end());
            Queries               = 1;
            auto const QueryFacts = musym::makeQueryFacts(std::move(Facts));
            // At High, run Medium first so a decision at High comes from ISL or a sampled satisfying point.
            bool const AtHigh = *Effort == musym::Efforts::High;
            auto const FirstAnswer =
                musym::isSatisfiable(QueryFacts, musym::ReasoningPolicy { .Effort = AtHigh ? musym::Efforts::Medium : *Effort });
            bool const RunHighQuery = AtHigh && FirstAnswer.isIndeterminate();
            Queries += RunHighQuery;
            auto const Satisfiability =
                RunHighQuery ? musym::isSatisfiable(QueryFacts, musym::ReasoningPolicy { .Effort = musym::Efforts::High }) : FirstAnswer;
            if (!Satisfiability.isIndeterminate())
            {
                Answer   = Satisfiability.isTrue() ? "sat" : "unsat";
                Decisive = !FirstAnswer.isIndeterminate() ? "\"core\"" : Satisfiability.isTrue() ? "\"point\"" : "\"isl\"";
            }
        }
        catch (std::bad_alloc const&)
        {
            throw;
        }
        catch (std::exception const&)
        {
            ++Errors;
        }
    else
        // Check the final assertions first because they often express the property under test.
        for (auto i = Assertions.size(); i-- > 0;)
        {
            auto Facts = Problem->BooleanBounds;
            for (std::size_t j = 0; j < Assertions.size(); ++j)
                if (j != i)
                    Facts.push_back(Assertions[j]);
            ++Queries;
            try
            {
                auto const Truth = musym::prove(Assertions[i], musym::makeQueryFacts(std::move(Facts)));
                TrueAnswers += Truth.isTrue();
                IndeterminateAnswers += Truth.isIndeterminate();
                if (Truth.isFalse())
                {
                    Answer   = "unsat";
                    Decisive = std::to_string(i);
                    break;
                }
            }
            catch (std::bad_alloc const&)
            {
                throw;
            }
            catch (std::exception const&)
            {
                ++Errors;
            }
        }
    std::printf(
        "{\"answer\": \"%s\", \"logic\": %s, \"assertions\": %zu, \"literals\": %zu, \"encoded\": %zu, "
        "\"bool_constants\": %zu, \"lifted_ite\": %zu, \"minmax_ite\": %zu, \"queries\": %ld, \"true\": %ld, "
        "\"indeterminate\": %ld, \"errors\": %ld, \"decisive\": %s, \"parse_s\": %.6f, \"reason_s\": %.6f}\n",
        Answer.c_str(),
        quoteJsonString(Problem->Logic).c_str(),
        Assertions.size(),
        Problem->ComparisonAssertions,
        Problem->EncodedAssertions,
        Problem->BooleanBounds.size() / 2,
        Problem->SplitIteTerms,
        Problem->MinMaxIteTerms,
        Queries,
        TrueAnswers,
        IndeterminateAnswers,
        Errors,
        Decisive.c_str(),
        ParseSeconds,
        secondsSince(ReasonStart)
    );
    return 0;
}

}    // namespace

int main(int Argc, char** Argv)
{
    std::span<char* const> const Args(Argv + 1, static_cast<std::size_t>(Argc > 0 ? Argc - 1 : 0));
    std::string_view const       Command = Args.empty() ? "" : Args[0];
    if (Command == "answer" && Args.size() >= 4
        && knownOptions(Args.subspan(4), { "--repeat", "--compiles", "--timing", "--full-answers" }, { "--isolated" }))
        return answer(Args[1], Args[2], Args[3], Args.subspan(4));
    if (Command == "check" && Args.size() >= 2
        && knownOptions(Args.subspan(2), { "--answerer", "--expected", "--shuffles", "--threads" }, {}))
        return check(Args[1], Args.subspan(2));
    if (Command == "normalize" && Args.size() == 3)
        return normalize(Args[1], Args[2]);
    if (Command == "smt" && Args.size() >= 3 && knownOptions(Args.subspan(3), {}, { "--print-facts", "--satisfiable" }))
    {
        try
        {
            return smt(Args[1], Args[2], hasFlag(Args.subspan(3), "--print-facts"), hasFlag(Args.subspan(3), "--satisfiable"));
        }
        catch (std::bad_alloc const&)
        {
            std::puts("{\"answer\": \"memout\"}");
            return 0;
        }
        catch (std::exception const& Error)
        {
            // A printing error, such as a predicate that is too long, can leave the fact list incomplete.
            std::printf("{\"answer\": \"error\", \"reason\": %s}\n", quoteJsonString(Error.what()).c_str());
            return 0;
        }
    }
    std::fputs(Usage, stderr);
    return 2;
}
