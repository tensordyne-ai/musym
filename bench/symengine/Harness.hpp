// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.
// Portions derived from SymEngine, Copyright (c) 2013-2017 SymEngine Development Team, under the MIT licence:
// ../corpora/licenses/symengine.LICENSE

// Command line, timing, output and matrix operands shared by the musym and SymEngine drivers of the SymEngine
// comparison (README.md).
#pragma once

#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../Json.hpp"

namespace bench
{

using Clock = std::chrono::steady_clock;

/// \brief The nanoseconds \p Body takes.
template<typename F>
std::int64_t timeNs(F&& Body)
{
    auto const Start = Clock::now();
    Body();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - Start).count();
}

/// \brief The nanoseconds \p N calls of \p Body take, and those of the first call, which builds every result for the
///        first time.
template<typename F>
std::pair<std::int64_t, std::int64_t> timeRepeated(std::int64_t const N, F const& Body)
{
    auto const Start = Clock::now();
    Body();
    auto const AfterFirst = Clock::now();
    for (std::int64_t i = 1; i < N; ++i)
        Body();
    auto const End = Clock::now();
    auto const ns  = [](Clock::duration const D) { return std::chrono::duration_cast<std::chrono::nanoseconds>(D).count(); };
    return { ns(End - Start), ns(AfterFirst - Start) };
}

/// \brief The value of symbol \p Name at evaluation point \p Point: 1 at point 0, -1 at point 1, and an integer in
///        [2, 4] that depends on the name at point 2. Both drivers evaluate their results at these points.
inline std::int64_t pointValue(std::string_view const Name, int const Point)
{
    if (Point < 2)
        return Point == 0 ? 1 : -1;
    std::uint64_t Sum = 0;
    for (char const C : Name)
        Sum = Sum * 31 + static_cast<unsigned char>(C);
    return static_cast<std::int64_t>(Sum % 3) + 2;
}

inline constexpr int Points = 3;

/// \brief The prime 2^61 - 1, modulo which both drivers evaluate their results: many exact values leave int64.
inline constexpr std::uint64_t Prime = (std::uint64_t { 1 } << 61U) - 1U;

/// The operands of SymEngine's matrix programs, row-major: matrix_add1's 4×4 integer matrix, matrix_mul1's two, and the
/// 3×3 symbol matrices of matrix_add2 and matrix_mul2.
inline constexpr std::array<int, 16>        MatrixAdd1 { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
inline constexpr std::array<int, 16>        MatrixMul1A { -23, 67, 3, 4, 54, 61, 7, 8, 32, 15, 12, 13, 100, 17, 15, 178 };
inline constexpr std::array<int, 16>        MatrixMul1B { 12, 22, 30, 40, 45, 6, 37, 80, 91, 10, 16, 52, 45, 14, 2, 6 };
inline constexpr std::array<char const*, 9> MatrixSymbolsA { "a", "b", "c", "d", "e", "f", "g", "h", "i" };
inline constexpr std::array<char const*, 9> MatrixSymbolsB { "x", "y", "z", "p", "q", "r", "u", "v", "w" };

/// \brief The symbols of both symbol matrices, at which the matrix benchmarks evaluate their results.
inline std::vector<std::string> matrixSymbols()
{
    std::vector<std::string> Names(MatrixSymbolsA.begin(), MatrixSymbolsA.end());
    Names.insert(Names.end(), MatrixSymbolsB.begin(), MatrixSymbolsB.end());
    return Names;
}

/// \brief What one benchmark run reports. The fingerprint (summands, values, counters) is computed outside the timed
///        region.
struct Report
{
    std::int64_t Ns = 0;
    /// The summands of every result expression, a nonzero constant included.
    std::int64_t Summands = 0;
    /// For each evaluation point, each result's value modulo \c Prime, or nullopt when the engine cannot evaluate it.
    std::vector<std::vector<std::optional<std::string>>> Values;
    /// The peak resident set size in KiB before the fingerprint was computed.
    long PeakRssKb = -1;
    /// Further fields of the record: a benchmark-specific `count`, such as the size of a set; the `iterations` of a
    /// repeated operation and the first one's time, `first_ns`; the `intermediate_summands` of a result whose expansion
    /// the upstream program times, such as expand6's square; engine counters, such as interned `nodes`.
    std::map<std::string, std::int64_t> Counters;
};

/// \brief The process's peak resident set size in KiB, from VmHWM: unlike getrusage's ru_maxrss, it restarts at exec,
///        so it does not report the peak of the process that started the driver.
inline long peakRssKb()
{
    std::FILE* const Status = std::fopen("/proc/self/status", "r");
    if (Status == nullptr)
        return -1;
    char Line[256];
    long Kb = -1;
    while (std::fgets(Line, sizeof Line, Status) != nullptr)
        if (std::string_view(Line).starts_with("VmHWM:"))
        {
            Kb = std::strtol(Line + 6, nullptr, 10);
            break;
        }
    std::fclose(Status);
    return Kb;
}

/// \brief Prints the fields that open every record, without closing it.
inline void printHead(std::string_view const Engine, std::string_view const Benchmark, std::int64_t const Size)
{
    std::printf(
        "{\"engine\": %s, \"benchmark\": %s, \"size\": %lld",
        quoteJsonString(Engine).c_str(),
        quoteJsonString(Benchmark).c_str(),
        static_cast<long long>(Size)
    );
}

/// \brief Prints \p R as one JSON line.
inline void printReport(std::string_view const Engine, std::string_view const Benchmark, std::int64_t const Size, Report const& R)
{
    printHead(Engine, Benchmark, Size);
    std::printf(
        ", \"ns\": %lld, \"summands\": %lld, \"maxrss_kb\": %ld",
        static_cast<long long>(R.Ns),
        static_cast<long long>(R.Summands),
        R.PeakRssKb
    );
    std::printf(", \"values\": [");
    for (std::size_t p = 0; p < R.Values.size(); ++p)
    {
        std::printf(p == 0 ? "[" : ", [");
        for (std::size_t i = 0; i < R.Values[p].size(); ++i)
        {
            if (i != 0)
                std::printf(", ");
            if (R.Values[p][i])
                std::fputs(quoteJsonString(*R.Values[p][i]).c_str(), stdout);
            else
                std::printf("null");
        }
        std::printf("]");
    }
    std::printf("]");
    for (auto const& [Name, Value] : R.Counters)
        std::printf(", %s: %lld", quoteJsonString(Name).c_str(), static_cast<long long>(Value));
    std::printf("}\n");
}

/// \brief One benchmark: its name, the upstream default of its size parameter, and its body for a size.
struct Benchmark
{
    std::string_view                         Name;
    std::int64_t                             DefaultSize;
    std::function<Report(std::int64_t Size)> Run;
};

/// \brief Runs the benchmark named by `Args[1]` at the positive size `Args[2]` (the upstream default when absent) and prints its
///        report. `list` prints each benchmark with its default size.
/// \return the process exit status.
inline int main(std::string_view const Engine, std::vector<Benchmark> const& Benchmarks, std::span<char* const> const Args)
{
    constexpr char const* Usage = "usage: DRIVER BENCHMARK [SIZE] | DRIVER list\n";
    if (Args.size() < 2 || Args.size() > 3)
    {
        std::fputs(Usage, stderr);
        return 2;
    }
    std::string_view const Name = Args[1];
    if (Name == "list")
    {
        for (auto const& B : Benchmarks)
            std::printf("%.*s %lld\n", static_cast<int>(B.Name.size()), B.Name.data(), static_cast<long long>(B.DefaultSize));
        return 0;
    }
    for (auto const& B : Benchmarks)
    {
        if (B.Name != Name)
            continue;
        auto Size = B.DefaultSize;
        if (Args.size() == 3)
        {
            std::string_view const Text   = Args[2];
            auto const             Parsed = std::from_chars(Text.data(), Text.data() + Text.size(), Size);
            if (Parsed.ec != std::errc {} || Parsed.ptr != Text.data() + Text.size() || Size < 1)
            {
                std::fputs(Usage, stderr);
                return 2;
            }
        }
        // An exception, such as musym's std::overflow_error for a literal outside int64, is the run's result.
        try
        {
            printReport(Engine, Name, Size, B.Run(Size));
            return 0;
        }
        catch (std::exception const& Error)
        {
            printHead(Engine, Name, Size);
            std::printf(", \"error\": %s}\n", quoteJsonString(Error.what()).c_str());
            return 1;
        }
    }
    std::fprintf(stderr, "unknown benchmark '%.*s'\n", static_cast<int>(Name.size()), Name.data());
    return 2;
}

}    // namespace bench
