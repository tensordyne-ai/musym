// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.
// Portions derived from SymEngine, Copyright (c) 2013-2017 SymEngine Development Team, under the MIT licence:
// ../corpora/licenses/symengine.LICENSE

// symengine-suite runs the workloads of SymEngine's benchmarks/ programs with SymEngine, timing the region the upstream
// program times (README.md). Each benchmark names its upstream program.

#include <algorithm>
#include <set>
#include <string>
#include <vector>

#include <symengine/add.h>
#include <symengine/basic.h>
#include <symengine/integer.h>
#include <symengine/matrix.h>
#include <symengine/mul.h>
#include <symengine/ntheory.h>
#include <symengine/pow.h>
#include <symengine/real_double.h>
#include <symengine/symbol.h>

#include "Harness.hpp"

namespace
{

using SymEngine::Add;
using SymEngine::Basic;
using SymEngine::DenseMatrix;
using SymEngine::Integer;
using SymEngine::integer;
using SymEngine::RCP;
using SymEngine::symbol;

std::int64_t summands(RCP<Basic const> const& Value)
{
    if (SymEngine::is_a<Add>(*Value))
    {
        auto const& Sum = SymEngine::down_cast<Add const&>(*Value);
        return static_cast<std::int64_t>(Sum.get_dict().size()) + (SymEngine::eq(*Sum.get_coef(), *SymEngine::zero) ? 0 : 1);
    }
    return SymEngine::eq(*Value, *SymEngine::zero) ? 0 : 1;
}

/// \brief The fingerprint of \p Results over the symbols named \p Symbols.
bench::Report fingerprint(std::int64_t const Ns, std::vector<RCP<Basic const>> const& Results, std::vector<std::string> const& Symbols)
{
    bench::Report R;
    R.PeakRssKb = bench::peakRssKb();
    R.Ns        = Ns;
    for (auto const& Result : Results)
        R.Summands += summands(Result);
    for (int p = 0; p < bench::Points; ++p)
    {
        SymEngine::map_basic_basic Point;
        for (auto const& Name : Symbols)
            Point[symbol(Name)] = integer(bench::pointValue(Name, p));
        auto const Prime  = integer(static_cast<long>(bench::Prime));
        auto&      Values = R.Values.emplace_back();
        for (auto const& Result : Results)
        {
            auto const Value = Result->subs(Point);
            if (SymEngine::is_a<Integer>(*Value))
                Values.push_back(SymEngine::mod_f(SymEngine::down_cast<Integer const&>(*Value), *Prime)->__str__());
            else
                Values.emplace_back();
        }
    }
    return R;
}

std::vector<RCP<Basic const>> entries(DenseMatrix const& M)
{
    std::vector<RCP<Basic const>> Result;
    for (unsigned i = 0; i < M.nrows(); ++i)
        for (unsigned j = 0; j < M.ncols(); ++j)
            Result.push_back(M.get(i, j));
    return Result;
}

/// add1.cpp: `a += c·x^i` with alternating `c`, for i < N.
bench::Report add1(std::int64_t const N)
{
    RCP<Basic const> const X  = symbol("x");
    RCP<Basic const>       A  = X;
    RCP<Basic const>       C  = integer(1);
    auto const             Ns = bench::timeNs(
        [&]
        {
            for (std::int64_t i = 0; i < N; ++i)
            {
                A = SymEngine::add(A, SymEngine::mul(C, SymEngine::pow(X, integer(i))));
                C = SymEngine::mul(C, integer(-1));
            }
        }
    );
    return fingerprint(Ns, { A }, { "x" });
}

/// expand1.cpp (exponent 60) and bench.cpp's expand1 (2 to 64): expand `(x + y + z + w)^n`.
bench::Report expand1(std::int64_t const N)
{
    auto const       X = symbol("x"), Y = symbol("y"), Z = symbol("z"), W = symbol("w");
    auto const       E = SymEngine::pow(SymEngine::add(SymEngine::add(SymEngine::add(X, Y), Z), W), integer(N));
    RCP<Basic const> Result;
    auto const       Ns = bench::timeNs([&] { Result = SymEngine::expand(E); });
    return fingerprint(Ns, { Result }, { "x", "y", "z", "w" });
}

/// expand2.cpp (N = 15) and bench.cpp's expand2 (2 to 16): expand `e·(e + w)` for `e = (x + y + z + w)^N`.
bench::Report expand2(std::int64_t const N)
{
    auto const       X = symbol("x"), Y = symbol("y"), Z = symbol("z"), W = symbol("w");
    auto const       E = SymEngine::pow(SymEngine::add(SymEngine::add(SymEngine::add(X, Y), Z), W), integer(N));
    auto const       F = SymEngine::mul(E, SymEngine::add(E, W));
    RCP<Basic const> Result;
    auto const       Ns = bench::timeNs([&] { Result = SymEngine::expand(F); });
    return fingerprint(Ns, { Result }, { "x", "y", "z", "w" });
}

/// expand6.cpp: expand `(a0 + ... + a(N-1))^2`, substitute `a0 = -(a2 + ... + a(N-1))`, expand again.
bench::Report expand6(std::int64_t const N)
{
    std::vector<std::string> Symbols { "a0", "a1" };
    auto const               A0 = symbol("a0");
    RCP<Basic const>         E  = SymEngine::add(A0, symbol("a1"));
    RCP<Basic const>         F  = SymEngine::zero;
    for (std::int64_t i = 2; i < N; ++i)
    {
        Symbols.push_back("a" + std::to_string(i));
        auto const S = symbol(Symbols.back());
        E            = SymEngine::add(E, S);
        F            = SymEngine::add(F, S);
    }
    F                    = SymEngine::neg(F);
    std::int64_t Squared = 0;
    auto const   Ns      = bench::timeNs(
        [&]
        {
            E = SymEngine::expand(SymEngine::pow(E, integer(2)));
            // Counting the dict is constant time; holding the square past the timer would move its release out of it.
            Squared = summands(E);
            E       = E->subs({ { A0, F } });
            E       = SymEngine::expand(E);
        }
    );
    auto R                              = fingerprint(Ns, { E }, Symbols);
    R.Counters["intermediate_summands"] = Squared;
    return R;
}

/// symbench.cpp R2: the Hermite polynomial `H_n(y)` by its recurrence, expanded at each step.
RCP<Basic const> hermite(RCP<Integer const> const& N, RCP<Basic const> const& Y)
{
    if (SymEngine::eq(*N, *SymEngine::one))
        return SymEngine::mul(Y, integer(2));
    if (SymEngine::eq(*N, *SymEngine::zero))
        return SymEngine::one;
    return SymEngine::expand(
        SymEngine::sub(
            SymEngine::mul(SymEngine::mul(integer(2), Y), hermite(N->subint(*SymEngine::one), Y)),
            SymEngine::mul(integer(2), SymEngine::mul(N->subint(*SymEngine::one), hermite(N->subint(*integer(2)), Y)))
        )
    );
}

bench::Report r2(std::int64_t const N)
{
    auto const       Y = symbol("y");
    RCP<Basic const> Result;
    auto const       Ns = bench::timeNs([&] { Result = hermite(integer(N), Y); });
    return fingerprint(Ns, { Result }, { "y" });
}

/// symbench.cpp R3: N structural equality tests of `x + y + z` with itself (upstream N = 10).
bench::Report r3(std::int64_t const N)
{
    auto const        F = SymEngine::add(symbol("x"), SymEngine::add(symbol("y"), symbol("z")));
    std::vector<bool> Equal;
    Equal.reserve(static_cast<std::size_t>(N));
    auto const Ns = bench::timeNs(
        [&]
        {
            for (std::int64_t i = 0; i < N; ++i)
                Equal.push_back(SymEngine::eq(*F, *F));
        }
    );
    auto R                   = fingerprint(Ns, { F }, { "x", "y", "z" });
    R.Counters["count"]      = std::ranges::count(Equal, true);
    R.Counters["iterations"] = N;
    return R;
}

/// symbench.cpp R5: an ordered set of 11 sums built from x, y, z.
bench::Report r5(std::int64_t)
{
    SymEngine::vec_basic V { symbol("x"), symbol("y"), symbol("z") };
    for (int i = 0; i < 8; ++i)
        V.push_back(SymEngine::add(V[i], SymEngine::add(V[i + 1], V[i + 2])));
    std::set<RCP<Basic const>, SymEngine::RCPBasicKeyLess> Set;
    auto const                                             Ns = bench::timeNs([&] { Set = { V.begin(), V.end() }; });
    auto                                                   R  = fingerprint(Ns, { V.back() }, { "x", "y", "z" });
    R.Counters["count"]                                       = static_cast<std::int64_t>(Set.size());
    return R;
}

/// symbench.cpp R7: N substitutions of x in a degree-24 polynomial (upstream N = 10000), at `Point`. The first
/// substitution's time is also reported as `first_ns`.
template<typename MakePoint>
bench::Report r7(std::int64_t const N, MakePoint const& Point)
{
    auto const X  = symbol("x");
    auto const Px = [&](std::int64_t const Exponent) { return SymEngine::pow(X, integer(Exponent)); };
    auto const F  = SymEngine::add(
        Px(24),
        SymEngine::add(
            SymEngine::mul(integer(34), Px(12)),
            SymEngine::add(
                SymEngine::mul(integer(45), Px(3)),
                SymEngine::add(
                    SymEngine::mul(integer(9), Px(18)),
                    SymEngine::add(SymEngine::mul(integer(34), Px(10)), SymEngine::mul(integer(32), Px(21)))
                )
            )
        )
    );
    SymEngine::vec_basic V;
    auto const [Ns, First]   = bench::timeRepeated(N, [&] { V.push_back(F->subs({ { X, Point() } })); });
    auto R                   = fingerprint(Ns, { V.back() }, {});
    R.Counters["first_ns"]   = First;
    R.Counters["iterations"] = N;
    return R;
}

/// symbench.cpp S1: expand `e·(e + 1)` for `e = (x + y + z + 1)^k` (upstream k = 7).
bench::Report s1(std::int64_t const K)
{
    auto const       X = symbol("x"), Y = symbol("y"), Z = symbol("z");
    auto const       E  = SymEngine::pow(SymEngine::add(X, SymEngine::add(Y, SymEngine::add(Z, SymEngine::one))), integer(K));
    RCP<Basic const> F  = SymEngine::mul(E, SymEngine::add(E, SymEngine::one));
    auto const       Ns = bench::timeNs([&] { F = SymEngine::expand(F); });
    return fingerprint(Ns, { F }, { "x", "y", "z" });
}

DenseMatrix integerMatrix(std::array<int, 16> const& Values)
{
    SymEngine::vec_basic Entries;
    for (int const V : Values)
        Entries.push_back(integer(V));
    return DenseMatrix(4, 4, Entries);
}

DenseMatrix symbolMatrix(std::array<char const*, 9> const& Names)
{
    SymEngine::vec_basic Entries;
    for (char const* Name : Names)
        Entries.push_back(symbol(Name));
    return DenseMatrix(3, 3, Entries);
}

/// matrix_add1/2.cpp and matrix_mul1/2.cpp: N additions or products of two dense matrices into a third. The first
/// iteration's time is also reported as `first_ns`.
template<typename Op>
bench::Report matrixLoop(std::int64_t const N, DenseMatrix const& A, DenseMatrix const& B, Op const& Operation)
{
    DenseMatrix C(A.nrows(), B.ncols());
    auto const [Ns, First]   = bench::timeRepeated(N, [&] { Operation(A, B, C); });
    auto R                   = fingerprint(Ns, entries(C), bench::matrixSymbols());
    R.Counters["first_ns"]   = First;
    R.Counters["iterations"] = N;
    return R;
}

}    // namespace

int main(int Argc, char** Argv)
{
    auto const Add = [](DenseMatrix const& A, DenseMatrix const& B, DenseMatrix& C) { add_dense_dense(A, B, C); };
    auto const Mul = [](DenseMatrix const& A, DenseMatrix const& B, DenseMatrix& C) { mul_dense_dense(A, B, C); };
    using bench::MatrixAdd1, bench::MatrixMul1A, bench::MatrixMul1B, bench::MatrixSymbolsA, bench::MatrixSymbolsB;
    // SymEngine's constants are static objects of its library, so the matrices are built when a benchmark runs.
    std::vector<bench::Benchmark> const Benchmarks {
        { "add1", 3000, add1 },
        { "expand1", 60, expand1 },
        { "expand2", 15, expand2 },
        { "expand6", 100, expand6 },
        { "R2", 15, r2 },
        { "R3", 10, r3 },
        { "R5", 1, r5 },
        { "R7", 10000, [](std::int64_t N) { return r7(N, [] { return SymEngine::real_double(0.5); }); } },
        { "R7int", 10000, [](std::int64_t N) { return r7(N, [] { return integer(2); }); } },
        { "S1", 7, s1 },
        { "matrix_add1", 10000, [&](std::int64_t N) { return matrixLoop(N, integerMatrix(MatrixAdd1), integerMatrix(MatrixAdd1), Add); } },
        { "matrix_add2",
          10000,
          [&](std::int64_t N) { return matrixLoop(N, symbolMatrix(MatrixSymbolsA), symbolMatrix(MatrixSymbolsB), Add); } },
        { "matrix_mul1",
          10000,
          [&](std::int64_t N) { return matrixLoop(N, integerMatrix(MatrixMul1A), integerMatrix(MatrixMul1B), Mul); } },
        { "matrix_mul2",
          10000,
          [&](std::int64_t N) { return matrixLoop(N, symbolMatrix(MatrixSymbolsA), symbolMatrix(MatrixSymbolsB), Mul); } },
    };
    return bench::main("symengine", Benchmarks, { Argv, static_cast<std::size_t>(Argc) });
}
