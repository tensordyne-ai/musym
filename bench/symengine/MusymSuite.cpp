// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.
// Portions derived from SymEngine, Copyright (c) 2013-2017 SymEngine Development Team, under the MIT licence:
// ../corpora/licenses/symengine.LICENSE

// musym-suite runs the workloads of SymEngine's benchmarks/ programs with musym, through its public API (`public`) or
// its core (`core`), timing the region the upstream program times (README.md).
//
// musym normalizes on construction and has no expand: the timed region holds the constructions whose normal form
// SymEngine's `expand` computes, and the operands that upstream builds before its timer are built before ours.

#include <algorithm>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "musym/SymInt.hpp"
#include "musym/core/Expr.hpp"
#include "musym/core/Parse.hpp"

#include "Harness.hpp"

namespace
{

namespace core = musym::core;

/// \brief Summands of a core expression, a nonzero constant included.
/// \throws std::runtime_error for a failed construction: the core returns null where the public API throws.
std::int64_t coreSummands(core::Expr const Value)
{
    if (!Value)
        throw std::runtime_error("a construction failed");
    if (Value->kind() == core::Kinds::Add)
        return static_cast<std::int64_t>(Value->terms().size()) + (Value->value() != 0 ? 1 : 0);
    if (Value->kind() == core::Kinds::Const)
        return Value->value() != 0 ? 1 : 0;
    return 1;
}

__extension__ using UInt128 = unsigned __int128;

std::uint64_t mulMod(std::uint64_t const A, std::uint64_t const B)
{
    return static_cast<std::uint64_t>(static_cast<UInt128>(A) * B % bench::Prime);
}

std::uint64_t reduce(std::int64_t const Value)
{
    auto const Prime = static_cast<std::int64_t>(bench::Prime);
    return static_cast<std::uint64_t>((Value % Prime + Prime) % Prime);
}

/// \brief The value of \p Value modulo \c bench::Prime with every symbol at \c bench::pointValue, or nullopt for a
///        division, a remainder, \c min, \c max or \c abs, which have none.
std::optional<std::string> residue(core::Expr const Value, int const Point)
{
    auto const walk = [&](this auto const& Self, core::Expr const Node) -> std::optional<std::uint64_t>
    {
        switch (Node->kind())
        {
        case core::Kinds::Const: return reduce(Node->value());
        case core::Kinds::Sym: return reduce(bench::pointValue(Node->name(), Point));
        case core::Kinds::Add:
        {
            std::uint64_t Sum = reduce(Node->value());
            for (auto const& [Coefficient, Operand] : Node->terms())
            {
                auto const Summand = Self(Operand);
                if (!Summand)
                    return std::nullopt;
                Sum = (Sum + mulMod(reduce(Coefficient), *Summand)) % bench::Prime;
            }
            return Sum;
        }
        case core::Kinds::Mul:
        {
            std::uint64_t Product = 1;
            for (auto const& [Exponent, Base] : Node->terms())
            {
                auto Factor = Self(Base);
                if (!Factor)
                    return std::nullopt;
                // Normal form: every exponent is at least 1.
                for (auto E = static_cast<std::uint64_t>(Exponent); E > 0; E >>= 1U)
                {
                    if ((E & 1U) != 0)
                        Product = mulMod(Product, *Factor);
                    Factor = mulMod(*Factor, *Factor);
                }
            }
            return Product;
        }
        default: return std::nullopt;
        }
    };
    auto const Result = walk(Value);
    return Result ? std::optional(std::to_string(*Result)) : std::nullopt;
}

/// \brief musym's public API: \c SymInt arithmetic, \c power and \c substitute.
struct Public
{
    using T = musym::SymInt;

    static constexpr std::string_view Engine = "musym";

    static T sym(std::string const& Name) { return T::symbol(Name); }

    static T lit(std::int64_t const Value) { return T { Value }; }

    static T add(T const& A, T const& B) { return A + B; }

    static T sub(T const& A, T const& B) { return A - B; }

    static T mul(T const& A, T const& B) { return A * B; }

    static T neg(T const& A) { return -A; }

    static T pow(T const& A, std::int64_t const K) { return power(A, static_cast<std::uint64_t>(K)); }

    static T subs(T const& Value, T const& Symbol, T const& Replacement)
    {
        return musym::substitute(Value, musym::SymIntSubstitutionMap { { Symbol, Replacement } });
    }

    static bool equal(T const& A, T const& B) { return structurallyEqual(A, B); }

    /// The public API has no order on values; its container of distinct values is a hash set.
    using Set = std::unordered_set<T, musym::SymIntHash, musym::SymIntEqual>;

    /// The fingerprint reads the printed value back into a core expression; the public API does not expose terms.
    static core::Expr core(T const& Value)
    {
        static core::Context Ctx;
        auto const           Parsed = core::parseExpr(Ctx, Value.toString());
        if (!Parsed)
            throw std::runtime_error("the printed result does not parse");
        return *Parsed;
    }

    static void counters(bench::Report&) {}
};

/// \brief musym's core: \c core::Expr in one \c core::Context, without the public layer.
struct Core
{
    using T = core::Expr;

    static constexpr std::string_view Engine = "musym-core";

    static core::Context& ctx()
    {
        static core::Context Ctx;
        return Ctx;
    }

    static T sym(std::string const& Name) { return core::symbol(ctx(), Name); }

    static T lit(std::int64_t const Value) { return core::constant(ctx(), Value); }

    static T add(T A, T B) { return core::add(A, B); }

    static T sub(T A, T B) { return core::sub(A, B); }

    static T mul(T A, T B) { return core::mul(A, B); }

    static T neg(T A) { return core::neg(A); }

    static T pow(T A, std::int64_t const K) { return core::pow(A, K); }

    /// Rebuilds every node that contains \p Symbol, once per node.
    static T subs(T const Value, T const Symbol, T const Replacement)
    {
        std::unordered_map<core::Node const*, T> Done;
        auto const                               walk = [&](this auto const& Self, T const Node) -> T
        {
            if (!Node)
                return Node;
            if (Node == Symbol)
                return Replacement;
            if (Node->kind() == core::Kinds::Const || Node->kind() == core::Kinds::Sym)
                return Node;
            if (auto const It = Done.find(Node.get()); It != Done.end())
                return It->second;
            auto const Result = core::rebuilt(Node, Self);
            Done.emplace(Node.get(), Result);
            return Result;
        };
        return walk(Value);
    }

    static bool equal(T const A, T const B) { return A == B; }

    struct Less
    {
        bool operator()(T const A, T const B) const { return core::compare(A, B) < 0; }
    };

    using Set = std::set<T, Less>;

    static core::Expr core(T const Value) { return Value; }

    static void counters(bench::Report& R) { R.Counters["nodes"] = static_cast<std::int64_t>(ctx().stats().Nodes); }
};

template<typename Api>
bench::Report fingerprint(std::int64_t const Ns, std::vector<typename Api::T> const& Results)
{
    bench::Report R;
    R.PeakRssKb = bench::peakRssKb();
    R.Ns        = Ns;
    std::vector<core::Expr> Cores;
    for (auto const& Result : Results)
    {
        Cores.push_back(Api::core(Result));
        R.Summands += coreSummands(Cores.back());
    }
    for (int p = 0; p < bench::Points; ++p)
    {
        auto& Values = R.Values.emplace_back();
        for (auto const Core : Cores)
            Values.push_back(residue(Core, p));
    }
    Api::counters(R);
    return R;
}

/// add1.cpp: `a += c·x^i` with alternating `c`, for i < N.
template<typename Api>
bench::Report add1(std::int64_t const N)
{
    auto const      X  = Api::sym("x");
    typename Api::T A  = X;
    typename Api::T C  = Api::lit(1);
    auto const      Ns = bench::timeNs(
        [&]
        {
            for (std::int64_t i = 0; i < N; ++i)
            {
                A = Api::add(A, Api::mul(C, Api::pow(X, i)));
                C = Api::mul(C, Api::lit(-1));
            }
        }
    );
    return fingerprint<Api>(Ns, { A });
}

template<typename Api>
typename Api::T sumXyzw()
{
    return Api::add(Api::add(Api::add(Api::sym("x"), Api::sym("y")), Api::sym("z")), Api::sym("w"));
}

/// expand1.cpp: `(x + y + z + w)^n`.
template<typename Api>
bench::Report expand1(std::int64_t const N)
{
    auto const      Sum = sumXyzw<Api>();
    typename Api::T Result;
    auto const      Ns = bench::timeNs([&] { Result = Api::pow(Sum, N); });
    return fingerprint<Api>(Ns, { Result });
}

/// expand2.cpp: `e·(e + w)` for `e = (x + y + z + w)^N`.
template<typename Api>
bench::Report expand2(std::int64_t const N)
{
    auto const      Sum = sumXyzw<Api>();
    auto const      W   = Api::sym("w");
    typename Api::T Result;
    auto const      Ns = bench::timeNs(
        [&]
        {
            auto const E = Api::pow(Sum, N);
            Result       = Api::mul(E, Api::add(E, W));
        }
    );
    return fingerprint<Api>(Ns, { Result });
}

/// expand6.cpp: `(a0 + ... + a(N-1))^2` with `a0 = -(a2 + ... + a(N-1))` substituted.
template<typename Api>
bench::Report expand6(std::int64_t const N)
{
    auto const A0 = Api::sym("a0");
    auto       E  = Api::add(A0, Api::sym("a1"));
    auto       F  = Api::lit(0);
    for (std::int64_t i = 2; i < N; ++i)
    {
        auto const S = Api::sym("a" + std::to_string(i));
        E            = Api::add(E, S);
        F            = Api::add(F, S);
    }
    F = Api::neg(F);
    typename Api::T Squared;
    auto const      Ns = bench::timeNs(
        [&]
        {
            Squared = Api::pow(E, 2);
            E       = Api::subs(Squared, A0, F);
        }
    );
    // Above the expansion budget the square stays a power, which the substitution collapses: the report compares
    // the square's summands to tell that apart from an expansion.
    auto R                              = fingerprint<Api>(Ns, { E });
    R.Counters["intermediate_summands"] = coreSummands(Api::core(Squared));
    return R;
}

/// symbench.cpp R2: the Hermite polynomial `H_n(y)` by its recurrence.
template<typename Api>
typename Api::T hermite(std::int64_t const N, typename Api::T const& Y)
{
    if (N == 1)
        return Api::mul(Y, Api::lit(2));
    if (N == 0)
        return Api::lit(1);
    return Api::sub(
        Api::mul(Api::mul(Api::lit(2), Y), hermite<Api>(N - 1, Y)), Api::mul(Api::lit(2), Api::mul(Api::lit(N - 1), hermite<Api>(N - 2, Y)))
    );
}

template<typename Api>
bench::Report r2(std::int64_t const N)
{
    auto const      Y = Api::sym("y");
    typename Api::T Result;
    auto const      Ns = bench::timeNs([&] { Result = hermite<Api>(N, Y); });
    return fingerprint<Api>(Ns, { Result });
}

/// symbench.cpp R3: N structural equality tests of `x + y + z` with itself.
template<typename Api>
bench::Report r3(std::int64_t const N)
{
    auto const        F = Api::add(Api::sym("x"), Api::add(Api::sym("y"), Api::sym("z")));
    std::vector<bool> Equal;
    Equal.reserve(static_cast<std::size_t>(N));
    auto const Ns = bench::timeNs(
        [&]
        {
            for (std::int64_t i = 0; i < N; ++i)
                Equal.push_back(Api::equal(F, F));
        }
    );
    auto R                   = fingerprint<Api>(Ns, { F });
    R.Counters["count"]      = std::ranges::count(Equal, true);
    R.Counters["iterations"] = N;
    return R;
}

/// symbench.cpp R5: a set of 11 sums built from x, y, z.
template<typename Api>
bench::Report r5(std::int64_t)
{
    std::vector<typename Api::T> V { Api::sym("x"), Api::sym("y"), Api::sym("z") };
    for (std::size_t i = 0; i < 8; ++i)
        V.push_back(Api::add(V[i], Api::add(V[i + 1], V[i + 2])));
    typename Api::Set Set;
    auto const        Ns = bench::timeNs([&] { Set = typename Api::Set(V.begin(), V.end()); });
    auto              R  = fingerprint<Api>(Ns, { V.back() });
    R.Counters["count"]  = static_cast<std::int64_t>(Set.size());
    return R;
}

/// symbench.cpp R7 at the integer point x = 2: N substitutions of x in a degree-24 polynomial. The first substitution's
/// time is also reported as `first_ns`.
template<typename Api>
bench::Report r7int(std::int64_t const N)
{
    auto const X  = Api::sym("x");
    auto const Px = [&](std::int64_t const Exponent) { return Api::pow(X, Exponent); };
    auto const F  = Api::add(
        Px(24),
        Api::add(
            Api::mul(Api::lit(34), Px(12)),
            Api::add(
                Api::mul(Api::lit(45), Px(3)),
                Api::add(Api::mul(Api::lit(9), Px(18)), Api::add(Api::mul(Api::lit(34), Px(10)), Api::mul(Api::lit(32), Px(21))))
            )
        )
    );
    std::vector<typename Api::T> V;
    auto const [Ns, First]   = bench::timeRepeated(N, [&] { V.push_back(Api::subs(F, X, Api::lit(2))); });
    auto R                   = fingerprint<Api>(Ns, { V.back() });
    R.Counters["first_ns"]   = First;
    R.Counters["iterations"] = N;
    return R;
}

/// symbench.cpp S1: `e·(e + 1)` for `e = (x + y + z + 1)^k`.
template<typename Api>
bench::Report s1(std::int64_t const K)
{
    auto const      Sum = Api::add(Api::sym("x"), Api::add(Api::sym("y"), Api::add(Api::sym("z"), Api::lit(1))));
    typename Api::T F;
    auto const      Ns = bench::timeNs(
        [&]
        {
            auto const E = Api::pow(Sum, K);
            F            = Api::mul(E, Api::add(E, Api::lit(1)));
        }
    );
    return fingerprint<Api>(Ns, { F });
}

/// A dense row-major matrix, with SymEngine's add_dense_dense and mul_dense_dense loops.
template<typename Api>
struct Matrix
{
    std::size_t                  Rows = 0, Cols = 0;
    std::vector<typename Api::T> M;

    static void add(Matrix const& A, Matrix const& B, Matrix& C)
    {
        for (std::size_t i = 0; i < A.Rows; ++i)
            for (std::size_t j = 0; j < A.Cols; ++j)
                C.M[i * A.Cols + j] = Api::add(A.M[i * A.Cols + j], B.M[i * A.Cols + j]);
    }

    static void mul(Matrix const& A, Matrix const& B, Matrix& C)
    {
        for (std::size_t r = 0; r < A.Rows; ++r)
            for (std::size_t c = 0; c < B.Cols; ++c)
            {
                C.M[r * B.Cols + c] = Api::lit(0);
                for (std::size_t k = 0; k < A.Cols; ++k)
                    C.M[r * B.Cols + c] = Api::add(C.M[r * B.Cols + c], Api::mul(A.M[r * A.Cols + k], B.M[k * B.Cols + c]));
            }
    }
};

template<typename Api>
Matrix<Api> integerMatrix(std::array<int, 16> const& Values)
{
    Matrix<Api> Result { 4, 4, {} };
    for (int const V : Values)
        Result.M.push_back(Api::lit(V));
    return Result;
}

template<typename Api>
Matrix<Api> symbolMatrix(std::array<char const*, 9> const& Names)
{
    Matrix<Api> Result { 3, 3, {} };
    for (char const* Name : Names)
        Result.M.push_back(Api::sym(Name));
    return Result;
}

/// matrix_add1/2.cpp and matrix_mul1/2.cpp: N additions or products of two dense matrices into a third. The first
/// iteration's time is also reported as `first_ns`.
template<typename Api, typename Op>
bench::Report matrixLoop(std::int64_t const N, Matrix<Api> const& A, Matrix<Api> const& B, Op const& Operation)
{
    Matrix<Api> C { A.Rows, B.Cols, std::vector<typename Api::T>(A.Rows * B.Cols) };
    auto const [Ns, First]   = bench::timeRepeated(N, [&] { Operation(A, B, C); });
    auto R                   = fingerprint<Api>(Ns, C.M);
    R.Counters["first_ns"]   = First;
    R.Counters["iterations"] = N;
    return R;
}

template<typename Api>
std::vector<bench::Benchmark> benchmarks()
{
    using bench::MatrixAdd1, bench::MatrixMul1A, bench::MatrixMul1B, bench::MatrixSymbolsA, bench::MatrixSymbolsB;
    return {
        { "add1", 3000, add1<Api> },
        { "expand1", 60, expand1<Api> },
        { "expand2", 15, expand2<Api> },
        { "expand6", 100, expand6<Api> },
        { "R2", 15, r2<Api> },
        { "R3", 10, r3<Api> },
        { "R5", 1, r5<Api> },
        { "R7int", 10000, r7int<Api> },
        { "S1", 7, s1<Api> },
        { "matrix_add1",
          10000,
          [](std::int64_t N)
          { return matrixLoop<Api>(N, integerMatrix<Api>(MatrixAdd1), integerMatrix<Api>(MatrixAdd1), Matrix<Api>::add); } },
        { "matrix_add2",
          10000,
          [](std::int64_t N)
          { return matrixLoop<Api>(N, symbolMatrix<Api>(MatrixSymbolsA), symbolMatrix<Api>(MatrixSymbolsB), Matrix<Api>::add); } },
        { "matrix_mul1",
          10000,
          [](std::int64_t N)
          { return matrixLoop<Api>(N, integerMatrix<Api>(MatrixMul1A), integerMatrix<Api>(MatrixMul1B), Matrix<Api>::mul); } },
        { "matrix_mul2",
          10000,
          [](std::int64_t N)
          { return matrixLoop<Api>(N, symbolMatrix<Api>(MatrixSymbolsA), symbolMatrix<Api>(MatrixSymbolsB), Matrix<Api>::mul); } },
    };
}

}    // namespace

int main(int Argc, char** Argv)
{
    std::span<char* const> const Args(Argv, static_cast<std::size_t>(Argc));
    std::string_view const       Api = Args.size() > 1 ? Args[1] : "";
    if (Api == "public")
        return bench::main(Public::Engine, benchmarks<Public>(), Args.subspan(1));
    if (Api == "core")
        return bench::main(Core::Engine, benchmarks<Core>(), Args.subspan(1));
    std::fputs("usage: musym-suite public|core BENCHMARK [SIZE] | musym-suite public|core list\n", stderr);
    return 2;
}
