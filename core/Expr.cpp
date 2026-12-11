// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/core/Expr.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>

#include "musym/core/Fold.hpp"

#include "Internal.hpp"

namespace musym::core
{
using namespace detail;

namespace
{

std::size_t combine(std::size_t Seed, std::size_t const Value)
{
    Seed ^= Value + GoldenRatio64 + (Seed << 6U) + (Seed >> 2U);
    return Seed;
}

/// \brief Whether \p A and \p B have the same kind, value, name, coefficients and operand pointers.
bool isShallowEqual(Node const& A, Node const& B) noexcept
{
    if (A.kind() != B.kind() || A.value() != B.value() || A.name() != B.name())
        return false;
    auto const TermsA = A.terms();
    auto const TermsB = B.terms();
    if (TermsA.size() != TermsB.size() || A.args().size() != B.args().size())
        return false;
    for (std::size_t i = 0; i < TermsA.size(); ++i)
        if (TermsA[i].Coefficient != TermsB[i].Coefficient || TermsA[i].Operand != TermsB[i].Operand)
            return false;
    return std::ranges::equal(A.args(), B.args());
}

/// \brief Interned nodes indexed by shallow structure in an open-addressed table.
/// \details The table size is a power of two, and at most half the slots are occupied. Each slot stores the node's hash
/// so probes read nodes only for matching hashes. Nodes are never removed.
class NodeSet
{
public:
    /// \brief The node equal to \p Key, or null.
    Node const* find(Node const& Key) const
    {
        if (mSlots.empty())
            return nullptr;
        for (auto i = indexOf(Key.hash());; i = (i + 1) & (mSlots.size() - 1))
        {
            auto const& S = mSlots[i];
            // A free slot means the key is absent. This holds only because no node is removed: removing one would
            // leave a free slot in front of the nodes that were placed past it.
            if (S.Stored == nullptr)
                return nullptr;
            if (S.Hash == Key.hash() && isShallowEqual(*S.Stored, Key))
                return S.Stored;
        }
    }

    /// \brief Inserts \p N; no node in the set may be shallow-equal to it.
    void insert(Node const* const N)
    {
        if (2 * (mCount + 1) > mSlots.size())    // at most half full
        {
            auto const OldSlots = std::exchange(mSlots, std::vector<Slot>(std::max(InitialCapacity, 2 * mSlots.size())));
            for (auto const& S : OldSlots)
                if (S.Stored != nullptr)
                    place(S);
        }
        place(Slot { N->hash(), N });
        ++mCount;
    }

private:
    /// Initial slot count per shard; a context may have only a few nodes in each shard.
    static constexpr std::size_t InitialCapacity = 8;

    struct Slot
    {
        std::size_t Hash   = 0;
        Node const* Stored = nullptr;
    };

    /// \brief Computes the first probe index using the splitmix64 finalizer.
    /// \details Mixing distributes hashes within a shard across the table after shard selection groups them by hash bits.
    std::size_t indexOf(std::size_t Hash) const
    {
        Hash ^= Hash >> 30U;
        Hash *= 0xbf58476d1ce4e5b9ULL;
        Hash ^= Hash >> 27U;
        Hash *= 0x94d049bb133111ebULL;
        Hash ^= Hash >> 31U;
        return Hash & (mSlots.size() - 1);
    }

    void place(Slot const& S)
    {
        auto i = indexOf(S.Hash);
        while (mSlots[i].Stored != nullptr)
            i = (i + 1) & (mSlots.size() - 1);
        mSlots[i] = S;
    }

    std::vector<Slot> mSlots;
    std::size_t       mCount = 0;
};

/// \brief Whether every operand belongs to \p Ctx.
[[maybe_unused]] bool hasSameContext(Context const& Ctx, std::span<Expr const> const Operands)
{
    return std::ranges::all_of(Operands, [&](Expr const E) { return &E->context() == &Ctx; });
}

[[maybe_unused]] bool hasSameContext(Context const& Ctx, std::span<Term const> const Operands)
{
    return std::ranges::all_of(Operands, [&](Term const& T) { return &T.Operand->context() == &Ctx; });
}

/// \brief The first invariant of the normal form (listed in Expr.hpp) that \p N breaks, or empty.
/// \details Checks \p N against its operands only; it builds no node.
[[maybe_unused]] std::string_view violation(Node const& N)
{
    auto const Min64          = std::numeric_limits<std::int64_t>::min();
    auto const sameLinearForm = [](std::vector<Term> const& A, std::vector<Term> const& B)
    {
        return std::ranges::equal(
            A, B, [](Term const& X, Term const& Y) { return X.Coefficient == Y.Coefficient && X.Operand == Y.Operand; }
        );
    };
    if (std::ranges::any_of(N.terms(), [](Term const& T) { return !T.Operand; })
        || std::ranges::any_of(N.args(), [](Expr const A) { return !A; }))
        return "a null operand";
    switch (N.kind())
    {
    case Kinds::Const: return N.value() == Min64 ? "a literal is INT64_MIN" : "";
    case Kinds::Sym: return "";
    case Kinds::Add:
    {
        auto const Terms = N.terms();
        if (Terms.empty() || (Terms.size() == 1 && Terms[0].Coefficient == 1 && N.value() == 0))
            return "a sum of fewer than one term with a coefficient or constant";
        if (N.value() == Min64)
            return "a sum's constant is INT64_MIN";
        for (std::size_t i = 0; i < Terms.size(); ++i)
        {
            auto const& T = Terms[i];
            if (T.Coefficient == 0 || T.Coefficient == Min64)
                return "a summand's coefficient is 0 or INT64_MIN";
            if (T.Operand->kind() == Kinds::Const || T.Operand->kind() == Kinds::Add)
                return "a summand is a literal or a sum";
            if (i > 0 && compare(Terms[i - 1].Operand, T.Operand) >= 0)
                return "summands out of structural order";
            if (T.Operand->kind() == Kinds::ExactDiv)
            {
                if (T.Coefficient != 1)
                    return "an exact division with a coefficient";
                for (std::size_t j = 0; j < i; ++j)
                    if (Terms[j].Operand->kind() == Kinds::ExactDiv && Terms[j].Operand->args()[1] == T.Operand->args()[1])
                        return "two exact divisions by one divisor";
            }
        }
        return "";
    }
    case Kinds::Mul:
    {
        auto const Factors = N.terms();
        if (Factors.empty() || (Factors.size() == 1 && Factors[0].Coefficient == 1))
            return "a product of fewer than two factors";
        for (std::size_t i = 0; i < Factors.size(); ++i)
        {
            auto const& F = Factors[i];
            if (F.Coefficient < 1)
                return "an exponent below 1";
            auto const Base = F.Operand->kind();
            if (Base == Kinds::Const || Base == Kinds::Mul || Base == Kinds::ExactDiv)
                return "a factor is a literal, a product or an exact division";
            if (Base == Kinds::Add && F.Operand->terms().size() == 1 && F.Operand->value() == 0)
                return "a factor is a scaled term";
            if (i > 0 && compare(Factors[i - 1].Operand, F.Operand) >= 0)
                return "factors out of structural order";
        }
        return "";
    }
    case Kinds::FloorDiv:
    case Kinds::CeilDiv:
    case Kinds::TruncDiv:
    case Kinds::Mod:
    case Kinds::ExactDiv:
    {
        if (N.args().size() != 2)
            return "a division without two operands";
        auto const C = literal(N.args()[1]).value_or(0);
        if (C == 0)
            return "";
        if (C < 2)
            return "a division by a literal below 2";
        auto const L = linearOf(N.args()[0]);
        if (L.Terms.empty() && N.kind() != Kinds::ExactDiv)
            return "a division of a literal by a literal";
        if (N.kind() == Kinds::TruncDiv)
            return "";
        if (L.Constant < 0 || L.Constant >= C)
            return "a dividend's constant outside [0, divisor)";
        auto Gcd = std::gcd(C, L.Constant);
        for (auto const& T : L.Terms)
        {
            if (T.Coefficient % C == 0)
                return "a dividend summand that the divisor divides";
            Gcd = std::gcd(Gcd, T.Coefficient);
        }
        if (Gcd > 1)
            return "a common factor of the dividend and the divisor";
        if (L.Terms.size() != 1 || L.Terms[0].Coefficient != 1 || L.Constant != 0)
            return "";
        // The nested rules: floor(floor(x/d)/c), ceiling(ceiling(x/d)/c), floor or ceiling of x/d, (x/d)/c, and
        // mod(mod(x, d), c) for c dividing d.
        auto const Sole = L.Terms[0].Operand;
        if (Sole->args().size() != 2)
            return "";
        auto const D = literal(Sole->args()[1]).value_or(0);
        if (D <= 0)
            return "";
        // A nested rule whose combined divisor d·c leaves int64 does not apply.
        bool const Nested = N.kind() == Kinds::Mod ? Sole->kind() == Kinds::Mod && D % C == 0
                                                   : (Sole->kind() == N.kind() || Sole->kind() == Kinds::ExactDiv) && timesOpt(D, C);
        return Nested ? "a division of a division by literals" : "";
    }
    case Kinds::Min:
    case Kinds::Max:
    {
        auto const Args = N.args();
        if (Args.size() < 2)
            return "a min or max of fewer than two arguments";
        std::vector<Linear> Forms;
        for (std::size_t i = 0; i < Args.size(); ++i)
        {
            if (Args[i]->kind() == N.kind())
                return "a nested min or max of the same kind";
            if (i > 0 && compare(Args[i - 1], Args[i]) >= 0)
                return "arguments out of structural order";
            Forms.push_back(linearOf(Args[i]));
            for (std::size_t j = 0; j < i; ++j)
                if (sameLinearForm(Forms[j].Terms, Forms[i].Terms))
                    return "two arguments that differ by a literal";
        }
        auto const common = [&](Term const& T)
        {
            return std::ranges::all_of(
                Forms,
                [&](Linear const& F)
                {
                    return std::ranges::any_of(
                        F.Terms, [&](Term const& U) { return U.Operand == T.Operand && U.Coefficient == T.Coefficient; }
                    );
                }
            );
        };
        return std::ranges::any_of(Forms.front().Terms, common) ? "a summand common to every argument" : "";
    }
    case Kinds::Abs:
    {
        if (N.args().size() != 1)
            return "an abs without one operand";
        auto const L = linearOf(N.args()[0]);
        if (L.Terms.empty() || N.args()[0]->kind() == Kinds::Abs || L.Terms.front().Coefficient < 0)
            return "an abs of a literal, of an abs, or with a negative first coefficient";
        return "";
    }
    }
    return "an unknown kind";
}

}    // namespace

/// \brief Interns structurally equal nodes and owns them for the lifetime of the context.
/// \details Nodes are assigned to shards by hash, each with its own mutex. Equal nodes have equal hashes and use the same shard.
class Context::Interner final : detail::Pinned
{
public:
    /// \brief The node of a literal \p Value whose slot is filled, found without a lock; null for any other node.
    Node const* knownLiteral(Kinds const Kind, std::int64_t const Value)
    {
        auto const* const Slot = literalSlot(Kind, Value);
        return Slot != nullptr ? Slot->load(std::memory_order_acquire) : nullptr;
    }

    Expr intern(Node Candidate)
    {
        auto&                 S = shardOf(Candidate.hash());
        std::lock_guard const Lock { S.Mutex };
        // The node and its literal slot are populated under the same mutex.
        if (auto const* const Found = S.Nodes.find(Candidate))
            return Expr { Found };
#ifndef NDEBUG
        if (auto const Broken = violation(Candidate); !Broken.empty())
        {
            std::fprintf(stderr, "musym::core: a new node breaks the normal form: %.*s\n", static_cast<int>(Broken.size()), Broken.data());
            std::abort();
        }
#endif
        auto const& Stored = S.Storage.emplace_back(std::move(Candidate));
        S.Nodes.insert(&Stored);
        if (auto* const Slot = literalSlot(Stored.kind(), Stored.value()))
            Slot->store(&Stored, std::memory_order_release);
        return Expr { &Stored };
    }

    /// \brief The interned node equal to \p Candidate, or null.
    Node const* find(Node const& Candidate)
    {
        auto&                 S = shardOf(Candidate.hash());
        std::lock_guard const Lock { S.Mutex };
        return S.Nodes.find(Candidate);
    }

    InternerStats stats() const
    {
        InternerStats Stats;
        for (auto const& S : mShards)
        {
            std::lock_guard const Lock { S.Mutex };
            Stats.Nodes += S.Storage.size();
        }
        return Stats;
    }

private:
    static constexpr std::int64_t MinSlotLiteral = -64;
    static constexpr std::int64_t MaxSlotLiteral = 1024;

    /// \brief The lock-free slot for a literal in [MinSlotLiteral, MaxSlotLiteral], or null for other nodes.
    std::atomic<Node const*>* literalSlot(Kinds const Kind, std::int64_t const Value)
    {
        if (Kind != Kinds::Const || Value < MinSlotLiteral || Value > MaxSlotLiteral)
            return nullptr;
        return &mLiterals[static_cast<std::size_t>(Value - MinSlotLiteral)];
    }

    std::array<std::atomic<Node const*>, MaxSlotLiteral - MinSlotLiteral + 1> mLiterals {};

    static constexpr std::size_t ShardBits = 6;

    /// \brief One hash shard of the interner, protected by its own mutex.
    struct alignas(ShardAlignment) Shard
    {
        mutable std::mutex Mutex;
        std::deque<Node>   Storage;
        NodeSet            Nodes;
    };

    static_assert(sizeof(std::size_t) == 8, "shardOf takes the top bits of a 64-bit hash");

    /// \brief Select a shard using the high bits of the mixed hash, preserving hash-set bucket spread.
    Shard& shardOf(std::size_t const Hash) { return mShards[(Hash * GoldenRatio64) >> (64U - ShardBits)]; }

    std::array<Shard, std::size_t { 1 } << ShardBits> mShards;
};

Context::Context() : mInterner(std::make_unique<Interner>())
{
}

Context::~Context() = default;

InternerStats Context::stats() const
{
    return mInterner->stats();
}

/// \brief The only creator of nodes: it holds the key to \c Node's constructor and reaches the context's interner.
struct detail::Builder
{
    static Expr intern(Context& Ctx, Kinds Kind, std::int64_t Value, std::string Name, std::vector<Term> Terms, std::vector<Expr> Args)
    {
        // Reuse an interned literal without constructing a candidate.
        if (auto const* const Known = Ctx.mInterner->knownLiteral(Kind, Value))
            return Expr { Known };
        Node Candidate { Node::Key {}, Ctx, Kind, Value, std::move(Name), std::move(Terms), std::move(Args) };
        if (Candidate.depth() > MaxDepth)
            return Expr {};
        return Ctx.mInterner->intern(std::move(Candidate));
    }

    static Expr find(Context& Ctx, Kinds Kind, std::vector<Term> Terms)
    {
        Node const Candidate { Node::Key {}, Ctx, Kind, 0, {}, std::move(Terms), {} };
        return Expr { Ctx.mInterner->find(Candidate) };
    }
};

namespace
{

Expr intern(Context& Ctx, Kinds Kind, std::int64_t Value, std::string Name, std::vector<Term> Terms, std::vector<Expr> Args)
{
    return detail::Builder::intern(Ctx, Kind, Value, std::move(Name), std::move(Terms), std::move(Args));
}

Expr intern(Context& Ctx, Kinds Kind, std::vector<Expr> Args)
{
    return intern(Ctx, Kind, 0, {}, {}, std::move(Args));
}

/// \brief The interned node of \p Kind with the terms \p Terms, or null when \p Ctx has none; interns nothing.
Expr findInterned(Context& Ctx, Kinds Kind, std::vector<Term> Terms)
{
    return detail::Builder::find(Ctx, Kind, std::move(Terms));
}

/// \brief Adds \p B to \p A; false when the sum leaves 128 bits.
bool accumulate(Int128& A, Int128 const B)
{
    return !__builtin_add_overflow(A, B, &A);
}

/// \brief \p Value as an int64 in the symmetric range, or \c nullopt outside it.
OptInt narrowed(Int128 const Value)
{
    if (Value < -std::numeric_limits<std::int64_t>::max() || Value > std::numeric_limits<std::int64_t>::max())
        return std::nullopt;
    return static_cast<std::int64_t>(Value);
}

bool lessByOperand(Term const& A, Term const& B)
{
    return compare(A.Operand, B.Operand) < 0;
}

/// \brief The divisor of \p E when it is a floor or ceiling division of \p Kind by a positive literal.
OptInt positiveLiteralDivisor(Expr const E, Kinds const Kind)
{
    if (E->kind() != Kind)
        return std::nullopt;
    auto const Divisor = literal(E->args()[1]);
    return Divisor && *Divisor > 0 ? Divisor : std::nullopt;
}

/// \brief `Dividend = Divisor·Quotient + Rest`, splitting off the terms whose coefficients \p Divisor divides and the
///        floor quotient of the constant, so that `Rest.Constant` lies in [0, Divisor).
struct Split
{
    Linear Quotient;
    Linear Rest;
};

Split splitMultiples(Linear const& Dividend, std::int64_t const Divisor)
{
    Split Result;
    for (auto const& T : Dividend.Terms)
        if (T.Coefficient % Divisor == 0)
            Result.Quotient.Terms.push_back(Term { T.Coefficient / Divisor, T.Operand });
        else
            Result.Rest.Terms.push_back(T);
    Result.Quotient.Constant = floorDivide(Dividend.Constant, Divisor);
    // The remainder lies in [0, divisor), so modular (unsigned) arithmetic gives it exactly where the product overflows.
    Result.Rest.Constant = static_cast<std::int64_t>(
        static_cast<std::uint64_t>(Dividend.Constant)
        - static_cast<std::uint64_t>(Result.Quotient.Constant) * static_cast<std::uint64_t>(Divisor)
    );
    return Result;
}

/// \brief Divides \p Rest and \p Divisor by the gcd of the divisor, the constant and every coefficient.
/// \return The gcd divided out, 1 when there is none.
std::int64_t reduceByGcd(Linear& Rest, std::int64_t& Divisor)
{
    auto Gcd = std::gcd(Divisor, Rest.Constant);
    for (auto const& T : Rest.Terms)
        Gcd = std::gcd(Gcd, T.Coefficient);
    if (Gcd <= 1)
        return 1;
    for (auto& T : Rest.Terms)
        T.Coefficient /= Gcd;
    Rest.Constant /= Gcd;
    Divisor /= Gcd;
    return Gcd;
}

/// \brief A dividend split into `Divisor·Quotient + Rest`.
struct MultiplesOfDivisor
{
    std::vector<Term> Quotient;
    Linear            Rest;
};

/// \brief Extract `j·y - j·mod(y, d)` as `(j·d/c)·floordiv(y, d)` when c divides d; nullopt if none match.
/// \details `add` keeps `y - mod(y, d)`, which equals `d·floordiv(y, d)`, as written.
std::optional<MultiplesOfDivisor> extractFloorMultiples(Linear const& Dividend, std::int64_t const C)
{
    if (std::ranges::none_of(Dividend.Terms, [](Term const& T) { return T.Operand->kind() == Kinds::Mod; }))
        return std::nullopt;
    MultiplesOfDivisor Result { {}, Dividend };
    for (auto const& T : Dividend.Terms)
    {
        auto const D = positiveLiteralDivisor(T.Operand, Kinds::Mod).value_or(0);
        if (D == 0 || D % C != 0)
            continue;
        auto const J                   = -T.Coefficient;
        auto const Y                   = linearOf(T.Operand->args()[0]);
        auto&      Rest                = Result.Rest;
        auto const indexOf             = [&](Expr const Operand) { return std::ranges::find(Rest.Terms, Operand, &Term::Operand); };
        auto const QuotientCoefficient = timesOpt(J, D / C);
        auto const Constant            = minusOpt(Rest.Constant, timesOpt(J, Y.Constant));
        bool const Present             = indexOf(T.Operand) != Rest.Terms.end()
                                         && std::ranges::all_of(
                                             Y.Terms,
                                             [&](Term const& Part)
                                             {
                                     auto const It = indexOf(Part.Operand);
                                     return It != Rest.Terms.end() && It->Coefficient == timesOpt(J, Part.Coefficient);
                                             }
                                         );
        if (!QuotientCoefficient || !Constant || !Present)
            continue;
        std::erase_if(
            Rest.Terms,
            [&](Term const& Other)
            { return Other.Operand == T.Operand || std::ranges::find(Y.Terms, Other.Operand, &Term::Operand) != Y.Terms.end(); }
        );
        Rest.Constant = *Constant;
        Result.Quotient.push_back(Term { *QuotientCoefficient, floorDiv(T.Operand->args()[0], T.Operand->args()[1]) });
    }
    if (Result.Quotient.empty())
        return std::nullopt;
    return Result;
}

Expr fromLinear(Context& Ctx, Linear const& L)
{
    return add(Ctx, L.Terms, L.Constant);
}

/// \brief \p Rest as a node: \p Dividend itself when \c splitMultiples split nothing off into \p Quotient and
///        \c reduceByGcd divided nothing out (\p Gcd is 1).
/// \details Rebuilding a node returns it, so reusing the dividend gives the node \c fromLinear would.
Expr restNode(Context& Ctx, Expr const Dividend, Linear const& Quotient, Linear const& Rest, std::int64_t const Gcd)
{
    if (Quotient.Terms.empty() && Quotient.Constant == 0 && Gcd == 1)
        return Dividend;
    return fromLinear(Ctx, Rest);
}

/// \brief Whether construction kept the coefficients and constant of \p L.
bool hasLinearForm(Expr const Value, Linear const& L)
{
    if (Value->kind() == Kinds::Const)
        return L.Terms.empty() && Value->value() == L.Constant;
    if (Value->kind() != Kinds::Add)
        return L.Constant == 0 && L.Terms.size() == 1 && L.Terms.front().Coefficient == 1 && L.Terms.front().Operand == Value;
    return Value->value() == L.Constant
           && std::ranges::equal(
               Value->terms(),
               L.Terms,
               [](Term const& A, Term const& B) { return A.Coefficient == B.Coefficient && A.Operand == B.Operand; }
           );
}

/// \brief The single term of `Σ Terms + Constant` when it is `1·Term` with no constant.
std::optional<Expr> soleTerm(std::span<Term const> const Terms, std::int64_t const Constant)
{
    if (Terms.size() == 1 && Terms.front().Coefficient == 1 && Constant == 0)
        return Terms.front().Operand;
    return std::nullopt;
}

/// \brief `Coefficient · Π factor^exponent`.
struct Monomial
{
    std::int64_t      Coefficient;
    std::vector<Term> Factors;
};

std::optional<Monomial> monomialOf(Expr const E)
{
    switch (E->kind())
    {
    case Kinds::Const: return Monomial { E->value(), {} };
    case Kinds::Add:
        if (E->terms().size() == 1 && E->value() == 0)
            return Monomial { E->terms().front().Coefficient, factorsOf(E->terms().front().Operand) };
        return std::nullopt;
    default: return Monomial { 1, factorsOf(E) };
    }
}

/// \brief `T / D` when the monomial \p D divides the summand \p T: its coefficient and each of its factors.
std::optional<Term> monomialQuotient(Context& Ctx, Term const& T, Monomial const& D)
{
    if (T.Coefficient % D.Coefficient != 0)
        return std::nullopt;
    auto Factors = factorsOf(T.Operand);
    for (auto const& F : D.Factors)
    {
        auto const It = std::ranges::find(Factors, F.Operand, &Term::Operand);
        if (It == Factors.end() || It->Coefficient < F.Coefficient)
            return std::nullopt;
        It->Coefficient -= F.Coefficient;
    }
    return Term { T.Coefficient / D.Coefficient, mul(Ctx, Factors) };
}

/// \brief `Dividend / Divisor` for a symbolic \p Divisor, assumed nonzero, when the quotient is a polynomial: \p Divisor
///        is a monomial that divides every term of \p Dividend, or a sum that \p Dividend is a monomial multiple of.
std::optional<Expr> exactQuotient(Expr const Dividend, Expr const Divisor)
{
    if (!Dividend)
        return std::nullopt;
    auto& Ctx = Dividend->context();
    if (literal(Dividend) == 0)
        return constant(Ctx, 0);
    auto const L = linearOf(Dividend);
    auto const D = monomialOf(Divisor);
    if (!D.has_value())
    {
        // `q·t` for the leading divisor term t is a dividend term, so each dividend term divisible by t gives a
        // candidate q. Verify q·Divisor == Dividend; a nonzero divisor has a unique quotient.
        auto const& Leading         = Divisor->terms().front();
        auto const  LeadingMonomial = Monomial { Leading.Coefficient, factorsOf(Leading.Operand) };
        for (auto const& T : L.Terms)
            if (auto const Q = monomialQuotient(Ctx, T, LeadingMonomial))
                if (auto const Candidate = scale(Q->Coefficient, Q->Operand); mul(Candidate, Divisor) == Dividend)
                    return Candidate;
        return std::nullopt;
    }
    if (D->Factors.empty() || D->Coefficient == 0 || L.Constant != 0)
        return std::nullopt;
    std::vector<Term> Quotient;
    for (auto const& T : L.Terms)
    {
        auto Q = monomialQuotient(Ctx, T, *D);
        if (!Q)
            return std::nullopt;
        Quotient.push_back(*Q);
    }
    return add(Ctx, Quotient, 0);
}

/// \brief Return coefficients a and b when `Dividend = a·M` and `Divisor = b·M` share a symbolic monomial M.
/// \details A nonzero divisor implies M is nonzero, so the quotient is a/b wherever it is defined.
std::optional<std::pair<std::int64_t, std::int64_t>> commonMonomialRatio(Expr const Dividend, Expr const Divisor)
{
    auto const A = monomialOf(Dividend);
    auto const B = monomialOf(Divisor);
    if (!A || !B || A->Factors.empty() || B->Coefficient == 0 || A->Factors.size() != B->Factors.size())
        return std::nullopt;
    for (std::size_t i = 0; i < A->Factors.size(); ++i)
        if (A->Factors[i].Operand != B->Factors[i].Operand || A->Factors[i].Coefficient != B->Factors[i].Coefficient)
            return std::nullopt;
    return std::pair { A->Coefficient, B->Coefficient };
}

/// \brief A dividend and divisor after cancelling their common integer factor.
struct ReducedDivision
{
    Expr         Dividend;
    Expr         Divisor;
    std::int64_t Factor;
};

/// \brief Divide \p Dividend and \p Divisor by the greatest common divisor g of their coefficients and constants.
/// \details Return nullopt if g <= 1.
/// `(g·a)/(g·b) = a/b` as rationals, and `g·b` is zero exactly where `b` is.
std::optional<ReducedDivision> cancelCommonFactor(Expr const Dividend, Expr const Divisor)
{
    auto A   = linearOf(Dividend);
    auto B   = linearOf(Divisor);
    auto Gcd = std::gcd(A.Constant, B.Constant);
    for (auto const* L : { &A, &B })
        for (auto const& T : L->Terms)
            Gcd = std::gcd(Gcd, T.Coefficient);
    if (Gcd <= 1)
        return std::nullopt;
    for (auto* L : { &A, &B })
    {
        for (auto& T : L->Terms)
            T.Coefficient /= Gcd;
        L->Constant /= Gcd;
    }
    auto& Ctx = Dividend->context();
    return ReducedDivision { fromLinear(Ctx, A), fromLinear(Ctx, B), Gcd };
}

/// \brief Who builds a product.
enum class ProductSources : std::uint8_t
{
    /// A caller of the public constructors.
    Caller,
    /// The expansion of an enclosing product, which multiplies pairs of summands.
    Expansion,
};

/// \brief `Π base^exponent` built by \p Source.
Expr mul(Context& Ctx, std::span<Term const> Factors, ProductSources Source);

/// \brief `A·S` with the product distributed over the terms of the sum \p S; null when a coefficient leaves int64.
Expr distribute(Expr const A, Expr const S)
{
    auto&             Ctx        = A->context();
    auto const        FactorForm = linearOf(A);
    auto const        SumForm    = linearOf(S);
    std::vector<Term> Terms;
    // A coefficient that leaves int64 becomes a null summand, which makes the sum null.
    auto const push = [&](OptInt const Coefficient, Expr const Operand)
    { Terms.push_back(Term { Coefficient.value_or(0), Coefficient ? Operand : Expr {} }); };
    for (auto const& T : FactorForm.Terms)
    {
        for (auto const& U : SumForm.Terms)
        {
            Term const Pair[] = { Term { 1, T.Operand }, Term { 1, U.Operand } };
            push(timesOpt(T.Coefficient, U.Coefficient), mul(Ctx, Pair, ProductSources::Expansion));
        }
        push(timesOpt(T.Coefficient, SumForm.Constant), T.Operand);
    }
    for (auto const& U : SumForm.Terms)
        push(timesOpt(FactorForm.Constant, U.Coefficient), U.Operand);
    auto const Constant = timesOpt(FactorForm.Constant, SumForm.Constant);
    return Constant ? add(Ctx, Terms, *Constant) : Expr {};
}

// Addend + ResultCoefficient·result, where result comes from normalizing the rebuilt division.
struct DeferredSum
{
    Linear       Addend;
    std::int64_t ResultCoefficient = 1;
};

struct DivisionContinuation
{
    std::optional<DeferredSum> ResultSum;
    Expr                       Dividend;
    Expr                       Divisor;
};

using DivisionStep = std::variant<Expr, DivisionContinuation>;

/// \brief Runs division passes, then applies deferred sums from innermost to outermost.
/// \details Rebuilding can leave the expression depth unchanged, so the number of passes can exceed that depth.
template<typename PassFn>
Expr runDivisionPasses(Expr Dividend, Expr Divisor, PassFn const& Normalize)
{
    std::vector<DeferredSum> DeferredSums;
    while (true)
    {
        auto Step = Normalize(Dividend, Divisor);
        if (auto const* Result = std::get_if<Expr>(&Step))
        {
            auto Value = *Result;
            // Every continuation supplies a non-null divisor in the same context as the deferred sums.
            for (auto Sum = DeferredSums.rbegin(); Sum != DeferredSums.rend(); ++Sum)
            {
                Sum->Addend.Terms.push_back(Term { Sum->ResultCoefficient, Value });
                Value = fromLinear(Divisor->context(), Sum->Addend);
            }
            return Value;
        }
        auto& Continuation = std::get<DivisionContinuation>(Step);
        if (Continuation.ResultSum)
            DeferredSums.push_back(std::move(*Continuation.ResultSum));
        Dividend = Continuation.Dividend;
        Divisor  = Continuation.Divisor;
    }
}

/// \brief Splits off the summands of \p Dividend that are multiples of the symbolic \p Divisor: their quotients and
///        the rest.
MultiplesOfDivisor symbolicMultiples(Expr const Dividend, Expr const Divisor)
{
    MultiplesOfDivisor Result;
    auto const         L = linearOf(Dividend);
    Result.Rest.Constant = L.Constant;
    for (auto const& T : L.Terms)
        if (auto const Q = exactQuotient(scale(T.Coefficient, T.Operand), Divisor))
            Result.Quotient.push_back(Term { 1, *Q });
        else
            Result.Rest.Terms.push_back(T);
    return Result;
}

Expr minOrMax(Kinds Kind, std::span<Expr const> Args);

/// \brief The min or max of \p Args, or fewer arguments to normalize again.
std::variant<Expr, std::vector<Expr>> minOrMaxRound(Kinds const Kind, std::span<Expr const> const Args)
{
    if (Args.empty() || std::ranges::any_of(Args, [](Expr const A) { return !A; }))
        return Expr {};
    assert(hasSameContext(Args.front()->context(), Args) && "operands from two contexts");
    auto&             Ctx   = Args.front()->context();
    bool const        IsMin = Kind == Kinds::Min;
    std::vector<Expr> Flat;
    for (auto const A : Args)
        if (A->kind() == Kind)
            Flat.insert(Flat.end(), A->args().begin(), A->args().end());
        else
            Flat.push_back(A);

    // min(a + s, b + s) = s + min(a, b): pull out the summands every argument has.
    if (Flat.size() > 1)
    {
        auto Common = linearOf(Flat.front()).Terms;
        for (std::size_t i = 1; i < Flat.size() && !Common.empty(); ++i)
        {
            Term       Single {};
            auto const Other = linearTermsOf(Flat[i], Single);
            std::erase_if(
                Common,
                [&](Term const& T)
                {
                    auto const It = std::ranges::find(Other, T.Operand, &Term::Operand);
                    return It == Other.end() || It->Coefficient != T.Coefficient;
                }
            );
        }
        if (!Common.empty())
        {
            std::vector<Expr> Reduced;
            for (auto const A : Flat)
            {
                std::vector<Term> Terms { Term { 1, A } };
                for (auto const& T : Common)
                    Terms.push_back(Term { -T.Coefficient, T.Operand });
                Reduced.push_back(add(Ctx, Terms));
            }
            Common.push_back(Term { 1, minOrMax(Kind, Reduced) });
            return add(Ctx, Common);
        }
    }

    // Arguments that differ by a literal: only the least (Min) or greatest (Max) can be the result, so each group of
    // them keeps its member with the least (Min) or greatest (Max) constant.
    std::vector<Expr> Result;
    for (auto const A : Flat)
    {
        Term       Single {};
        auto const Terms = linearTermsOf(A, Single);
        // Compare the terms rather than build a zero-offset base: constructing one can enable a rewrite whose new
        // constant cannot be added back to the original offset.
        auto const It = std::ranges::find_if(
            Result,
            [&](Expr const Member)
            {
                Term MemberSingle {};
                return std::ranges::equal(
                    linearTermsOf(Member, MemberSingle),
                    Terms,
                    [](Term const& X, Term const& Y) { return X.Coefficient == Y.Coefficient && X.Operand == Y.Operand; }
                );
            }
        );
        if (It == Result.end())
            Result.push_back(A);
        else if (IsMin ? linearConstantOf(A) < linearConstantOf(*It) : linearConstantOf(A) > linearConstantOf(*It))
            *It = A;
    }

    // min(a, max(a, b)) = a and max(a, min(a, b)) = a.
    auto const Dual       = IsMin ? Kinds::Max : Kinds::Min;
    auto const isAbsorbed = [&](Expr const A)
    {
        return A->kind() == Dual
               && std::ranges::any_of(A->args(), [&](Expr const Inner) { return std::ranges::find(Result, Inner) != Result.end(); });
    };
    if (std::ranges::any_of(Result, isAbsorbed))
    {
        std::vector<Expr> Unabsorbed;
        for (auto const A : Result)
            if (!isAbsorbed(A))
                Unabsorbed.push_back(A);
        Result = std::move(Unabsorbed);
    }
    // An argument that another one never exceeds (Min) or never falls below (Max) cannot be the result.
    auto const dominated = [&](Expr const A)
    {
        auto const BoundsA = A->bounds();
        return std::ranges::any_of(
            Result,
            [&](Expr const B)
            {
                auto const BoundsB = B->bounds();
                if (B == A)
                    return false;
                return IsMin ? (BoundsB.Upper && BoundsA.Lower && *BoundsB.Upper <= *BoundsA.Lower
                                && !(BoundsA.Upper && BoundsB.Lower && *BoundsA.Upper <= *BoundsB.Lower))
                             : (BoundsB.Lower && BoundsA.Upper && *BoundsB.Lower >= *BoundsA.Upper
                                && !(BoundsA.Lower && BoundsB.Upper && *BoundsA.Lower >= *BoundsB.Upper));
            }
        );
    };
    std::vector<Expr> Kept;
    for (auto const A : Result)
        if (!dominated(A))
            Kept.push_back(A);
    if (Kept.empty())    // every argument has the same single value
        Kept.push_back(Result.front());
    std::ranges::sort(Kept, structurallyLess);
    if (Kept.size() == 1)
        return Kept.front();
    // The remaining arguments can share summands that a dropped one did not have: normalize them again.
    if (Kept.size() < Flat.size())
        return Kept;
    return intern(Ctx, Kind, std::move(Kept));
}

Expr minOrMax(Kinds const Kind, std::span<Expr const> const Args)
{
    auto Round = minOrMaxRound(Kind, Args);
    // Each round has fewer arguments than the one before, so the loop ends.
    while (auto* const Fewer = std::get_if<std::vector<Expr>>(&Round))
    {
        auto const Arguments = std::move(*Fewer);
        Round                = minOrMaxRound(Kind, Arguments);
    }
    return std::get<Expr>(Round);
}

}    // namespace

Node::Node(Key, Context& Owner, Kinds Kind, std::int64_t Value, std::string Name, std::vector<Term> Terms, std::vector<Expr> Args) :
    mContext(&Owner),
    mKind(Kind),
    mDepth(1),
    mHash(0),
    mValue(Value),
    mName(std::move(Name)),
    mTerms(std::move(Terms)),
    mArgs(std::move(Args)),
    mKindsWithin(1U << static_cast<std::uint32_t>(Kind))
{
    static_assert(
        static_cast<std::uint32_t>(Kinds::Abs) < std::numeric_limits<decltype(mKindsWithin)>::digits,
        "mKindsWithin has a bit for every kind, and Abs is the last kind"
    );
    std::size_t Seed = combine(static_cast<std::size_t>(mKind), static_cast<std::size_t>(mValue));
    if (!mName.empty())
        Seed = combine(Seed, std::hash<std::string> {}(mName));
    for (auto const& T : mTerms)
    {
        Seed   = combine(combine(Seed, static_cast<std::size_t>(T.Coefficient)), T.Operand->hash());
        mDepth = std::max(mDepth, T.Operand->depth() + 1);
        mKindsWithin |= T.Operand->mKindsWithin;
    }
    for (auto const A : mArgs)
    {
        Seed   = combine(Seed, A->hash());
        mDepth = std::max(mDepth, A->depth() + 1);
        mKindsWithin |= A->mKindsWithin;
    }
    mHash             = Seed;
    auto const Bounds = structuralBounds(mKind, mValue, mTerms, mArgs, [](Expr const E) { return E->bounds(); });
    mLower            = Bounds.Lower.value_or(0);
    mUpper            = Bounds.Upper.value_or(0);
    mHasLower         = Bounds.Lower.has_value();
    mHasUpper         = Bounds.Upper.has_value();
}

Expr constant(Context& Ctx, std::int64_t const Value)
{
    if (!isRepresentable(Value))
        return Expr {};
    return intern(Ctx, Kinds::Const, Value, {}, {}, {});
}

Expr symbol(Context& Ctx, std::string_view const Name)
{
    auto const letter = [](char const C) { return (C >= 'a' && C <= 'z') || (C >= 'A' && C <= 'Z') || C == '_'; };
    auto const digit  = [](char const C) { return C >= '0' && C <= '9'; };
    if (Name.empty() || !letter(Name.front()) || !std::ranges::all_of(Name, [&](char const C) { return letter(C) || digit(C); }))
        return Expr {};
    return intern(Ctx, Kinds::Sym, 0, std::string(Name), {}, {});
}

namespace
{

/// \brief \p Terms and \p Offset with like terms merged and sorted, or nullopt when an operand is null or a coefficient
///        or the constant leaves the symmetric int64 range.
std::optional<Linear> merged(std::span<Term const> const Terms, std::int64_t const Offset)
{
    // Accumulate in 128 bits, then check int64 after merging. An intermediate 128-bit overflow fails immediately.
    struct WideTerm
    {
        Int128 Coefficient;
        Expr   Operand;
    };

    if (!isRepresentable(Offset) || std::ranges::any_of(Terms, [](Term const& T) { return !T.Operand || !isRepresentable(T.Coefficient); }))
        return std::nullopt;
    Int128      Sum   = Offset;
    std::size_t Count = 0;
    for (auto const& T : Terms)
        Count += T.Operand->kind() == Kinds::Add ? T.Operand->terms().size() : 1;
    // A sum of few terms, the common case, flattens into a buffer on the stack.
    constexpr std::size_t             InlineTerms = 16;
    std::array<WideTerm, InlineTerms> Inline;
    std::vector<WideTerm>             Spilled;
    std::span<WideTerm>               Buffer = Inline;
    if (Count > InlineTerms)
    {
        Spilled.resize(Count);
        Buffer = Spilled;
    }
    std::size_t Flattened = 0;
    for (auto const& T : Terms)
    {
        if (T.Coefficient == 0)
            continue;
        Int128 const Coefficient = T.Coefficient;
        switch (T.Operand->kind())
        {
        case Kinds::Const:
            if (!accumulate(Sum, Coefficient * T.Operand->value()))
                return std::nullopt;
            break;
        case Kinds::Add:
            if (!accumulate(Sum, Coefficient * T.Operand->value()))
                return std::nullopt;
            for (auto const& Inner : T.Operand->terms())
                Buffer[Flattened++] = WideTerm { Coefficient * Inner.Coefficient, Inner.Operand };
            break;
        default: Buffer[Flattened++] = WideTerm { Coefficient, T.Operand }; break;
        }
    }
    auto const Flat = Buffer.first(Flattened);
    std::ranges::sort(Flat, [](WideTerm const& A, WideTerm const& B) { return compare(A.Operand, B.Operand) < 0; });
    // Merge equal operands in place: the first Distinct entries hold one term per operand.
    std::size_t Distinct = 0;
    for (auto const& T : Flat)
    {
        if (Distinct > 0 && Flat[Distinct - 1].Operand == T.Operand)
        {
            if (!accumulate(Flat[Distinct - 1].Coefficient, T.Coefficient))
                return std::nullopt;
        }
        else
            Flat[Distinct++] = T;
    }
    auto const Narrowed = narrowed(Sum);
    if (!Narrowed)
        return std::nullopt;
    std::int64_t const Constant = *Narrowed;
    std::vector<Term>  Merged;
    Merged.reserve(Distinct);
    for (auto const& T : Flat.first(Distinct))
        if (T.Coefficient != 0)
        {
            auto const Coefficient = narrowed(T.Coefficient);
            if (!Coefficient)
                return std::nullopt;
            Merged.push_back(Term { *Coefficient, T.Operand });
        }
    return Linear { Constant, std::move(Merged) };
}

/// \brief The summands after one rule of the normal form for sums, or nullopt when no rule applies.
std::optional<Linear> rewritten(Context& Ctx, Linear const& Sum)
{
    auto const& Merged   = Sum.Terms;
    auto const  Constant = Sum.Constant;
    // Σ k·exactdiv(e, d) = exactdiv(Σ k·e, d) for one divisor d: one exact division per divisor, with coefficient 1, as
    // a product with a literal factor builds it. The combined division is defined wherever every summand was, and
    // possibly more widely.
    for (auto const& T : Merged)
    {
        if (T.Operand->kind() != Kinds::ExactDiv)
            continue;
        auto const sameDivisor = [&](Term const& Other)
        { return Other.Operand->kind() == Kinds::ExactDiv && Other.Operand->args()[1] == T.Operand->args()[1]; };
        if (T.Coefficient == 1 && std::ranges::count_if(Merged, sameDivisor) == 1)
            continue;
        std::vector<Term> Numerator, Rest;
        for (auto const& Other : Merged)
            if (sameDivisor(Other))
                Numerator.push_back(Term { Other.Coefficient, Other.Operand->args()[0] });
            else
                Rest.push_back(Other);
        Rest.push_back(Term { 1, exactDiv(add(Ctx, Numerator), T.Operand->args()[1]) });
        return Linear { Constant, std::move(Rest) };
    }
    // m·e - m·c·floordiv(e, c) = m·mod(e, c), when every term of m·e occurs in this sum. An overflowing product
    // cannot match a representable coefficient. If the rewritten constant overflows, preserve the original sum.
    for (auto const& T : Merged)
    {
        if (T.Operand->kind() != Kinds::FloorDiv)
            continue;
        auto const C = literal(T.Operand->args()[1]).value_or(0);
        if (C <= 0 || T.Coefficient % C != 0)
            continue;
        auto const M       = -(T.Coefficient / C);
        auto const E       = linearOf(T.Operand->args()[0]);
        auto const present = [&](Term const& Part)
        {
            auto const It = std::ranges::find(Merged, Part.Operand, &Term::Operand);
            return It != Merged.end() && It->Coefficient == timesOpt(M, Part.Coefficient);
        };
        auto const RewrittenConstant = plusOpt(Constant, timesOpt(-M, E.Constant));
        if (!RewrittenConstant || !std::ranges::all_of(E.Terms, present))
            continue;
        std::vector<Term> Rest;
        for (auto const& Other : Merged)
            if (Other.Operand != T.Operand && std::ranges::find(E.Terms, Other.Operand, &Term::Operand) == E.Terms.end())
                Rest.push_back(Other);
        auto const Remainder = mod(T.Operand->args()[0], T.Operand->args()[1]);
        // Keep the original sum when adding M to the coefficient of a remainder already in it leaves int64.
        if (auto const It = std::ranges::find(Rest, Remainder, &Term::Operand); It != Rest.end() && !plusOpt(It->Coefficient, M))
            continue;
        Rest.push_back(Term { M, Remainder });
        return Linear { *RewrittenConstant, std::move(Rest) };
    }
    // k·mod(e, c) + k·c·floordiv(e, c) = k·e: the inverse of the rule above, so that one value has one form. Only a
    // summand with coefficient k·c can be the quotient, so a sum without one builds no quotient node.
    for (auto const& T : Merged)
    {
        if (T.Operand->kind() != Kinds::Mod)
            continue;
        auto const C = literal(T.Operand->args()[1]).value_or(0);
        if (C <= 0)
            continue;
        auto const QuotientCoefficient = timesOpt(T.Coefficient, C);
        if (!QuotientCoefficient || std::ranges::find(Merged, *QuotientCoefficient, &Term::Coefficient) == Merged.end())
            continue;
        auto const Quotient = floorDiv(T.Operand->args()[0], T.Operand->args()[1]);
        auto const It       = std::ranges::find(Merged, Quotient, &Term::Operand);
        if (It == Merged.end() || It->Coefficient != *QuotientCoefficient)
            continue;
        std::vector<Term> Rest;
        for (auto const& Other : Merged)
            if (Other.Operand != T.Operand && Other.Operand != Quotient)
                Rest.push_back(Other);
        Rest.push_back(Term { T.Coefficient, T.Operand->args()[0] });
        // The expanded dividend may need an out-of-range coefficient or constant; keep the original sum then.
        if (auto Candidate = merged(Rest, Constant))
            return Candidate;
    }
    return std::nullopt;
}

}    // namespace

// Construction terminates. A constructor interns its node, calls constructors on operands of its inputs or on parts of
// its inputs with fewer summands, factors or arguments, or continues with a rewrite that is smaller in the order: the greatest
// operand depth of the input, then the multiset of the summands' operand depths, then the number of exact-division
// summands with a coefficient or a shared divisor. In add, the remainder rule replaces a floor quotient and the
// summands of m·e (depth at most d + 1) by one remainder of depth d + 1; its inverse replaces a remainder and its
// quotient by the summands of their dividend (depth at most d); merging exact divisions leaves one per divisor with
// coefficient 1. So no rule and its inverse undo each other in a cycle. A division may also continue with its dividend and
// divisor divided by a common factor g > 1 of their coefficients and constants; each such step divides those magnitudes
// by g, so it repeats finitely often.
Expr add(Context& Ctx, std::span<Term const> const Terms, std::int64_t const Offset)
{
    if (std::ranges::any_of(Terms, [](Term const& T) { return !T.Operand; }))
        return Expr {};
    assert(hasSameContext(Ctx, Terms) && "operands from two contexts");
    // Rebuilding a node returns it, so a lone operand with coefficient 1 is its own sum.
    if (auto const Sole = soleTerm(Terms, Offset))
        return *Sole;
    auto Sum = merged(Terms, Offset);
    // Each rewrite is smaller in the order above, so the loop ends.
    while (Sum)
    {
        auto const Next = rewritten(Ctx, *Sum);
        if (!Next)
            break;
        Sum = merged(Next->Terms, Next->Constant);
    }
    if (!Sum)
        return Expr {};
    if (Sum->Terms.empty())
        return constant(Ctx, Sum->Constant);
    if (auto const Sole = soleTerm(Sum->Terms, Sum->Constant))
        return *Sole;
    return intern(Ctx, Kinds::Add, Sum->Constant, {}, std::move(Sum->Terms), {});
}

Expr add(Expr const LHS, Expr const RHS)
{
    if (!LHS)
        return Expr {};
    auto&      Ctx     = LHS->context();
    Term const Terms[] = { Term { 1, LHS }, Term { 1, RHS } };
    return add(Ctx, Terms);
}

Expr sub(Expr const LHS, Expr const RHS)
{
    if (!LHS)
        return Expr {};
    auto&      Ctx     = LHS->context();
    Term const Terms[] = { Term { 1, LHS }, Term { -1, RHS } };
    return add(Ctx, Terms);
}

Expr neg(Expr const Value)
{
    return scale(-1, Value);
}

Expr scale(std::int64_t const Factor, Expr const Value)
{
    if (!Value)
        return Expr {};
    auto&      Ctx     = Value->context();
    Term const Terms[] = { Term { Factor, Value } };
    return add(Ctx, Terms);
}

namespace
{

Expr mul(Context& Ctx, std::span<Term const> const Factors, ProductSources const Source)
{
    if (std::ranges::any_of(Factors, [](Term const& F) { return !F.Operand || F.Coefficient < 0; }))
        return Expr {};
    assert(hasSameContext(Ctx, Factors) && "operands from two contexts");
    // A zero factor gives 0 before any other literal is multiplied, so success does not depend on the factor order:
    // without one, every partial product of literals is at most the final one in magnitude.
    if (std::ranges::any_of(
            Factors, [](Term const& F) { return F.Coefficient > 0 && F.Operand->kind() == Kinds::Const && F.Operand->value() == 0; }
        ))
        return constant(Ctx, 0);
    // The literal factors multiply into Coefficient, which becomes nullopt when the product leaves int64.
    OptInt            Coefficient = 1;
    bool              Overflow    = false;
    std::vector<Term> Flat;
    auto const        collect = [&](this auto const& Self, std::int64_t const Exponent, Expr const Base)
    {
        if (Exponent == 0)
            return;
        switch (Base->kind())
        {
        case Kinds::Const: Coefficient = timesOpt(Coefficient, powerOpt(Base->value(), Exponent)); return;
        case Kinds::Mul:
            for (auto const& F : Base->terms())
                if (auto const Product = timesOpt(F.Coefficient, Exponent))
                    Self(*Product, F.Operand);
                else
                    Overflow = true;
            return;
        case Kinds::Add:
            // A scaled term `k·t` contributes k^e to the coefficient and t^e to the product.
            if (Base->terms().size() == 1 && Base->value() == 0)
            {
                Coefficient = timesOpt(Coefficient, powerOpt(Base->terms().front().Coefficient, Exponent));
                Self(Exponent, Base->terms().front().Operand);
                return;
            }
            Flat.push_back(Term { Exponent, Base });
            return;
        default: Flat.push_back(Term { Exponent, Base }); return;
        }
    };
    for (auto const& F : Factors)
        collect(F.Coefficient, F.Operand);
    if (!Coefficient || Overflow)
        return Expr {};
    // a·(b/d) = (a·b)/d: one exact division outside the product, defined wherever the factors were.
    if (std::ranges::any_of(Flat, [](Term const& F) { return F.Operand->kind() == Kinds::ExactDiv; }))
    {
        std::vector<Term> Numerator, Denominator;
        for (auto const& F : Flat)
            if (F.Operand->kind() == Kinds::ExactDiv)
            {
                Numerator.push_back(Term { F.Coefficient, F.Operand->args()[0] });
                Denominator.push_back(Term { F.Coefficient, F.Operand->args()[1] });
            }
            else
                Numerator.push_back(F);
        return exactDiv(scale(*Coefficient, mul(Ctx, Numerator, Source)), mul(Ctx, Denominator, Source));
    }
    std::ranges::sort(Flat, lessByOperand);
    std::vector<Term> Merged;
    for (auto const& F : Flat)
        if (!Merged.empty() && Merged.back().Operand == F.Operand)
        {
            auto const Exponent = plusOpt(Merged.back().Coefficient, F.Coefficient);
            if (!Exponent)
                return Expr {};
            Merged.back().Coefficient = *Exponent;
        }
        else
            Merged.push_back(F);
    if (Merged.empty())
        return constant(Ctx, *Coefficient);
    // Distribute products over sums to normalize polynomials as sums of monomials. Leave the product unexpanded if
    // the result would exceed MaxExpandedTerms.
    constexpr std::int64_t MaxExpandedExponent = 4;
    constexpr std::size_t  MaxExpandedTerms    = 64;
    if (std::ranges::any_of(Merged, [&](Term const& F) { return F.Operand->kind() == Kinds::Add && F.Coefficient <= MaxExpandedExponent; }))
    {
        // Here a Mul contains a sum raised to at most MaxExpandedExponent. If that Mul is already interned,
        // expansion exceeded a limit either here or in the context it was cloned from. The limits depend only on
        // the factors. Reuse the node when multiplying summands: retrying expansion for every pair takes
        // exponential time in the nesting depth. Direct calls skip this lookup and its shard lock.
        if (Source == ProductSources::Expansion)
            if (auto const Kept = findInterned(Ctx, Kinds::Mul, Merged))
                return *Coefficient == 1 ? Kept : scale(*Coefficient, Kept);
        std::vector<Term> Others;
        std::vector<Expr> Sums;
        for (auto const& F : Merged)
            if (F.Operand->kind() == Kinds::Add && F.Coefficient <= MaxExpandedExponent)
                Sums.insert(Sums.end(), static_cast<std::size_t>(F.Coefficient), F.Operand);
            else
                Others.push_back(F);
        // The kept Mul has no numeric coefficient, so its expansion decision must not depend on that coefficient.
        auto Expanded = Others.empty() ? constant(Ctx, 1) : mul(Ctx, Others);
        // A step that would multiply out more than MaxExpandedTerms² summand pairs stops before it builds anything.
        auto const summands = [](Expr const E)
        { return E->kind() == Kinds::Add ? E->terms().size() + (E->value() != 0 ? 1 : 0) : std::size_t { 1 }; };
        bool Small = true;
        for (auto const S : Sums)
        {
            if (!Expanded)
            {
                Small = false;
                break;
            }
            if (summands(Expanded) * summands(S) > MaxExpandedTerms * MaxExpandedTerms)
            {
                Small = false;
                break;
            }
            Expanded = distribute(Expanded, S);
            if (!Expanded || (Expanded->kind() == Kinds::Add && Expanded->terms().size() > MaxExpandedTerms))
            {
                Small = false;
                break;
            }
        }
        if (Small)
            return *Coefficient == 1 ? Expanded : scale(*Coefficient, Expanded);
    }
    auto const Product = (Merged.size() == 1 && Merged.front().Coefficient == 1) ? Merged.front().Operand
                                                                                 : intern(Ctx, Kinds::Mul, 0, {}, std::move(Merged), {});
    return *Coefficient == 1 ? Product : scale(*Coefficient, Product);
}

}    // namespace

Expr mul(Context& Ctx, std::span<Term const> const Factors)
{
    return mul(Ctx, Factors, ProductSources::Caller);
}

Expr mul(Expr const LHS, Expr const RHS)
{
    if (!LHS)
        return Expr {};
    auto&      Ctx       = LHS->context();
    Term const Factors[] = { Term { 1, LHS }, Term { 1, RHS } };
    return mul(Ctx, Factors);
}

Expr pow(Expr const Base, std::int64_t const Exponent)
{
    if (!Base)
        return Expr {};
    auto&      Ctx       = Base->context();
    Term const Factors[] = { Term { Exponent, Base } };
    return mul(Ctx, Factors);
}

namespace
{

template<Kinds Kind>
Expr roundedDiv(Expr Dividend, Expr Divisor);

// The floor division identities below also apply to ceiling division.
template<Kinds Kind>
DivisionStep roundedDivPass(Expr const Dividend, Expr const Divisor)
{
    static_assert(Kind == Kinds::FloorDiv || Kind == Kinds::CeilDiv);
    constexpr auto Divide = Kind == Kinds::FloorDiv ? floorDivide : ceilDivide;
    if (!Dividend || !Divisor)
        return Expr {};
    assert(&Dividend->context() == &Divisor->context() && "operands from two contexts");
    auto&      Ctx            = Dividend->context();
    auto const LiteralDivisor = literal(Divisor);
    if (!LiteralDivisor)
    {
        if (auto const Quotient = exactQuotient(Dividend, Divisor))
            return *Quotient;
        // floor(a·M/(b·M)) = floor(a/b) for a nonzero monomial M
        if (auto const Ratio = commonMonomialRatio(Dividend, Divisor))
            return constant(Ctx, Divide(Ratio->first, Ratio->second));
        // floor((g·a)/(g·b)) = floor(a/b) for an integer g > 1
        if (auto const Reduced = cancelCommonFactor(Dividend, Divisor))
            return roundedDiv<Kind>(Reduced->Dividend, Reduced->Divisor);
        // floor((b·q + r)/b) = q + floor(r/b) when b is not zero.
        if (auto [Quotient, Rest] = symbolicMultiples(Dividend, Divisor); !Quotient.empty())
            return DivisionContinuation { DeferredSum { Linear { 0, std::move(Quotient) } }, fromLinear(Ctx, Rest), Divisor };
        return intern(Ctx, Kind, { Dividend, Divisor });
    }
    auto C = *LiteralDivisor;
    if (C == 0)
        return intern(Ctx, Kind, { Dividend, Divisor });
    if (C < 0)    // floor(a/(-c)) = floor(-a/c)
        return roundedDiv<Kind>(neg(Dividend), constant(Ctx, -C));
    if (C == 1)
        return Dividend;
    if (auto const Value = literal(Dividend))
        return constant(Ctx, Divide(*Value, C));
    if (auto const Q = quotientFromBounds(Dividend->bounds(), C, Divide))
        return constant(Ctx, *Q);

    // floor((r + j·y - j·mod(y, d))/c) = (j·d/c)·floordiv(y, d) + floor(r/c) when c divides d.
    auto const Form = linearOf(Dividend);
    if (auto Multiples = extractFloorMultiples(Form, C))
    {
        Multiples->Quotient.push_back(Term { 1, roundedDiv<Kind>(fromLinear(Ctx, Multiples->Rest), constant(Ctx, C)) });
        return add(Ctx, Multiples->Quotient);
    }

    // floor((c·q + r)/c) = q + floor(r/c) for integer q.
    auto [Quotient, Rest]   = splitMultiples(Form, C);
    auto const quotientPlus = [&](std::int64_t const Q)
    {
        auto const Constant = plusOpt(Quotient.Constant, Q);
        if (!Constant)
            return Expr {};
        Quotient.Constant = *Constant;
        return fromLinear(Ctx, Quotient);
    };
    if (Rest.Terms.empty())    // 0 <= Rest.Constant < c
        return quotientPlus(Divide(Rest.Constant, C));
    auto const Gcd       = reduceByGcd(Rest, C);
    auto const Remainder = restNode(Ctx, Dividend, Quotient, Rest, Gcd);
    if (!Remainder)
        return Expr {};
    // Rebuilding the remainder can enable another sum rewrite.
    if (!hasLinearForm(Remainder, Rest))
        return DivisionContinuation { DeferredSum { std::move(Quotient) }, Remainder, constant(Ctx, C) };
    if (auto const Q = quotientFromBounds(Remainder->bounds(), C, Divide))
        return quotientPlus(*Q);
    // floor(floor(x/d)/c) = floor(x/(d·c)) for positive d and c; also for an exact inner division.
    std::optional<Expr> Nested;
    if (auto const Sole = soleTerm(Rest.Terms, Rest.Constant); Sole.has_value())
        if (auto const D = positiveLiteralDivisor(*Sole, Kind).or_else([&] { return positiveLiteralDivisor(*Sole, Kinds::ExactDiv); }))
            if (auto const Product = timesOpt(D, C))
                Nested = roundedDiv<Kind>((*Sole)->args()[0], constant(Ctx, *Product));
    Quotient.Terms.push_back(Term { 1, Nested ? *Nested : intern(Ctx, Kind, { Remainder, constant(Ctx, C) }) });
    return fromLinear(Ctx, Quotient);
}

template<Kinds Kind>
Expr roundedDiv(Expr const Dividend, Expr const Divisor)
{
    return runDivisionPasses(Dividend, Divisor, roundedDivPass<Kind>);
}

}    // namespace

Expr floorDiv(Expr const Dividend, Expr const Divisor)
{
    return roundedDiv<Kinds::FloorDiv>(Dividend, Divisor);
}

Expr ceilDiv(Expr const Dividend, Expr const Divisor)
{
    return roundedDiv<Kinds::CeilDiv>(Dividend, Divisor);
}

namespace
{

DivisionStep modPass(Expr const Dividend, Expr const Divisor)
{
    if (!Dividend || !Divisor)
        return Expr {};
    assert(&Dividend->context() == &Divisor->context() && "operands from two contexts");
    auto&      Ctx            = Dividend->context();
    auto const LiteralDivisor = literal(Divisor);
    if (!LiteralDivisor)
    {
        if (exactQuotient(Dividend, Divisor).has_value())
            return constant(Ctx, 0);
        // mod(a·M, b·M) = (a - b·floor(a/b))·M for a nonzero monomial M
        if (auto const Ratio = commonMonomialRatio(Dividend, Divisor))
        {
            auto const Multiple = timesOpt(Ratio->second, floorDivide(Ratio->first, Ratio->second));
            if (auto const Factor = Multiple ? minusOpt(Ratio->first, Multiple) : std::nullopt)
                return scale(*Factor, mul(Ctx, monomialOf(Divisor)->Factors));
        }
        // mod(g·a, g·b) = g·mod(a, b).
        if (auto const Reduced = cancelCommonFactor(Dividend, Divisor))
            return scale(Reduced->Factor, mod(Reduced->Dividend, Reduced->Divisor));
        // mod(b·q + r, b) = mod(r, b).
        if (auto const [Quotient, Rest] = symbolicMultiples(Dividend, Divisor); !Quotient.empty())
            return DivisionContinuation { std::nullopt, fromLinear(Ctx, Rest), Divisor };
        return intern(Ctx, Kinds::Mod, { Dividend, Divisor });
    }
    auto C = *LiteralDivisor;
    if (C == 0)
        return intern(Ctx, Kinds::Mod, { Dividend, Divisor });
    if (C < 0)    // mod(a, -c) = -mod(-a, c)
        return neg(mod(neg(Dividend), constant(Ctx, -C)));
    if (C == 1)
        return constant(Ctx, 0);
    if (auto const Value = literal(Dividend))
        return constant(Ctx, floorRemainder(*Value, C));
    if (auto const R = remainderFromBounds(Dividend, C, Dividend->bounds()))
        return *R;

    // mod(r + j·y - j·mod(y, d), c) = mod(r, c) when c divides d.
    auto const Form = linearOf(Dividend);
    if (auto const Multiples = extractFloorMultiples(Form, C))
        return mod(fromLinear(Ctx, Multiples->Rest), constant(Ctx, C));

    // mod(c·q + r, c) = mod(r, c) for integer q.
    auto [Quotient, Rest] = splitMultiples(Form, C);
    if (Rest.Terms.empty())
        return constant(Ctx, Rest.Constant);
    // mod(g·r, g·c) = g·mod(r, c).
    auto const Gcd       = reduceByGcd(Rest, C);
    auto const Remainder = restNode(Ctx, Dividend, Quotient, Rest, Gcd);
    if (!Remainder)
        return Expr {};
    if (!hasLinearForm(Remainder, Rest))
        return DivisionContinuation { DeferredSum { Linear {}, Gcd }, Remainder, constant(Ctx, C) };
    if (auto const R = remainderFromBounds(Remainder, C, Remainder->bounds()))
        return scale(Gcd, *R);
    // mod(mod(x, d), c) = mod(x, c) when c divides d.
    if (auto const Sole = soleTerm(Rest.Terms, Rest.Constant); Sole.has_value() && (*Sole)->kind() == Kinds::Mod)
        if (auto const D = literal((*Sole)->args()[1]).value_or(0); D > 0 && D % C == 0)
            return scale(Gcd, mod((*Sole)->args()[0], constant(Ctx, C)));
    return scale(Gcd, intern(Ctx, Kinds::Mod, { Remainder, constant(Ctx, C) }));
}

}    // namespace

Expr mod(Expr const Dividend, Expr const Divisor)
{
    return runDivisionPasses(Dividend, Divisor, modPass);
}

Expr truncDiv(Expr const Dividend, Expr const Divisor)
{
    if (!Dividend || !Divisor)
        return Expr {};
    assert(&Dividend->context() == &Divisor->context() && "operands from two contexts");
    auto&      Ctx            = Dividend->context();
    auto const LiteralDivisor = literal(Divisor);
    if (!LiteralDivisor)
    {
        if (auto const Quotient = exactQuotient(Dividend, Divisor))
            return *Quotient;
        if (auto const Ratio = commonMonomialRatio(Dividend, Divisor))
            return constant(Ctx, truncDivide(Ratio->first, Ratio->second));
        if (auto const Reduced = cancelCommonFactor(Dividend, Divisor))
            return truncDiv(Reduced->Dividend, Reduced->Divisor);
        return intern(Ctx, Kinds::TruncDiv, { Dividend, Divisor });
    }
    auto const C = *LiteralDivisor;
    if (C == 0)
        return intern(Ctx, Kinds::TruncDiv, { Dividend, Divisor });
    if (C < 0)    // truncate(a/(-c)) = -truncate(a/c)
        return neg(truncDiv(Dividend, constant(Ctx, -C)));
    if (C == 1)
        return Dividend;
    if (auto const Value = literal(Dividend))
        return constant(Ctx, truncDivide(*Value, C));
    if (auto const Q = quotientFromBounds(Dividend->bounds(), C, truncDivide))
        return constant(Ctx, *Q);
    return intern(Ctx, Kinds::TruncDiv, { Dividend, Divisor });
}

namespace
{

DivisionStep exactDivPass(Expr const Dividend, Expr const Divisor)
{
    if (!Dividend || !Divisor)
        return Expr {};
    assert(&Dividend->context() == &Divisor->context() && "operands from two contexts");
    auto&      Ctx            = Dividend->context();
    auto const LiteralDivisor = literal(Divisor);
    if (!LiteralDivisor)
    {
        // A literal factor of a symbolic divisor divides after the symbolic part: a/(k·m) = (a/m)/k.
        if (auto const D = monomialOf(Divisor); D.has_value() && D->Coefficient != 1 && !D->Factors.empty())
            return exactDiv(exactDiv(Dividend, mul(Ctx, D->Factors)), constant(Ctx, D->Coefficient));
        if (auto const Quotient = exactQuotient(Dividend, Divisor))
            return *Quotient;
        // (b·q + r)/b = q + r/b, defined at the same points.
        if (auto [Quotient, Rest] = symbolicMultiples(Dividend, Divisor); !Quotient.empty())
            return DivisionContinuation { DeferredSum { Linear { 0, std::move(Quotient) } }, fromLinear(Ctx, Rest), Divisor };
        return intern(Ctx, Kinds::ExactDiv, { Dividend, Divisor });
    }
    auto C = *LiteralDivisor;
    if (C == 0)
        return intern(Ctx, Kinds::ExactDiv, { Dividend, Divisor });
    if (C < 0)    // a/(-c) = (-a)/c
        return exactDiv(neg(Dividend), constant(Ctx, -C));
    if (C == 1)
        return Dividend;
    if (auto const Value = literal(Dividend); Value && *Value % C == 0)
        return constant(Ctx, *Value / C);

    // (c·q + r)/c = q + r/c, defined at the same points; the constant of r lies in [0, c).
    auto [Quotient, Rest] = splitMultiples(linearOf(Dividend), C);
    if (Rest.Terms.empty() && Rest.Constant == 0)
        return fromLinear(Ctx, Quotient);
    auto const Gcd       = reduceByGcd(Rest, C);    // (g·r)/(g·c) = r/c, defined at the same points
    auto const Numerator = restNode(Ctx, Dividend, Quotient, Rest, Gcd);
    if (!Numerator)
        return Expr {};
    if (!hasLinearForm(Numerator, Rest))
        return DivisionContinuation { DeferredSum { std::move(Quotient) }, Numerator, constant(Ctx, C) };
    // (x/d)/c = x/(d·c): both are defined exactly where d·c divides x.
    std::optional<Expr> Nested;
    if (auto const Sole = soleTerm(Rest.Terms, Rest.Constant); Sole.has_value())
        if (auto const D = positiveLiteralDivisor(*Sole, Kinds::ExactDiv))
            if (auto const Product = timesOpt(D, C))
                Nested = exactDiv((*Sole)->args()[0], constant(Ctx, *Product));
    Quotient.Terms.push_back(Term { 1, Nested ? *Nested : intern(Ctx, Kinds::ExactDiv, { Numerator, constant(Ctx, C) }) });
    return fromLinear(Ctx, Quotient);
}

}    // namespace

Expr exactDiv(Expr const Dividend, Expr const Divisor)
{
    return runDivisionPasses(Dividend, Divisor, exactDivPass);
}

Expr min(std::span<Expr const> const Args)
{
    return minOrMax(Kinds::Min, Args);
}

Expr max(std::span<Expr const> const Args)
{
    return minOrMax(Kinds::Max, Args);
}

Expr abs(Expr const Value)
{
    if (!Value)
        return Expr {};
    auto& Ctx = Value->context();
    if (auto const Literal = literal(Value))
        return constant(Ctx, *Literal < 0 ? -*Literal : *Literal);
    if (Value->kind() == Kinds::Abs)
        return Value;
    // abs(-a) = abs(a): keep the sign that makes the first term's coefficient positive.
    auto const L = linearOf(Value);
    if (!L.Terms.empty() && L.Terms.front().Coefficient < 0)
        return abs(neg(Value));
    return intern(Ctx, Kinds::Abs, { Value });
}

Expr clone(Expr const Value, Context& Ctx)
{
    if (!Value || &Value->context() == &Ctx)
        return Value;
    // A normal form does not depend on the context (terms sort by structure, symbols by name), so the copy interns the
    // same structure directly; a shared operand is copied once.
    std::unordered_map<Node const*, Expr> Copies;
    auto const                            copy = [&](this auto const& Self, Expr const E)
    {
        if (auto const It = Copies.find(E.get()); It != Copies.end())
            return It->second;
        std::vector<Term> Terms;
        for (auto const& T : E->terms())
            Terms.push_back(Term { T.Coefficient, Self(T.Operand) });
        std::vector<Expr> Args;
        for (auto const A : E->args())
            Args.push_back(Self(A));
        auto const Copy = intern(Ctx, E->kind(), E->value(), E->name(), std::move(Terms), std::move(Args));
        Copies.emplace(E.get(), Copy);
        return Copy;
    };
    return copy(Value);
}

std::strong_ordering compare(Expr const LHS, Expr const RHS)
{
    if (LHS == RHS)
        return std::strong_ordering::equal;
    if (LHS->kind() != RHS->kind())
        return LHS->kind() <=> RHS->kind();
    switch (LHS->kind())
    {
    case Kinds::Const: return LHS->value() <=> RHS->value();
    case Kinds::Sym: return LHS->name() <=> RHS->name();
    case Kinds::Add:
    case Kinds::Mul:
    {
        auto const A = LHS->terms();
        auto const B = RHS->terms();
        for (std::size_t i = 0; i < std::min(A.size(), B.size()); ++i)
        {
            if (auto const C = compare(A[i].Operand, B[i].Operand); C != 0)
                return C;
            if (auto const C = A[i].Coefficient <=> B[i].Coefficient; C != 0)
                return C;
        }
        if (auto const C = A.size() <=> B.size(); C != 0)
            return C;
        return LHS->value() <=> RHS->value();
    }
    default:
    {
        auto const A = LHS->args();
        auto const B = RHS->args();
        for (std::size_t i = 0; i < std::min(A.size(), B.size()); ++i)
            if (auto const C = compare(A[i], B[i]); C != 0)
                return C;
        return A.size() <=> B.size();
    }
    }
}

OptInt literal(Expr const Value)
{
    if (Value->kind() != Kinds::Const)
        return std::nullopt;
    return Value->value();
}

namespace
{

/// \brief The value of operation or leaf \p E from the values of its operands, terms first; \c nullopt where undefined.
OptInt evaluateNode(Expr const E, std::span<std::int64_t const> const Operands, std::function<OptInt(Expr)> const& ValueOf)
{
    // A quotient or remainder by zero is undefined
    auto const divided = [&](auto const& Divide) { return Operands[1] != 0 ? OptInt { Divide(Operands[0], Operands[1]) } : std::nullopt; };
    switch (E->kind())
    {
    case Kinds::Const: return E->value();
    case Kinds::Sym: return CheckedInt { ValueOf(E) }.value();
    case Kinds::Add:
    {
        CheckedInt Sum = E->value();
        for (std::size_t i = 0; i < Operands.size(); ++i)
            Sum = Sum + E->terms()[i].Coefficient * CheckedInt { Operands[i] };
        return Sum.value();
    }
    case Kinds::Mul:
    {
        CheckedInt Product = 1;
        for (std::size_t i = 0; i < Operands.size(); ++i)
            Product = Product * power(CheckedInt { Operands[i] }, static_cast<std::uint64_t>(E->terms()[i].Coefficient));
        return Product.value();
    }
    case Kinds::FloorDiv: return divided(floorDivide);
    case Kinds::CeilDiv: return divided(ceilDivide);
    case Kinds::Mod: return divided(floorRemainder);
    case Kinds::TruncDiv: return divided(truncDivide);
    case Kinds::ExactDiv:
        // Also undefined where the divisor leaves a remainder
        return divided([](std::int64_t const N, std::int64_t const D) { return N % D == 0 ? OptInt { N / D } : std::nullopt; });
    case Kinds::Min: return std::ranges::min(Operands);
    case Kinds::Max: return std::ranges::max(Operands);
    case Kinds::Abs: return Operands[0] < 0 ? -Operands[0] : Operands[0];
    }
    return std::nullopt;
}

/// \brief Operand capacity of \c evaluateShallow; a node with more operands takes the fold.
constexpr std::size_t MaxShallowOperands = 32;

/// \brief Visit limit for \c evaluateShallow. Recursion visits a shared node once per path to it.
constexpr std::uint32_t MaxShallowVisits = 256;

/// \brief \c evaluate by recursion, without allocation, for a node no deeper than \c MaxShallowDepth.
/// \details If traversal exceeds \c MaxShallowVisits or a node has more than \c MaxShallowOperands operands, sets
/// \p Fits to false. The caller must discard the result.
OptInt evaluateShallow(Expr const E, std::function<OptInt(Expr)> const& ValueOf, bool& Fits, std::uint32_t& Visits)
{
    auto const Terms = E->terms();
    auto const Args  = E->args();
    auto const Count = Terms.size() + Args.size();
    if (Count > MaxShallowOperands || ++Visits > MaxShallowVisits)
    {
        Fits = false;
        return std::nullopt;
    }
    std::array<std::int64_t, MaxShallowOperands> Operands;
    for (std::size_t i = 0; i < Count; ++i)
    {
        auto const V = evaluateShallow(i < Terms.size() ? Terms[i].Operand : Args[i - Terms.size()], ValueOf, Fits, Visits);
        if (!V || !Fits)
            return std::nullopt;
        Operands[i] = *V;
    }
    return evaluateNode(E, std::span<std::int64_t const>(Operands.data(), Count), ValueOf);
}

/// \brief Depth up to which \c evaluate recurses instead of folding; also bounds the recursion's stack.
constexpr std::uint32_t MaxShallowDepth = 8;

}    // namespace

OptInt evaluate(Expr const Value, std::function<OptInt(Expr)> const& ValueOf)
{
    // An undefined operand makes its parent undefined, so stop at the first undefined node.
    if (Value->depth() <= MaxShallowDepth)
    {
        bool          Fits   = true;
        std::uint32_t Visits = 0;
        auto const    Result = evaluateShallow(Value, ValueOf, Fits, Visits);
        if (Fits)
            return Result;
    }
    return foldPostOrder<std::int64_t>(
        Value, [&](Expr const E, std::span<std::int64_t const> const Operands) { return evaluateNode(E, Operands, ValueOf); }
    );
}

}    // namespace musym::core
