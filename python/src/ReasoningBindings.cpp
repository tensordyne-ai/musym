// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "musym/Canonicalize.hpp"
#include "musym/Declarations.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/RangeAnalysis.hpp"
#include "musym/ReasoningPolicy.hpp"
#include "musym/SymEnv.hpp"
#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"

#include "Common.hpp"

namespace musym::py
{

namespace
{

std::string_view effortName(Efforts const Effort)
{
    switch (Effort)
    {
    case Efforts::Low: return "Low";
    case Efforts::Medium: return "Medium";
    case Efforts::High: return "High";
    }
    std::unreachable();
}

/// \brief The guards of the `with reasoning_policy(...)` blocks that are active on this thread, innermost last.
/// \details musym terminates the process unless a guard is destroyed on its thread before every guard created earlier
///          there. A Python object can be released at any time and on any thread, so this stack owns the guards and
///          a context manager identifies its guard by stack ID and serial number.
class PolicyBlockStack
{
public:
    PolicyBlockStack()                                   = default;
    PolicyBlockStack(PolicyBlockStack const&)            = delete;
    PolicyBlockStack& operator=(PolicyBlockStack const&) = delete;

    ~PolicyBlockStack() { truncate(0); }

    std::uint64_t id() const { return mId; }

    /// \brief Enter a block and return the serial number of its guard.
    std::uint64_t push(ReasoningPolicy const& Policy)
    {
        mBlocks.push_back({ ++mLastSerial, std::make_unique<ScopedReasoningContext>(ReasoningContext { Policy }) });
        return mLastSerial;
    }

    /// \brief Whether the block that holds the guard \p Serial at \p Depth is still active.
    bool holds(std::size_t const Depth, std::uint64_t const Serial) const
    {
        return Depth != 0 && Depth <= mBlocks.size() && mBlocks[Depth - 1].Serial == Serial;
    }

    std::size_t depth() const { return mBlocks.size(); }

    /// \brief Leave every block deeper than \p Depth, innermost first.
    void truncate(std::size_t const Depth)
    {
        while (mBlocks.size() > Depth)
            mBlocks.pop_back();
    }

private:
    // A context manager can outlive its thread. A later thread can reuse the same std::thread::id.
    static std::uint64_t nextId()
    {
        static std::atomic<std::uint64_t> Next { 1 };
        return Next.fetch_add(1, std::memory_order_relaxed);
    }

    struct Block
    {
        std::uint64_t                           Serial;
        std::unique_ptr<ScopedReasoningContext> Guard;
    };

    std::uint64_t const mId         = nextId();
    std::uint64_t       mLastSerial = 0;
    std::vector<Block>  mBlocks;
};

thread_local PolicyBlockStack ThreadPolicyBlocks;

/// \brief The state of a `reasoning_policy` object: its policy and, while it is entered, where its guard is.
struct PolicyBlock
{
    ReasoningPolicy Policy;
    std::uint64_t   StackId = 0;
    std::size_t     Depth   = 0;
    std::uint64_t   Serial  = 0;
};

SymbolSet symbolsFromPy(nb::iterable const& Symbols)
{
    // A str is an iterable of one-character strs; reject it rather than split a name into letters.
    if (nb::isinstance<nb::str>(Symbols))
        throw nb::type_error("expected an iterable of symbol names, not a single str");
    SymbolSet Result;
    for (auto const Symbol : Symbols)
    {
        if (!nb::isinstance<nb::str>(Symbol))
            throw nb::type_error("expected a str symbol name");
        Result.insert(nb::cast<std::string>(Symbol));
    }
    return Result;
}

}    // namespace

void bindReasoning(nb::module_& m)
{
    nb::enum_<Efforts>(m, "ReasoningEffort", "The reasoning methods a query may use.")
        .value("Low", Efforts::Low, "Bounds over intervals, linear facts, congruences and one-step combination.")
        .value("Medium", Efforts::Medium, "Also Fourier-Motzkin projection and case splits.")
        .value("High", Efforts::High, "Also exact ISL reasoning on what the core leaves undecided; the built-in default.");

    nb::class_<ReasoningPolicy>(m, "ReasoningPolicy", "Immutable options that affect reasoning and cache identity.")
        .def(nb::init<Efforts>(), nb::arg("effort"), "The policy that reasons at `effort`.")
        .def_prop_ro(
            "effort", [](ReasoningPolicy const& Self) { return Self.Effort; }, "The reasoning effort."
        )
        .def(
            "__eq__", [](ReasoningPolicy const& LHS, ReasoningPolicy const& RHS) { return LHS == RHS; }, nb::is_operator()
        )
        .def("__hash__", [](ReasoningPolicy const& Self) { return static_cast<Py_ssize_t>(std::hash<ReasoningPolicy> {}(Self)); })
        .def(
            "__repr__",
            [](ReasoningPolicy const& Self) { return fmt::format("ReasoningPolicy(ReasoningEffort.{})", effortName(Self.Effort)); }
        )
        // copy, deepcopy and pickle carry a policy as its effort.
        .def("__getstate__", [](ReasoningPolicy const& Self) { return Self.Effort; })
        .def("__setstate__", [](ReasoningPolicy& Self, Efforts const Effort) { new (&Self) ReasoningPolicy(Effort); });

    nb::class_<PolicyBlock>(
        m,
        "reasoning_policy",
        "Inside the with block, calls on this thread that omit a policy use `policy`. Blocks nest. "
        "Entering a block fixes the process default effort. Exit on the thread that entered the block. "
        "Exiting also ends the blocks entered later on that thread. You can reuse the context manager after its "
        "with statement exits. Re-entering it before then raises RuntimeError, even on another thread."
    )
        .def(
            "__init__",
            [](PolicyBlock* Self, ReasoningPolicy const& Policy) { new (Self) PolicyBlock { .Policy = Policy }; },
            nb::arg("policy"),
            "A block that sets `policy` while it is active."
        )
        .def(
            "__enter__",
            [](PolicyBlock& Self)
            {
                if (Self.Serial != 0)
                    throw std::runtime_error { "this reasoning_policy context manager has already been entered" };
                Self.Serial  = ThreadPolicyBlocks.push(Self.Policy);
                Self.Depth   = ThreadPolicyBlocks.depth();
                Self.StackId = ThreadPolicyBlocks.id();
                return Self.Policy;
            }
        )
        .def(
            "__exit__",
            [](PolicyBlock& Self, nb::handle, nb::handle, nb::handle)
            {
                if (Self.Serial == 0)
                    throw std::runtime_error { "this reasoning_policy block was not entered" };
                if (Self.StackId != ThreadPolicyBlocks.id())
                    throw std::runtime_error { "leave a reasoning_policy block on the thread that entered it" };
                // A block that an outer block already ended has nothing left to restore.
                if (ThreadPolicyBlocks.holds(Self.Depth, Self.Serial))
                    ThreadPolicyBlocks.truncate(Self.Depth - 1);
                Self.Serial = 0;
            },
            nb::arg("exc_type").none(),
            nb::arg("exc_value").none(),
            nb::arg("traceback").none()
        );

    m.def(
        "clear_reasoning_caches",
        &clearReasoningCaches,
        "Empty the process-wide reasoning caches: the answer tables, the prepared reasoners and the scope snapshots. "
        "Interned expressions and fact sets stay."
    );
    m.def(
        "current_reasoning_policy",
        &currentReasoningPolicy,
        "The policy inherited by calls that omit one; reading it fixes the process default effort."
    );
    m.def(
        "select_default_reasoning_effort",
        &ReasoningPolicy::selectDefaultEffort,
        nb::arg("effort"),
        "Select the process default effort before anything reads it; a later different selection raises RuntimeError."
    );

    nb::class_<QueryFacts>(m, "QueryFacts", "Immutable snapshot. Its canonical predicates determine equality and hashing.")
        .def(
            "__init__", [](QueryFacts* Self) { new (Self) QueryFacts(noFacts()); }, "The snapshot with no predicates."
        )
        .def_static(
            "from_predicates",
            [](nb::iterable const& Predicates)
            {
                SymPredicateList Typed;
                for (auto const Predicate : Predicates)
                {
                    SymPredicate const* Value = nullptr;
                    if (!nb::try_cast<SymPredicate const*>(Predicate, Value, /*convert=*/false) || Value == nullptr)
                        throw nb::type_error("expected a SymPredicate");
                    Typed.push_back(*Value);
                }
                return makeQueryFacts(std::move(Typed));
            },
            nb::arg("predicates"),
            nb::sig("def from_predicates(predicates: Iterable[SymPredicate]) -> QueryFacts"),
            "The snapshot of the given predicates."
        )
        .def(
            "predicates", [](QueryFacts const& Self) { return Self.predicates(); }, "The canonical, deduplicated predicates."
        )
        .def(
            "__eq__", [](QueryFacts const& LHS, QueryFacts const& RHS) { return LHS == RHS; }, nb::is_operator()
        )
        .def("__hash__", [](QueryFacts const& Self) { return static_cast<Py_ssize_t>(Self.hash()); })
        // copy, deepcopy and pickle carry a snapshot as its canonical predicates.
        .def("__getstate__", [](QueryFacts const& Self) { return Self.predicates(); })
        .def(
            "__setstate__",
            [](QueryFacts& Self, std::vector<SymPredicate> const& Predicates) { new (&Self) QueryFacts(makeQueryFacts(Predicates)); }
        )
        .def(
            "__repr__",
            [](QueryFacts const& Self)
            {
                std::vector<std::string> Items;
                for (auto const& Predicate : Self.predicates())
                    Items.push_back(Predicate.toString());
                return fmt::format("QueryFacts([{}])", fmt::join(Items, ", "));
            }
        );

    // Every call that takes a SymEnv holds the GIL: the store does no locking, so the GIL supplies the serialization
    // the C++ contract requires from callers.
    nb::class_<SymEnv>(m, "SymEnv", "Mutable store of predicates indexed by free symbol.")
        .def(nb::init<>(), "An environment with no facts.")
        .def(
            "add_predicate",
            [](SymEnv& Self, SymPredicate const& Predicate) { Self.addPredicate(Predicate); },
            nb::arg("predicate"),
            "Register a predicate idempotently. The constant true is ignored. ValueError for a predicate without a free "
            "symbol that is false or undefined."
        )
        .def("clear", &SymEnv::clearPredicates, "Remove all facts.")
        .def(
            "snapshot",
            [](SymEnv const& Self, nb::iterable const& Symbols) { return Self.snapshot(Self.rootScope(), symbolsFromPy(Symbols)); },
            nb::arg("symbols"),
            nb::sig("def snapshot(self, symbols: Iterable[str]) -> QueryFacts"),
            "An immutable snapshot of predicates connected to `symbols` by chains of shared free symbols.\n\n"
            "Later changes to the environment do not affect it."
        );

    m.def(
        "range_of",
        [](SymInt const& Expr, QueryFacts const& Facts, OptPolicy const& Policy)
        {
            auto const                   Resolved = resolve(Policy);
            nb::gil_scoped_release const Release;
            auto const                   Range = rangeOf(Expr, Facts, Resolved);
            return std::pair { Range.Lower, Range.Upper };
        },
        nb::arg("expr"),
        nb::arg("facts"),
        nb::arg("policy") = nb::none(),
        "A conservative range (lower, upper) of `expr` under `facts`; a side is None where no finite bound is proved."
    );
}

}    // namespace musym::py
