// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/variant.h>

#include "musym/QueryFacts.hpp"
#include "musym/SymEnv.hpp"
#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"
#include "musym/Tribool.hpp"

#include "Common.hpp"

namespace musym::py
{

void bindTribool(nb::module_& m)
{
    // Three-valued logic. `&`, `|` and `~` follow strong Kleene logic (see musym/core/Tribool.hpp); `==` is definite
    // state comparison, so two indeterminate values compare equal. `__bool__` and `==` with a bool raise: mapping to
    // `True | False | None` is the caller's job.
    nb::class_<Tribool>(m, "Tribool", "Three-valued logic: true, false, or indeterminate (the default).")
        .def(nb::init<>(), "The indeterminate value.")
        .def(nb::init<bool>(), nb::arg("value"), "The definite value `value`.")
        .def("is_true", &Tribool::isTrue, "Whether the value is true.")
        .def("is_false", &Tribool::isFalse, "Whether the value is false.")
        .def("is_indeterminate", &Tribool::isIndeterminate, "Whether the value is neither true nor false.")
        .def(
            "value",
            [](Tribool const Value)
            {
                if (Value.isIndeterminate())
                    throw std::logic_error { "Cannot obtain value for indeterminate Tribool" };
                return Value.isTrue();
            },
            "The definite value; raises RuntimeError when indeterminate."
        )
        .def("value_or", &Tribool::valueOr, nb::arg("fallback"), "The definite value, or `fallback` when indeterminate.")
        .def(
            "__and__", [](Tribool const LHS, Tribool const RHS) { return LHS && RHS; }, nb::is_operator()
        )
        .def(
            "__or__", [](Tribool const LHS, Tribool const RHS) { return LHS || RHS; }, nb::is_operator()
        )
        .def("__invert__", [](Tribool const Value) { return !Value; })
        // A bool raises: without that, `prove(...) == True` falls back to identity and is False even for a proved
        // relation. Any other type compares unequal.
        .def(
            "__eq__",
            [](Tribool const LHS, std::variant<Tribool, bool> const& RHS)
            {
                if (std::holds_alternative<bool>(RHS))
                    throw nb::type_error("a Tribool does not compare with a bool; use is_true(), is_false() or value_or()");
                return LHS == std::get<Tribool>(RHS);
            },
            nb::is_operator()
        )
        // A definite state hashes like its bool on purpose: a lookup among bool keys, such as
        // `{True: ..., False: ...}.get(verdict)`, then compares the keys and raises, where it would otherwise miss.
        .def("__hash__", [](Tribool const Value) { return Value.isTrue()    ? 1
                                                          : Value.isFalse() ? 0
                                                                            : 2; })
        .def(
            "__bool__",
            [](Tribool const) -> bool { throw nb::type_error("a Tribool may be indeterminate; use value() or value_or()"); },
            nb::sig("def __bool__(self) -> Never")
        )
        .def("__repr__", [](Tribool const Value) { return "Tribool." + std::string { Value.toString() }; })
        // copy, deepcopy and pickle carry a Tribool as the name of its state.
        .def("__getstate__", [](Tribool const Value) { return std::string { Value.toString() }; })
        .def(
            "__setstate__",
            [](Tribool& Self, std::string const& State)
            {
                if (State != "True" && State != "False" && State != "Indeterminate")
                    throw nb::value_error("expected the Tribool state True, False or Indeterminate");
                new (&Self) Tribool(State == "Indeterminate" ? Tribool {} : Tribool { State == "True" });
            }
        );
}

namespace
{

std::optional<std::tuple<std::string, SymInt, SymInt>> relationOf(SymPredicate const& Predicate)
{
    auto Comparison = comparisonOf(Predicate);
    if (!Comparison.has_value())
        return std::nullopt;
    auto const Operator = [&]
    {
        switch (Comparison->Kind)
        {
        case RelationKinds::Less: return "<";
        case RelationKinds::LessEqual: return "<=";
        case RelationKinds::Equal: return "==";
        case RelationKinds::NotEqual: return "!=";
        }
        std::unreachable();
    }();
    return std::tuple { std::string { Operator }, std::move(Comparison->LHS), std::move(Comparison->RHS) };
}

}    // namespace

void bindSymPredicate(nb::module_& m)
{
    nb::class_<SymPredicate>(m, "SymPredicate", "A relation between integer expressions, or a Boolean constant.")
        .def_static(
            "parse",
            [](std::string const& Text) { return valueOrRaise(SymPredicate::parse(Text)); },
            nb::arg("text"),
            "Parse a relation or a Boolean constant. ValueError on any parse failure: invalid syntax, a non-integer "
            "literal, an unknown function, an integer outside [-(2**63 - 1), 2**63 - 1] or an expression deeper than the "
            "depth limit. SortError on an arithmetic root."
        )
        .def_static("always_true", &SymPredicate::alwaysTrue, "The predicate that always holds.")
        .def_static("always_false", &SymPredicate::alwaysFalse, "The predicate that never holds.")
        .def("free_symbols", &SymPredicate::freeSymbols, "The names of the symbols in the predicate.")
        .def("is_static", &SymPredicate::isStatic, "Whether the predicate contains no free symbols (syntactic).")
        .def(
            "relation",
            &relationOf,
            nb::sig("def relation(self) -> tuple[str, SymInt, SymInt] | None"),
            "The operator and operands of the stored comparison, or None for a Boolean constant. A predicate is stored "
            "as one expression compared with 0, so the operator is `<=`, `==` or `!=` and the right operand is 0: "
            "`x < y` gives ('<=', x - y + 1, 0)."
        )
        .def(
            "__invert__", [](SymPredicate const& Value) { return !Value; }, "The negated relation."
        )
        // Structural identity, so predicates work in sets and as dictionary keys. Truth is decided by prove().
        .def(
            "__eq__", [](SymPredicate const& LHS, SymPredicate const& RHS) { return structurallyEqual(LHS, RHS); }, nb::is_operator()
        )
        .def(
            "__ne__", [](SymPredicate const& LHS, SymPredicate const& RHS) { return !structurallyEqual(LHS, RHS); }, nb::is_operator()
        )
        .def("__hash__", [](SymPredicate const& Value) { return static_cast<Py_ssize_t>(SymPredicateHash {}(Value)); })
        .def(
            "__bool__",
            [](SymPredicate const&) -> bool { throw nb::type_error("a SymPredicate has no truth value; call prove()"); },
            nb::sig("def __bool__(self) -> Never")
        )
        // copy, deepcopy and pickle carry a predicate as its text, which parses back to an equal predicate.
        .def("__getstate__", [](SymPredicate const& Self) { return Self.toString(); })
        .def(
            "__setstate__",
            [](SymPredicate& Self, std::string const& Text) { new (&Self) SymPredicate(valueOrRaise(SymPredicate::parse(Text))); }
        )
        .def(
            "prove",
            [](SymPredicate const& Self, QueryFacts const& Facts, OptPolicy const& Policy)
            {
                auto const                   Resolved = resolve(Policy);
                nb::gil_scoped_release const Release;
                return Self.prove(Facts, Resolved);
            },
            nb::arg("facts"),
            nb::arg("policy") = nb::none(),
            "Prove under an immutable snapshot, assuming every free symbol is integral."
        )
        .def(
            "prove",
            [](SymPredicate const& Self, SymEnv const& Env, OptPolicy const& Policy)
            { return Self.prove(Env.rootScope(), resolve(Policy)); },
            nb::arg("env"),
            nb::arg("policy") = nb::none(),
            "Prove under the facts of the environment."
        )
        .def(
            "substitute",
            [](SymPredicate const& Self, SymIntSubstitutionMap const& Mapping) { return valueOrRaise(substituteChecked(Self, Mapping)); },
            nb::arg("mapping"),
            nb::sig("def substitute(self, mapping: Mapping[SymInt, SymInt | int]) -> SymPredicate"),
            "Replace integer symbols with integer expressions. EvaluationError: Undefined when the result is undefined, "
            "such as a division by zero, and NotInteger when an exact division leaves a remainder. OverflowError when "
            "the result needs an integer outside [-(2**63 - 1), 2**63 - 1] or exceeds the expression depth limit."
        )
        .def("__str__", nb::overload_cast<>(&SymPredicate::toString, nb::const_))
        .def("__repr__", [](SymPredicate const& Self) { return fmt::format("SymPredicate('{}')", Self.toString()); });
}

}    // namespace musym::py
