// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <cstdint>
#include <limits>
#include <string>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>

#include "musym/Prove.hpp"
#include "musym/QueryFacts.hpp"
#include "musym/SymEnv.hpp"
#include "musym/SymInt.hpp"
#include "musym/SymPredicate.hpp"
#include "musym/Tribool.hpp"

#include "Common.hpp"

namespace musym::py
{

void bindSymInt(nb::module_& m)
{
    // Values are immutable: the compound C++ operators are not bound, so augmented assignment in Python falls back to
    // the binary operators and rebinds the name, leaving aliases and dictionary keys stable.
    nb::class_<SymInt> Class(m, "SymInt", "Integer-valued symbolic expression.");
    Class.def(nb::init<>(), "Zero.")
        .def(
            "__init__",
            [](SymInt* Self, nb::handle Value) { new (Self) SymInt(int64FromInt(Value, "a symbolic integer literal")); },
            nb::arg("value"),
            nb::sig("def __init__(self, value: int) -> None"),
            "An integer literal in [-(2**63 - 1), 2**63 - 1]; OverflowError beyond it. bool is rejected."
        )
        .def_static("symbol", &SymInt::symbol, nb::arg("name"), "A named integer-valued symbol.")
        .def_static(
            "parse",
            [](std::string const& Text) { return valueOrRaise(SymInt::parse(Text)); },
            nb::arg("text"),
            "Parse an arithmetic expression. ValueError on any parse failure: invalid syntax, a non-integer literal, an "
            "unknown function, an integer outside [-(2**63 - 1), 2**63 - 1] or an expression deeper than the depth limit. "
            "SortError on a relational root."
        )
        .def("free_symbols", &SymInt::freeSymbols, "The names of the symbols in the expression.")
        .def("is_static", &SymInt::isStatic, "Whether the expression contains no free symbols; syntactic, no reasoning.")
        .def("is_symbol", &SymInt::isSymbol, "Whether the expression is a single symbol.")
        .def("is_integer_literal", &SymInt::isIntegerLiteral, "Whether the expression is an integer literal; no reasoning.")
        .def(
            "is_integer_valued",
            &SymInt::isIntegerValued,
            "Whether the expression contains no exact division (div_exact), so it is defined wherever its divisors are "
            "nonzero; syntactic, no reasoning."
        )
        .def(
            "evaluate_exact",
            [](SymInt const& Self) { return nb::int_(valueOrRaise(Self.evaluateExact())); },
            "Evaluate a static integer expression exactly, or raise EvaluationError."
        )
        // Arithmetic is closed over the integer sort; ints convert implicitly (see below).
        .def(
            "__add__",
            [](SymInt const& LHS, SymInt const& RHS) { return LHS + RHS; },
            nb::is_operator(),
            nb::sig("def __add__(self, other: SymInt | int, /) -> SymInt")
        )
        .def(
            "__radd__",
            [](SymInt const& RHS, SymInt const& LHS) { return LHS + RHS; },
            nb::is_operator(),
            nb::sig("def __radd__(self, other: int, /) -> SymInt")
        )
        .def(
            "__sub__",
            [](SymInt const& LHS, SymInt const& RHS) { return LHS - RHS; },
            nb::is_operator(),
            nb::sig("def __sub__(self, other: SymInt | int, /) -> SymInt")
        )
        .def(
            "__rsub__",
            [](SymInt const& RHS, SymInt const& LHS) { return LHS - RHS; },
            nb::is_operator(),
            nb::sig("def __rsub__(self, other: int, /) -> SymInt")
        )
        .def(
            "__mul__",
            [](SymInt const& LHS, SymInt const& RHS) { return LHS * RHS; },
            nb::is_operator(),
            nb::sig("def __mul__(self, other: SymInt | int, /) -> SymInt")
        )
        .def(
            "__rmul__",
            [](SymInt const& RHS, SymInt const& LHS) { return LHS * RHS; },
            nb::is_operator(),
            nb::sig("def __rmul__(self, other: int, /) -> SymInt")
        )
        .def("__neg__", [](SymInt const& Value) { return -Value; })
        .def("__abs__", [](SymInt const& Value) { return abs(Value); })
        // `//` is floor division and `%` the floor-compatible remainder; the truncating pair stays explicitly named.
        // There is no `/`: general division leaves the integer sort.
        .def(
            "__floordiv__",
            [](SymInt const& LHS, SymInt const& RHS) { return divFloor(LHS, RHS); },
            nb::is_operator(),
            nb::sig("def __floordiv__(self, other: SymInt | int, /) -> SymInt")
        )
        .def(
            "__rfloordiv__",
            [](SymInt const& RHS, SymInt const& LHS) { return divFloor(LHS, RHS); },
            nb::is_operator(),
            nb::sig("def __rfloordiv__(self, other: int, /) -> SymInt")
        )
        .def(
            "__mod__",
            [](SymInt const& LHS, SymInt const& RHS) { return moduloSize(LHS, RHS); },
            nb::is_operator(),
            nb::sig("def __mod__(self, other: SymInt | int, /) -> SymInt")
        )
        .def(
            "__rmod__",
            [](SymInt const& RHS, SymInt const& LHS) { return moduloSize(LHS, RHS); },
            nb::is_operator(),
            nb::sig("def __rmod__(self, other: int, /) -> SymInt")
        )
        .def(
            "div_floor",
            [](SymInt const& LHS, SymInt const& RHS) { return divFloor(LHS, RHS); },
            nb::arg("other"),
            nb::sig("def div_floor(self, other: SymInt | int) -> SymInt"),
            "floor(self / other)."
        )
        .def(
            "div_ceil",
            [](SymInt const& LHS, SymInt const& RHS) { return divCeil(LHS, RHS); },
            nb::arg("other"),
            nb::sig("def div_ceil(self, other: SymInt | int) -> SymInt"),
            "ceiling(self / other)."
        )
        .def(
            "div_exact",
            [](SymInt const& Self, nb::handle Divisor) { return valueOrRaise(divExact(Self, int64FromInt(Divisor, "the divisor"))); },
            nb::arg("divisor"),
            nb::sig("def div_exact(self, divisor: int) -> SymInt"),
            "Return the exact quotient self / divisor. Raise EvaluationError for a zero divisor or a static dividend "
            "without a divisible integer value. Symbolic dividends require the caller to establish divisibility."
        )
        .def(
            "affine_coefficients",
            [](SymInt const& Self, SymInt const& Symbol) -> nb::object
            {
                auto const Coefficients = affineCoefficients(Self, Symbol);
                if (!Coefficients.has_value())
                    return nb::none();
                auto const Fraction = nb::module_::import_("fractions").attr("Fraction");
                auto const fraction = [&](ExactRational const& Value) { return Fraction(Value.Numerator, Value.Denominator); };
                return nb::make_tuple(fraction(Coefficients->Slope), fraction(Coefficients->Offset));
            },
            nb::arg("symbol"),
            nb::sig("def affine_coefficients(self, symbol: SymInt) -> tuple[fractions.Fraction, fractions.Fraction] | None"),
            "Return (slope, offset) for self = slope*symbol + offset with exact rational coefficients, or None. "
            "Extract coefficients without evaluating self."
        )
        .def(
            "div_truncate",
            [](SymInt const& LHS, SymInt const& RHS) { return divTruncate(LHS, RHS); },
            nb::arg("other"),
            nb::sig("def div_truncate(self, other: SymInt | int) -> SymInt"),
            "self / other rounded toward zero."
        )
        .def(
            "modulo",
            [](SymInt const& LHS, SymInt const& RHS) { return modulo(LHS, RHS); },
            nb::arg("other"),
            nb::sig("def modulo(self, other: SymInt | int) -> SymInt"),
            "Truncating remainder self - other * div_truncate(self, other); not to be mixed with modulo_size."
        )
        .def(
            "modulo_size",
            [](SymInt const& LHS, SymInt const& RHS) { return moduloSize(LHS, RHS); },
            nb::arg("other"),
            nb::sig("def modulo_size(self, other: SymInt | int) -> SymInt"),
            "Floor remainder: self - other * (self // other). Same as `%`."
        )
        .def(
            "min",
            [](SymInt const& LHS, SymInt const& RHS) { return min(LHS, RHS); },
            nb::arg("other"),
            nb::sig("def min(self, other: SymInt | int) -> SymInt"),
            "The smaller of self and other."
        )
        .def(
            "max",
            [](SymInt const& LHS, SymInt const& RHS) { return max(LHS, RHS); },
            nb::arg("other"),
            nb::sig("def max(self, other: SymInt | int) -> SymInt"),
            "The larger of self and other."
        )
        .def(
            "power",
            [](SymInt const& Base, nb::handle Exponent) { return power(Base, exponentFromInt(Exponent)); },
            nb::arg("exponent"),
            nb::sig("def power(self, exponent: int) -> SymInt"),
            "self raised to the non-negative integer `exponent`."
        )
        .def(
            "round_up",
            [](SymInt const& LHS, SymInt const& RHS) { return roundUp(LHS, RHS); },
            nb::arg("other"),
            nb::sig("def round_up(self, other: SymInt | int) -> SymInt"),
            "other * ceiling(self / other)."
        )
        // Comparisons cross into the predicate sort. `==` stays structural (bool) so values work in containers and as
        // dictionary keys; symbolic equality is spelled equals()/not_equals().
        .def(
            "__lt__",
            [](SymInt const& LHS, SymInt const& RHS) { return LHS < RHS; },
            nb::is_operator(),
            nb::sig("def __lt__(self, other: SymInt | int, /) -> SymPredicate")
        )
        .def(
            "__le__",
            [](SymInt const& LHS, SymInt const& RHS) { return LHS <= RHS; },
            nb::is_operator(),
            nb::sig("def __le__(self, other: SymInt | int, /) -> SymPredicate")
        )
        .def(
            "__gt__",
            [](SymInt const& LHS, SymInt const& RHS) { return LHS > RHS; },
            nb::is_operator(),
            nb::sig("def __gt__(self, other: SymInt | int, /) -> SymPredicate")
        )
        .def(
            "__ge__",
            [](SymInt const& LHS, SymInt const& RHS) { return LHS >= RHS; },
            nb::is_operator(),
            nb::sig("def __ge__(self, other: SymInt | int, /) -> SymPredicate")
        )
        .def(
            "equals",
            [](SymInt const& LHS, SymInt const& RHS) { return LHS == RHS; },
            nb::arg("other"),
            nb::sig("def equals(self, other: SymInt | int) -> SymPredicate"),
            "The symbolic predicate self == other."
        )
        .def(
            "not_equals",
            [](SymInt const& LHS, SymInt const& RHS) { return LHS != RHS; },
            nb::arg("other"),
            nb::sig("def not_equals(self, other: SymInt | int) -> SymPredicate"),
            "The symbolic predicate self != other."
        )
        .def(
            "__eq__", [](SymInt const& LHS, SymInt const& RHS) { return structurallyEqual(LHS, RHS); }, nb::is_operator()
        )
        .def(
            "__ne__", [](SymInt const& LHS, SymInt const& RHS) { return !structurallyEqual(LHS, RHS); }, nb::is_operator()
        )
        // `SymInt(3) == 3` holds through the implicit conversion, so a literal must hash as the equal Python int does.
        .def(
            "__hash__",
            [](SymInt const& Value)
            {
                if (auto const Small = Value.literalInt64())
                    return nb::hash(nb::int_(*Small));
                return static_cast<Py_ssize_t>(SymIntHash {}(Value));
            }
        )
        // Without this, every SymInt is true, even SymInt(0), so `if size % 128:` would always take its branch.
        .def(
            "__bool__",
            [](SymInt const&) -> bool { throw nb::type_error("a SymInt has no truth value; compare it and call prove()"); },
            nb::sig("def __bool__(self) -> Never")
        )
        // copy, deepcopy and pickle carry a value as its text, which parses back to an equal value.
        .def("__getstate__", [](SymInt const& Self) { return Self.toString(); })
        .def("__setstate__", [](SymInt& Self, std::string const& Text) { new (&Self) SymInt(valueOrRaise(SymInt::parse(Text))); })
        // Reasoning. Snapshot overloads release the GIL: QueryFacts is immutable and the caches are mutex-protected.
        // SymEnv overloads hold it, because a SymEnv does no locking of its own.
        .def(
            "simplify",
            [](SymInt const& Self, QueryFacts const& Facts, OptPolicy const& Policy)
            {
                auto const                   Resolved = resolve(Policy);
                nb::gil_scoped_release const Release;
                return Self.simplify(Facts, Resolved);
            },
            nb::arg("facts"),
            nb::arg("policy") = nb::none(),
            "Canonicalize under an immutable snapshot, assuming every free symbol is integral."
        )
        .def(
            "simplify",
            [](SymInt const& Self, SymEnv const& Env, OptPolicy const& Policy) { return Self.simplify(Env.rootScope(), resolve(Policy)); },
            nb::arg("env"),
            nb::arg("policy") = nb::none(),
            "Canonicalize under the facts of the environment."
        )
        .def(
            "equivalent_to",
            [](SymInt const& Self, SymInt const& Other, QueryFacts const& Facts, OptPolicy const& Policy)
            {
                auto const                   Resolved  = resolve(Policy);
                auto const                   Predicate = Self == Other;
                nb::gil_scoped_release const Release;
                return Predicate.prove(Facts, Resolved);
            },
            nb::arg("other"),
            nb::arg("facts"),
            nb::arg("policy") = nb::none(),
            nb::sig("def equivalent_to(self, other: SymInt | int, facts: QueryFacts, policy: ReasoningPolicy | None = None) -> Tribool"),
            "Whether self == other under an immutable snapshot, assuming every free symbol is integral."
        )
        .def(
            "equivalent_to",
            [](SymInt const& Self, SymInt const& Other, SymEnv const& Env, OptPolicy const& Policy)
            { return (Self == Other).prove(Env.rootScope(), resolve(Policy)); },
            nb::arg("other"),
            nb::arg("env"),
            nb::arg("policy") = nb::none(),
            nb::sig("def equivalent_to(self, other: SymInt | int, env: SymEnv, policy: ReasoningPolicy | None = None) -> Tribool"),
            "Whether self == other under the facts of the environment."
        )
        .def(
            "substitute",
            [](SymInt const& Self, SymIntSubstitutionMap const& Mapping) { return valueOrRaise(substituteChecked(Self, Mapping)); },
            nb::arg("mapping"),
            nb::sig("def substitute(self, mapping: Mapping[SymInt, SymInt | int]) -> SymInt"),
            "Replace integer symbols with integer expressions. EvaluationError: Undefined when the result is undefined, "
            "such as a division by zero, and NotInteger when an exact division leaves a remainder. OverflowError when "
            "the result needs an integer outside [-(2**63 - 1), 2**63 - 1] or exceeds the expression depth limit."
        )
        .def("__str__", nb::overload_cast<>(&SymInt::toString, nb::const_))
        .def("__repr__", [](SymInt const& Self) { return fmt::format("SymInt('{}')", Self.toString()); });

    // Every operator above accepts a plain int for the other operand through this conversion. bool and an int outside
    // [-(2**63 - 1), 2**63 - 1] are excluded by the predicate rather than by the constructor, which nanobind would report
    // on stderr as a failed implicit conversion; such an operand makes the operator raise TypeError.
    // nanobind exposes the predicate form only internally, through NB_CALL / NB_CTX; nb::implicitly_convertible<Source,
    // Target> and nb::init_implicit register their predicates the same way.
    bool (*const IsSymIntLiteral)(PyTypeObject*, PyObject*, nb::detail::cleanup_list*) noexcept =
        [](PyTypeObject*, PyObject* Value, nb::detail::cleanup_list*) noexcept
    {
        if (!PyLong_Check(Value) || PyBool_Check(Value))
            return false;
        int        Overflow = 0;
        auto const Small    = PyLong_AsLongLongAndOverflow(Value, &Overflow);
        return Overflow == 0 && Small != std::numeric_limits<long long>::min();
    };
    NB_CALL(implicitly_convertible)(NB_CTX, &typeid(SymInt), reinterpret_cast<void*>(IsSymIntLiteral), /* is_predicate = */ true);
}

}    // namespace musym::py
