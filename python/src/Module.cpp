// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <variant>

#include <fmt/format.h>
#include <nanobind/nanobind.h>

#include "musym/Errors.hpp"
#include "musym/SymInt.hpp"

#include "Common.hpp"

namespace musym::py
{

namespace
{

/// \brief The error kinds, bound by name so that reordering the C++ enumerators cannot change a Python kind.
///
/// An enumerator missing here fails the cast in raiseError instead of being reported as another kind.
void bindErrorKinds(nb::module_& m)
{
    nb::enum_<SortErrorKinds>(m, "SortErrorKind", "Why a value could not be used as the requested symbolic sort.")
        .value("RelationalInIntegerContext", SortErrorKinds::RelationalInIntegerContext)
        .value("ArithmeticInPredicateContext", SortErrorKinds::ArithmeticInPredicateContext);

    nb::enum_<EvaluationErrorKinds>(m, "EvaluationErrorKind", "Why exact integer evaluation could not produce a value.")
        .value("NotStatic", EvaluationErrorKinds::NotStatic)
        .value("NotInteger", EvaluationErrorKinds::NotInteger)
        .value("Undefined", EvaluationErrorKinds::Undefined);
}

template<typename KindT>
[[noreturn]] void raiseError(char const* Class, KindT const Kind, std::string const& Detail)
{
    auto const Exception = nb::module_::import_("musym.errors").attr(Class)(nb::cast(Kind), Detail);
    PyErr_SetObject(Exception.type().ptr(), Exception.ptr());
    throw nb::python_error();
}

/// \throws nb::type_error for a bool or a non-int, naming the argument by \p What.
void requireInt(nb::handle Value, char const* What)
{
    if (nb::isinstance<nb::bool_>(Value))
        throw nb::type_error(fmt::format("{} must be an int, not a bool", What).c_str());
    if (!nb::isinstance<nb::int_>(Value))
        throw nb::type_error(fmt::format("{} must be an int", What).c_str());
}

}    // namespace

std::int64_t int64FromInt(nb::handle Value, char const* What)
{
    requireInt(Value, What);
    // Literals are int64 in [-INT64_MAX, INT64_MAX], the range of musym's integers
    int        Overflow = 0;
    auto const Small    = PyLong_AsLongLongAndOverflow(Value.ptr(), &Overflow);
    if (Overflow != 0 || Small == std::numeric_limits<long long>::min())
        throw std::overflow_error(fmt::format("{} must lie in [-(2**63 - 1), 2**63 - 1]", What));
    return static_cast<std::int64_t>(Small);
}

std::uint64_t exponentFromInt(nb::handle Value)
{
    requireInt(Value, "the exponent");
    int        Overflow = 0;
    auto const Small    = PyLong_AsLongLongAndOverflow(Value.ptr(), &Overflow);
    if (Overflow < 0 || (Overflow == 0 && Small < 0))
        throw nb::value_error("the exponent must be non-negative");
    if (Overflow == 0)
        return static_cast<std::uint64_t>(Small);
    auto const Large = PyLong_AsUnsignedLongLong(Value.ptr());
    if (Large == std::numeric_limits<unsigned long long>::max() && PyErr_Occurred() != nullptr)
    {
        PyErr_Clear();
        throw std::overflow_error("the exponent must be below 2**64");
    }
    return static_cast<std::uint64_t>(Large);
}

void raise(SortError const& Error)
{
    raiseError("SortError", Error.Kind, Error.Detail);
}

void raise(ParseFailure const& Failure)
{
    if (auto const* Parse = std::get_if<ParseError>(&Failure))
        throw nb::value_error(Parse->Detail.c_str());
    raise(std::get<SortError>(Failure));
}

void raise(EvaluationError const& Error)
{
    raiseError("EvaluationError", Error.Kind, Error.Detail);
}

}    // namespace musym::py

namespace nb = nanobind;

NB_MODULE(_musym, m)
{
    musym::py::bindErrorKinds(m);
    musym::py::bindTribool(m);
    musym::py::bindSymPredicate(m);
    musym::py::bindSymInt(m);
    musym::py::bindReasoning(m);
}
