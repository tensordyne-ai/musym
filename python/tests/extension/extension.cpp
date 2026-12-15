// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "musym/SymInt.hpp"

namespace nb = nanobind;

// Import musym first. It registers musym::SymInt in the shared nanobind domain, so this module
// can use the type without binding it again.
NB_MODULE(musym_test_extension, m)
{
    m.def("twice", [](musym::SymInt const& Value) { return Value + Value; }, "The sum of a value with itself.");
    m.def("symbol", [](std::string const& Name) { return musym::SymInt::symbol(Name); }, "A symbol created in C++.");
}
