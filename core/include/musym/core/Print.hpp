// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>

#include "musym/core/Expr.hpp"
#include "musym/core/Relation.hpp"

namespace musym::core
{

/// \brief Maps a symbol name to its printed text, e.g. a table lookup or an anonymous name.
/// \details Must not throw: the core is built without exceptions.
using SymbolRenderer = std::function<std::string(std::string const&)>;

/// \brief Diagnostic text retains up to 1 MiB per expression or sum before the truncation marker.
inline constexpr std::size_t MaxPrintedLength = std::size_t { 1 } << 20U;

/// \brief Prints \p Value in the syntax that \c parseExpr reads back, e.g. `floordiv(x + 3, 8)`.
/// \details When \p RenderSymbol is given, each symbol prints as `(*RenderSymbol)(name)` instead of its name. The text
///          then parses back, with the symbols renamed, only if the rendered names are distinct identifiers.
///          Output is unbounded. It repeats shared subexpressions at each use, so length can grow exponentially with depth.
std::string toString(Expr Value, SymbolRenderer const* RenderSymbol = nullptr);

/// \brief Returns \c toString(Value, RenderSymbol) if it fits in \p MaxLength bytes, or \c std::nullopt.
/// \details Stops expanding subexpressions once the output exceeds \p MaxLength.
std::optional<std::string> toBoundedString(Expr Value, std::size_t MaxLength, SymbolRenderer const* RenderSymbol = nullptr);

/// \brief Prints \p Value in the same syntax as \c toString. If the text exceeds \c MaxPrintedLength bytes,
///        keeps that prefix and appends `<truncated>`.
/// \details Truncated text cannot be parsed. Use \c toString or \c toBoundedString for parsing, hashing or comparison.
std::string toDiagnosticString(Expr Value);

/// \brief Prints the sum of \p Terms and \p Constant as \c toString prints an addition, e.g. `x - 2*y + 3`.
/// \details The terms print in the given order and the constant last. No terms print \p Constant alone, e.g. `0`.
///          Output is unbounded and supports all int64 coefficients and constants, including INT64_MIN.
std::string toString(std::span<Term const> Terms, std::int64_t Constant, SymbolRenderer const* RenderSymbol = nullptr);

/// \brief Returns \c toString(Terms, Constant, RenderSymbol) if it fits in \p MaxLength bytes, or \c std::nullopt.
/// \see toBoundedString(Expr, std::size_t, SymbolRenderer const*)
std::optional<std::string>
toBoundedString(std::span<Term const> Terms, std::int64_t Constant, std::size_t MaxLength, SymbolRenderer const* RenderSymbol = nullptr);

/// \brief Prints the sum of \p Terms and \p Constant with the diagnostic truncation limit.
/// \see toDiagnosticString(Expr)
std::string toDiagnosticString(std::span<Term const> Terms, std::int64_t Constant);

/// \brief Prints a normalized relation as `Value == 0`, `Value != 0` or `Value <= 0`.
/// \details A failed construction prints its null expression as `<null>`; this diagnostic text cannot be parsed.
std::string toString(Relation const& Value);

/// \brief Prints a Boolean as `True` or `False`, or a normalized relation.
std::string toString(RelationResult const& Value);

}    // namespace musym::core
