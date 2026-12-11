// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/core/Print.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>
#include <variant>

namespace musym::core
{
namespace
{

/// \brief The absolute value of \p Value, defined for INT64_MIN too.
std::uint64_t magnitude(std::int64_t const Value)
{
    return Value < 0 ? 0 - static_cast<std::uint64_t>(Value) : static_cast<std::uint64_t>(Value);
}

constexpr std::size_t NoLengthLimit = std::numeric_limits<std::size_t>::max();

class Printer final
{
public:
    Printer(SymbolRenderer const* RenderSymbol, std::size_t MaxLength) : mRenderSymbol(RenderSymbol), mMaxLength(MaxLength) {}

    void print(Expr const Value)
    {
        if (mOut.size() > mMaxLength)
            return;
        switch (Value->kind())
        {
        case Kinds::Const: mOut += std::to_string(Value->value()); return;
        case Kinds::Sym: mOut += mRenderSymbol != nullptr ? (*mRenderSymbol)(Value->name()) : Value->name(); return;
        case Kinds::Add: sum(Value->terms(), Value->value()); return;
        case Kinds::Mul:
        {
            bool First = true;
            for (auto const& F : Value->terms())
            {
                if (!First)
                    mOut += '*';
                First = false;
                operand(F.Operand);
                if (F.Coefficient != 1)
                {
                    mOut += "**";
                    mOut += std::to_string(F.Coefficient);
                }
            }
            return;
        }
        case Kinds::FloorDiv: call("floordiv", Value); return;
        case Kinds::CeilDiv: call("ceildiv", Value); return;
        case Kinds::Mod: call("mod", Value); return;
        case Kinds::TruncDiv: call("truncdiv", Value); return;
        case Kinds::ExactDiv: call("exactdiv", Value); return;
        case Kinds::Min: call("min", Value); return;
        case Kinds::Max: call("max", Value); return;
        case Kinds::Abs: call("abs", Value); return;
        }
    }

    void sum(std::span<Term const> const Terms, std::int64_t const Constant)
    {
        bool First = true;
        for (auto const& T : Terms)
        {
            if (!First)
                mOut += T.Coefficient < 0 ? " - " : " + ";
            else if (T.Coefficient < 0)
                mOut += '-';
            First = false;
            if (auto const Magnitude = magnitude(T.Coefficient); Magnitude != 1)
            {
                mOut += std::to_string(Magnitude);
                mOut += '*';
            }
            operand(T.Operand);
        }
        if (First)
            mOut += std::to_string(Constant);
        else if (Constant != 0)
        {
            mOut += Constant < 0 ? " - " : " + ";
            mOut += std::to_string(magnitude(Constant));
        }
    }

    std::string textWithTruncation() &&
    {
        if (mOut.size() > mMaxLength)
        {
            mOut.resize(mMaxLength);
            mOut += "<truncated>";
        }
        return std::move(mOut);
    }

    std::optional<std::string> textWithinLimit() &&
    {
        if (mOut.size() > mMaxLength)
            return std::nullopt;
        return std::move(mOut);
    }

private:
    /// \brief Prints a summand or factor operand, parenthesized when it is a sum.
    void operand(Expr const Value)
    {
        if (Value->kind() == Kinds::Add)
        {
            mOut += '(';
            print(Value);
            mOut += ')';
        }
        else
            print(Value);
    }

    void call(std::string_view const Name, Expr const Value)
    {
        mOut += Name;
        mOut += '(';
        bool First = true;
        for (auto const A : Value->args())
        {
            if (!First)
                mOut += ", ";
            First = false;
            print(A);
        }
        mOut += ')';
    }

    SymbolRenderer const* mRenderSymbol;
    std::size_t           mMaxLength;
    std::string           mOut;
};

std::string printWithTruncation(Expr const Value, SymbolRenderer const* const RenderSymbol, std::size_t const MaxLength)
{
    assert(Value && "printing a null expression");
    Printer P { RenderSymbol, MaxLength };
    P.print(Value);
    return std::move(P).textWithTruncation();
}

}    // namespace

std::string toString(Expr const Value, SymbolRenderer const* const RenderSymbol)
{
    return printWithTruncation(Value, RenderSymbol, NoLengthLimit);
}

std::string toDiagnosticString(Expr const Value)
{
    return printWithTruncation(Value, nullptr, MaxPrintedLength);
}

std::optional<std::string> toBoundedString(Expr const Value, std::size_t const MaxLength, SymbolRenderer const* const RenderSymbol)
{
    assert(Value && "printing a null expression");
    Printer P { RenderSymbol, MaxLength };
    P.print(Value);
    return std::move(P).textWithinLimit();
}

std::string toString(std::span<Term const> const Terms, std::int64_t const Constant, SymbolRenderer const* const RenderSymbol)
{
    Printer P { RenderSymbol, NoLengthLimit };
    P.sum(Terms, Constant);
    return std::move(P).textWithTruncation();
}

std::optional<std::string> toBoundedString(
    std::span<Term const> const Terms, std::int64_t const Constant, std::size_t const MaxLength, SymbolRenderer const* const RenderSymbol
)
{
    Printer P { RenderSymbol, MaxLength };
    P.sum(Terms, Constant);
    return std::move(P).textWithinLimit();
}

std::string toDiagnosticString(std::span<Term const> const Terms, std::int64_t const Constant)
{
    Printer P { nullptr, MaxPrintedLength };
    P.sum(Terms, Constant);
    return std::move(P).textWithTruncation();
}

std::string toString(Relation const& Value)
{
    auto Out = Value.Value ? toString(Value.Value) : "<null>";
    Out += ' ';
    Out += operatorOf(Value.Kind);
    Out += " 0";
    return Out;
}

std::string toString(RelationResult const& Value)
{
    if (auto const* Truth = std::get_if<bool>(&Value))
        return *Truth ? "True" : "False";
    return toString(std::get<Relation>(Value));
}

}    // namespace musym::core
