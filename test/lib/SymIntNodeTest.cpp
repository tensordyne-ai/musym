// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "musym/SymIntNode.hpp"

#include <string>

#include <catch2/catch_all.hpp>

#include "musym/SymInt.hpp"

namespace musym::test
{

namespace
{

// The expression rebuilt from its nodes, one level at a time
SymInt rebuilt(SymInt const& Value)
{
    SymIntNode const S = nodeOf(Value);
    switch (S.Kind)
    {
    case NodeKinds::Const: return SymInt { S.Value };
    case NodeKinds::Sym: return SymInt::symbol(S.Name);
    case NodeKinds::Add:
    {
        SymInt Sum { S.Value };
        for (SymIntTerm const& Term : S.Terms)
            Sum += SymInt { Term.Coefficient } * rebuilt(Term.Operand);
        return Sum;
    }
    case NodeKinds::Mul:
    {
        SymInt Product { 1 };
        for (SymIntTerm const& Term : S.Terms)
            Product *= power(rebuilt(Term.Operand), static_cast<std::uint64_t>(Term.Coefficient));
        return Product;
    }
    case NodeKinds::FloorDiv: return divFloor(rebuilt(S.Args.at(0)), rebuilt(S.Args.at(1)));
    case NodeKinds::CeilDiv: return divCeil(rebuilt(S.Args.at(0)), rebuilt(S.Args.at(1)));
    case NodeKinds::Mod: return moduloSize(rebuilt(S.Args.at(0)), rebuilt(S.Args.at(1)));
    case NodeKinds::TruncDiv: return divTruncate(rebuilt(S.Args.at(0)), rebuilt(S.Args.at(1)));
    case NodeKinds::ExactDiv: return SymInt::parse(Value.toString()).value();
    case NodeKinds::Min:
    case NodeKinds::Max:
    {
        SymIntList Operands;
        for (SymInt const& Operand : S.Args)
            Operands.push_back(rebuilt(Operand));
        return S.Kind == NodeKinds::Min ? min(Operands) : max(Operands);
    }
    case NodeKinds::Abs: return abs(rebuilt(S.Args.at(0)));
    }
    return Value;
}

void checkRebuilds(std::string const& Text)
{
    SymInt const Value = SymInt::parse(Text).value();
    INFO(Text << " is " << Value.toString());
    CHECK(structurallyEqual(rebuilt(Value), Value));
}

}    // namespace

TEST_CASE("The nodes of an expression", "[musym][node]")
{
    SECTION("A literal and a symbol are leaves")
    {
        SymIntNode const Literal = nodeOf(SymInt { -7 });
        CHECK(Literal.Kind == NodeKinds::Const);
        CHECK(Literal.Value == -7);

        SymIntNode const Symbol = nodeOf(SymInt::symbol("len"));
        CHECK(Symbol.Kind == NodeKinds::Sym);
        CHECK(Symbol.Name == "len");
    }

    SECTION("A sum has a constant and scaled terms")
    {
        SymIntNode const Sum = nodeOf(SymInt { 2 } * SymInt::symbol("k") + 3);
        REQUIRE(Sum.Kind == NodeKinds::Add);
        CHECK(Sum.Value == 3);
        REQUIRE(Sum.Terms.size() == 1);
        CHECK(Sum.Terms[0].Coefficient == 2);
        CHECK(structurallyEqual(Sum.Terms[0].Operand, SymInt::symbol("k")));
    }

    SECTION("A product has factors with exponents")
    {
        SymIntNode const Product = nodeOf(SymInt::symbol("a") * SymInt::symbol("a") * SymInt::symbol("b"));
        REQUIRE(Product.Kind == NodeKinds::Mul);
        REQUIRE(Product.Terms.size() == 2);
        CHECK(Product.Terms[0].Coefficient + Product.Terms[1].Coefficient == 3);
        CHECK(Product.Value == 0);
        CHECK(Product.Args.empty());
    }

    SECTION("A division has a dividend and a divisor")
    {
        SymIntNode const Division = nodeOf(divFloor(SymInt::symbol("k") + 127, SymInt { 128 }));
        REQUIRE(Division.Kind == NodeKinds::FloorDiv);
        REQUIRE(Division.Args.size() == 2);
        CHECK(structurallyEqual(Division.Args[0], SymInt::symbol("k") + 127));
        CHECK(structurallyEqual(Division.Args[1], 128));
        CHECK(Division.Terms.empty());
    }

    SECTION("Rebuilding an expression from its nodes gives the expression")
    {
        checkRebuilds("x");
        checkRebuilds("3*x - 2*y + 7");
        checkRebuilds("x*x*y");
        checkRebuilds("floor((k + 127)/128)*128");
        checkRebuilds("ceiling((x + y)/3) - x");
        checkRebuilds("min(x, 512) + max(y, 2*x, 1)");
        checkRebuilds("i*(len + 1)");
        checkRebuilds("truncate(x/4) + abs(y - x)");
    }
}

}    // namespace musym::test
