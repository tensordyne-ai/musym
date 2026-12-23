// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tensordyne, Inc.

#include "Corpus.hpp"

#include <catch2/catch_test_macros.hpp>

namespace musym::bench
{

TEST_CASE("Shared setup and query work can be fastest in different passes")
{
    Setup const Slow { SetupKinds::Prepare, 0, 100 };
    Setup const Fast { SetupKinds::Prepare, 0, 10 };
    Answer      First { "True", 101, 131, { Slow } };
    Answer      Second { "True", 5, 15, { Slow } };
    REQUIRE(keepFastest(First, { "True", 110, 140, { Fast } }, 0));
    REQUIRE(keepFastest(Second, { "True", 5, 15, { Fast } }, 1));
    CHECK(First.Nanoseconds + Second.Nanoseconds == 16);
    CHECK(First.FullNanoseconds + Second.FullNanoseconds == 56);
    CHECK(Second.Setups.front().Nanoseconds + Second.Nanoseconds == 15);
}

TEST_CASE("A repeated query can share parsing with an earlier query and prepare its own facts")
{
    Setup const Parse { SetupKinds::Parse, 0, 30 };
    Answer      Best { "True", 101, 103, { Parse, { SetupKinds::Prepare, 1, 100 } } };
    REQUIRE(keepFastest(Best, { "True", 110, 112, { Parse, { SetupKinds::Prepare, 1, 10 } } }, 1));
    CHECK(Best.Nanoseconds == 11);
    REQUIRE(keepFastest(Best, { "True", 12, 14, { Parse, { SetupKinds::Prepare, 1, 5 } } }, 1));
    CHECK(Best.Nanoseconds == 6);
    CHECK(Best.FullNanoseconds == 8);
    CHECK_FALSE(keepFastest(Best, { "True", 12, 14, { Parse, { SetupKinds::Prepare, 0, 5 } } }, 1));
}

TEST_CASE("Only full timings include shared parse time")
{
    // The call time includes only a preparation, so parsing or encoding facts is no part of it.
    Setup const Parse { SetupKinds::Parse, 0, 30 };
    Answer      Encoded { "True", 5, 25, { { SetupKinds::Encode, 0, 20 } } };
    REQUIRE(keepFastest(Encoded, { "True", 4, 34, { { SetupKinds::Encode, 0, 10 } } }, 0));
    CHECK(Encoded.Nanoseconds == 4);
    CHECK(Encoded.FullNanoseconds == 15);
    Answer Best { "True", 101, 133, { Parse, { SetupKinds::Prepare, 0, 100 } } };
    REQUIRE(keepFastest(Best, { "True", 110, 142, { Parse, { SetupKinds::Prepare, 0, 10 } } }, 0));
    CHECK(Best.Nanoseconds == 11);
    CHECK(Best.FullNanoseconds == 43);
}

TEST_CASE("Call and full times can be fastest in different passes")
{
    Answer Best { "True", 1, 100 };
    REQUIRE(keepFastest(Best, { "True", 5, 10 }, 0));
    CHECK(Best.Nanoseconds == 1);
    CHECK(Best.FullNanoseconds == 10);
}

}    // namespace musym::bench
