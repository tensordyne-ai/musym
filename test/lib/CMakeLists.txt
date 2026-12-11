# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026 Tensordyne, Inc.

enable_testing()

add_executable(musym_test)
target_sources(
    musym_test
    PRIVATE CanonicalizationCacheTest.cpp
            CanonicalizeTest.cpp
            DifferenceTest.cpp
            FactPointsTest.cpp
            FuzzModel.cpp
            HighEffortTest.cpp
            IntegerRangeCacheTest.cpp
            IslOracleTest.cpp
            Main.cpp
            PoolTest.cpp
            PrintTest.cpp
            ProveCacheTest.cpp
            ProveTest.cpp
            QueryFactsTest.cpp
            RangeAnalysisTest.cpp
            ReasoningFuzzTest.cpp
            ReasoningPolicyTest.cpp
            SortsTest.cpp
            SymEnvTest.cpp
            SymIntNodeTest.cpp
            SymIntTest.cpp)
set_target_properties(musym_test PROPERTIES OUTPUT_NAME musym-test)
target_link_libraries(musym_test PRIVATE musym::musym Catch2::Catch2)
# Tests include private headers from lib.
target_include_directories(musym_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../lib)

# Register non-fuzz tests per process default effort with effort labels. Register fuzz tests under High with Catch2 tag
# labels; they check every effort internally. ReasoningFuzzTest.cpp splits fuzz cases into parallel tests.
foreach(Effort high medium)
    catch_discover_tests(
        musym_test
        DISCOVERY_MODE
        PRE_TEST
        TEST_SPEC
        "~[fuzz]"
        EXTRA_ARGS
        --reasoning-effort=${Effort}
        TEST_PREFIX
        "${Effort}: "
        PROPERTIES
        LABELS
        ${Effort})
endforeach()
catch_discover_tests(
    musym_test
    DISCOVERY_MODE
    PRE_TEST
    TEST_SPEC
    "[fuzz]"
    EXTRA_ARGS
    --reasoning-effort=high
    TEST_PREFIX
    "high: "
    ADD_TAGS_AS_LABELS)
