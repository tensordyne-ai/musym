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
# Before version 20, libc++ requires -fexperimental-library for std::jthread (Apple Clang 17 and Clang 19 with libc++).
# Check whether the tests can compile and link without the flag.
include(CheckCXXSourceCompiles)
block()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
check_cxx_source_compiles("#include <thread>\nint main() { std::jthread Thread { [] {} }; }" MUSYM_HAVE_JTHREAD)
endblock()
if(NOT MUSYM_HAVE_JTHREAD)
    target_compile_options(musym_test PRIVATE -fexperimental-library)
    target_link_options(musym_test PRIVATE -fexperimental-library)
endif()

# Register non-fuzz tests per process default effort with effort labels. Register fuzz tests under High with Catch2 tag
# labels; they check every effort internally. ReasoningFuzzTest.cpp splits fuzz cases into parallel tests.
foreach(Effort high medium)
    set(DiscoveryArgs DISCOVERY_MODE PRE_TEST EXTRA_ARGS --reasoning-effort=${Effort} TEST_PREFIX "${Effort}: ")
    catch_discover_tests(
        musym_test
        ${DiscoveryArgs}
        TEST_SPEC
        "~[fuzz]~[shared-division-operands]"
        PROPERTIES
        LABELS
        ${Effort})
    catch_discover_tests(
        musym_test
        ${DiscoveryArgs}
        TEST_SPEC
        "[shared-division-operands]"
        PROPERTIES
        LABELS
        ${Effort}
        TIMEOUT
        60)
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

# Check the symbols that libmusym exports, unless a parent project supplies musym as another kind of target.
get_target_property(musym_type musym TYPE)
if(musym_type STREQUAL "SHARED_LIBRARY")
    add_test(NAME musym_exports COMMAND ${CMAKE_COMMAND} -DNM=${CMAKE_NM} -DLIBRARY=$<TARGET_FILE:musym> -P
                                        ${CMAKE_CURRENT_SOURCE_DIR}/CheckExports.cmake)
endif()
