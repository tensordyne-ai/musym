# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026 Tensordyne, Inc.

enable_testing()

add_executable(musym_core_test)
target_sources(musym_core_test PRIVATE CheckedIntTest.cpp ExprTest.cpp NodeMapTest.cpp PropertyTest.cpp
                                       ReasonerTest.cpp)
set_target_properties(musym_core_test PROPERTIES OUTPUT_NAME musym-core-test)
target_link_libraries(musym_core_test PRIVATE musym_core Catch2::Catch2 Catch2::Catch2WithMain)
catch_discover_tests(musym_core_test DISCOVERY_MODE PRE_TEST)
