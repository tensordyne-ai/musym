# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026 Tensordyne, Inc.

# musym-bench checks answer determinism and expected answers for musym, its core and Halide (README.md).

# A standalone benchmark build needs the parent project's musym target but skips its tests.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.25)
    project(musym_bench CXX)
    set(CMAKE_CXX_STANDARD 23)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    find_package(Catch2 3 REQUIRED)
    include(Catch)
    set(MUSYM_BUILD_TESTS OFF)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/.. musym)
endif()
enable_testing()
add_executable(musym_bench)
target_sources(musym_bench PRIVATE CoreAnswerer.cpp Corpus.cpp Main.cpp MusymAnswerer.cpp SmtLib.cpp)
set_target_properties(musym_bench PROPERTIES OUTPUT_NAME musym-bench)
# musym embeds and re-exports the core, so linking the core's archive too would add a second copy of it.
target_link_libraries(musym_bench PRIVATE musym::musym)
# The halide answerer needs Halide's C++ library: a directory with include/Halide.h and lib64/libHalide.so
# (setup_halide.sh). The default build leaves it out.
set(MUSYM_HALIDE_DIR "" CACHE PATH "Halide's C++ library for musym-bench's halide answerer")
if(MUSYM_HALIDE_DIR)
    target_sources(musym_bench PRIVATE HalideAnswerer.cpp)
    target_include_directories(musym_bench SYSTEM PRIVATE ${MUSYM_HALIDE_DIR}/include)
    target_link_libraries(musym_bench PRIVATE ${MUSYM_HALIDE_DIR}/lib64/libHalide.so)
    set_property(TARGET musym_bench APPEND PROPERTY BUILD_RPATH ${MUSYM_HALIDE_DIR}/lib64)
else()
    target_sources(musym_bench PRIVATE NoHalideAnswerer.cpp)
endif()

# Unit tests for timing and SMT-LIB translation.
add_executable(musym_bench_test Corpus.cpp CorpusTest.cpp SmtLib.cpp SmtLibTest.cpp)
set_target_properties(musym_bench_test PROPERTIES OUTPUT_NAME musym-bench-test)
target_link_libraries(musym_bench_test PRIVATE musym::musym Catch2::Catch2WithMain)
catch_discover_tests(
    musym_bench_test
    DISCOVERY_MODE
    PRE_TEST
    TEST_PREFIX
    "musym-bench: "
    PROPERTIES
    LABELS
    bench
    TIMEOUT
    60)

# Compile the musym driver in every default build to catch errors even without SymEngine. symengine/CMakeLists.txt
# builds both drivers when SymEngine is available.
add_executable(musym_suite symengine/MusymSuite.cpp)
set_target_properties(musym_suite PROPERTIES OUTPUT_NAME musym-suite)
target_link_libraries(musym_suite PRIVATE musym::musym)

find_program(MUSYM_XZ xz)
if(NOT MUSYM_XZ)
    message(STATUS "xz not found: the musym-bench determinism tests are not registered")
    return()
endif()

set(CORPORA_DIR ${CMAKE_CURRENT_BINARY_DIR}/corpora)
file(MAKE_DIRECTORY ${CORPORA_DIR})
# One line per corpus: a ported corpus (README.md, Ported corpora) adds its line, and a line to MUSYM_BENCH_LARGE when
# its check takes more than a few seconds.
set(MUSYM_BENCH_CORPORA)
list(APPEND MUSYM_BENCH_CORPORA mlir)
list(APPEND MUSYM_BENCH_CORPORA torch)
list(APPEND MUSYM_BENCH_CORPORA e2e)
list(APPEND MUSYM_BENCH_CORPORA fuzz)
list(APPEND MUSYM_BENCH_CORPORA xla-tests)
list(APPEND MUSYM_BENCH_CORPORA tinygrad-tests)
list(APPEND MUSYM_BENCH_CORPORA tvm-tests)
list(APPEND MUSYM_BENCH_CORPORA halide-tests)
list(APPEND MUSYM_BENCH_CORPORA halide-rules)
list(APPEND MUSYM_BENCH_CORPORA halide-rule-instances)
list(APPEND MUSYM_BENCH_CORPORA jax-tests)
set(MUSYM_BENCH_LARGE)
list(APPEND MUSYM_BENCH_LARGE e2e)
list(APPEND MUSYM_BENCH_LARGE fuzz)
# `musym_bench corpora` cannot build these recordings.
set(MUSYM_BENCH_UNPUBLISHED e2e fuzz)
# Skip absent corpora and check determinism even without expected answers. Checkouts with internal/ require the full
# data set so missing files fail the build instead of silently removing checks.
set(RequireCorpusData OFF)
if(IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/internal")
    set(RequireCorpusData ON)
endif()
# Adding or removing data changes which tests CMake registers.
file(GLOB CorpusData CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/corpora/*.tsv.xz
     ${CMAKE_CURRENT_SOURCE_DIR}/expected/*.xz)
set(UNPACKED)
foreach(Corpus ${MUSYM_BENCH_CORPORA})
    set(Packed ${CMAKE_CURRENT_SOURCE_DIR}/corpora/${Corpus}.tsv.xz)
    if(NOT RequireCorpusData AND NOT EXISTS ${Packed})
        if(Corpus IN_LIST MUSYM_BENCH_UNPUBLISHED)
            message(STATUS "Skipping unpublished corpus ${Corpus}.")
        else()
            message(STATUS "Skipping missing corpus ${Corpus}. Build it with `python -m musym_bench corpora`.")
        endif()
        continue()
    endif()
    set(Tsv ${CORPORA_DIR}/${Corpus}.tsv)
    add_custom_command(
        OUTPUT ${Tsv}
        COMMAND ${MUSYM_XZ} -dc ${Packed} > ${Tsv}
        DEPENDS ${Packed}
        COMMENT "Unpacking musym corpus ${Corpus}"
        VERBATIM)
    list(APPEND UNPACKED ${Tsv})
    set(Labels bench)
    if(Corpus IN_LIST MUSYM_BENCH_LARGE)
        list(APPEND Labels bench-large)
    endif()
    foreach(Answerer musym-low musym-medium musym-high)
        set(PackedExpected ${CMAKE_CURRENT_SOURCE_DIR}/expected/${Corpus}.${Answerer}.xz)
        if(NOT RequireCorpusData AND NOT EXISTS ${PackedExpected})
            set(Test "musym-bench: ${Answerer} answers to ${Corpus} are deterministic")
            add_test(NAME ${Test} COMMAND musym_bench check ${Tsv} --answerer ${Answerer})
            set_tests_properties(${Test} PROPERTIES LABELS "${Labels}" TIMEOUT 3600)
            continue()
        endif()
        set(Expected ${CORPORA_DIR}/${Corpus}.${Answerer}.expected)
        add_custom_command(
            OUTPUT ${Expected}
            COMMAND ${MUSYM_XZ} -dc ${PackedExpected} > ${Expected}
            DEPENDS ${PackedExpected}
            COMMENT "Unpacking the expected ${Answerer} answers to ${Corpus}"
            VERBATIM)
        list(APPEND UNPACKED ${Expected})
        set(Test "musym-bench: ${Answerer} answers to ${Corpus} are the expected ones and deterministic")
        add_test(NAME ${Test} COMMAND musym_bench check ${Tsv} --answerer ${Answerer} --expected ${Expected})
        set_tests_properties(${Test} PROPERTIES LABELS "${Labels}" TIMEOUT 3600)
    endforeach()
endforeach()
# SmtTest.cmake requires both the exit code 0 and output matching Pattern.
function(musym_bench_smt_test Test Answerer Script Option Pattern)
    add_test(NAME ${Test}
             COMMAND ${CMAKE_COMMAND} -DBENCH=$<TARGET_FILE:musym_bench> -DANSWERER=${Answerer} -DSCRIPT=${Script}
                     -DOPTION=${Option} "-DPATTERN=${Pattern}" -P ${CMAKE_CURRENT_SOURCE_DIR}/SmtTest.cmake)
    set_tests_properties(${Test} PROPERTIES LABELS bench TIMEOUT 60)
endfunction()
# Each SMT-LIB script's name starts with the answer `musym-bench smt` must give.
file(GLOB SMTLIB_SCRIPTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/smtlib/*.smt2)
foreach(Script ${SMTLIB_SCRIPTS})
    get_filename_component(Name ${Script} NAME_WE)
    string(REGEX MATCH "^[a-z]+" Answer ${Name})
    musym_bench_smt_test("musym-bench: smt answers ${Name}" musym-medium ${Script} "" "\"answer\": \"${Answer}\"")
endforeach()
set(SMTLIB_DIR ${CMAKE_CURRENT_SOURCE_DIR}/smtlib)
musym_bench_smt_test(
    "musym-bench: smt --satisfiable decides unsat-boolean-structure at Medium" musym-high
    ${SMTLIB_DIR}/unsat-boolean-structure.smt2 --satisfiable
    "\"answer\": \"unsat\".*\"queries\": 1,.*\"decisive\": \"core\"")
musym_bench_smt_test(
    "musym-bench: smt --satisfiable decides unknown-satisfiable at High" musym-high
    ${SMTLIB_DIR}/unknown-satisfiable.smt2 --satisfiable
    "\"answer\": \"sat\".*\"queries\": 2,.*\"decisive\": \"point\"")
musym_bench_smt_test(
    "musym-bench: smt --print-facts prints the translation of unsat-boolean-structure and asks nothing" musym-high
    ${SMTLIB_DIR}/unsat-boolean-structure.smt2 --print-facts
    "\\) \\+ 1\\) <= 0\nfact\tv2 <= 0\n{\"answer\": \"unknown\".*\"queries\": 0,")
find_package(Python3 COMPONENTS Interpreter)
# Python checks use only the standard library and import musym_bench from its source directory.
set(MUSYM_BENCH_PYTHON "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python;PYTHONDONTWRITEBYTECODE=1")
# Run the multithreaded recording test under ThreadSanitizer to catch data races.
if(MUSYM_QUERY_RECORDER AND Python3_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/corpora/mlir.tsv.xz)
    set(Test "musym-bench: musym records the queries and counts of check from 4 threads")
    add_test(NAME ${Test} COMMAND ${Python3_EXECUTABLE} -m musym_bench.recording_check $<TARGET_FILE:musym_bench>
                                  ${CORPORA_DIR}/mlir.tsv --threads 4)
    set_tests_properties(${Test} PROPERTIES LABELS bench TIMEOUT 600 ENVIRONMENT "${MUSYM_BENCH_PYTHON}")
elseif(MUSYM_QUERY_RECORDER)
    message(STATUS "Skipping the musym recording test because Python 3 or the mlir corpus is missing")
endif()
if(Python3_FOUND AND Python3_VERSION VERSION_GREATER_EQUAL 3.12)
    set(Test "musym-bench answer: shared setup time is attributed to the first query")
    add_test(NAME ${Test} COMMAND ${Python3_EXECUTABLE} -m musym_bench.setup_check $<TARGET_FILE:musym_bench>)
    set_tests_properties(${Test} PROPERTIES LABELS bench TIMEOUT 60 ENVIRONMENT "${MUSYM_BENCH_PYTHON}")
else()
    message(STATUS "Python 3.12 or newer not found: the musym-bench setup test is not registered")
endif()
add_custom_target(musym_bench_corpora ALL DEPENDS ${UNPACKED})
add_dependencies(musym_bench musym_bench_corpora)
