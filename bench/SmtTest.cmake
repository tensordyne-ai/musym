# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026 Tensordyne, Inc.

# Runs `BENCH smt ANSWERER SCRIPT OPTION` and fails unless it exits with 0 and its output matches PATTERN. A test with
# only PASS_REGULAR_EXPRESSION ignores the exit code, so a sanitizer report printed after the answer would pass.
execute_process(
    COMMAND ${BENCH} smt ${ANSWERER} ${SCRIPT} ${OPTION}
    OUTPUT_VARIABLE Output
    ERROR_VARIABLE Output
    RESULT_VARIABLE Result)
message("${Output}")
if(NOT Result EQUAL 0)
    message(FATAL_ERROR "musym-bench smt exited with ${Result}")
endif()
if(NOT Output MATCHES "${PATTERN}")
    message(FATAL_ERROR "The output does not match ${PATTERN}")
endif()
