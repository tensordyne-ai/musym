# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026 Tensordyne, Inc.

# Require at least one export and check every mangled name against the *5musym* pattern of lib/musym.map and
# lib/musym.exp.
#
# cmake -DNM=<nm> -DLIBRARY=<libmusym> -P CheckExports.cmake
if(CMAKE_HOST_APPLE)
    set(_nm_options -g --defined-only)
else()
    set(_nm_options -D --defined-only)
endif()
execute_process(COMMAND ${NM} ${_nm_options} ${LIBRARY} OUTPUT_VARIABLE _nm_output COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCHALL "[^\n]+" _unexpected_exports "${_nm_output}")
list(FILTER _unexpected_exports EXCLUDE REGEX "5musym")
list(LENGTH _unexpected_exports _unexpected_count)
if(_unexpected_count GREATER 0)
    list(JOIN _unexpected_exports "\n" _unexpected_exports)
    message(FATAL_ERROR "${_unexpected_count} exports from ${LIBRARY} do not match *5musym*:\n${_unexpected_exports}")
endif()
if(NOT _nm_output MATCHES "5musym")
    message(FATAL_ERROR "${LIBRARY} exports no symbols matching *5musym*.")
endif()
