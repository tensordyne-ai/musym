; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026 Tensordyne, Inc.

; 2x - 3 is never 0 for an integer x, so the comparison simplifies to true when musym builds it, and musym reports
; sat without querying the reasoner.
(set-logic QF_LIA)
(declare-fun x () Int)
(assert (not (= (* 2 x) 3)))
(check-sat)
