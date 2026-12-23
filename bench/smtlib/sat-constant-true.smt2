; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026 Tensordyne, Inc.

; The assertion simplifies to true, so musym reports sat without querying the reasoner.
(set-logic QF_LIA)
(declare-fun x () Int)
(assert (= (+ x 1) (+ 1 x)))
(check-sat)
