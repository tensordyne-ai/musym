; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026 Tensordyne, Inc.

; Unsat: a square is never negative.
(set-logic QF_NIA)
(declare-fun x () Int)
(assert (< (* x x) 0))
(check-sat)
