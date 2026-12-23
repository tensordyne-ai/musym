; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026 Tensordyne, Inc.

; The script is satisfiable. The default entailment check returns unknown, and --satisfiable at High returns sat.
(set-logic QF_LIA)
(declare-fun x () Int)
(assert (and (> x 0) (< x 5)))
(check-sat)
