; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026 Tensordyne, Inc.

; SMT-LIB can satisfy this script by assigning 5 to (div x 0). Division by zero is undefined in musym,
; and the translator requires a nonzero literal divisor.
(set-logic QF_NIA)
(declare-fun x () Int)
(declare-fun y () Int)
(assert (= (div x y) 5))
(assert (= y 0))
(check-sat)
