; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026 Tensordyne, Inc.

; With Euclidean division by -3, the first assertion fixes x = 15 and y = -5.
; The two ite branches give 15 and -10. Neither can satisfy the second assertion.
(set-logic QF_LIA)
(declare-fun x () Int)
(declare-fun y () Int)
(assert (let ((s (+ x y))) (and (= s 10) (distinct x y) (= (mod x 2) 1) (= (div y (- 3)) 2))))
(assert (> (ite (> x 3) x (* 2 y)) 100))
(check-sat)
