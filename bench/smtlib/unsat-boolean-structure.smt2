; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026 Tensordyne, Inc.

; Since y >= 3, max(x, y) cannot be negative. The last two assertions require opposite values for |p q|.
(set-logic QF_LIA)
(declare-fun x () Int)
(declare-fun y () Int)
(declare-fun |p q| () Bool)
(define-fun mx ((a Int) (b Int)) Int (ite (>= a b) a b))
(assert (and (>= x 0) (> y (+ x 2))))
(assert (or |p q| (< (mx x y) 0)))
(assert (not |p q|))
(check-sat)
