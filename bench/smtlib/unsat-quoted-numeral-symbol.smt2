; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026 Tensordyne, Inc.

; The first assertion uses |5| as a Boolean symbol and 5 as a numeral. It fixes x = 5, so x + 1 must equal 6.
(set-logic QF_LIA)
(declare-fun |5| () Bool)
(declare-fun x () Int)
(assert (and |5| (= x 5)))
(assert (not (= (+ x 1) 6)))
(check-sat)
