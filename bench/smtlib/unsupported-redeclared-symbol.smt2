; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026 Tensordyne, Inc.

; Reject the second declaration of a so numbering by the declaration count cannot give a and c the same name.
(set-logic QF_LIA)
(declare-fun a () Int)
(declare-fun b () Int)
(declare-fun a () Int)
(declare-fun c () Int)
(assert (= a 0))
(assert (= c 1))
(check-sat)
