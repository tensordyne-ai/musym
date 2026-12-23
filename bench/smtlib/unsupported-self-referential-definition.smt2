; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026 Tensordyne, Inc.

; The definition of f refers to itself. The depth limit stops expansion before it can overflow the stack.
(set-logic QF_LIA)
(define-fun f () Int (+ f 1))
(assert (> f 0))
(check-sat)
