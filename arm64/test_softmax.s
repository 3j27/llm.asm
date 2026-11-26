.include "constants.inc"
.section __TEXT,__text,regular,pure_instructions
.globl _main
.extern _softmax
.extern _sys_open_wr
.extern _sys_write_all
.extern _sys_close
.extern _sys_exit
.p2align 2
_main:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    adrp    x19, L_buf@PAGE
    add     x19, x19, L_buf@PAGEOFF
    // buf = [10.4759, -3.5, 7.25, 0.125, 1e-3, 0,0,0, 5, -2, ...] 12 floats
    adrp    x9, L_vals@PAGE
    add     x9, x9, L_vals@PAGEOFF
    ldp     q0, q1, [x9]
    ldr     q2, [x9, #32]
    stp     q0, q1, [x19]
    str     q2, [x19, #32]
    // softmax(buf, 12)
    mov     x0, x19
    mov     x1, #12
    bl      _softmax
    // also run softmax(buf2, 1) where buf2 = [10.4759]
    ldr     s0, [x19]
    str     s0, [x19, #64]
    add     x0, x19, #64
    mov     x1, #1
    bl      _softmax
    // softmax(buf3, 5)
    adrp    x9, L_vals@PAGE
    add     x9, x9, L_vals@PAGEOFF
    ldp     q0, q1, [x9]
    stp     q0, q1, [x19, #128]
    add     x0, x19, #128
    mov     x1, #5
    bl      _softmax
    // dump 192 bytes
    adrp    x0, L_path@PAGE
    add     x0, x0, L_path@PAGEOFF
    bl      _sys_open_wr
    mov     x20, x0
    mov     x0, x20
    mov     x1, x19
    mov     x2, #192
    bl      _sys_write_all
    mov     x0, x20
    bl      _sys_close
    mov     x0, #0
    bl      _sys_exit

.section __TEXT,__const
.p2align 4
L_vals:
    .float 10.4759, -3.5, 7.25, 0.125, 0.001, 0.0, 0.0, 0.0, 5.0, -2.0, 1.5, -8.0
.section __TEXT,__cstring
L_path:
    .asciz "/tmp/sm_out.bin"
.section __DATA,__bss
.p2align 4
L_buf:
    .zero 256
