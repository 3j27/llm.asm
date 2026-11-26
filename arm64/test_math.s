// ============================================================================
// test_math.s — Standalone binary unit-testing the arm64 math/matmul kernels
//
// Protocol (identical to 01-qwen3-inference/test_math.asm):
//   stdin : 3424 bytes =
//             [64 f32 exp][64 f32 sincos][128 f32 rms x][128 f32 rms w]
//             [64 f32 gate][64 f32 up][64 f32 mm x]
//             [8 x Q8_0 v1 rows (64 + 8 bytes each = 576)]
//             [8 x Q8_0 v2 rows (64 + 4 bytes each = 544)]
//   stdout: [64 exp][64 sin][64 cos][64 f64 rope][128 rms][64 silu]
//           [8 mm v1][8 mm v2]
// ============================================================================

.include "constants.inc"

.equ IN_TOTAL_BYTES, 3424

.section __TEXT,__text,regular,pure_instructions

.globl _main

// ----------------------------------------------------------------------------
// read_all(buf, len) -> bytes read (negative on error)
// ----------------------------------------------------------------------------
.p2align 2
L_read_all:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
L_ra_loop:
    cbz     x20, L_ra_done
    mov     x0, #0
    mov     x1, x19
    mov     x2, x20
    bl      _sys_read
    cmp     x0, #0
    b.le    L_ra_ret
    add     x19, x19, x0
    sub     x20, x20, x0
    b       L_ra_loop
L_ra_done:
    mov     x0, #0
L_ra_ret:
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

.p2align 2
_main:
    // Read the whole payload in one shot.
    adrp    x0, in_exp@PAGE
    add     x0, x0, in_exp@PAGEOFF
    mov     x1, #IN_TOTAL_BYTES
    bl      L_read_all

    // ---- 1. expf on 64 floats (4 at a time) ----
    mov     x19, #0
L_exp_loop:
    cmp     x19, #64
    b.hs    L_do_sincos
    lsl     x20, x19, #2
    adrp    x21, in_exp@PAGE
    add     x21, x21, in_exp@PAGEOFF
    ldr     q0, [x21, x20]
    bl      _fast_expf_4x
    adrp    x21, out_exp@PAGE
    add     x21, x21, out_exp@PAGEOFF
    str     q0, [x21, x20]
    add     x19, x19, #4
    b       L_exp_loop

    // ---- 2. sincosf on 64 floats ----
L_do_sincos:
    mov     x19, #0
L_sc_loop:
    cmp     x19, #64
    b.hs    L_do_rope
    lsl     x20, x19, #2
    adrp    x21, in_sc@PAGE
    add     x21, x21, in_sc@PAGEOFF
    ldr     s0, [x21, x20]
    bl      _fast_sincosf               // s0=sin, s1=cos
    adrp    x21, out_sin@PAGE
    add     x21, x21, out_sin@PAGEOFF
    str     s0, [x21, x20]
    adrp    x21, out_cos@PAGE
    add     x21, x21, out_cos@PAGEOFF
    str     s1, [x21, x20]
    add     x19, x19, #1
    b       L_sc_loop

    // ---- 3. init_rope_freqs(out_rope, 128, 1e6f) ----
L_do_rope:
    adrp    x0, out_rope@PAGE
    add     x0, x0, out_rope@PAGEOFF
    mov     x1, #128
    adrp    x9, f_theta@PAGE
    add     x9, x9, f_theta@PAGEOFF
    ldr     s0, [x9]
    bl      _init_rope_freqs

    // ---- 4. rmsnorm(out_rms, in_rms_x, in_rms_w, 128, 1e-6f) ----
    adrp    x0, out_rms@PAGE
    add     x0, x0, out_rms@PAGEOFF
    adrp    x1, in_rms_x@PAGE
    add     x1, x1, in_rms_x@PAGEOFF
    adrp    x2, in_rms_w@PAGE
    add     x2, x2, in_rms_w@PAGEOFF
    mov     x3, #128
    adrp    x9, f_eps@PAGE
    add     x9, x9, f_eps@PAGEOFF
    ldr     s0, [x9]
    bl      _rmsnorm

    // ---- 5. silu_mul(in_gate, in_up, 64) ----
    adrp    x0, in_gate@PAGE
    add     x0, x0, in_gate@PAGEOFF
    adrp    x1, in_up@PAGE
    add     x1, x1, in_up@PAGEOFF
    mov     x2, #64
    bl      _silu_mul

    // ---- 6. Q8_0 matmul, v1 (fp32 scales) and v2 (fp16 scales) ----
.if FAST_Q8
    adrp    x0, in_mm_x@PAGE
    add     x0, x0, in_mm_x@PAGEOFF
    mov     x1, #64
    bl      _quantize_x_q8_0
.endif
    mov     x0, #0
    bl      _matmul_set_fp16
    adrp    x0, in_mm_w@PAGE
    add     x0, x0, in_mm_w@PAGEOFF
    adrp    x1, in_mm_x@PAGE
    add     x1, x1, in_mm_x@PAGEOFF
    adrp    x2, out_mm@PAGE
    add     x2, x2, out_mm@PAGEOFF
    mov     x3, #64
    mov     x4, #0
    mov     x5, #8
    bl      _matmul_q8_0_range

    mov     x0, #1
    bl      _matmul_set_fp16
    adrp    x0, in_mm_w16@PAGE
    add     x0, x0, in_mm_w16@PAGEOFF
    adrp    x1, in_mm_x@PAGE
    add     x1, x1, in_mm_x@PAGEOFF
    adrp    x2, out_mm16@PAGE
    add     x2, x2, out_mm16@PAGEOFF
    mov     x3, #64
    mov     x4, #0
    mov     x5, #8
    bl      _matmul_q8_0_range

    // ---- write results ----
    mov     x0, #1
    adrp    x1, out_exp@PAGE
    add     x1, x1, out_exp@PAGEOFF
    mov     x2, #256
    bl      _sys_write_all

    mov     x0, #1
    adrp    x1, out_sin@PAGE
    add     x1, x1, out_sin@PAGEOFF
    mov     x2, #256
    bl      _sys_write_all

    mov     x0, #1
    adrp    x1, out_cos@PAGE
    add     x1, x1, out_cos@PAGEOFF
    mov     x2, #256
    bl      _sys_write_all

    mov     x0, #1
    adrp    x1, out_rope@PAGE
    add     x1, x1, out_rope@PAGEOFF
    mov     x2, #512
    bl      _sys_write_all

    mov     x0, #1
    adrp    x1, out_rms@PAGE
    add     x1, x1, out_rms@PAGEOFF
    mov     x2, #512
    bl      _sys_write_all

    mov     x0, #1
    adrp    x1, in_gate@PAGE
    add     x1, x1, in_gate@PAGEOFF
    mov     x2, #256
    bl      _sys_write_all

    mov     x0, #1
    adrp    x1, out_mm@PAGE
    add     x1, x1, out_mm@PAGEOFF
    mov     x2, #32
    bl      _sys_write_all

    mov     x0, #1
    adrp    x1, out_mm16@PAGE
    add     x1, x1, out_mm16@PAGEOFF
    mov     x2, #32
    bl      _sys_write_all

    mov     x0, #0
    bl      _sys_exit
    ret

.section __DATA,__const
.p2align 2
f_theta:
    .float 1000000.0
f_eps:
    .float 1.0e-6

.section __DATA,__bss
.p2align 6
in_exp:
    .zero 256
in_sc:
    .zero 256
in_rms_x:
    .zero 512
in_rms_w:
    .zero 512
in_gate:
    .zero 256
in_up:
    .zero 256
in_mm_x:
    .zero 256
in_mm_w:
    .zero 576
in_mm_w16:
    .zero 544

.p2align 6
out_exp:
    .zero 256
out_sin:
    .zero 256
out_cos:
    .zero 256
out_rope:
    .zero 512
out_rms:
    .zero 512
out_mm:
    .zero 32
out_mm16:
    .zero 32
