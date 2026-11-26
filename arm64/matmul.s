// ============================================================================
// matmul.s — AArch64 NEON Q8_0 matmul kernels (Apple Silicon)
//
// Weight layout (per-row split Q8_0, block size = 32, int8 in [-127, 127]):
//   v2 (FP16 scales, HDR_FLAG_FP16_SCALES):
//     row_stride = K + (K / 32) * 2 = K + (K >> 4) bytes
//     [row + 0 .. row + K - 1]         : K int8 weights
//     [row + K .. row + row_stride - 1]: K/32 IEEE-754 fp16 block scales
//   v1 (FP32 scales, legacy):
//     row_stride = K + (K / 32) * 4 = K + (K >> 3) bytes
//
// Compile-time modes (FAST_Q8 must be passed on the command line):
//   FAST_Q8=1 : Q8_0 x Q8_0 INT8xINT8 NEON (sdot), 4 blocks (128B) per pass.
//   FAST_Q8=0 : Q8_0 x FP32 exact-activation matmul (dequant row + dot).
//
// Functions:
//   matmul_set_fp16   : (uint64 is_fp16)
//   quantize_x_q8_0   : (const float *x, uint64 K)        [FAST_Q8=1]
//   dequant_row_q8_0  : (const void *row_ptr, float *out, uint64 K)
//   matmul_q8_0_range : (const void *W, const float *x, float *out,
//                        uint64 K, uint64 r0, uint64 r1)
//   dot_f32           : (const float *a, const float *b, uint64 n) -> s0
//   saxpy_f32         : (float *dst, const float *src, uint64 n, float alpha)
// ============================================================================

.include "constants.inc"

.section __TEXT,__text,regular,pure_instructions

.globl _matmul_set_fp16
.globl _dequant_row_q8_0
.globl _matmul_q8_0_range
.globl _dot_f32
.globl _saxpy_f32
.globl _q8_xq
.globl _q8_xs
.globl _mm_fbuf
.if FAST_Q8
.globl _quantize_x_q8_0
.endif

// ----------------------------------------------------------------------------
// void matmul_set_fp16(uint64 is_fp16)
// ----------------------------------------------------------------------------
.p2align 2
_matmul_set_fp16:
    adrp    x9, _g_fp16_scales@PAGE
    add     x9, x9, _g_fp16_scales@PAGEOFF
    cmp     x0, #0
    cset    w10, ne
    str     w10, [x9]
    ret

// ----------------------------------------------------------------------------
// void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
// Auto-detects v1 FP32 vs v2 FP16 scales via g_fp16_scales.
// ----------------------------------------------------------------------------
.p2align 2
_dequant_row_q8_0:
    add     x3, x0, x2                  // scales_ptr = row_ptr + K
    lsr     x4, x2, #5                  // nb = K / 32
    adrp    x6, _g_fp16_scales@PAGE
    add     x6, x6, _g_fp16_scales@PAGEOFF
    ldr     w7, [x6]
    mov     x5, #0                      // b = 0
    cbz     x4, L_dq_done
    cbnz    w7, L_dq_f16
// --- v1: FP32 scales ---
L_dq_f32:
    lsl     x8, x5, #5                  // q offset = b*32
    add     x9, x0, x8
    ldr     q0, [x9]
    ldr     q1, [x9, #16]
    ldr     s10, [x3, x5, lsl #2]
    dup     v10.4s, v10.s[0]

    sshll   v2.8h, v0.8b, #0
    sshll2  v3.8h, v0.16b, #0
    sshll   v4.4s, v2.4h, #0
    sshll2  v5.4s, v2.8h, #0
    sshll   v6.4s, v3.4h, #0
    sshll2  v7.4s, v3.8h, #0
    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v4.4s, v4.4s, v10.4s
    fmul    v5.4s, v5.4s, v10.4s
    fmul    v6.4s, v6.4s, v10.4s
    fmul    v7.4s, v7.4s, v10.4s

    lsl     x11, x5, #7                  // out offset = b*128
    add     x11, x1, x11
    stp     q4, q5, [x11]
    stp     q6, q7, [x11, #32]

    sshll   v2.8h, v1.8b, #0
    sshll2  v3.8h, v1.16b, #0
    sshll   v4.4s, v2.4h, #0
    sshll2  v5.4s, v2.8h, #0
    sshll   v6.4s, v3.4h, #0
    sshll2  v7.4s, v3.8h, #0
    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v4.4s, v4.4s, v10.4s
    fmul    v5.4s, v5.4s, v10.4s
    fmul    v6.4s, v6.4s, v10.4s
    fmul    v7.4s, v7.4s, v10.4s
    stp     q4, q5, [x11, #64]
    stp     q6, q7, [x11, #96]

    add     x5, x5, #1
    cmp     x5, x4
    b.lo    L_dq_f32
    ret

// --- v2: FP16 scales ---
L_dq_f16:
    lsl     x8, x5, #5
    add     x9, x0, x8
    ldr     q0, [x9]
    ldr     q1, [x9, #16]
    ldr     h10, [x3, x5, lsl #1]
    fcvtl   v10.4s, v10.4h
    dup     v10.4s, v10.s[0]

    sshll   v2.8h, v0.8b, #0
    sshll2  v3.8h, v0.16b, #0
    sshll   v4.4s, v2.4h, #0
    sshll2  v5.4s, v2.8h, #0
    sshll   v6.4s, v3.4h, #0
    sshll2  v7.4s, v3.8h, #0
    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v4.4s, v4.4s, v10.4s
    fmul    v5.4s, v5.4s, v10.4s
    fmul    v6.4s, v6.4s, v10.4s
    fmul    v7.4s, v7.4s, v10.4s

    lsl     x11, x5, #7
    add     x11, x1, x11
    stp     q4, q5, [x11]
    stp     q6, q7, [x11, #32]

    sshll   v2.8h, v1.8b, #0
    sshll2  v3.8h, v1.16b, #0
    sshll   v4.4s, v2.4h, #0
    sshll2  v5.4s, v2.8h, #0
    sshll   v6.4s, v3.4h, #0
    sshll2  v7.4s, v3.8h, #0
    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v4.4s, v4.4s, v10.4s
    fmul    v5.4s, v5.4s, v10.4s
    fmul    v6.4s, v6.4s, v10.4s
    fmul    v7.4s, v7.4s, v10.4s
    stp     q4, q5, [x11, #64]
    stp     q6, q7, [x11, #96]

    add     x5, x5, #1
    cmp     x5, x4
    b.lo    L_dq_f16
L_dq_done:
    ret

.if FAST_Q8
// ----------------------------------------------------------------------------
// void quantize_x_q8_0(const float *x, uint64 K)
//   q8_xq[0..K-1]  : int8 in [-127, 127]
//   q8_xs[0..K/32] : float32 scale = max_abs / 127.0f
// ----------------------------------------------------------------------------
.p2align 2
_quantize_x_q8_0:
    adrp    x9, _q8_xq@PAGE
    add     x9, x9, _q8_xq@PAGEOFF
    adrp    x10, _q8_xs@PAGE
    add     x10, x10, _q8_xs@PAGEOFF
    lsr     x2, x1, #5                  // nb
    mov     x4, x0                      // src ptr
    mov     x5, x9                      // q8_xq ptr
    mov     x6, x10                     // q8_xs ptr
    mov     x3, #0
    cbz     x2, L_q_done
    movz    w7, #0x42FE, lsl #16        // 127.0f
    fmov    s9, w7
L_q_loop:
    ldr     q0, [x4]
    ldr     q1, [x4, #16]
    ldr     q2, [x4, #32]
    ldr     q3, [x4, #48]
    ldr     q4, [x4, #64]
    ldr     q5, [x4, #80]
    ldr     q6, [x4, #96]
    ldr     q7, [x4, #112]
    fabs    v0.4s, v0.4s
    fabs    v1.4s, v1.4s
    fabs    v2.4s, v2.4s
    fabs    v3.4s, v3.4s
    fabs    v4.4s, v4.4s
    fabs    v5.4s, v5.4s
    fabs    v6.4s, v6.4s
    fabs    v7.4s, v7.4s
    fmax    v0.4s, v0.4s, v1.4s
    fmax    v2.4s, v2.4s, v3.4s
    fmax    v4.4s, v4.4s, v5.4s
    fmax    v6.4s, v6.4s, v7.4s
    fmax    v0.4s, v0.4s, v2.4s
    fmax    v4.4s, v4.4s, v6.4s
    fmax    v0.4s, v0.4s, v4.4s
    fmaxv   s8, v0.4s                   // max_abs

    movz    w7, #0x3C01, lsl #16        // 1/127.0f
    movk    w7, #0x0204
    fmov    s11, w7
    fmul    s11, s8, s11
    str     s11, [x6], #4               // xs[b] = max_abs / 127

    fmov    s12, wzr
    fcmp    s8, #0.0
    b.le    L_q_inv_zero
    fdiv    s12, s9, s8                 // inv_scale = 127 / max_abs
L_q_inv_zero:
    dup     v12.4s, v12.s[0]

    ldr     q0, [x4]
    ldr     q1, [x4, #16]
    ldr     q2, [x4, #32]
    ldr     q3, [x4, #48]
    ldr     q4, [x4, #64]
    ldr     q5, [x4, #80]
    ldr     q6, [x4, #96]
    ldr     q7, [x4, #112]
    fmul    v0.4s, v0.4s, v12.4s
    fmul    v1.4s, v1.4s, v12.4s
    fmul    v2.4s, v2.4s, v12.4s
    fmul    v3.4s, v3.4s, v12.4s
    fmul    v4.4s, v4.4s, v12.4s
    fmul    v5.4s, v5.4s, v12.4s
    fmul    v6.4s, v6.4s, v12.4s
    fmul    v7.4s, v7.4s, v12.4s
    fcvtns  v0.4s, v0.4s
    fcvtns  v1.4s, v1.4s
    fcvtns  v2.4s, v2.4s
    fcvtns  v3.4s, v3.4s
    fcvtns  v4.4s, v4.4s
    fcvtns  v5.4s, v5.4s
    fcvtns  v6.4s, v6.4s
    fcvtns  v7.4s, v7.4s

    sqxtn   v0.4h, v0.4s
    sqxtn2  v0.8h, v1.4s
    sqxtn   v1.4h, v2.4s
    sqxtn2  v1.8h, v3.4s
    sqxtn   v8.8b, v0.8h
    sqxtn2  v8.16b, v1.8h
    sqxtn   v2.4h, v4.4s
    sqxtn2  v2.8h, v5.4s
    sqxtn   v3.4h, v6.4s
    sqxtn2  v3.8h, v7.4s
    sqxtn   v10.8b, v2.8h
    sqxtn2  v10.16b, v3.8h

    str     q8, [x5]
    str     q10, [x5, #16]

    add     x4, x4, #128
    add     x5, x5, #32
    add     x3, x3, #1
    cmp     x3, x2
    b.lo    L_q_loop
L_q_done:
    ret

// ----------------------------------------------------------------------------
// void matmul_q8_0_range(const void *W, const float *x, float *out,
//                        uint64 K, uint64 r0, uint64 r1)
// FAST_Q8=1: one row at a time, 4 blocks (128 bytes) per pass, 8x sdot.
// ----------------------------------------------------------------------------
.p2align 2
_matmul_q8_0_range:
    sub     x6, x5, x4                  // rows_left = r1 - r0
    cbz     x6, L_mm_exit
    add     x2, x2, x4, lsl #2          // out += r0*4

    adrp    x9, _g_fp16_scales@PAGE
    add     x9, x9, _g_fp16_scales@PAGEOFF
    ldr     w9, [x9]                    // is_fp16

    lsr     x7, x3, #4
    cbnz    w9, 1f
    lsr     x7, x3, #3
1:  add     x7, x7, x3                  // row_stride = K + K/32*sizeof(scale)
    mul     x8, x4, x7
    add     x0, x0, x8                  // w_cur = W + r0*row_stride

    adrp    x10, _q8_xq@PAGE
    add     x10, x10, _q8_xq@PAGEOFF
    adrp    x11, _q8_xs@PAGE
    add     x11, x11, _q8_xs@PAGEOFF
    and     x12, x3, #-128              // K_128 = K & ~127

L_mm_row:
    add     x13, x0, x3                 // s_cur = w_cur + K
    add     x14, x0, x7                 // w_next
    movi    v16.4s, #0                  // fp32 accumulator
    mov     x15, #0                     // weight byte offset
    mov     x16, #0                     // xs byte offset
    mov     x17, #0                     // scale byte offset
    cbz     x12, L_mm_tail

L_mm_blk4:
    add     x4, x10, x15                // xq ptr
    add     x5, x0, x15                 // w ptr
    ldr     q0, [x4]
    ldr     q1, [x4, #16]
    ldr     q2, [x4, #32]
    ldr     q3, [x4, #48]
    ldr     q4, [x4, #64]
    ldr     q5, [x4, #80]
    ldr     q6, [x4, #96]
    ldr     q7, [x4, #112]
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    ldr     q24, [x5]
    ldr     q25, [x5, #16]
    sdot    v20.4s, v0.16b, v24.16b
    sdot    v20.4s, v1.16b, v25.16b
    ldr     q24, [x5, #32]
    ldr     q25, [x5, #48]
    sdot    v21.4s, v2.16b, v24.16b
    sdot    v21.4s, v3.16b, v25.16b
    ldr     q24, [x5, #64]
    ldr     q25, [x5, #80]
    sdot    v22.4s, v4.16b, v24.16b
    sdot    v22.4s, v5.16b, v25.16b
    ldr     q24, [x5, #96]
    ldr     q25, [x5, #112]
    sdot    v23.4s, v6.16b, v24.16b
    sdot    v23.4s, v7.16b, v25.16b

    addp    v20.4s, v20.4s, v21.4s
    addp    v22.4s, v22.4s, v23.4s
    addp    v20.4s, v20.4s, v22.4s      // [b0,b1,b2,b3] integer sums
    scvtf   v20.4s, v20.4s

    cbnz    w9, L_mm_sc_f16
    ldr     q24, [x13, x17]             // 4x fp32 weight scales
    b       L_mm_sc_ok
L_mm_sc_f16:
    ldr     d24, [x13, x17]             // 4x fp16 weight scales
    fcvtl   v24.4s, v24.4h
L_mm_sc_ok:
    ldr     q25, [x11, x16]             // 4x fp32 activation scales
    fmul    v24.4s, v24.4s, v25.4s
    fmla    v16.4s, v20.4s, v24.4s

    add     x15, x15, #128
    add     x16, x16, #16
    cbnz    w9, L_mm_adv8
    add     x17, x17, #16
    b       L_mm_cmp4
L_mm_adv8:
    add     x17, x17, #8
L_mm_cmp4:
    cmp     x15, x12
    b.lo    L_mm_blk4

L_mm_tail:
    cmp     x15, x3
    b.hs    L_mm_red
    add     x4, x10, x15
    add     x5, x0, x15
    ldr     q0, [x4]
    ldr     q1, [x4, #16]
    movi    v20.4s, #0
    ldr     q24, [x5]
    ldr     q25, [x5, #16]
    sdot    v20.4s, v0.16b, v24.16b
    sdot    v20.4s, v1.16b, v25.16b
    addv    s20, v20.4s                 // scalar block sum
    scvtf   s20, s20

    cbnz    w9, L_mm_t_sc_f16
    ldr     s24, [x13, x17]
    b       L_mm_t_sc_ok
L_mm_t_sc_f16:
    ldr     h24, [x13, x17]
    fcvt    s24, h24
L_mm_t_sc_ok:
    ldr     s25, [x11, x16]
    fmul    s24, s24, s25
    fmadd   s16, s20, s24, s16

    add     x15, x15, #32
    add     x16, x16, #4
    cbnz    w9, L_mm_t_adv2
    add     x17, x17, #4
    b       L_mm_tail
L_mm_t_adv2:
    add     x17, x17, #2
    b       L_mm_tail

L_mm_red:
    faddp   v16.4s, v16.4s, v16.4s
    faddp   v16.4s, v16.4s, v16.4s
    str     s16, [x2]
    add     x2, x2, #4
    mov     x0, x14
    subs    x6, x6, #1
    b.ne    L_mm_row
L_mm_exit:
    ret

.else
// ----------------------------------------------------------------------------
// FAST_Q8=0: Q8_0 x FP32.  Dequantize each weight row, then dot with x.
// ----------------------------------------------------------------------------
.p2align 2
_matmul_q8_0_range:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x27, x28, [sp, #64]
    mov     x19, x1                     // x
    mov     x20, x2                     // out
    mov     x21, x3                     // K
    sub     x22, x5, x4                 // rows_left
    add     x20, x20, x4, lsl #2

    // Per-thread dequant scratch on THIS thread's stack (K floats, 64B
    // aligned): workers must not share a global _mm_fbuf (data race).
    mov     x28, sp                     // saved sp for exit
    sub     x9, sp, x21, lsl #2
    bic     x9, x9, #63
    mov     sp, x9
    add     x27, sp, #63
    bic     x27, x27, #63               // x27 = scratch base (64B aligned)
    cbz     x22, L_f0_exit

    adrp    x9, _g_fp16_scales@PAGE
    add     x9, x9, _g_fp16_scales@PAGEOFF
    ldr     w9, [x9]
    lsr     x23, x21, #4
    cbnz    w9, 1f
    lsr     x23, x21, #3
1:  add     x23, x23, x21               // row_stride
    mul     x24, x4, x23
    add     x24, x24, x0                // w_cur

L_f0_row:
    mov     x0, x24
    mov     x1, x27
    mov     x2, x21
    bl      _dequant_row_q8_0
    mov     x0, x27
    mov     x1, x19
    mov     x2, x21
    bl      _dot_f32
    str     s0, [x20]
    add     x20, x20, #4
    add     x24, x24, x23
    subs    x22, x22, #1
    b.ne    L_f0_row
L_f0_exit:
    mov     sp, x28
    ldp     x27, x28, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret
.endif

// ----------------------------------------------------------------------------
// float dot_f32(const float *a, const float *b, uint64 n) -> s0
// n is a multiple of 32.
// ----------------------------------------------------------------------------
.p2align 2
_dot_f32:
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v4.4s, #0
    movi    v5.4s, #0
    movi    v6.4s, #0
    movi    v7.4s, #0
    lsl     x3, x2, #2
    cbz     x3, L_dot_red
L_dot_lp:
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x0, #32]
    ldp     q20, q21, [x0, #64]
    ldp     q22, q23, [x0, #96]
    ldp     q24, q25, [x1]
    ldp     q26, q27, [x1, #32]
    ldp     q28, q29, [x1, #64]
    ldp     q30, q31, [x1, #96]
    fmla    v0.4s, v16.4s, v24.4s
    fmla    v1.4s, v17.4s, v25.4s
    fmla    v2.4s, v18.4s, v26.4s
    fmla    v3.4s, v19.4s, v27.4s
    fmla    v4.4s, v20.4s, v28.4s
    fmla    v5.4s, v21.4s, v29.4s
    fmla    v6.4s, v22.4s, v30.4s
    fmla    v7.4s, v23.4s, v31.4s
    add     x0, x0, #128
    add     x1, x1, #128
    subs    x3, x3, #128
    b.ne    L_dot_lp
L_dot_red:
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v4.4s, v4.4s, v5.4s
    fadd    v6.4s, v6.4s, v7.4s
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v4.4s, v4.4s, v6.4s
    fadd    v0.4s, v0.4s, v4.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.4s, v0.4s, v0.4s
    ret

// ----------------------------------------------------------------------------
// void saxpy_f32(float *dst, const float *src, uint64 n, float alpha)
// dst[i] += alpha * src[i]   (alpha in s0, n multiple of 32)
// ----------------------------------------------------------------------------
.p2align 2
_saxpy_f32:
    dup     v0.4s, v0.s[0]
    lsl     x3, x2, #2
    cbz     x3, L_sx_done
L_sx_lp:
    ldp     q16, q17, [x0]
    ldp     q18, q19, [x0, #32]
    ldp     q20, q21, [x1]
    ldp     q22, q23, [x1, #32]
    fmla    v16.4s, v0.4s, v20.4s
    fmla    v17.4s, v0.4s, v21.4s
    fmla    v18.4s, v0.4s, v22.4s
    fmla    v19.4s, v0.4s, v23.4s
    stp     q16, q17, [x0]
    stp     q18, q19, [x0, #32]
    add     x0, x0, #64
    add     x1, x1, #64
    subs    x3, x3, #64
    b.ne    L_sx_lp
L_sx_done:
    ret

.section __DATA,__bss
.p2align 6
_g_fp16_scales:
    .zero 8
.p2align 6
_q8_xq:
    .zero 16384
.p2align 6
_q8_xs:
    .zero 2048
.p2align 6
_mm_fbuf:
    .zero 65536
