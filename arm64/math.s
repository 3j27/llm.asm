// ============================================================================
// math.s — Pure AArch64 NEON math primitives (ZERO libm!)
//
// Functions:
//   fast_expf_4x    : v0.4s -> v0.4s (4x float32 exp, ~2e-7 rel err)
//   fast_expf_scalar: s0 -> s0
//   fast_sincos_f64 : d0 -> d0 (sin), d1 (cos)  (~1e-13 err)
//   fast_sincosf    : s0 -> s0 (sin), s1 (cos)
//   log_f64         : d0 -> d0 (ln)
//   exp_f64         : d0 -> d0 (exp)
//   init_rope_freqs : (double *out, uint64 head_dim, float rope_theta)
//   compute_rope_cs : (float *cos, float *sin, const double *inv_freq, uint64 half, uint64 pos)
//   rope_apply      : (float *vec, const float *cos, const float *sin, uint64 n_heads, uint64 head_dim)
//   rmsnorm         : (float *out, const float *x, const float *w, uint64 n, float eps)
//   softmax         : (float *x, uint64 n)
//   silu_mul        : (float *gate_inout, const float *up, uint64 n)
//   vec_add         : (float *dst, const float *src, uint64 n)
//   argmax          : (const float *x, uint64 n) -> uint64
//   sample_top_p    : (float *logits, float *probs, uint64 vocab, float temp,
//                      float topp, uint64 *rng) -> uint64
// ============================================================================

.include "constants.inc"

// ---- tiny load macros -------------------------------------------------------
.macro LDR1R dst, sym
    adrp    x9, \sym@PAGE
    add     x9, x9, \sym@PAGEOFF
    ld1r    {\dst}, [x9]
.endm

.macro LDRD dst, sym
    adrp    x9, \sym@PAGE
    add     x9, x9, \sym@PAGEOFF
    ldr     \dst, [x9]
.endm

.section __TEXT,__text,regular,pure_instructions

.globl _fast_expf_4x
.globl _fast_expf_scalar
.globl _fast_sincos_f64
.globl _fast_sincosf
.globl _log_f64
.globl _exp_f64
.globl _init_rope_freqs
.globl _compute_rope_cs
.globl _rope_apply
.globl _rmsnorm
.globl _softmax
.globl _silu_mul
.globl _vec_add
.globl _argmax
.globl _sample_top_p

// ----------------------------------------------------------------------------
// v0.4s = fast_expf_4x(v0.4s)
// Clobbers ONLY v0..v7 and x9.  Callers may keep state in v8+.
// ----------------------------------------------------------------------------
.p2align 2
_fast_expf_4x:
    LDR1R   v4.4s, L_f_exp_lo
    mov     v6.16b, v0.16b              // save original x
    fmax    v0.4s, v0.4s, v4.4s
    LDR1R   v5.4s, L_f_exp_hi
    fmin    v0.4s, v0.4s, v5.4s

    LDR1R   v4.4s, L_f_log2e
    fmul    v1.4s, v0.4s, v4.4s
    frintn  v1.4s, v1.4s                // k_f = round_nearest_even(x*log2e)
    fcvtns  v2.4s, v1.4s                // k_i

    LDR1R   v4.4s, L_f_ln2_hi
    fmls    v0.4s, v1.4s, v4.4s         // r = x - k*ln2_hi
    LDR1R   v4.4s, L_f_ln2_lo
    fmls    v0.4s, v1.4s, v4.4s         // r -= k*ln2_lo

    LDR1R   v3.4s, L_f_exp_c6
    LDR1R   v4.4s, L_f_exp_c5
    fmul    v3.4s, v3.4s, v0.4s
    fadd    v3.4s, v3.4s, v4.4s
    LDR1R   v4.4s, L_f_exp_c4
    fmul    v3.4s, v3.4s, v0.4s
    fadd    v3.4s, v3.4s, v4.4s
    LDR1R   v4.4s, L_f_exp_c3
    fmul    v3.4s, v3.4s, v0.4s
    fadd    v3.4s, v3.4s, v4.4s
    LDR1R   v4.4s, L_f_exp_c2
    fmul    v3.4s, v3.4s, v0.4s
    fadd    v3.4s, v3.4s, v4.4s
    LDR1R   v4.4s, L_f_one
    fmul    v3.4s, v3.4s, v0.4s
    fadd    v3.4s, v3.4s, v4.4s
    fmul    v3.4s, v3.4s, v0.4s
    fadd    v3.4s, v3.4s, v4.4s

    movi    v4.4s, #127
    add     v2.4s, v2.4s, v4.4s
    shl     v2.4s, v2.4s, #23
    fmul    v0.4s, v3.4s, v2.4s

    LDR1R   v4.4s, L_f_exp_lo
    fcmge   v5.4s, v6.4s, v4.4s
    and     v0.16b, v0.16b, v5.16b      // flush underflowed lanes to 0
    ret

// ----------------------------------------------------------------------------
// s0 = fast_expf_scalar(s0)
// ----------------------------------------------------------------------------
.p2align 2
_fast_expf_scalar:
    dup     v0.4s, v0.s[0]
    b       _fast_expf_4x

// ----------------------------------------------------------------------------
// (d0=sin, d1=cos) = fast_sincos_f64(d0=angle)
// ----------------------------------------------------------------------------
.p2align 2
_fast_sincos_f64:
    LDRD    d1, L_d_inv_pio2
    fmul    d1, d0, d1
    frintn  d1, d1
    fcvtns  x0, d1                      // q

    LDRD    d2, L_d_pio2_hi
    fmsub   d0, d1, d2, d0              // r = x - q*pio2_hi
    LDRD    d2, L_d_pio2_lo
    fmsub   d0, d1, d2, d0              // r -= q*pio2_lo

    fmul    d2, d0, d0                  // r2

    LDRD    d3, L_d_sin_s5
    LDRD    d5, L_d_sin_s4
    fmadd   d3, d3, d2, d5
    LDRD    d5, L_d_sin_s3
    fmadd   d3, d3, d2, d5
    LDRD    d5, L_d_sin_s2
    fmadd   d3, d3, d2, d5
    LDRD    d5, L_d_sin_s1
    fmadd   d3, d3, d2, d5
    LDRD    d5, L_d_one
    fmadd   d3, d3, d2, d5
    fmul    d3, d3, d0                  // sin_r

    LDRD    d4, L_d_cos_c5
    LDRD    d5, L_d_cos_c4
    fmadd   d4, d4, d2, d5
    LDRD    d5, L_d_cos_c3
    fmadd   d4, d4, d2, d5
    LDRD    d5, L_d_cos_c2
    fmadd   d4, d4, d2, d5
    LDRD    d5, L_d_cos_c1
    fmadd   d4, d4, d2, d5
    LDRD    d5, L_d_one
    fmadd   d4, d4, d2, d5              // cos_r

    and     w0, w0, #3
    cbz     w0, L_sc_q0
    cmp     w0, #1
    b.eq    L_sc_q1
    cmp     w0, #2
    b.eq    L_sc_q2
    fneg    d0, d4                      // q3: sin=-cos_r
    fmov    d1, d3                      //     cos= sin_r
    ret
L_sc_q0:
    fmov    d0, d3
    fmov    d1, d4
    ret
L_sc_q1:
    fmov    d0, d4                      // sin= cos_r
    fneg    d1, d3                      // cos=-sin_r
    ret
L_sc_q2:
    fneg    d0, d3
    fneg    d1, d4
    ret

// ----------------------------------------------------------------------------
// (s0=sin, s1=cos) = fast_sincosf(s0=angle)
// ----------------------------------------------------------------------------
.p2align 2
_fast_sincosf:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    fcvt    d0, s0
    bl      _fast_sincos_f64
    fcvt    s0, d0
    fcvt    s1, d1
    ldp     x29, x30, [sp], #16
    ret

// ----------------------------------------------------------------------------
// d0 = log_f64(d0) for d0 > 0
// ----------------------------------------------------------------------------
.p2align 2
_log_f64:
    fmov    x0, d0
    lsr     x1, x0, #52
    and     x1, x1, #0x7ff
    sub     x1, x1, #1023               // e
    lsl     x0, x0, #12
    lsr     x0, x0, #12                 // mantissa bits
    movz    x2, #0x3ff0, lsl #48
    orr     x0, x0, x2
    fmov    d0, x0                      // m in [1,2)

    LDRD    d1, L_d_sqrt2
    fcmp    d0, d1
    b.lt    L_log_red
    LDRD    d1, L_d_half
    fmul    d0, d0, d1
    add     x1, x1, #1
L_log_red:
    LDRD    d1, L_d_one
    fsub    d2, d0, d1
    fadd    d3, d0, d1
    fdiv    d0, d2, d3                  // u = (m-1)/(m+1)
    fmul    d2, d0, d0                  // u^2

    LDRD    d3, L_d_inv13
    LDRD    d5, L_d_inv11
    fmadd   d3, d3, d2, d5
    LDRD    d5, L_d_inv9
    fmadd   d3, d3, d2, d5
    LDRD    d5, L_d_inv7
    fmadd   d3, d3, d2, d5
    LDRD    d5, L_d_inv5
    fmadd   d3, d3, d2, d5
    LDRD    d5, L_d_inv3
    fmadd   d3, d3, d2, d5
    LDRD    d5, L_d_one
    fmadd   d3, d3, d2, d5
    fmul    d3, d3, d0
    fadd    d3, d3, d3                  // ln(m)

    scvtf   d4, x1
    LDRD    d5, L_d_ln2
    fmadd   d3, d4, d5, d3
    fmov    d0, d3
    ret

// ----------------------------------------------------------------------------
// d0 = exp_f64(d0)
// ----------------------------------------------------------------------------
.p2align 2
_exp_f64:
    LDRD    d1, L_d_log2e
    fmul    d1, d0, d1
    frintn  d1, d1
    fcvtns  x0, d1
    LDRD    d2, L_d_ln2
    fmsub   d0, d1, d2, d0              // r

    LDRD    d3, L_d_e10
    LDRD    d5, L_d_e9
    fmadd   d3, d3, d0, d5
    LDRD    d5, L_d_e8
    fmadd   d3, d3, d0, d5
    LDRD    d5, L_d_e7
    fmadd   d3, d3, d0, d5
    LDRD    d5, L_d_e6
    fmadd   d3, d3, d0, d5
    LDRD    d5, L_d_e5
    fmadd   d3, d3, d0, d5
    LDRD    d5, L_d_e4
    fmadd   d3, d3, d0, d5
    LDRD    d5, L_d_e3
    fmadd   d3, d3, d0, d5
    LDRD    d5, L_d_half
    fmadd   d3, d3, d0, d5
    LDRD    d5, L_d_one
    fmadd   d3, d3, d0, d5
    fmadd   d3, d3, d0, d5

    add     x0, x0, #1023
    lsl     x0, x0, #52
    fmov    d2, x0
    fmul    d0, d3, d2
    ret

// ----------------------------------------------------------------------------
// void init_rope_freqs(double *out, uint64 head_dim, float rope_theta)
// ----------------------------------------------------------------------------
.p2align 2
_init_rope_freqs:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     d8, d9, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    fcvt    d0, s0
    bl      _log_f64
    scvtf   d1, x20
    fdiv    d0, d0, d1
    fneg    d0, d0
    fmov    d8, d0                      // step
    lsr     x21, x20, #1                // half_dim
    mov     x22, #0
L_rf_loop:
    cmp     x22, x21
    b.hs    L_rf_done
    lsl     x1, x22, #1
    scvtf   d0, x1
    fmul    d0, d0, d8
    bl      _exp_f64
    str     d0, [x19, x22, lsl #3]
    add     x22, x22, #1
    b       L_rf_loop
L_rf_done:
    ldp     d8, d9, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// void compute_rope_cs(float *cos, float *sin, const double *inv_freq,
//                      uint64 half_dim, uint64 pos)
// ----------------------------------------------------------------------------
.p2align 2
_compute_rope_cs:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0                     // cos
    mov     x20, x1                     // sin
    mov     x21, x2                     // inv_freq
    mov     x22, x3                     // half
    scvtf   d8, x4                      // pos
    mov     x23, #0
L_rc_loop:
    cmp     x23, x22
    b.hs    L_rc_done
    ldr     d0, [x21, x23, lsl #3]
    fmul    d0, d0, d8
    bl      _fast_sincos_f64            // d0=sin d1=cos
    fcvt    s0, d0
    fcvt    s1, d1
    str     s0, [x20, x23, lsl #2]
    str     s1, [x19, x23, lsl #2]
    add     x23, x23, #1
    b       L_rc_loop
L_rc_done:
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// void rope_apply(float *vec, const float *cos, const float *sin,
//                 uint64 n_heads, uint64 head_dim)
// ----------------------------------------------------------------------------
.p2align 2
_rope_apply:
    lsr     x5, x4, #1
    lsl     x5, x5, #2                  // half_bytes
    lsl     x6, x4, #2                  // head_bytes
L_ra_head:
    cbz     x3, L_ra_done
    add     x7, x0, x5
    mov     x8, #0
L_ra_dim:
    cmp     x8, x5
    b.hs    L_ra_next
    ldr     q0, [x0, x8]
    ldr     q1, [x7, x8]
    ldr     q2, [x1, x8]
    ldr     q3, [x2, x8]
    fmul    v4.4s, v0.4s, v2.4s
    fmls    v4.4s, v1.4s, v3.4s         // x1*cos - x2*sin
    fmul    v5.4s, v1.4s, v2.4s
    fmla    v5.4s, v0.4s, v3.4s         // x2*cos + x1*sin
    str     q4, [x0, x8]
    str     q5, [x7, x8]
    add     x8, x8, #16
    b       L_ra_dim
L_ra_next:
    add     x0, x0, x6
    sub     x3, x3, #1
    b       L_ra_head
L_ra_done:
    ret

// ----------------------------------------------------------------------------
// void rmsnorm(float *out, const float *x, const float *w, uint64 n, float eps)
// ----------------------------------------------------------------------------
.p2align 2
_rmsnorm:
    fmov    s24, s0                     // keep eps (v0..v7 are loop temps)
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    mov     x4, x1
    add     x7, x1, x3, lsl #2          // end of x
    lsr     x5, x3, #4
L_rms_sum16:
    cbz     x5, L_rms_sum4
    ldp     q0, q1, [x4]
    ldp     q2, q3, [x4, #32]
    fmla    v16.4s, v0.4s, v0.4s
    fmla    v17.4s, v1.4s, v1.4s
    fmla    v18.4s, v2.4s, v2.4s
    fmla    v19.4s, v3.4s, v3.4s
    add     x4, x4, #64
    sub     x5, x5, #1
    b       L_rms_sum16
L_rms_sum4:
    cmp     x4, x7
    b.hs    L_rms_reduce
    ldr     q0, [x4]
    fmla    v16.4s, v0.4s, v0.4s
    add     x4, x4, #16
    b       L_rms_sum4
L_rms_reduce:
    fadd    v16.4s, v16.4s, v17.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v16.4s, v16.4s, v18.4s
    faddp   v16.4s, v16.4s, v16.4s
    faddp   v16.4s, v16.4s, v16.4s
    fmov    s1, s16
    scvtf   s2, x3
    fdiv    s1, s1, s2
    fadd    s1, s1, s24
    fsqrt   s1, s1
    fmov    s2, #1.0
    fdiv    s1, s2, s1
    dup     v1.4s, v1.s[0]

    mov     x4, x1
    mov     x6, x2
    mov     x8, x0
    lsr     x5, x3, #4
L_rms_scale16:
    cbz     x5, L_rms_scale4
    ldp     q0, q2, [x4]
    ldp     q3, q4, [x4, #32]
    fmul    v0.4s, v0.4s, v1.4s
    fmul    v2.4s, v2.4s, v1.4s
    fmul    v3.4s, v3.4s, v1.4s
    fmul    v4.4s, v4.4s, v1.4s
    ldp     q5, q6, [x6]
    ldp     q7, q16, [x6, #32]
    fmul    v0.4s, v0.4s, v5.4s
    fmul    v2.4s, v2.4s, v6.4s
    fmul    v3.4s, v3.4s, v7.4s
    fmul    v4.4s, v4.4s, v16.4s
    stp     q0, q2, [x8]
    stp     q3, q4, [x8, #32]
    add     x4, x4, #64
    add     x6, x6, #64
    add     x8, x8, #64
    sub     x5, x5, #1
    b       L_rms_scale16
L_rms_scale4:
    cmp     x4, x7
    b.hs    L_rms_done
    ldr     q0, [x4]
    ldr     q5, [x6]
    fmul    v0.4s, v0.4s, v1.4s
    fmul    v0.4s, v0.4s, v5.4s
    str     q0, [x8]
    add     x4, x4, #16
    add     x6, x6, #16
    add     x8, x8, #16
    b       L_rms_scale4
L_rms_done:
    ret

// ----------------------------------------------------------------------------
// void softmax(float *x, uint64 n)
// ----------------------------------------------------------------------------
.p2align 2
_softmax:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    add     x23, x0, x1, lsl #2         // end pointer

    LDR1R   v16.4s, L_f_neg_inf
    mov     v17.16b, v16.16b
    mov     v18.16b, v16.16b
    mov     v19.16b, v16.16b
    mov     x22, x0
L_sm_max16:
    add     x24, x22, #64
    cmp     x24, x23
    b.hi    L_sm_max4
    ldp     q0, q1, [x22]
    ldp     q2, q3, [x22, #32]
    fmax    v16.4s, v16.4s, v0.4s
    fmax    v17.4s, v17.4s, v1.4s
    fmax    v18.4s, v18.4s, v2.4s
    fmax    v19.4s, v19.4s, v3.4s
    add     x22, x22, #64
    b       L_sm_max16
L_sm_max4:
    add     x24, x22, #16
    cmp     x24, x23
    b.hi    L_sm_max1
    ldr     q0, [x22]
    fmax    v16.4s, v16.4s, v0.4s
    add     x22, x22, #16
    b       L_sm_max4
L_sm_max1:                                        // scalar tail
    cmp     x22, x23
    b.hs    L_sm_maxred
    ldr     s0, [x22]
    mov     s1, v16.s[0]
    fmax    s0, s0, s1
    mov     v16.s[0], v0.s[0]
    add     x22, x22, #4
    b       L_sm_max1
L_sm_maxred:
    fmax    v16.4s, v16.4s, v17.4s
    fmax    v18.4s, v18.4s, v19.4s
    fmax    v16.4s, v16.4s, v18.4s
    fmaxv   s20, v16.4s
    dup     v20.4s, v20.s[0]

    movi    v21.4s, #0
    movi    v23.4s, #0                  // s23 = scalar tail sum (NOT s21: v21.s[0] alias!)
    mov     x22, x19
L_sm_exp4:
    add     x24, x22, #16
    cmp     x24, x23
    b.hi    L_sm_exp1
    ldr     q0, [x22]
    fsub    v0.4s, v0.4s, v20.4s
    bl      _fast_expf_4x
    fadd    v21.4s, v21.4s, v0.4s
    str     q0, [x22]
    add     x22, x22, #16
    b       L_sm_exp4
L_sm_exp1:                                        // scalar tail
    cmp     x22, x23
    b.hs    L_sm_expred
    ldr     s0, [x22]
    mov     s1, v20.s[0]
    fsub    s0, s0, s1
    bl      _fast_expf_scalar
    str     s0, [x22]
    fadd    s23, s23, s0
    add     x22, x22, #4
    b       L_sm_exp1
L_sm_expred:
    faddp   v21.4s, v21.4s, v21.4s
    faddp   v21.4s, v21.4s, v21.4s
    mov     s0, v21.s[0]
    fadd    s23, s23, s0
    fmov    s22, #1.0
    fdiv    s22, s22, s23
    dup     v22.4s, v22.s[0]

    mov     x22, x19
L_sm_norm4:
    add     x24, x22, #16
    cmp     x24, x23
    b.hi    L_sm_norm1
    ldr     q0, [x22]
    fmul    v0.4s, v0.4s, v22.4s
    str     q0, [x22]
    add     x22, x22, #16
    b       L_sm_norm4
L_sm_norm1:                                       // scalar tail
    cmp     x22, x23
    b.hs    L_sm_done
    ldr     s0, [x22]
    mov     s1, v22.s[0]
    fmul    s0, s0, s1
    str     s0, [x22]
    add     x22, x22, #4
    b       L_sm_norm1
L_sm_done:
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// void silu_mul(float *gate_inout, const float *up, uint64 n)
// ----------------------------------------------------------------------------
.p2align 2
_silu_mul:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    LDR1R   v10.4s, L_f_one
    movi    v11.4s, #0
    mov     x22, #0
    lsl     x23, x2, #2
L_silu_loop:
    cmp     x22, x23
    b.hs    L_silu_done
    ldr     q4, [x19, x22]
    ldr     q5, [x20, x22]
    fabs    v0.4s, v4.4s
    fneg    v0.4s, v0.4s
    mov     v8.16b, v4.16b
    mov     v9.16b, v5.16b
    bl      _fast_expf_4x
    fcmgt   v6.4s, v11.4s, v8.4s        // x < 0
    bsl     v6.16b, v0.16b, v10.16b     // e : 1.0
    fadd    v7.4s, v0.4s, v10.4s        // 1 + e
    fmul    v6.4s, v6.4s, v8.4s         // x * num
    fdiv    v6.4s, v6.4s, v7.4s
    fmul    v6.4s, v6.4s, v9.4s
    str     q6, [x19, x22]
    add     x22, x22, #16
    b       L_silu_loop
L_silu_done:
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// void vec_add(float *dst, const float *src, uint64 n)
// ----------------------------------------------------------------------------
.p2align 2
_vec_add:
    lsl     x2, x2, #2
    add     x5, x0, x2                  // end dst
    add     x6, x1, x2                  // end src
L_va_loop64:
    add     x4, x0, #64
    cmp     x4, x5
    b.hi    L_va_tail
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x1]
    ldp     q6, q7, [x1, #32]
    fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    stp     q0, q1, [x0]
    stp     q2, q3, [x0, #32]
    add     x0, x0, #64
    add     x1, x1, #64
    b       L_va_loop64
L_va_tail:
    add     x4, x0, #16
    cmp     x4, x5
    b.hi    L_va_done
    ldr     q0, [x0]
    ldr     q1, [x1]
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x0]
    add     x0, x0, #16
    add     x1, x1, #16
    b       L_va_tail
L_va_done:
    ret

// ----------------------------------------------------------------------------
// uint64 argmax(const float *x, uint64 n)
// ----------------------------------------------------------------------------
.p2align 2
_argmax:
    cbz     x1, L_am_zero
    ldr     s0, [x0]
    mov     x2, #0
    mov     x3, #1
L_am_loop:
    cmp     x3, x1
    b.hs    L_am_done
    ldr     s1, [x0, x3, lsl #2]
    fcmp    s1, s0
    fcsel   s0, s1, s0, gt
    csel    x2, x3, x2, gt
    add     x3, x3, #1
    b       L_am_loop
L_am_done:
    mov     x0, x2
    ret
L_am_zero:
    mov     x0, #0
    ret

// ----------------------------------------------------------------------------
// uint64 sample_top_p(float *logits, float *probs, uint64 vocab,
//                     float temp, float topp, uint64 *rng)
// ----------------------------------------------------------------------------
.p2align 2
_sample_top_p:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     d8, d9, [sp, #64]
    stp     d10, d11, [sp, #80]
    mov     x19, x0                     // logits
    mov     x20, x1                     // probs
    mov     x21, x2                     // vocab
    mov     x22, x3                     // &rng
    fmov    s8, s1                      // topp

    fmov    s9, #1.0
    fdiv    s9, s9, s0                  // inv_temp
    dup     v9.4s, v9.s[0]
    mov     x23, #0
    lsl     x24, x21, #2
L_st_scale:
    cmp     x23, x24
    b.hs    L_st_softmax
    ldr     q0, [x19, x23]
    fmul    v0.4s, v0.4s, v9.4s
    str     q0, [x20, x23]
    add     x23, x23, #16
    b       L_st_scale

L_st_softmax:
    mov     x0, x20
    mov     x1, x21
    bl      _softmax

    // xorshift64*
    ldr     x0, [x22]
    mov     x1, x0
    lsr     x2, x0, #12
    eor     x1, x1, x2
    lsl     x2, x1, #25
    eor     x1, x1, x2
    lsr     x2, x1, #27
    eor     x1, x1, x2
    str     x1, [x22]
    movz    x2, #0xCDD1
    movk    x2, #0x4F6C, lsl #16
    movk    x2, #0xF491, lsl #32
    movk    x2, #0x2545, lsl #48
    mul     x1, x1, x2
    lsr     x1, x1, #40
    scvtf   s10, x1
    adrp    x9, L_f_inv_2p24@PAGE
    add     x9, x9, L_f_inv_2p24@PAGEOFF
    ldr     s11, [x9]
    fmul    s10, s10, s11               // u in [0,1)

    fmov    s1, #1.0
    fsub    s1, s1, s8                  // 1 - topp
    adrp    x9, L_f_tiny@PAGE
    add     x9, x9, L_f_tiny@PAGEOFF
    ldr     s2, [x9]
    fcmp    s1, s2
    b.le    L_st_full_cdf

    // max prob
    ldr     s3, [x20]
    mov     x23, #1
L_st_maxp:
    cmp     x23, x21
    b.hs    L_st_maxp_done
    ldr     s4, [x20, x23, lsl #2]
    fmax    s3, s3, s4
    add     x23, x23, #1
    b       L_st_maxp
L_st_maxp_done:
    fmul    s3, s3, s1                  // threshold = max_p * (1-topp)

    fmov    s6, #0.0
    mov     x23, #0
L_st_sum:
    cmp     x23, x21
    b.hs    L_st_sum_done
    ldr     s4, [x20, x23, lsl #2]
    fcmp    s4, s3
    b.lt    L_st_sum_next
    fadd    s6, s6, s4
L_st_sum_next:
    add     x23, x23, #1
    b       L_st_sum
L_st_sum_done:
    fmul    s10, s10, s6                // target

    fmov    s6, #0.0
    mov     x0, #0
    mov     x2, #0
L_st_cdf:
    cmp     x0, x21
    b.hs    L_st_last
    ldr     s4, [x20, x0, lsl #2]
    fcmp    s4, s3
    b.lt    L_st_cdf_next
    mov     x2, x0
    fadd    s6, s6, s4
    fcmp    s6, s10
    b.ge    L_st_ret
L_st_cdf_next:
    add     x0, x0, #1
    b       L_st_cdf
L_st_last:
    mov     x0, x2
    b       L_st_ret

L_st_full_cdf:
    fmov    s6, #0.0
    mov     x0, #0
L_st_fcdf:
    cmp     x0, x21
    b.hs    L_st_fend
    ldr     s4, [x20, x0, lsl #2]
    fadd    s6, s6, s4
    fcmp    s6, s10
    b.ge    L_st_ret
    add     x0, x0, #1
    b       L_st_fcdf
L_st_fend:
    sub     x0, x21, #1

L_st_ret:
    ldp     d10, d11, [sp, #80]
    ldp     d8, d9, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

// ============================================================================
// Constants
// ============================================================================
.section __TEXT,__const
.p2align 4
L_f_one:       .float 1.0
L_f_exp_hi:    .float 88.3762626647949
L_f_exp_lo:    .float -87.3365447504000
L_f_log2e:     .float 1.4426950408889634
L_f_ln2_hi:    .float 0.693359375
L_f_ln2_lo:    .float -0.000212194440
L_f_exp_c2:    .float 0.5
L_f_exp_c3:    .float 0.1666666716337204
L_f_exp_c4:    .float 0.0416666679084301
L_f_exp_c5:    .float 0.008333333767950535
L_f_exp_c6:    .float 0.0013888889225199819
L_f_inv_2p24:  .float 5.960464477539063e-8
L_f_tiny:      .float 1.0e-5
L_f_neg_inf:   .word 0xff800000

.p2align 3
L_d_one:       .double 1.0
L_d_half:      .double 0.5
L_d_sqrt2:     .double 1.4142135623730951
L_d_ln2:       .double 0.69314718055994530942
L_d_log2e:     .double 1.44269504088896340736
L_d_inv_pio2:  .double 0.63661977236758134308
L_d_pio2_hi:   .double 1.57079632673412561417
L_d_pio2_lo:   .double 6.07710050650619224932e-11

L_d_sin_s1:    .double -0.16666666666666666667
L_d_sin_s2:    .double  0.00833333333333333333
L_d_sin_s3:    .double -0.00019841269841269841
L_d_sin_s4:    .double  0.00000275573192239859
L_d_sin_s5:    .double -0.00000002505210838544

L_d_cos_c1:    .double -0.5
L_d_cos_c2:    .double  0.04166666666666666667
L_d_cos_c3:    .double -0.00138888888888888889
L_d_cos_c4:    .double  0.00002480158730158730
L_d_cos_c5:    .double -0.00000027557319223986

L_d_inv3:      .double 0.33333333333333333333
L_d_inv5:      .double 0.2
L_d_inv7:      .double 0.14285714285714285714
L_d_inv9:      .double 0.11111111111111111111
L_d_inv11:     .double 0.09090909090909090909
L_d_inv13:     .double 0.07692307692307692308

L_d_e3:        .double 0.16666666666666666667
L_d_e4:        .double 0.04166666666666666667
L_d_e5:        .double 0.00833333333333333333
L_d_e6:        .double 0.00138888888888888889
L_d_e7:        .double 0.00019841269841269841
L_d_e8:        .double 0.00002480158730158730
L_d_e9:        .double 0.00000275573192239859
L_d_e10:       .double 0.00000027557319223986
