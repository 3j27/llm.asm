// ============================================================================
// threads.s — pthread-based thread pool for Q8_0 matmul + GQA attention
//
// Architecture (mirrors shared/threads.asm, adapted to Darwin arm64):
//   - Spawns (n_threads - 1) workers with pthread_create from libSystem.
//   - Lock-free cache-line-isolated completion array (tp_done_arr[tid * 64]):
//     each worker signals completion with a stlr (release) store to its own
//     64-byte cache line.
//   - Idle workers spin on an acquire load of tp_gen, then fall back to
//     nanosleep(100us). No futex: active generation never sleeps.
//   - Deterministic ceiling-balanced static partitioning: outputs are
//     BIT-FOR-BIT identical across 1T..64T.
// ============================================================================

.include "constants.inc"

.equ SPIN_LIMIT,  200000
.equ IDLE_NS,     100000

.section __TEXT,__text,regular,pure_instructions

.globl _tp_init
.globl _tp_shutdown
.globl _tp_matmul_q8_0
.if FAST_Q8
.globl _tp_gqa_attn
.endif

.extern _quantize_x_q8_0
.extern _matmul_q8_0_range
.extern _gqa_attn_range
.extern _pthread_create
.extern _pthread_join
.extern _nanosleep

// ----------------------------------------------------------------------------
// void tp_init(uint64 n_threads)
// ----------------------------------------------------------------------------
.p2align 2
_tp_init:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]

    mov     x19, x0
    cmp     x19, #1
    b.ge    L_tpi_chkmax
    mov     x19, #1
L_tpi_chkmax:
    cmp     x19, #MAX_THREADS
    b.le    L_tpi_store
    mov     x19, #MAX_THREADS
L_tpi_store:
    adrp    x9, _tp_n_threads@PAGE
    add     x9, x9, _tp_n_threads@PAGEOFF
    str     x19, [x9]

    adrp    x9, _tp_gen@PAGE
    add     x9, x9, _tp_gen@PAGEOFF
    str     wzr, [x9]
    adrp    x9, _tp_stop@PAGE
    add     x9, x9, _tp_stop@PAGEOFF
    str     wzr, [x9]

    // Clear per-worker completion slots (MAX_THREADS * 64 bytes)
    adrp    x9, _tp_done_arr@PAGE
    add     x9, x9, _tp_done_arr@PAGEOFF
    mov     x10, #(MAX_THREADS * 4)     // 16-byte chunks
L_tpi_clr:
    stp     xzr, xzr, [x9], #16
    subs    x10, x10, #1
    b.ne    L_tpi_clr

    cmp     x19, #1
    b.le    L_tpi_done

    // Spawn workers tid = 1 .. n_threads-1
    mov     x20, #1
L_tpi_spawn:
    cmp     x20, x19
    b.hs    L_tpi_done

    adrp    x0, _tp_handles@PAGE
    add     x0, x0, _tp_handles@PAGEOFF
    add     x0, x0, x20, lsl #3
    mov     x1, #0                      // attr = NULL (default stack)
    adrp    x2, L_tp_worker@PAGE
    add     x2, x2, L_tp_worker@PAGEOFF
    mov     x3, x20                     // arg = tid
    bl      _pthread_create
    cbnz    w0, L_tpi_fail

    add     x20, x20, #1
    b       L_tpi_spawn

L_tpi_fail:
    adrp    x9, _tp_n_threads@PAGE
    add     x9, x9, _tp_n_threads@PAGEOFF
    str     x20, [x9]                   // threads 0..x20-1 are valid

L_tpi_done:
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ----------------------------------------------------------------------------
// Worker thread entrypoint.  x0 = tid (1 .. n_threads-1)
// ----------------------------------------------------------------------------
.p2align 2
L_tp_worker:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]

    mov     x19, x0                     // tid
    mov     x20, #0                     // my_gen = 0

L_tpw_wait:
    movz    w21, #0x0D40                // SPIN_LIMIT = 200000
    movk    w21, #0x3, lsl #16
L_tpw_spin:
    adrp    x9, _tp_gen@PAGE
    add     x9, x9, _tp_gen@PAGEOFF
    ldar    w22, [x9]
    cmp     w22, w20
    b.ne    L_tpw_got
    yield
    subs    w21, w21, #1
    b.ne    L_tpw_spin

    adrp    x0, L_idle_ts@PAGE
    add     x0, x0, L_idle_ts@PAGEOFF
    mov     x1, #0
    bl      _nanosleep
    b       L_tpw_wait

L_tpw_got:
    adrp    x9, _tp_stop@PAGE
    add     x9, x9, _tp_stop@PAGEOFF
    ldar    w10, [x9]
    cbnz    w10, L_tpw_exit
    mov     w20, w22                    // latch new generation

    // Deterministic balanced row/head slice [r0, r1) for tid = x19
    adrp    x9, _tp_M@PAGE
    add     x9, x9, _tp_M@PAGEOFF
    ldr     x23, [x9]                   // M
    adrp    x9, _tp_n_threads@PAGE
    add     x9, x9, _tp_n_threads@PAGEOFF
    ldr     x24, [x9]                   // N
.if FAST_Q8
    // Ceiling-balanced: r0 = (tid*M + N - 1) / N
    sub     x25, x24, #1                // N - 1
    mul     x26, x23, x19
    add     x26, x26, x25
    udiv    x26, x26, x24               // r0
    add     x27, x19, #1
    cmp     x27, x24
    b.eq    L_tpw_last
    mul     x27, x27, x23
    add     x27, x27, x25
    udiv    x27, x27, x24               // r1
    b       L_tpw_slice
L_tpw_last:
    mov     x27, x23                    // r1 = M
L_tpw_slice:
.else
    // 4-row-aligned: blocks4 = M / 4
    lsr     x25, x23, #2
    mul     x26, x25, x19
    udiv    x26, x26, x24
    lsl     x26, x26, #2                // r0
    add     x27, x19, #1
    cmp     x27, x24
    b.eq    L_tpw_last
    mul     x27, x27, x25
    udiv    x27, x27, x24
    lsl     x27, x27, #2                // r1
    b       L_tpw_slice
L_tpw_last:
    mov     x27, x23                    // r1 = M
L_tpw_slice:
.endif

    cmp     x27, x26
    b.le    L_tpw_job_done

    adrp    x9, _tp_W@PAGE
    add     x9, x9, _tp_W@PAGEOFF
    ldr     x0, [x9]
    adrp    x9, _tp_x@PAGE
    add     x9, x9, _tp_x@PAGEOFF
    ldr     x1, [x9]
    adrp    x9, _tp_out@PAGE
    add     x9, x9, _tp_out@PAGEOFF
    ldr     x2, [x9]
    adrp    x9, _tp_K@PAGE
    add     x9, x9, _tp_K@PAGEOFF
    ldr     x3, [x9]
.if FAST_Q8
    cbnz    x3, L_tpw_matmul
    // K == 0 -> GQA attention job; h0 = r0, h1 = r1
    mov     x3, x26
    mov     x4, x27
    bl      _gqa_attn_range
    b       L_tpw_job_done
L_tpw_matmul:
.endif
    mov     x4, x26                     // r0
    mov     x5, x27                     // r1
    bl      _matmul_q8_0_range

L_tpw_job_done:
    // Release store of new generation to this worker's private cache line
    adrp    x9, _tp_done_arr@PAGE
    add     x9, x9, _tp_done_arr@PAGEOFF
    add     x9, x9, x19, lsl #6         // tid * 64
    stlr    w20, [x9]
    b       L_tpw_wait

L_tpw_exit:
    mov     x0, #0                      // return NULL
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// void tp_shutdown(void)
// ----------------------------------------------------------------------------
.p2align 2
_tp_shutdown:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]

    adrp    x9, _tp_n_threads@PAGE
    add     x9, x9, _tp_n_threads@PAGEOFF
    ldr     x19, [x9]
    cmp     x19, #1
    b.le    L_tps_ret

    adrp    x9, _tp_stop@PAGE
    add     x9, x9, _tp_stop@PAGEOFF
    mov     w10, #1
    stlr    w10, [x9]

    // Release bump of tp_gen to wake sleeping workers
    adrp    x9, _tp_gen@PAGE
    add     x9, x9, _tp_gen@PAGEOFF
L_tps_bump:
    ldaxr   w10, [x9]
    add     w11, w10, #1
    stlxr   w12, w11, [x9]
    cbnz    w12, L_tps_bump

    mov     x20, #1
L_tps_join:
    cmp     x20, x19
    b.hs    L_tps_ret
    adrp    x9, _tp_handles@PAGE
    add     x9, x9, _tp_handles@PAGEOFF
    ldr     x0, [x9, x20, lsl #3]
    mov     x1, #0
    bl      _pthread_join
    add     x20, x20, #1
    b       L_tps_join

L_tps_ret:
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ----------------------------------------------------------------------------
// Internal: dispatch one job described by the tp_* globals.
// ----------------------------------------------------------------------------
.p2align 2
L_tp_run:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]

    // Release increment of tp_gen, capturing new generation in w19
    adrp    x9, _tp_gen@PAGE
    add     x9, x9, _tp_gen@PAGEOFF
L_tpr_bump:
    ldaxr   w10, [x9]
    add     w11, w10, #1
    stlxr   w12, w11, [x9]
    cbnz    w12, L_tpr_bump
    mov     w19, w11

    adrp    x9, _tp_n_threads@PAGE
    add     x9, x9, _tp_n_threads@PAGEOFF
    ldr     x20, [x9]                   // N

    // Main thread (tid 0) slice upper bound
    adrp    x9, _tp_M@PAGE
    add     x9, x9, _tp_M@PAGEOFF
    ldr     x21, [x9]                   // M
.if FAST_Q8
    add     x22, x21, x20
    sub     x22, x22, #1
    udiv    x22, x22, x20               // r1 = ceil(M / N)
.else
    lsr     x22, x21, #2
    udiv    x22, x22, x20
    lsl     x22, x22, #2                // r1
.endif
    cbz     x22, L_tpr_wait

    adrp    x9, _tp_W@PAGE
    add     x9, x9, _tp_W@PAGEOFF
    ldr     x0, [x9]
    adrp    x9, _tp_x@PAGE
    add     x9, x9, _tp_x@PAGEOFF
    ldr     x1, [x9]
    adrp    x9, _tp_out@PAGE
    add     x9, x9, _tp_out@PAGEOFF
    ldr     x2, [x9]
    adrp    x9, _tp_K@PAGE
    add     x9, x9, _tp_K@PAGEOFF
    ldr     x3, [x9]
.if FAST_Q8
    cbnz    x3, L_tpr_matmul
    mov     x3, #0                      // h0 = 0
    mov     x4, x22                     // h1
    bl      _gqa_attn_range
    b       L_tpr_wait
L_tpr_matmul:
.endif
    mov     x4, #0                      // r0 = 0
    mov     x5, x22                     // r1
    bl      _matmul_q8_0_range

L_tpr_wait:
    mov     x21, #1
L_tpr_wait_tid:
    cmp     x21, x20
    b.hs    L_tpr_done
    adrp    x9, _tp_done_arr@PAGE
    add     x9, x9, _tp_done_arr@PAGEOFF
    add     x9, x9, x21, lsl #6
L_tpr_wspin:
    ldar    w10, [x9]
    cmp     w10, w19
    b.ne    L_tpr_wspin
    add     x21, x21, #1
    b       L_tpr_wait_tid

L_tpr_done:
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64 M,
//                     uint64 K)
// ----------------------------------------------------------------------------
.p2align 2
_tp_matmul_q8_0:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]

    mov     x19, x0                     // W
    mov     x20, x1                     // x
    mov     x21, x2                     // out
    mov     x22, x3                     // M
    mov     x23, x4                     // K (must survive the quantize call!)

.if FAST_Q8
    // Quantize input vector ONCE for all worker threads
    mov     x0, x20
    mov     x1, x23
    bl      _quantize_x_q8_0
.endif

    adrp    x9, _tp_n_threads@PAGE
    add     x9, x9, _tp_n_threads@PAGEOFF
    ldr     x10, [x9]
    cmp     x10, #1
    b.gt    L_tpm_multi

    // Single-threaded: direct call
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, x23                     // K
    mov     x4, #0                      // r0 = 0
    mov     x5, x22                     // r1 = M
    bl      _matmul_q8_0_range
    b       L_tpm_ret

L_tpm_multi:
    adrp    x9, _tp_W@PAGE
    add     x9, x9, _tp_W@PAGEOFF
    str     x19, [x9]
    adrp    x9, _tp_x@PAGE
    add     x9, x9, _tp_x@PAGEOFF
    str     x20, [x9]
    adrp    x9, _tp_out@PAGE
    add     x9, x9, _tp_out@PAGEOFF
    str     x21, [x9]
    adrp    x9, _tp_M@PAGE
    add     x9, x9, _tp_M@PAGEOFF
    str     x22, [x9]
    adrp    x9, _tp_K@PAGE
    add     x9, x9, _tp_K@PAGEOFF
    str     x23, [x9]
    bl      L_tp_run

L_tpm_ret:
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

.if FAST_Q8
// ----------------------------------------------------------------------------
// void tp_gqa_attn(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
//                  uint64 n_heads)
// ----------------------------------------------------------------------------
.p2align 2
_tp_gqa_attn:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]

    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3

    adrp    x9, _tp_n_threads@PAGE
    add     x9, x9, _tp_n_threads@PAGEOFF
    ldr     x10, [x9]
    cmp     x10, #1
    b.gt    L_tpa_multi

    // Single-threaded: h0 = 0, h1 = n_heads
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, #0
    mov     x4, x22
    bl      _gqa_attn_range
    b       L_tpa_ret

L_tpa_multi:
    adrp    x9, _tp_W@PAGE
    add     x9, x9, _tp_W@PAGEOFF
    str     x19, [x9]
    adrp    x9, _tp_x@PAGE
    add     x9, x9, _tp_x@PAGEOFF
    str     x20, [x9]
    adrp    x9, _tp_out@PAGE
    add     x9, x9, _tp_out@PAGEOFF
    str     x21, [x9]
    adrp    x9, _tp_M@PAGE
    add     x9, x9, _tp_M@PAGEOFF
    str     x22, [x9]
    adrp    x9, _tp_K@PAGE
    add     x9, x9, _tp_K@PAGEOFF
    str     xzr, [x9]                   // K == 0 -> attention job
    bl      L_tp_run

L_tpa_ret:
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
.endif

// ----------------------------------------------------------------------------
// Data
// ----------------------------------------------------------------------------
.section __DATA,__data
.p2align 3
L_idle_ts:
    .quad 0
    .quad IDLE_NS

.section __DATA,__bss
.p2align 6
_tp_gen:       .space 4
_tp_stop:      .space 4
.p2align 3
_tp_n_threads: .space 8
_tp_W:         .space 8
_tp_x:         .space 8
_tp_out:       .space 8
_tp_M:         .space 8
_tp_K:         .space 8

.p2align 6
_tp_handles:   .space MAX_THREADS * 8

.p2align 6
_tp_done_arr:  .space MAX_THREADS * 64
