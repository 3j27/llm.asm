// ============================================================================
// transformer.s — Qwen3-0.6B Transformer Forward Pass & Model Loader (AArch64)
//
// Implements exact Qwen3 architecture:
//   - Q8_0 tied embeddings + LM head
//   - 28 layers: RMSNorm -> Q/K/V (shared Q8_0 activation quant) -> per-head
//     QK-Norm -> split-half NeoX RoPE -> KV-cache -> GQA Attention (16Q/8KV)
//     -> O-proj + residual -> RMSNorm -> SwiGLU MLP + residual
//   - Final RMSNorm -> tied LM head logits
// ============================================================================

.include "constants.inc"

#ifndef DBG_STAGE
#define DBG_STAGE 0
#endif

.section __TEXT,__text,regular,pure_instructions

.globl _g_ctx
.globl _model_init
.globl _model_free
.globl _transformer_forward
.if FAST_Q8
.globl _gqa_attn_range
.endif

.extern _sys_open_ro
.extern _sys_close
.extern _sys_file_size
.extern _sys_mmap_file
.extern _sys_mmap_anon
.extern _sys_munmap

.extern _init_rope_freqs
.extern _compute_rope_cs
.extern _rope_apply
.extern _rmsnorm
.extern _softmax
.extern _silu_mul
.extern _vec_add

.extern _matmul_set_fp16
.extern _dequant_row_q8_0
.extern _dot_f32
.extern _saxpy_f32

.extern _tp_matmul_q8_0
.if FAST_Q8
.extern _tp_gqa_attn
.endif

.if DBG_STAGE
.extern _sys_open_wr
.extern _sys_write_all
// Debug: L_dbg_dump(void *buf, uint64 bytes) appends to /tmp/asm_stages.bin.
// Clobbers only caller-saved regs; the fd is cached in L_dbg_fd.
.p2align 2
L_dbg_dump:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x22, [sp, #16]
    mov     x19, x0
    mov     x8, x1
    adrp    x9, L_dbg_fd@PAGE
    add     x9, x9, L_dbg_fd@PAGEOFF
    ldr     x9, [x9]
    cbnz    x9, 1f
    adrp    x0, L_dbg_path@PAGE
    add     x0, x0, L_dbg_path@PAGEOFF
    bl      _sys_open_wr
    adrp    x9, L_dbg_fd@PAGE
    add     x9, x9, L_dbg_fd@PAGEOFF
    str     x0, [x9]
    cbz     x0, 2f
    mov     x9, x0
1:  mov     x0, x9
    mov     x1, x19
    mov     x2, x8
    bl      _sys_write_all
2:  ldp     x19, x22, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
.endif

// Helper macro: align reg up to 64 bytes
.macro ALIGN64 r
    add     \r, \r, #63
    and     \r, \r, #-64
.endm

// Arena bump allocator: x25 = running offset, x19 = ctx
.macro ALOC off, sz
    ALIGN64 x25
    str     x25, [x19, #\off]
    add     x25, x25, \sz
.endm

// transformer_forward stack locals (frame = 224 bytes)
.set F_POS,   96
.set F_LOG,   104
.set F_L,     112
.set F_IN,    120
.set F_QN,    128
.set F_KN,    136
.set F_PN,    144
.set F_QP,    152
.set F_KP,    160
.set F_VP,    168
.set F_OP,    176
.set F_GP,    184
.set F_UP,    192
.set F_DP,    200
.set F_ATT,   208                 // float att_scale
.set F_RATIO, 212                 // uint32 gqa_ratio
.set F_KVB,   216                 // l * max_seq * kv_dim * 4

// gqa_attn_range stack locals (frame = 160 bytes)
.set A_KVB,   96
.set A_POS,   104
.set A_ATT,   112
.set A_RATIO, 116
.set A_H1,    120
.set A_STRIDE,128

// ----------------------------------------------------------------------------
// int64 model_init(const char *path, uint64 max_seq_override)
// Returns 0 on success, negative error code on failure.
// ----------------------------------------------------------------------------
.p2align 2
_model_init:
    stp     x29, x30, [sp, #-112]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]

    adrp    x19, _g_ctx@PAGE
    add     x19, x19, _g_ctx@PAGEOFF
    mov     x22, x1                     // max_seq_override

    bl      _sys_open_ro
    cbz     x0, L_mi_err
    cmp     x0, #0
    b.lt    L_mi_err
    mov     x23, x0                     // fd

    mov     x0, x23
    bl      _sys_file_size
    cmp     x0, #0
    b.lt    L_mi_err_close
    mov     x21, x0                     // file size

    mov     x0, x21
    mov     x1, x23
    bl      _sys_mmap_file
    mov     x20, x0                     // mmap_base

    mov     x0, x23
    bl      _sys_close

    cbz     x20, L_mi_err_mmap
    cmp     x20, #0
    b.lt    L_mi_err_mmap

    // Verify header magic and version
    ldr     w9, [x20, #HDR_MAGIC]
    movz    w10, #0x5341
    movk    w10, #0x4C4D, lsl #16       // ASMBIN_MAGIC
    cmp     w9, w10
    b.ne    L_mi_err_hdr
    ldr     w8, [x20, #HDR_VERSION]
    cmp     w8, #ASMBIN_VERSION
    b.eq    L_mi_ver_ok
    cmp     w8, #ASMBIN_VERSION_V2
    b.ne    L_mi_err_hdr
L_mi_ver_ok:
    ldr     w9, [x20, #HDR_FLAGS]
    and     w10, w9, #HDR_FLAG_FP16_SCALES
    cset    w10, ne
    cmp     w8, #ASMBIN_VERSION_V2
    b.lo    1f
    mov     w10, #1
1:  str     w10, [x19, #CTX_FP16_SCALES]
    add     w11, w10, #3                // 3 fp32 (K>>3), 4 fp16 (K>>4)
    str     w11, [x19, #CTX_SCALE_SHIFT]
    mov     x0, x10
    bl      _matmul_set_fp16

    str     x20, [x19, #CTX_MMAP_BASE]
    str     x21, [x19, #CTX_MMAP_SIZE]

    // Scalar dimensions
    ldr     w9, [x20, #HDR_DIM]
    str     x9, [x19, #CTX_DIM]
    ldr     w9, [x20, #HDR_HIDDEN_DIM]
    str     x9, [x19, #CTX_HIDDEN_DIM]
    ldr     w9, [x20, #HDR_N_LAYERS]
    str     x9, [x19, #CTX_N_LAYERS]
    ldr     w9, [x20, #HDR_N_HEADS]
    str     x9, [x19, #CTX_N_HEADS]
    ldr     w9, [x20, #HDR_N_KV_HEADS]
    str     x9, [x19, #CTX_N_KV_HEADS]
    ldr     w9, [x20, #HDR_HEAD_DIM]
    str     x9, [x19, #CTX_HEAD_DIM]

    ldr     x9, [x19, #CTX_N_HEADS]
    ldr     x10, [x19, #CTX_HEAD_DIM]
    mul     x9, x9, x10
    str     x9, [x19, #CTX_Q_DIM]
    ldr     x9, [x19, #CTX_N_KV_HEADS]
    mul     x9, x9, x10
    str     x9, [x19, #CTX_KV_DIM]

    ldr     w9, [x20, #HDR_VOCAB_SIZE]
    str     x9, [x19, #CTX_VOCAB_SIZE]
    ldr     w9, [x20, #HDR_MAX_SEQ_LEN]
    cbz     x22, 1f
    cmp     x22, x9
    b.hi    1f
    mov     x9, x22
1:  str     x9, [x19, #CTX_MAX_SEQ]

    ldr     x9, [x20, #HDR_LAYER_STRIDE]
    str     x9, [x19, #CTX_LAYER_STRIDE]
    ldr     w9, [x20, #HDR_HT_MASK]
    str     x9, [x19, #CTX_HT_MASK]
    ldr     w9, [x20, #HDR_EOS_1]
    str     x9, [x19, #CTX_EOS_1]
    ldr     w9, [x20, #HDR_EOS_2]
    str     x9, [x19, #CTX_EOS_2]
    ldr     w9, [x20, #HDR_RMS_EPS]
    str     w9, [x19, #CTX_RMS_EPS]
    ldr     w9, [x20, #HDR_ROPE_THETA]
    str     w9, [x19, #CTX_ROPE_THETA]

    // Pointers into mmap'd .asmbin
    ldr     x9, [x20, #HDR_OFF_TOKENIZER]
    add     x9, x9, x20                 // tok_base
    ldr     x10, [x9, #TOKH_OFF_B2T]
    add     x10, x10, x9
    str     x10, [x19, #CTX_B2T_PTR]
    ldr     x10, [x9, #TOKH_OFF_OFFSETS]
    add     x10, x10, x9
    str     x10, [x19, #CTX_TOK_OFFS_PTR]
    ldr     x10, [x9, #TOKH_OFF_BYTES]
    add     x10, x10, x9
    str     x10, [x19, #CTX_TOK_BYTES_PTR]
    ldr     x10, [x9, #TOKH_OFF_HT]
    add     x10, x10, x9
    str     x10, [x19, #CTX_HT_PTR]

    ldr     x9, [x20, #HDR_OFF_EMBED]
    add     x9, x9, x20
    str     x9, [x19, #CTX_EMB_PTR]
    ldr     x9, [x20, #HDR_OFF_LAYERS]
    add     x9, x9, x20
    str     x9, [x19, #CTX_LAYERS_PTR]
    ldr     x9, [x20, #HDR_OFF_FINAL_NORM]
    add     x9, x9, x20
    str     x9, [x19, #CTX_FINAL_NORM_PTR]

    // Single anonymous mmap arena: relative offsets first, relocated below
    mov     x25, #0

    ldr     x24, [x19, #CTX_DIM]
    lsl     x24, x24, #2
    ALOC    CTX_BUF_X, x24
    ALOC    CTX_BUF_XB, x24

    // buf_q, buf_k, buf_v CONTIGUOUS -> ONE fused QKV matmul
    ldr     x24, [x19, #CTX_Q_DIM]
    lsl     x24, x24, #2
    ALOC    CTX_BUF_Q, x24
    ldr     x24, [x19, #CTX_KV_DIM]
    lsl     x24, x24, #2
    ALOC    CTX_BUF_K, x24
    ALOC    CTX_BUF_V, x24

    ldr     x24, [x19, #CTX_Q_DIM]
    lsl     x24, x24, #2
    ALOC    CTX_BUF_ATT_OUT, x24

    ldr     x24, [x19, #CTX_N_HEADS]
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x24, x24, x9
    lsl     x24, x24, #2
    ALOC    CTX_BUF_ATT_SCR, x24

    // buf_gate and buf_up CONTIGUOUS -> ONE fused gate+up matmul
    ldr     x24, [x19, #CTX_HIDDEN_DIM]
    lsl     x24, x24, #2
    ALOC    CTX_BUF_GATE, x24
    ALOC    CTX_BUF_UP, x24

    ldr     x24, [x19, #CTX_VOCAB_SIZE]
    lsl     x24, x24, #2
    ALOC    CTX_BUF_LOGITS, x24
    ALOC    CTX_BUF_PROBS, x24

    // Activation Q8_0 buffers (max_K = max(hidden, q_dim))
    ldr     x24, [x19, #CTX_HIDDEN_DIM]
    ldr     x9, [x19, #CTX_Q_DIM]
    cmp     x24, x9
    csel    x24, x24, x9, hi
    ALOC    CTX_BUF_XQ, x24
    lsr     x24, x24, #3
    ALOC    CTX_BUF_XS, x24

    // RoPE: inv_freq (hd/2 * 8), cos (hd/2 * 4), sin (hd/2 * 4)
    ldr     x24, [x19, #CTX_HEAD_DIM]
    lsl     x24, x24, #2
    ALOC    CTX_BUF_INV_FREQ, x24
    lsr     x24, x24, #1
    ALOC    CTX_BUF_COS, x24
    ALOC    CTX_BUF_SIN, x24

    ALOC    CTX_BUF_PROMPT, #MAX_PROMPT_TOKENS * 4
    ALOC    CTX_BUF_GEN, #MAX_GEN_TOKENS * 4

    // KV-cache: n_layers * max_seq * kv_dim * 4 each
    ldr     x24, [x19, #CTX_N_LAYERS]
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x24, x24, x9
    ldr     x9, [x19, #CTX_KV_DIM]
    mul     x24, x24, x9
    lsl     x24, x24, #2
    ALOC    CTX_BUF_K_CACHE, x24
    ALOC    CTX_BUF_V_CACHE, x24

    ALIGN64 x25
    str     x25, [x19, #CTX_ARENA_SIZE]

    mov     x0, x25
    bl      _sys_mmap_anon
    cmp     x0, #0
    b.lt    L_mi_err_arena
    str     x0, [x19, #CTX_ARENA_BASE]

    // Relocate all 20 CTX_BUF_* offsets -> absolute pointers
    add     x9, x19, #CTX_BUF_X
    mov     x10, #20
L_mi_reloc:
    ldr     x11, [x9]
    add     x11, x11, x0
    str     x11, [x9]
    add     x9, x9, #8
    subs    x10, x10, #1
    b.ne    L_mi_reloc

    // Precompute exact FP64 RoPE inverse frequencies
    ldr     x0, [x19, #CTX_BUF_INV_FREQ]
    ldr     x1, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_ROPE_THETA]
    bl      _init_rope_freqs

    mov     x0, #0                      // success
    b       L_mi_ret

L_mi_err_arena:
    mov     x0, x20
    mov     x1, x21
    bl      _sys_munmap
    mov     x0, #-4
    b       L_mi_ret
L_mi_err_hdr:
    mov     x0, x20
    mov     x1, x21
    bl      _sys_munmap
    mov     x0, #-3
    b       L_mi_ret
L_mi_err_mmap:
    mov     x0, #-2
    b       L_mi_ret
L_mi_err_close:
    mov     x0, x23
    bl      _sys_close
L_mi_err:
    mov     x0, #-1
L_mi_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #112
    ret

// ----------------------------------------------------------------------------
// void model_free(void)
// ----------------------------------------------------------------------------
.p2align 2
_model_free:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]

    adrp    x19, _g_ctx@PAGE
    add     x19, x19, _g_ctx@PAGEOFF
    ldr     x0, [x19, #CTX_ARENA_BASE]
    cbz     x0, L_mf_model
    ldr     x1, [x19, #CTX_ARENA_SIZE]
    bl      _sys_munmap
L_mf_model:
    ldr     x0, [x19, #CTX_MMAP_BASE]
    cbz     x0, L_mf_done
    ldr     x1, [x19, #CTX_MMAP_SIZE]
    bl      _sys_munmap
L_mf_done:
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ----------------------------------------------------------------------------
// Internal: scatter-copy n_heads contiguous rows of head_bytes bytes each from
// a packed [n_heads, head_bytes] source into a strided destination.
// x0 = src, x1 = dst base, x2 = row_bytes, x3 = dst row stride, x4 = n_heads
// ----------------------------------------------------------------------------
.p2align 2
L_kv_scatter:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
L_kvs_head:
    cbz     x23, L_kvs_done
    mov     x9, #0
L_kvs_cp:
    cmp     x9, x21
    b.hs    L_kvs_next
    add     x10, x19, x9
    add     x11, x20, x9
    ldp     q0, q1, [x10]
    ldp     q2, q3, [x10, #32]
    stp     q0, q1, [x11]
    stp     q2, q3, [x11, #32]
    add     x9, x9, #64
    b       L_kvs_cp
L_kvs_next:
    add     x19, x19, x21
    add     x20, x20, x22
    sub     x23, x23, #1
    b       L_kvs_head
L_kvs_done:
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// void transformer_forward(uint32 token_id, uint64 pos, int compute_logits)
// ----------------------------------------------------------------------------
.p2align 2
_transformer_forward:
    stp     x29, x30, [sp, #-224]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]

    mov     x23, x0                     // token_id
    mov     x20, x1                     // pos
    mov     x21, x2                     // compute_logits

    adrp    x19, _g_ctx@PAGE
    add     x19, x19, _g_ctx@PAGEOFF
    str     x20, [sp, #F_POS]
    str     x21, [sp, #F_LOG]

    // att_scale = 1.0f / sqrt(head_dim); gqa_ratio = n_heads / n_kv_heads
    ldr     x9, [x19, #CTX_HEAD_DIM]
    scvtf   s0, x9
    fsqrt   s0, s0
    ldr     x9, [x19, #CTX_N_HEADS]
    ldr     x10, [x19, #CTX_N_KV_HEADS]
    udiv    x9, x9, x10
    str     w9, [sp, #F_RATIO]
    adrp    x9, L_tf_one@PAGE
    add     x9, x9, L_tf_one@PAGEOFF
    ldr     s1, [x9]
    fdiv    s0, s1, s0
    str     s0, [sp, #F_ATT]

    // 1. Embedding lookup: dequantize row token_id of embed into buf_x
    ldr     x9, [x19, #CTX_DIM]
    ldr     w11, [x19, #CTX_SCALE_SHIFT]
    lsr     x10, x9, x11
    add     x10, x10, x9                // emb_row_stride
    mul     x0, x23, x10
    ldr     x10, [x19, #CTX_EMB_PTR]
    add     x0, x0, x10
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x19, #CTX_DIM]
    bl      _dequant_row_q8_0
.if DBG_STAGE
    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_DIM]
    lsl     x1, x1, #2
    bl      L_dbg_dump                      // stage: embedding dequant
.endif

    // 2. RoPE cos/sin for this position (reused by all layers)
    ldr     x0, [x19, #CTX_BUF_COS]
    ldr     x1, [x19, #CTX_BUF_SIN]
    ldr     x2, [x19, #CTX_BUF_INV_FREQ]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    lsr     x3, x3, #1                  // half_dim
    mov     x4, x20                     // pos
    bl      _compute_rope_cs

    // 3. Layer loop
    mov     x22, #0                     // l
L_tf_layer:
    ldr     x9, [x19, #CTX_N_LAYERS]
    cmp     x22, x9
    b.hs    L_tf_layers_done

    // Resolve the 11 tensor pointers of layer l
    ldr     x9, [x19, #CTX_LAYER_STRIDE]
    mul     x9, x22, x9
    ldr     x10, [x19, #CTX_LAYERS_PTR]
    add     x9, x9, x10
    str     x9, [sp, #F_IN]             // in_norm
    ldr     x11, [x19, #CTX_DIM]
    lsl     x11, x11, #2
    add     x9, x9, x11
    str     x9, [sp, #F_QN]             // q_norm
    ldr     x11, [x19, #CTX_HEAD_DIM]
    lsl     x11, x11, #2
    add     x9, x9, x11
    str     x9, [sp, #F_KN]             // k_norm
    add     x9, x9, x11
    str     x9, [sp, #F_PN]             // post_norm
    ldr     x11, [x19, #CTX_DIM]
    lsl     x11, x11, #2
    add     x9, x9, x11

    add     x14, x19, #CTX_SCALE_SHIFT
    ldr     x11, [x14]
    ldr     x23, [x19, #CTX_DIM]        // dim_stride
    lsr     x12, x23, x11
    add     x23, x23, x12

    ALIGN64 x9
    str     x9, [sp, #F_QP]             // q_proj
    ldr     x10, [x19, #CTX_Q_DIM]
    mul     x10, x10, x23
    add     x9, x9, x10

    ALIGN64 x9
    str     x9, [sp, #F_KP]             // k_proj
    ldr     x10, [x19, #CTX_KV_DIM]
    mul     x10, x10, x23
    add     x9, x9, x10

    ALIGN64 x9
    str     x9, [sp, #F_VP]             // v_proj
    add     x9, x9, x10

    ALIGN64 x9
    str     x9, [sp, #F_OP]             // o_proj
    add     x14, x19, #CTX_SCALE_SHIFT
    ldr     x11, [x14]
    ldr     x24, [x19, #CTX_Q_DIM]
    lsr     x12, x24, x11
    add     x24, x24, x12               // q_dim_stride (x23 stays dim_stride!)
    ldr     x11, [x19, #CTX_DIM]
    mul     x24, x24, x11
    add     x9, x9, x24

    ALIGN64 x9
    str     x9, [sp, #F_GP]             // gate_proj
    ldr     x10, [x19, #CTX_HIDDEN_DIM]
    mul     x10, x10, x23
    add     x9, x9, x10

    ALIGN64 x9
    str     x9, [sp, #F_UP]             // up_proj
    add     x9, x9, x10

    ALIGN64 x9
    str     x9, [sp, #F_DP]             // down_proj

    // 3a. Input RMSNorm
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [sp, #F_IN]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      _rmsnorm

    // 3b. Fused Q + K + V projection in ONE matmul
    ldr     x0, [sp, #F_QP]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_BUF_Q]
    ldr     x3, [x19, #CTX_Q_DIM]
    ldr     x9, [x19, #CTX_KV_DIM]
    add     x3, x3, x9
    add     x3, x3, x9                  // M = q_dim + 2*kv_dim
    ldr     x4, [x19, #CTX_DIM]
    bl      _tp_matmul_q8_0
.if DBG_STAGE
    ldr     x0, [x19, #CTX_BUF_Q]
    ldr     x1, [x19, #CTX_Q_DIM]
    ldr     x9, [x19, #CTX_KV_DIM]
    add     x1, x1, x9
    add     x1, x1, x9
    lsl     x1, x1, #2
    bl      L_dbg_dump                      // stage: fused qkv matmul
.endif

    // 3c. Qwen3 QK-Norm (per-head RMSNorm, in-place)
    ldr     x23, [x19, #CTX_BUF_Q]
    ldr     x24, [x19, #CTX_N_HEADS]
    ldr     x25, [x19, #CTX_HEAD_DIM]
    lsl     x25, x25, #2                // head_bytes
L_tf_qnorm:
    cbz     x24, L_tf_qnorm_done
    mov     x0, x23
    mov     x1, x23
    ldr     x2, [sp, #F_QN]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      _rmsnorm
    add     x23, x23, x25
    sub     x24, x24, #1
    b       L_tf_qnorm
L_tf_qnorm_done:
    ldr     x23, [x19, #CTX_BUF_K]
    ldr     x24, [x19, #CTX_N_KV_HEADS]
L_tf_knorm:
    cbz     x24, L_tf_knorm_done
    mov     x0, x23
    mov     x1, x23
    ldr     x2, [sp, #F_KN]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      _rmsnorm
    add     x23, x23, x25
    sub     x24, x24, #1
    b       L_tf_knorm
L_tf_knorm_done:

    // 3d. Split-half RoPE on Q and K
    ldr     x0, [x19, #CTX_BUF_Q]
    ldr     x1, [x19, #CTX_BUF_COS]
    ldr     x2, [x19, #CTX_BUF_SIN]
    ldr     x3, [x19, #CTX_N_HEADS]
    ldr     x4, [x19, #CTX_HEAD_DIM]
    bl      _rope_apply

    ldr     x0, [x19, #CTX_BUF_K]
    ldr     x1, [x19, #CTX_BUF_COS]
    ldr     x2, [x19, #CTX_BUF_SIN]
    ldr     x3, [x19, #CTX_N_KV_HEADS]
    ldr     x4, [x19, #CTX_HEAD_DIM]
    bl      _rope_apply
.if DBG_STAGE
    ldr     x0, [x19, #CTX_BUF_Q]
    ldr     x1, [x19, #CTX_Q_DIM]
    ldr     x9, [x19, #CTX_KV_DIM]
    add     x1, x1, x9
    add     x1, x1, x9
    lsl     x1, x1, #2
    bl      L_dbg_dump                      // stage: after QK-norm + RoPE
.endif

    // 3e. Store K, V in the KV cache
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x9, x22, x9
    ldr     x10, [x19, #CTX_KV_DIM]
    mul     x9, x9, x10
    lsl     x9, x9, #2
    str     x9, [sp, #F_KVB]            // layer_kv_base bytes

.if FAST_Q8
    // Head-major contiguous KV layout: cache[l, kv_h, pos, head_dim]
    ldr     x2, [x19, #CTX_HEAD_DIM]
    lsl     x2, x2, #2                  // head_bytes
    ldr     x3, [x19, #CTX_MAX_SEQ]
    mul     x3, x3, x2                  // kv_head_stride
    ldr     x4, [x19, #CTX_N_KV_HEADS]
    ldr     x10, [sp, #F_POS]
    mul     x10, x10, x2                // pos * head_bytes

    ldr     x0, [x19, #CTX_BUF_K]
    ldr     x1, [x19, #CTX_BUF_K_CACHE]
    add     x1, x1, x9
    add     x1, x1, x10
    bl      L_kv_scatter

    ldr     x2, [x19, #CTX_HEAD_DIM]
    lsl     x2, x2, #2
    ldr     x3, [x19, #CTX_MAX_SEQ]
    mul     x3, x3, x2
    ldr     x4, [x19, #CTX_N_KV_HEADS]
    ldr     x9, [sp, #F_KVB]            // L_kv_scatter clobbers x9-x11, reload
    ldr     x10, [sp, #F_POS]
    mul     x10, x10, x2
    ldr     x0, [x19, #CTX_BUF_V]
    ldr     x1, [x19, #CTX_BUF_V_CACHE]
    add     x1, x1, x9
    add     x1, x1, x10
    bl      L_kv_scatter
.if DBG_STAGE
    cbnz    x22, L_dbg_kvc_done         // only dump layer-0 cache slices
    ldr     x0, [x19, #CTX_BUF_K_CACHE]
    ldr     x1, [sp, #F_KVB]
    add     x0, x0, x1
    ldr     x1, [x19, #CTX_MAX_SEQ]
    ldr     x2, [x19, #CTX_HEAD_DIM]
    lsl     x2, x2, #2
    mul     x1, x1, x2                  // first full kv_head_stride (kv_h 0 slice)
    bl      L_dbg_dump                  // stage: k_cache[l,0,:]
    ldr     x0, [x19, #CTX_BUF_V_CACHE]
    ldr     x1, [sp, #F_KVB]
    add     x0, x0, x1
    ldr     x1, [x19, #CTX_MAX_SEQ]
    ldr     x2, [x19, #CTX_HEAD_DIM]
    lsl     x2, x2, #2
    mul     x1, x1, x2
    bl      L_dbg_dump                  // stage: v_cache[l,0,:]
L_dbg_kvc_done:
.endif
    ldr     x0, [sp, #F_KVB]
    ldr     x1, [sp, #F_POS]
    ldr     w2, [sp, #F_RATIO]
    lsl     x2, x2, #32
    ldr     s3, [sp, #F_ATT]
    fmov    w3, s3                      // x3 = att_scale bits
    orr     x2, x2, x3
    ldr     x3, [x19, #CTX_N_HEADS]
    bl      _tp_gqa_attn
.else
    // Legacy layout: cache[l, pos, kv_h, head_dim]
    ldr     x10, [sp, #F_POS]
    ldr     x11, [x19, #CTX_KV_DIM]
    mul     x10, x10, x11
    lsl     x10, x10, #2
    add     x28, x9, x10                // x28 = full kv offset (survives the calls)

    ldr     x2, [x19, #CTX_KV_DIM]
    lsl     x2, x2, #2                  // kv_bytes
    mov     x3, x2                      // stride = kv_bytes
    mov     x4, #1
    ldr     x0, [x19, #CTX_BUF_K]
    ldr     x1, [x19, #CTX_BUF_K_CACHE]
    add     x1, x1, x28
    bl      L_kv_scatter
    ldr     x2, [x19, #CTX_KV_DIM]
    lsl     x2, x2, #2
    mov     x3, x2
    mov     x4, #1
    ldr     x0, [x19, #CTX_BUF_V]
    ldr     x1, [x19, #CTX_BUF_V_CACHE]
    add     x1, x1, x28
    bl      L_kv_scatter

    ldr     x0, [sp, #F_KVB]
    ldr     x1, [sp, #F_POS]
    ldr     w2, [sp, #F_RATIO]
    ldr     s2, [sp, #F_ATT]
    bl      L_attn_legacy
.endif
.if DBG_STAGE
    cbnz    x22, L_dbg_scr_done         // dump head-0 score buffer for layer 0
    ldr     x0, [x19, #CTX_BUF_ATT_SCR]
    ldr     x1, [x19, #CTX_MAX_SEQ]
    lsl     x1, x1, #2
    bl      L_dbg_dump                  // stage: head-0 softmax scores
L_dbg_scr_done:
    ldr     x0, [x19, #CTX_BUF_ATT_OUT]
    ldr     x1, [x19, #CTX_Q_DIM]
    lsl     x1, x1, #2
    bl      L_dbg_dump                      // stage: attention output
.endif

    // 3g. Output projection + residual
    ldr     x0, [sp, #F_OP]
    ldr     x1, [x19, #CTX_BUF_ATT_OUT]
    ldr     x2, [x19, #CTX_BUF_XB]
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_Q_DIM]
    bl      _tp_matmul_q8_0

    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_DIM]
    bl      _vec_add
.if DBG_STAGE
    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_DIM]
    lsl     x1, x1, #2
    bl      L_dbg_dump                      // stage: x after attn+o_proj+residual
.endif

    // 3h. Post-attention RMSNorm + SwiGLU MLP + residual
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [sp, #F_PN]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      _rmsnorm

    ldr     x0, [sp, #F_GP]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_BUF_GATE]
    ldr     x3, [x19, #CTX_HIDDEN_DIM]
    lsl     x3, x3, #1                  // M = 2 * hidden_dim
    ldr     x4, [x19, #CTX_DIM]
    bl      _tp_matmul_q8_0

    ldr     x0, [x19, #CTX_BUF_GATE]
    ldr     x1, [x19, #CTX_BUF_UP]
    ldr     x2, [x19, #CTX_HIDDEN_DIM]
    bl      _silu_mul
.if DBG_STAGE
    ldr     x0, [x19, #CTX_BUF_GATE]
    ldr     x1, [x19, #CTX_HIDDEN_DIM]
    lsl     x1, x1, #2
    bl      L_dbg_dump                      // stage: silu(gate)*up
.endif

    ldr     x0, [sp, #F_DP]
    ldr     x1, [x19, #CTX_BUF_GATE]
    ldr     x2, [x19, #CTX_BUF_XB]
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_HIDDEN_DIM]
    bl      _tp_matmul_q8_0

    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_DIM]
    bl      _vec_add

    add     x22, x22, #1
    b       L_tf_layer

L_tf_layers_done:
    ldr     x9, [sp, #F_LOG]
    cbz     x9, L_tf_done

    // 4. Final RMSNorm + tied LM-head projection
    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      _rmsnorm

    ldr     x0, [x19, #CTX_EMB_PTR]     // tied embeddings
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x19, #CTX_BUF_LOGITS]
    ldr     x3, [x19, #CTX_VOCAB_SIZE]
    ldr     x4, [x19, #CTX_DIM]
    bl      _tp_matmul_q8_0

L_tf_done:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #224
    ret

.if FAST_Q8
// ----------------------------------------------------------------------------
// void gqa_attn_range(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
//                     uint64 h0, uint64 h1)
// Thread-safe parallel GQA attention over contiguous cache[l, kv_h, pos, hd].
// ----------------------------------------------------------------------------
.p2align 2
_gqa_attn_range:
    stp     x29, x30, [sp, #-160]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]

    str     x0, [sp, #A_KVB]
    str     x1, [sp, #A_POS]
    fmov    s0, w2                      // att_scale bits
    str     s0, [sp, #A_ATT]
    lsr     x9, x2, #32
    str     w9, [sp, #A_RATIO]
    str     x4, [sp, #A_H1]

    adrp    x19, _g_ctx@PAGE
    add     x19, x19, _g_ctx@PAGEOFF
    ldr     x24, [x19, #CTX_HEAD_DIM]
    lsl     x24, x24, #2                // head_bytes (512B contiguous step)
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x9, x9, x24
    str     x9, [sp, #A_STRIDE]
    ldr     x27, [sp, #A_POS]

    mov     x20, x3                     // h = h0
L_gq_head:
    ldr     x9, [sp, #A_H1]
    cmp     x20, x9
    b.hs    L_gq_done

    // x28 = layer_kv_base + kv_h * kv_head_stride  (kv_h = h / gqa_ratio)
    ldr     w9, [sp, #A_RATIO]          // 32-bit load: slot only holds a u32
    udiv    x28, x20, x9
    ldr     x11, [sp, #A_STRIDE]
    mul     x28, x28, x11
    ldr     x11, [sp, #A_KVB]
    add     x28, x28, x11

    // q_head = buf_q + h * head_bytes
    ldr     x21, [x19, #CTX_BUF_Q]
    ldr     x11, [x19, #CTX_HEAD_DIM]
    lsl     x11, x11, #2
    mul     x12, x20, x11
    add     x21, x21, x12

    // scr_h = buf_att_scr + h * max_seq * 4
    ldr     x22, [x19, #CTX_BUF_ATT_SCR]
    ldr     x11, [x19, #CTX_MAX_SEQ]
    mul     x12, x20, x11
    lsl     x12, x12, #2
    add     x22, x22, x12

    // Scores[t] = dot(q_head, k[l, kv_h, t]) * att_scale
    ldr     x23, [x19, #CTX_BUF_K_CACHE]
    add     x23, x23, x28
    mov     x25, #0
L_gq_score:
    cmp     x25, x27
    b.hi    L_gq_score_done
    mov     x0, x21
    mov     x1, x23
    ldr     x2, [x19, #CTX_HEAD_DIM]
    bl      _dot_f32
    ldr     s1, [sp, #A_ATT]
    fmul    s0, s0, s1
    str     s0, [x22, x25, lsl #2]
    add     x23, x23, x24               // contiguous +512B
    add     x25, x25, #1
    b       L_gq_score
L_gq_score_done:
    mov     x0, x22
    add     x1, x27, #1
    bl      _softmax

    // Zero att_head = buf_att_out + h * head_bytes
    ldr     x26, [x19, #CTX_BUF_ATT_OUT]
    ldr     x11, [x19, #CTX_HEAD_DIM]
    lsl     x11, x11, #2
    mul     x12, x20, x11
    add     x26, x26, x12
    movi    v31.16b, #0
    mov     x9, x26
    add     x10, x26, x24
L_gq_zero:
    cmp     x9, x10
    b.hs    L_gq_vacc
    stp     q31, q31, [x9], #32
    b       L_gq_zero
L_gq_vacc:
    // att_head += probs[t] * v[l, kv_h, t]
    ldr     x23, [x19, #CTX_BUF_V_CACHE]
    add     x23, x23, x28
    mov     x25, #0
L_gq_v:
    cmp     x25, x27
    b.hi    L_gq_next
    ldr     s0, [x22, x25, lsl #2]
    mov     x0, x26
    mov     x1, x23
    ldr     x2, [x19, #CTX_HEAD_DIM]
    bl      _saxpy_f32
    add     x23, x23, x24               // contiguous +512B
    add     x25, x25, #1
    b       L_gq_v
L_gq_next:
    add     x20, x20, #1
    b       L_gq_head
L_gq_done:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #160
    ret

.else
// ----------------------------------------------------------------------------
// Internal (FAST_Q8=0): single-threaded GQA attention over the legacy
// cache[l, pos, kv_h, head_dim] layout.
// x0 = layer_kv_base (bytes), x1 = pos, w2 = gqa_ratio, s2 = att_scale
// ----------------------------------------------------------------------------
.p2align 2
L_attn_legacy:
    stp     x29, x30, [sp, #-160]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]

    str     x0, [sp, #A_KVB]
    str     x1, [sp, #A_POS]
    str     w2, [sp, #A_RATIO]
    str     s2, [sp, #A_ATT]

    adrp    x19, _g_ctx@PAGE
    add     x19, x19, _g_ctx@PAGEOFF
    ldr     x24, [x19, #CTX_KV_DIM]
    lsl     x24, x24, #2                // step per timestep = kv_bytes
    ldr     x9, [x19, #CTX_HEAD_DIM]
    lsl     x9, x9, #2
    str     x9, [sp, #A_STRIDE]         // head_bytes (zero-loop bound)
    ldr     x22, [x19, #CTX_BUF_ATT_SCR]
    ldr     x27, [sp, #A_POS]
    mov     x20, #0                     // h = 0
L_al_head:
    ldr     x9, [x19, #CTX_N_HEADS]
    cmp     x20, x9
    b.hs    L_al_done

    // x28 = cache base + layer_kv_base + kv_h * head_bytes
    ldr     w9, [sp, #A_RATIO]          // 32-bit load: slot only holds a u32
    udiv    x28, x20, x9
    ldr     x11, [sp, #A_STRIDE]
    mul     x28, x28, x11
    ldr     x11, [sp, #A_KVB]
    add     x28, x28, x11

    // q_head = buf_q + h * head_bytes
    ldr     x21, [x19, #CTX_BUF_Q]
    ldr     x11, [x19, #CTX_HEAD_DIM]
    lsl     x11, x11, #2
    mul     x12, x20, x11
    add     x21, x21, x12

    ldr     x23, [x19, #CTX_BUF_K_CACHE]
    add     x23, x23, x28
    mov     x25, #0
L_al_score:
    cmp     x25, x27
    b.hi    L_al_score_done
    mov     x0, x21
    mov     x1, x23
    ldr     x2, [x19, #CTX_HEAD_DIM]
    bl      _dot_f32
    ldr     s1, [sp, #A_ATT]
    fmul    s0, s0, s1
    str     s0, [x22, x25, lsl #2]
    add     x23, x23, x24
    add     x25, x25, #1
    b       L_al_score
L_al_score_done:
    mov     x0, x22
    add     x1, x27, #1
    bl      _softmax

    // Zero att_head = buf_att_out + h * head_bytes
    ldr     x26, [x19, #CTX_BUF_ATT_OUT]
    ldr     x11, [x19, #CTX_HEAD_DIM]
    lsl     x11, x11, #2
    mul     x12, x20, x11
    add     x26, x26, x12
    ldr     x11, [sp, #A_STRIDE]        // head_bytes
    movi    v31.16b, #0
    mov     x9, x26
    add     x10, x26, x11
L_al_zero:
    cmp     x9, x10
    b.hs    L_al_vacc
    stp     q31, q31, [x9], #32
    b       L_al_zero
L_al_vacc:
    ldr     x23, [x19, #CTX_BUF_V_CACHE]
    add     x23, x23, x28
    mov     x25, #0
L_al_v:
    cmp     x25, x27
    b.hi    L_al_next
    ldr     s0, [x22, x25, lsl #2]
    mov     x0, x26
    mov     x1, x23
    ldr     x2, [x19, #CTX_HEAD_DIM]
    bl      _saxpy_f32
    add     x23, x23, x24
    add     x25, x25, #1
    b       L_al_v
L_al_next:
    add     x20, x20, #1
    b       L_al_head
L_al_done:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #160
    ret
.endif

.section __TEXT,__const
.p2align 2
L_tf_one:
    .float 1.0

.if DBG_STAGE
.section __TEXT,__cstring
L_dbg_path:
    .asciz "/tmp/asm_stages.bin"
.section __DATA,__bss
.p2align 3
L_dbg_fd:
    .quad 0
.endif

.section __DATA,__bss
.p2align 6
_g_ctx:
    .zero CTX_SIZE
