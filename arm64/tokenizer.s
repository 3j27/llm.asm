// ============================================================================
// tokenizer.s — AArch64 BPE Encoder, UTF-8 Decoder & Qwen3 Chat Template
//
// Uses the pre-built Fibonacci-hashed open-addressing merge table directly
// from the mmap'd .asmbin file (zero heap allocations, zero libc).
// ============================================================================

.include "constants.inc"

.section __TEXT,__text,regular,pure_instructions

.globl _tok_encode_bpe
.globl _tok_build_chat_prompt
.globl _tok_write_stdout

.extern _g_ctx
.extern _sys_write_all
.extern _str_len

// ----------------------------------------------------------------------------
// uint64 tok_encode_bpe(const uint8 *text, uint64 len, uint32 *out_toks,
//                       uint64 max_toks) -> x0 = n_tokens
// ----------------------------------------------------------------------------
.p2align 2
_tok_encode_bpe:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]

    cmp     x1, x3
    csel    x1, x3, x1, hi              // len = min(len, max_toks)
    cbz     x1, L_te_zero

    mov     x19, x1                     // n = len
    adrp    x9, _g_ctx@PAGE
    add     x9, x9, _g_ctx@PAGEOFF
    ldr     x20, [x9, #CTX_B2T_PTR]     // uint32 byte_to_tok[256]
    ldr     x21, [x9, #CTX_HT_PTR]      // MergeEntry[]
    ldr     x22, [x9, #CTX_HT_MASK]     // ht_mask
    mov     x23, x2                     // out_toks

    // Step 1: map each raw UTF-8 byte -> single-byte base token ID
    mov     x24, #0
L_te_map:
    cmp     x24, x19
    b.hs    L_te_bpe
    ldrb    w10, [x0, x24]
    ldr     w10, [x20, x10, lsl #2]
    str     w10, [x23, x24, lsl #2]
    add     x24, x24, #1
    b       L_te_map

    // Step 2: Greedy lowest-rank BPE merge loop
L_te_bpe:
    cmp     x19, #2
    b.lo    L_te_done

    mvn     w17, wzr                    // w17 = HT_EMPTY_RANK (0xFFFFFFFF)
    mov     w24, w17                    // best_rank = 0xFFFFFFFF
    mov     x25, #-1                    // best_idx = -1
    mov     w26, #0                     // best_merged
    sub     x27, x19, #1                // limit = n - 1
    mov     x28, #0                     // i = 0
    movz    x4, #0x7C15                 // FIB_MULT_64
    movk    x4, #0x7F4A, lsl #16
    movk    x4, #0x79B9, lsl #32
    movk    x4, #0x9E37, lsl #48

L_te_scan:
    cmp     x28, x27
    b.hs    L_te_scan_done

    // key = ((uint64)toks[i] << 32) | toks[i + 1]
    ldr     w10, [x23, x28, lsl #2]
    lsl     x10, x10, #32
    add     x12, x23, x28, lsl #2
    ldr     w11, [x12, #4]
    orr     x10, x10, x11               // x10 = key

    // slot = (key * FIB_MULT_64) >> HT_SHIFT
    mul     x12, x10, x4
    lsr     x12, x12, #HT_SHIFT

L_te_probe:
    add     x13, x21, x12, lsl #4       // &table[slot]
    ldr     w14, [x13, #HT_RANK]
    cmp     w14, w17
    b.eq    L_te_scan_next              // empty slot -> pair not mergeable
    ldr     x15, [x13, #HT_KEY]
    cmp     x15, x10
    b.eq    L_te_found
    add     x12, x12, #1
    and     x12, x12, x22               // (slot + 1) & ht_mask
    b       L_te_probe

L_te_found:
    cmp     w14, w24                    // rank < best_rank?
    b.hs    L_te_scan_next
    mov     w24, w14
    mov     x25, x28
    ldr     w26, [x13, #HT_MERGED]

L_te_scan_next:
    add     x28, x28, #1
    b       L_te_scan

L_te_scan_done:
    cmp     x25, #0
    b.lt    L_te_done                   // no mergeable pair found

    // Apply best merge: toks[idx] = merged, shift tail left by 1
    str     w26, [x23, x25, lsl #2]
    add     x28, x25, #1
    sub     x27, x19, #1
L_te_shift:
    cmp     x28, x27
    b.hs    L_te_shift_done
    add     x12, x23, x28, lsl #2
    ldr     w10, [x12, #4]
    str     w10, [x12]
    add     x28, x28, #1
    b       L_te_shift
L_te_shift_done:
    sub     x19, x19, #1
    b       L_te_bpe

L_te_zero:
    mov     x24, #0
    b       L_te_ret
L_te_done:
    mov     x24, x19
L_te_ret:
    mov     x0, x24
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// uint64 tok_build_chat_prompt(const char *prompt, uint32 *out_toks,
//                              uint64 max_toks, int raw_mode, int think_mode)
// ----------------------------------------------------------------------------
.p2align 2
_tok_build_chat_prompt:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]

    mov     x19, x0                     // prompt
    mov     x20, x1                     // out_toks
    mov     x21, x2                     // max_toks
    mov     x22, x3                     // raw_mode
    mov     x23, x4                     // think_mode

    mov     x0, x19
    bl      _str_len
    mov     x24, x0                     // prompt byte length

    cbnz    x22, L_tcb_raw

    // Chat mode prefix:  user \n
    mov     x10, x20
    ldr     w11, =TOK_IM_START
    str     w11, [x10]
    ldr     w11, =TOK_USER
    str     w11, [x10, #4]
    ldr     w11, =TOK_NL
    str     w11, [x10, #8]

    // Encode user message into out_toks + 3
    mov     x0, x19
    mov     x1, x24
    add     x2, x20, #12
    sub     x3, x21, #16
    bl      _tok_encode_bpe
    add     x2, x0, #3                  // current count

    // Suffix:  assistant \n
    add     x10, x20, x2, lsl #2
    ldr     w11, =TOK_IM_END
    str     w11, [x10]
    ldr     w11, =TOK_NL
    str     w11, [x10, #4]
    ldr     w11, =TOK_IM_START
    str     w11, [x10, #8]
    ldr     w11, =TOK_ASSISTANT
    str     w11, [x10, #12]
    ldr     w11, =TOK_NL
    str     w11, [x10, #16]
    add     x2, x2, #5

    // If think_mode == 0, append empty think block: \n\n</think>\n\n
    cbnz    x23, L_tcb_ret
    ldr     w11, =TOK_THINK_START
    str     w11, [x10, #20]
    ldr     w11, =TOK_NL2
    str     w11, [x10, #24]
    ldr     w11, =TOK_THINK_END
    str     w11, [x10, #28]
    ldr     w11, =TOK_NL2
    str     w11, [x10, #32]
    add     x2, x2, #4
    b       L_tcb_ret

L_tcb_raw:
    mov     x0, x19
    mov     x1, x24
    mov     x2, x20
    mov     x3, x21
    bl      _tok_encode_bpe
    mov     x2, x0                      // raw mode: count is the return value

L_tcb_ret:
    mov     x0, x2                      // total tokens written
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// void tok_write_stdout(uint32 token_id)
// ----------------------------------------------------------------------------
.p2align 2
_tok_write_stdout:
    adrp    x9, _g_ctx@PAGE
    add     x9, x9, _g_ctx@PAGEOFF
    ldr     x10, [x9, #CTX_VOCAB_SIZE]
    cmp     x0, x10
    b.hs    L_tws_ret
    ldr     x10, [x9, #CTX_TOK_OFFS_PTR]
    add     x10, x10, x0, lsl #2
    ldr     w11, [x10]                  // start offset
    ldr     w12, [x10, #4]              // end offset
    sub     x12, x12, x11               // byte length
    cbz     x12, L_tws_ret
    ldr     x1, [x9, #CTX_TOK_BYTES_PTR]
    add     x1, x1, x11
    mov     w0, #1                      // stdout
    mov     x2, x12
    b       _sys_write_all              // tail call!
L_tws_ret:
    ret
