// ============================================================================
// main.s — Darwin arm64 Mach-O entrypoint (_main), CLI & Generation Loop
//
// Zero C runtime, zero libc runtime, zero libm. Only pthread_create/join and
// nanosleep come from libSystem (see threads.s).
// ============================================================================

.include "constants.inc"

.section __TEXT,__text,regular,pure_instructions

.globl _main

.extern _g_ctx
.extern _sys_open_wr
.extern _sys_close
.extern _sys_write_all
.extern _sys_read
.extern _sys_clock_ns
.extern _sys_exit
.extern _str_len
.extern _str_eq
.extern _parse_u64
.extern _parse_f32
.extern _write_cstr
.extern _write_u64
.extern _write_f64_2dp

.extern _argmax
.extern _sample_top_p
.extern _tp_init
.extern _tp_shutdown
.extern _tok_build_chat_prompt
.extern _tok_write_stdout
.extern _model_init
.extern _model_free
.extern _transformer_forward

// ---- CLI options block (single base register, all offsets < 256) ----
.set O_MODEL,   0
.set O_PROMPT,  8
.set O_MAXTOK,  16
.set O_THREADS, 24
.set O_CTXLEN,  32
.set O_CSV,     40
.set O_DUMP,    48
.set O_RNG,     56
.set O_CHATPOS, 64
.set O_TEMP,    72
.set O_TOPP,    76
.set O_THINK,   80
.set O_RAW,     84
.set O_CHAT,    88
.set O_HASP,    92
.set O_PTOKS,   96

// Flag table entry kinds
.set K_PTR,     0
.set K_U64,     1
.set K_FLAG,    2
.set K_F32,     3
.set K_SEED,    4
.set K_USAGE,   5
.set K_PROMPT,  6

// Timing block offsets (L_tm)
.set T_PREF_START, 0
.set T_PREF_END,   8
.set T_DEC_START,  16
.set T_DEC_END,    24
.set T_TMP,        32

// ----------------------------------------------------------------------------
// _main (argc in x0, argv in x1 at Mach-O process entry)
// ----------------------------------------------------------------------------
.p2align 2
_main:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]

    mov     x19, x0                     // argc
    mov     x20, x1                     // argv
    adrp    x21, L_opts@PAGE
    add     x21, x21, L_opts@PAGEOFF

    // Defaults
    str     xzr, [x21, #O_MODEL]
    adrp    x9, L_def_prompt@PAGE
    add     x9, x9, L_def_prompt@PAGEOFF
    str     x9, [x21, #O_PROMPT]
    mov     x9, #128
    str     x9, [x21, #O_MAXTOK]
    mov     x9, #32
    str     x9, [x21, #O_THREADS]
    mov     x9, #2048
    str     x9, [x21, #O_CTXLEN]
    str     wzr, [x21, #O_THINK]
    str     wzr, [x21, #O_RAW]
    str     wzr, [x21, #O_CHAT]
    str     wzr, [x21, #O_HASP]
    str     wzr, [x21, #O_PTOKS]
    str     xzr, [x21, #O_CHATPOS]
    str     xzr, [x21, #O_CSV]
    str     xzr, [x21, #O_DUMP]
    str     wzr, [x21, #O_TEMP]                 // 0.0f = greedy argmax
    mov     w9, #0x3F73
    movk    w9, #0x3333, lsl #16                // 0.95f
    str     w9, [x21, #O_TOPP]
    mov     x9, #42
    str     x9, [x21, #O_RNG]

    // Parse argv[1 .. argc-1]
    mov     x22, #1
L_arg_lp:
    cmp     x22, x19
    b.hs    L_args_done

    ldr     x23, [x20, x22, lsl #3]     // arg = argv[i]
    adrp    x24, L_flags@PAGE
    add     x24, x24, L_flags@PAGEOFF
L_flag_lp:
    ldr     x0, [x24]
    cbz     x0, L_usage
    mov     x1, x23
    bl      _str_eq
    cbnz    w0, L_flag_hit
    add     x24, x24, #24
    b       L_flag_lp

L_flag_hit:
    ldr     x9, [x24, #8]               // option slot offset
    ldr     x10, [x24, #16]             // kind
    cbz     x10, L_arg_ptr
    cmp     x10, #K_U64
    b.eq    L_arg_u64
    cmp     x10, #K_FLAG
    b.eq    L_flag_set
    cmp     x10, #K_F32
    b.eq    L_arg_f32
    cmp     x10, #K_SEED
    b.eq    L_arg_seed
    cmp     x10, #K_USAGE
    b.eq    L_usage
    // fallthrough: K_PROMPT

    add     x22, x22, #1
    cmp     x22, x19
    b.hs    L_usage
    ldr     x0, [x20, x22, lsl #3]
    str     x0, [x21, x9]
    mov     w10, #1
    str     w10, [x21, #O_HASP]
    b       L_arg_next

L_flag_set:
    mov     w10, #1
    str     w10, [x21, x9]
    b       L_arg_next

L_arg_ptr:
    add     x22, x22, #1
    cmp     x22, x19
    b.hs    L_usage
    ldr     x0, [x20, x22, lsl #3]
    str     x0, [x21, x9]
    b       L_arg_next

L_arg_u64:
    add     x22, x22, #1
    cmp     x22, x19
    b.hs    L_usage
    ldr     x0, [x20, x22, lsl #3]
    bl      _parse_u64
    str     x0, [x21, x9]
    b       L_arg_next

L_arg_f32:
    add     x22, x22, #1
    cmp     x22, x19
    b.hs    L_usage
    ldr     x0, [x20, x22, lsl #3]
    bl      _parse_f32
    str     s0, [x21, x9]
    b       L_arg_next

L_arg_seed:
    add     x22, x22, #1
    cmp     x22, x19
    b.hs    L_usage
    ldr     x0, [x20, x22, lsl #3]
    bl      _parse_u64
    cbnz    x0, 1f
    mov     x0, #1                      // xorshift64* state must be non-zero
1:  str     x0, [x21, x9]

L_arg_next:
    add     x22, x22, #1
    b       L_arg_lp

L_args_done:
    ldr     x0, [x21, #O_MODEL]
    cbz     x0, L_usage

    // Load & mmap model
    ldr     x1, [x21, #O_CTXLEN]
    bl      _model_init
    cmp     x0, #0
    b.lt    L_err_model

    // Start thread pool
    ldr     x0, [x21, #O_THREADS]
    bl      _tp_init

    adrp    x23, _g_ctx@PAGE
    add     x23, x23, _g_ctx@PAGEOFF
    ldr     w9, [x21, #O_CHAT]
    cbnz    w9, L_enter_chat

    // ========================================================================
    // SINGLE-SHOT MODE
    // ========================================================================
    ldr     x0, [x21, #O_CSV]
    cbnz    x0, L_parse_csv

    ldr     x0, [x21, #O_PROMPT]
    ldr     x1, [x23, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    ldr     w3, [x21, #O_RAW]
    ldr     w4, [x21, #O_THINK]
    bl      _tok_build_chat_prompt
    mov     x22, x0                     // n_prompt
    b       L_have_prompt

L_parse_csv:
    mov     x24, x0                     // csv string
    ldr     x20, [x23, #CTX_BUF_PROMPT]
    mov     x22, #0                     // count
L_csv_lp:
    ldrb    w9, [x24]
    cbz     w9, L_have_prompt
    mov     x9, #MAX_PROMPT_TOKENS
    cmp     x22, x9
    b.hs    L_have_prompt
    mov     x10, #0
L_csv_num:
    ldrb    w11, [x24]
    sub     w11, w11, #'0'
    cmp     w11, #9
    b.hi    L_csv_sep
    mov     x12, #10
    mul     x10, x10, x12
    add     x10, x10, x11
    add     x24, x24, #1
    b       L_csv_num
L_csv_sep:
    str     w10, [x20, x22, lsl #2]
    add     x22, x22, #1
    ldrb    w9, [x24]
    cmp     w9, #','
    b.ne    L_csv_chk_end
    add     x24, x24, #1
    b       L_csv_lp
L_csv_chk_end:
    cbz     w9, L_have_prompt
    add     x24, x24, #1
    b       L_csv_lp

L_have_prompt:
    cbz     x22, L_err_prompt
    mov     x0, x22
    bl      _run_tokens
    b       L_shutdown

    // ========================================================================
    // INTERACTIVE MULTI-TURN CHAT MODE
    // ========================================================================
L_enter_chat:
    mov     w0, #2
    adrp    x1, L_msg_chat_help@PAGE
    add     x1, x1, L_msg_chat_help@PAGEOFF
    bl      _write_cstr

    // A -p "..." becomes turn 1 and keeps its KV-cache
    ldr     w9, [x21, #O_HASP]
    cbnz    w9, 1f
    b       L_chat_loop
1:  ldr     x0, [x21, #O_PROMPT]
    ldr     x1, [x23, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    ldr     w3, [x21, #O_RAW]
    ldr     w4, [x21, #O_THINK]
    bl      _tok_build_chat_prompt
    cbz     x0, L_chat_loop
    bl      _run_tokens

L_chat_loop:
    mov     w0, #2
    adrp    x1, L_msg_chat_prompt@PAGE
    add     x1, x1, L_msg_chat_prompt@PAGEOFF
    bl      _write_cstr

    adrp    x0, L_line_buf@PAGE
    add     x0, x0, L_line_buf@PAGEOFF
    mov     x1, #4096
    bl      L_read_stdin_line
    cmp     x0, #0
    b.lt    L_shutdown                  // EOF / Ctrl-D

    // Trim leading spaces/tabs
    adrp    x22, L_line_buf@PAGE
    add     x22, x22, L_line_buf@PAGEOFF
L_trim_lead:
    ldrb    w9, [x22]
    cmp     w9, #' '
    b.eq    L_adv_lead
    cmp     w9, #9
    b.eq    L_adv_lead
    b       L_trim_tail
L_adv_lead:
    add     x22, x22, #1
    b       L_trim_lead

L_trim_tail:
    mov     x0, x22
    bl      _str_len
    cbz     x0, L_chat_loop             // empty line
    add     x10, x22, x0
    sub     x10, x10, #1
L_tt_lp:
    cmp     x10, x22
    b.lo    L_chk_chat_cmd
    ldrb    w9, [x10]
    cmp     w9, #' '
    b.eq    L_tt_chop
    cmp     w9, #9
    b.eq    L_tt_chop
    b       L_chk_chat_cmd
L_tt_chop:
    strb    wzr, [x10]
    sub     x10, x10, #1
    b       L_tt_lp

L_chk_chat_cmd:
    adrp    x24, L_cmds@PAGE
    add     x24, x24, L_cmds@PAGEOFF
L_cmd_lp:
    ldr     x0, [x24]
    cbz     x0, L_chat_infer            // unknown line -> just chat
    mov     x1, x22
    bl      _str_eq
    cbnz    w0, L_cmd_hit
    add     x24, x24, #16
    b       L_cmd_lp
L_cmd_hit:
    ldr     x10, [x24, #8]              // command kind
    cbz     x10, L_shutdown             // quit / exit
    cmp     x10, #1
    b.eq    L_do_clear
    cmp     x10, #2                     // /think
    b.eq    L_cmd_think_on
    // /nothink
    str     wzr, [x21, #O_THINK]
    mov     w0, #2
    adrp    x1, L_msg_think_off@PAGE
    add     x1, x1, L_msg_think_off@PAGEOFF
    bl      _write_cstr
    b       L_chat_loop
L_cmd_think_on:
    mov     w9, #1
    str     w9, [x21, #O_THINK]
    mov     w0, #2
    adrp    x1, L_msg_think_on@PAGE
    add     x1, x1, L_msg_think_on@PAGEOFF
    bl      _write_cstr
    b       L_chat_loop

L_do_clear:
    str     xzr, [x21, #O_CHATPOS]
    mov     w0, #2
    adrp    x1, L_msg_chat_cleared@PAGE
    add     x1, x1, L_msg_chat_cleared@PAGEOFF
    bl      _write_cstr
    mov     w0, #2
    ldr     x1, [x23, #CTX_MAX_SEQ]
    bl      _write_u64
    mov     w0, #2
    adrp    x1, L_msg_close_nl@PAGE
    add     x1, x1, L_msg_close_nl@PAGEOFF
    bl      _write_cstr
    b       L_chat_loop

L_chat_infer:
    mov     x0, x22
    ldr     x1, [x23, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    ldr     w3, [x21, #O_RAW]
    ldr     w4, [x21, #O_THINK]
    bl      _tok_build_chat_prompt
    cbz     x0, L_chat_loop
    bl      _run_tokens
    b       L_chat_loop

L_shutdown:
    bl      _tp_shutdown
    bl      _model_free
    mov     w0, #0
    bl      _sys_exit

L_usage:
    mov     w0, #2
    adrp    x1, L_msg_usage@PAGE
    add     x1, x1, L_msg_usage@PAGEOFF
    bl      _write_cstr
    mov     w0, #1
    bl      _sys_exit

L_err_model:
    mov     w0, #2
    adrp    x1, L_msg_err_model@PAGE
    add     x1, x1, L_msg_err_model@PAGEOFF
    bl      _write_cstr
    mov     w0, #2
    bl      _sys_exit

L_err_prompt:
    mov     w0, #2
    adrp    x1, L_msg_err_prompt@PAGE
    add     x1, x1, L_msg_err_prompt@PAGEOFF
    bl      _write_cstr
    mov     w0, #3
    bl      _sys_exit

// ----------------------------------------------------------------------------
// void run_tokens(uint64 n_prompt)
// Prefill (from chat_pos) + streaming decode + optional KV-cache close.
// ----------------------------------------------------------------------------
.p2align 2
_run_tokens:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    sub     sp, sp, #48                 // [sp, #0] = last_tok_unfed

    adrp    x19, L_opts@PAGE
    add     x19, x19, L_opts@PAGEOFF
    adrp    x23, _g_ctx@PAGE
    add     x23, x23, _g_ctx@PAGEOFF
    mov     x22, x0                     // n_prompt
    str     wzr, [sp, #0]

    // Multi-turn KV-cache bounds check (chat mode only)
    ldr     w9, [x19, #O_CHAT]
    cbz     w9, L_ctx_room_ok
    ldr     x9, [x19, #O_CHATPOS]
    cbz     x9, L_ctx_room_ok
    ldr     x10, [x23, #CTX_MAX_SEQ]
    add     x9, x9, x22
    add     x9, x9, #64
    cmp     x9, x10
    b.lo    L_ctx_room_ok
    str     xzr, [x19, #O_CHATPOS]
    mov     w0, #2
    adrp    x1, L_msg_ctx_full@PAGE
    add     x1, x1, L_msg_ctx_full@PAGEOFF
    bl      _write_cstr
L_ctx_room_ok:
    ldr     x9, [x23, #CTX_MAX_SEQ]
    cmp     x22, x9
    b.ls    1f
    mov     x22, x9
1:

    // PROMPT_TOKENS
    ldr     w9, [x19, #O_PTOKS]
    cbz     w9, L_do_prefill
    mov     w0, #2
    adrp    x1, L_msg_ptoks@PAGE
    add     x1, x1, L_msg_ptoks@PAGEOFF
    bl      _write_cstr
    ldr     x0, [x23, #CTX_BUF_PROMPT]
    mov     x1, x22
    bl      L_write_tok_csv_stderr

    // ========================================================================
    // PREFILL
    // ========================================================================
L_do_prefill:
    bl      _sys_clock_ns
    adrp    x9, L_tm@PAGE
    add     x9, x9, L_tm@PAGEOFF
    str     x0, [x9, #T_PREF_START]

    ldr     x25, [x19, #O_CHATPOS]      // pos
    mov     x24, #0                     // i
    ldr     x26, [x23, #CTX_BUF_PROMPT]
L_prefill_lp:
    cmp     x24, x22
    b.hs    L_prefill_done
    ldr     w0, [x26, x24, lsl #2]      // token_id
    mov     x1, x25                     // pos
    add     x9, x24, #1
    mov     x2, #0
    cmp     x9, x22
    b.ne    1f
    mov     x2, #1                      // compute_logits = (i == n_prompt-1)
1:  bl      _transformer_forward
    add     x24, x24, #1
    add     x25, x25, #1
    b       L_prefill_lp

L_prefill_done:
    bl      _sys_clock_ns
    adrp    x9, L_tm@PAGE
    add     x9, x9, L_tm@PAGEOFF
    str     x0, [x9, #T_PREF_END]

    // Optional raw float32 logit dump for exact verification
    ldr     x0, [x19, #O_DUMP]
    cbz     x0, L_sample_first
    bl      _sys_open_wr
    cmp     x0, #0
    b.lt    L_sample_first
    mov     x20, x0                     // dump fd
    mov     w0, w20
    ldr     x1, [x23, #CTX_BUF_LOGITS]
    ldr     x2, [x23, #CTX_VOCAB_SIZE]
    lsl     x2, x2, #2
    bl      _sys_write_all
    mov     x0, x20
    bl      _sys_close

L_sample_first:
    bl      L_pick_next_token
    mov     x26, x0                     // next_tok

    // ========================================================================
    // DECODE
    // ========================================================================
    bl      _sys_clock_ns
    adrp    x9, L_tm@PAGE
    add     x9, x9, L_tm@PAGEOFF
    str     x0, [x9, #T_DEC_START]

    mov     x27, #0                     // n_gen
    ldr     x24, [x19, #O_MAXTOK]
L_decode_lp:
    cmp     x27, x24
    b.hs    L_decode_done
    ldr     x9, [x23, #CTX_EOS_1]
    cmp     x26, x9
    b.eq    L_decode_done
    ldr     x9, [x23, #CTX_EOS_2]
    cmp     x26, x9
    b.eq    L_decode_done

    ldr     x9, [x23, #CTX_BUF_GEN]
    str     w26, [x9, x27, lsl #2]
    add     x27, x27, #1

    mov     x0, x26
    bl      _tok_write_stdout

    cmp     x27, x24
    b.hs    L_decode_done_unfed
    ldr     x9, [x23, #CTX_MAX_SEQ]
    cmp     x25, x9
    b.hs    L_decode_done

    mov     x0, x26
    mov     x1, x25
    mov     w2, #1                      // compute_logits
    bl      _transformer_forward
    add     x25, x25, #1

    bl      L_pick_next_token
    mov     x26, x0
    b       L_decode_lp

L_decode_done_unfed:
    mov     w9, #1
    str     w9, [sp, #0]
L_decode_done:
    bl      _sys_clock_ns
    adrp    x9, L_tm@PAGE
    add     x9, x9, L_tm@PAGEOFF
    str     x0, [x9, #T_DEC_END]

    mov     w0, #1
    adrp    x1, L_msg_nl@PAGE
    add     x1, x1, L_msg_nl@PAGEOFF
    mov     w2, #1
    bl      _sys_write_all

    // Close the assistant turn in the KV-cache when chatting
    ldr     w9, [x19, #O_CHAT]
    cbz     w9, L_after_kv_close
    ldr     w9, [sp, #0]
    cbz     w9, L_close_eot
    ldr     x9, [x23, #CTX_MAX_SEQ]
    cmp     x25, x9
    b.hs    L_save_chat_pos
    mov     x0, x26
    mov     x1, x25
    mov     w2, #0
    bl      _transformer_forward
    add     x25, x25, #1
L_close_eot:
    ldr     w9, [x19, #O_RAW]
    cbnz    w9, L_save_chat_pos
    ldr     x9, [x23, #CTX_MAX_SEQ]
    add     x10, x25, #2
    cmp     x10, x9
    b.hs    L_save_chat_pos
    ldr     w0, =TOK_IM_END
    mov     x1, x25
    mov     w2, #0
    bl      _transformer_forward
    add     x25, x25, #1
    mov     w0, #TOK_NL
    mov     x1, x25
    mov     w2, #0
    bl      _transformer_forward
    add     x25, x25, #1
L_save_chat_pos:
    str     x25, [x19, #O_CHATPOS]
L_after_kv_close:

    // GEN_TOKENS
    ldr     w9, [x19, #O_PTOKS]
    cbz     w9, L_print_stats
    mov     w0, #2
    adrp    x1, L_msg_gtoks@PAGE
    add     x1, x1, L_msg_gtoks@PAGEOFF
    bl      _write_cstr
    ldr     x0, [x23, #CTX_BUF_GEN]
    mov     x1, x27
    bl      L_write_tok_csv_stderr

    // ========================================================================
    // PERFORMANCE SUMMARY (stderr)
    // ========================================================================
L_print_stats:
    // Prefill
    mov     w0, #2
    adrp    x1, L_msg_prefill@PAGE
    add     x1, x1, L_msg_prefill@PAGEOFF
    bl      _write_cstr
    mov     w0, #2
    mov     x1, x22
    bl      _write_u64
    mov     w0, #2
    adrp    x1, L_msg_in@PAGE
    add     x1, x1, L_msg_in@PAGEOFF
    bl      _write_cstr

    adrp    x9, L_tm@PAGE
    add     x9, x9, L_tm@PAGEOFF
    ldr     x10, [x9, #T_PREF_END]
    ldr     x11, [x9, #T_PREF_START]
    sub     x10, x10, x11
    cbnz    x10, 1f
    mov     x10, #1
1:  str     x10, [x9, #T_TMP]
    scvtf   d0, x10
    adrp    x9, L_d_1e6@PAGE
    add     x9, x9, L_d_1e6@PAGEOFF
    ldr     d1, [x9]
    fdiv    d0, d0, d1                  // ms
    mov     w0, #2
    bl      _write_f64_2dp
    mov     w0, #2
    adrp    x1, L_msg_ms_open@PAGE
    add     x1, x1, L_msg_ms_open@PAGEOFF
    bl      _write_cstr
    scvtf   d0, x22
    adrp    x9, L_d_1e9@PAGE
    add     x9, x9, L_d_1e9@PAGEOFF
    ldr     d1, [x9]
    fmul    d0, d0, d1
    adrp    x9, L_tm@PAGE
    add     x9, x9, L_tm@PAGEOFF
    ldr     x10, [x9, #T_TMP]
    scvtf   d1, x10
    fdiv    d0, d0, d1                  // tok/s
    mov     w0, #2
    bl      _write_f64_2dp
    mov     w0, #2
    adrp    x1, L_msg_tps_end@PAGE
    add     x1, x1, L_msg_tps_end@PAGEOFF
    bl      _write_cstr

    // Decode
    mov     w0, #2
    adrp    x1, L_msg_decode@PAGE
    add     x1, x1, L_msg_decode@PAGEOFF
    bl      _write_cstr
    mov     w0, #2
    mov     x1, x27
    bl      _write_u64
    mov     w0, #2
    adrp    x1, L_msg_in@PAGE
    add     x1, x1, L_msg_in@PAGEOFF
    bl      _write_cstr

    adrp    x9, L_tm@PAGE
    add     x9, x9, L_tm@PAGEOFF
    ldr     x10, [x9, #T_DEC_END]
    ldr     x11, [x9, #T_DEC_START]
    sub     x10, x10, x11
    cbnz    x10, 1f
    mov     x10, #1
1:  str     x10, [x9, #T_TMP]
    scvtf   d0, x10
    adrp    x9, L_d_1e6@PAGE
    add     x9, x9, L_d_1e6@PAGEOFF
    ldr     d1, [x9]
    fdiv    d0, d0, d1                  // ms
    mov     w0, #2
    bl      _write_f64_2dp
    mov     w0, #2
    adrp    x1, L_msg_ms_open@PAGE
    add     x1, x1, L_msg_ms_open@PAGEOFF
    bl      _write_cstr
    mov     x10, x27
    cmp     x10, #1
    b.ls    1f
    sub     x10, x10, #1                // exact number of decode passes
1:  scvtf   d0, x10
    adrp    x9, L_d_1e9@PAGE
    add     x9, x9, L_d_1e9@PAGEOFF
    ldr     d1, [x9]
    fmul    d0, d0, d1
    adrp    x9, L_tm@PAGE
    add     x9, x9, L_tm@PAGEOFF
    ldr     x10, [x9, #T_TMP]
    scvtf   d1, x10
    fdiv    d0, d0, d1
    mov     w0, #2
    bl      _write_f64_2dp
    mov     w0, #2
    adrp    x1, L_msg_tps_thr@PAGE
    add     x1, x1, L_msg_tps_thr@PAGEOFF
    bl      _write_cstr
    mov     w0, #2
    ldr     x1, [x19, #O_THREADS]
    bl      _write_u64

    ldr     w9, [x19, #O_CHAT]
    cbz     w9, L_stats_close_single
    mov     w0, #2
    adrp    x1, L_msg_ctx_lbl@PAGE
    add     x1, x1, L_msg_ctx_lbl@PAGEOFF
    bl      _write_cstr
    mov     w0, #2
    mov     x1, x25
    bl      _write_u64
    mov     w0, #2
    adrp    x1, L_msg_slash@PAGE
    add     x1, x1, L_msg_slash@PAGEOFF
    bl      _write_cstr
    mov     w0, #2
    ldr     x1, [x23, #CTX_MAX_SEQ]
    bl      _write_u64
    mov     w0, #2
    adrp    x1, L_msg_nl@PAGE
    add     x1, x1, L_msg_nl@PAGEOFF
    mov     w2, #1
    bl      _sys_write_all
    b       L_rt_done

L_stats_close_single:
    mov     w0, #2
    adrp    x1, L_msg_close_nl@PAGE
    add     x1, x1, L_msg_close_nl@PAGEOFF
    bl      _write_cstr

L_rt_done:
    add     sp, sp, #48
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// int64 read_stdin_line(char *buf, uint64 max_len) -> len >= 0, -1 on EOF
// ----------------------------------------------------------------------------
.p2align 2
L_read_stdin_line:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0                     // buf
    sub     x20, x1, #1                 // limit
    mov     x21, #0                     // len
L_rd_lp:
    mov     w0, #0                      // stdin
    mov     x1, sp
    mov     w2, #1
    bl      _sys_read
    cmp     x0, #-4                     // EINTR
    b.eq    L_rd_lp
    cmp     x0, #0
    b.le    L_rd_eof
    ldrb    w9, [sp]
    cmp     w9, #10                     // '\n'
    b.eq    L_rd_done
    cmp     w9, #13                     // '\r'
    b.eq    L_rd_lp
    cmp     x21, x20
    b.hs    L_rd_lp
    strb    w9, [x19, x21]
    add     x21, x21, #1
    b       L_rd_lp
L_rd_eof:
    cbnz    x21, L_rd_done
    mov     x22, #-1
    b       L_rd_ret
L_rd_done:
    strb    wzr, [x19, x21]
    mov     x22, x21
L_rd_ret:
    mov     x0, x22
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// uint64 pick_next_token(void)
// Greedy argmax when opt_temp <= 0.0f, else temperature + top-p sampling.
// ----------------------------------------------------------------------------
.p2align 2
L_pick_next_token:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    adrp    x19, _g_ctx@PAGE
    add     x19, x19, _g_ctx@PAGEOFF
    adrp    x20, L_opts@PAGE
    add     x20, x20, L_opts@PAGEOFF

    ldr     s0, [x20, #O_TEMP]
    movi    v1.16b, #0
    fcmp    s0, s1
    b.gt    L_pick_sample

    ldr     x0, [x19, #CTX_BUF_LOGITS]
    ldr     x1, [x19, #CTX_VOCAB_SIZE]
    bl      _argmax
    b       L_pick_ret

L_pick_sample:
    ldr     x0, [x19, #CTX_BUF_LOGITS]
    ldr     x1, [x19, #CTX_BUF_PROBS]
    ldr     x2, [x19, #CTX_VOCAB_SIZE]
    ldr     s0, [x20, #O_TEMP]
    ldr     s1, [x20, #O_TOPP]
    add     x3, x20, #O_RNG
    bl      _sample_top_p
L_pick_ret:
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ----------------------------------------------------------------------------
// void write_tok_csv_stderr(const uint32 *toks, uint64 count)
// ----------------------------------------------------------------------------
.p2align 2
L_write_tok_csv_stderr:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, #0
L_csvp_lp:
    cmp     x21, x20
    b.hs    L_csvp_done
    cbz     x21, L_csvp_num
    mov     w0, #2
    adrp    x1, L_msg_comma@PAGE
    add     x1, x1, L_msg_comma@PAGEOFF
    mov     w2, #1
    bl      _sys_write_all
L_csvp_num:
    mov     w0, #2
    ldr     w1, [x19, x21, lsl #2]
    bl      _write_u64
    add     x21, x21, #1
    b       L_csvp_lp
L_csvp_done:
    mov     w0, #2
    adrp    x1, L_msg_nl@PAGE
    add     x1, x1, L_msg_nl@PAGEOFF
    mov     w2, #1
    bl      _sys_write_all
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// Read-only data.  Lives in the DATA segment: the flag/command tables hold
// absolute label pointers, which ld64 rejects inside __TEXT (text-relocs).
// ----------------------------------------------------------------------------
.section __DATA,__const
.p2align 3
L_d_1e6:    .double 1000000.0
L_d_1e9:    .double 1000000000.0

.p2align 3
L_flags:
    .quad L_flg_m,          O_MODEL,    K_PTR
    .quad L_flg_p,          O_PROMPT,   K_PROMPT
    .quad L_flg_n,          O_MAXTOK,   K_U64
    .quad L_flg_t,          O_THREADS,  K_U64
    .quad L_flg_c,          O_CTXLEN,   K_U64
    .quad L_flg_think,      O_THINK,    K_FLAG
    .quad L_flg_raw,        O_RAW,      K_FLAG
    .quad L_flg_tokens,     O_CSV,      K_PTR
    .quad L_flg_temp,       O_TEMP,     K_F32
    .quad L_flg_topp,       O_TOPP,     K_F32
    .quad L_flg_seed,       O_RNG,      K_SEED
    .quad L_flg_dump,       O_DUMP,     K_PTR
    .quad L_flg_ptoks,      O_PTOKS,    K_FLAG
    .quad L_flg_chat,       O_CHAT,     K_FLAG
    .quad L_flg_h,          O_CHAT,     K_USAGE
    .quad L_flg_help,       O_CHAT,     K_USAGE
    .quad 0,                0,          0

.p2align 3
L_cmds:
    .quad L_cmd_quit,       0
    .quad L_cmd_exit_slash, 0
    .quad L_cmd_exit,       0
    .quad L_cmd_clear,      1
    .quad L_cmd_new,        1
    .quad L_cmd_reset,      1
    .quad L_cmd_think,      2
    .quad L_cmd_nothink,    3
    .quad 0,                0

L_flg_m:      .asciz "-m"
L_flg_p:      .asciz "-p"
L_flg_n:      .asciz "-n"
L_flg_t:      .asciz "-t"
L_flg_c:      .asciz "-c"
L_flg_think:  .asciz "--think"
L_flg_raw:    .asciz "--raw"
L_flg_tokens: .asciz "--tokens"
L_flg_temp:   .asciz "--temp"
L_flg_topp:   .asciz "--topp"
L_flg_seed:   .asciz "--seed"
L_flg_dump:   .asciz "--dump-logits"
L_flg_ptoks:  .asciz "--print-tokens"
L_flg_chat:   .asciz "--chat"
L_flg_h:      .asciz "-h"
L_flg_help:   .asciz "--help"

L_cmd_quit:       .asciz "/quit"
L_cmd_exit_slash: .asciz "/exit"
L_cmd_exit:       .asciz "exit"
L_cmd_clear:      .asciz "/clear"
L_cmd_new:        .asciz "/new"
L_cmd_reset:      .asciz "/reset"
L_cmd_think:      .asciz "/think"
L_cmd_nothink:    .asciz "/nothink"

L_def_prompt:     .asciz "Hello!"
L_msg_nl:         .byte 10
L_msg_comma:      .asciz ","
L_msg_slash:      .asciz "/"
L_msg_ptoks:      .asciz "PROMPT_TOKENS:"
L_msg_gtoks:      .asciz "GEN_TOKENS:"
L_msg_prefill:    .asciz "[asm-llm] prefill: "
L_msg_decode:     .asciz "[asm-llm] decode : "
L_msg_in:         .asciz " tok in "
L_msg_ms_open:    .asciz " ms ("
L_msg_tps_end:    .asciz " tok/s)\n"
L_msg_tps_thr:    .asciz " tok/s, threads="
L_msg_ctx_lbl:    .asciz ") ctx="
L_msg_close_nl:   .asciz ")\n"
L_msg_chat_help:  .asciz "Interactive Multi-Turn Chat (/clear, /think, /nothink, /quit)\n"
L_msg_chat_prompt:.asciz "\nasm-llm> "
L_msg_chat_cleared: .asciz "[chat] history cleared (ctx=0/"
L_msg_ctx_full:   .asciz "[chat] context full, resetting KV-cache\n"
L_msg_think_on:   .asciz "[mode] think=1\n"
L_msg_think_off:  .asciz "[mode] think=0\n"
L_msg_err_model:  .asciz "error: failed to load .asmbin model\n"
L_msg_err_prompt: .asciz "error: empty prompt\n"
L_msg_usage:
    .ascii "asm-llm (pure AArch64 NEON Qwen3-0.6B Q8_0, Apple Silicon)\n"
    .ascii "Usage: asm-llm-arm64 -m <model.asmbin> [options]\n"
    .ascii "  -m <path>            Path to .asmbin model (required)\n"
    .ascii "  -p <prompt>          Prompt text (default: Hello!)\n"
    .ascii "  -n <max_tokens>      Max generated tokens (default: 128)\n"
    .ascii "  -t <threads>         Thread count (default: 32)\n"
    .ascii "  -c <ctx_len>         Max context / KV cache length (default: 2048)\n"
    .ascii "  --chat               Interactive multi-turn chat (preserves KV-cache)\n"
    .ascii "  --think              Enable Qwen3 <think> reasoning mode\n"
    .ascii "  --raw                Do not wrap prompt in Qwen3 chat template\n"
    .ascii "  --tokens <csv>       Pass exact comma-separated token IDs\n"
    .ascii "  --temp <float>       Temperature (0.0 = greedy, default: 0.0)\n"
    .ascii "  --topp <float>       Top-p threshold when temp > 0 (default: 0.95)\n"
    .ascii "  --seed <uint>        PRNG seed for sampling (default: 42)\n"
    .ascii "  --dump-logits <path> Dump float32 prefill logits to file\n"
    .ascii "  --print-tokens       Print prompt & generated token IDs to stderr\n"
    .byte 0

// ----------------------------------------------------------------------------
// Writable data
// ----------------------------------------------------------------------------
.section __DATA,__bss
.p2align 4
L_opts:
    .zero 104
.p2align 3
L_tm:
    .zero 40
.p2align 6
L_line_buf:
    .zero 4096
