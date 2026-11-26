// ============================================================================
// syscalls.s — Raw Darwin arm64 syscall wrappers & tiny formatting helpers
// Zero C, zero libc calls (except pthread/nanosleep in threads.s).
// ============================================================================

.include "constants.inc"

.section __TEXT,__text,regular,pure_instructions

.globl _sys_open_ro
.globl _sys_open_wr
.globl _sys_close
.globl _sys_file_size
.globl _sys_mmap_file
.globl _sys_mmap_anon
.globl _sys_munmap
.globl _sys_write_all
.globl _sys_read
.globl _sys_clock_ns
.globl _sys_exit
.globl _str_len
.globl _str_eq
.globl _parse_u64
.globl _parse_f32
.globl _write_cstr
.globl _write_u64
.globl _write_f64_2dp

// ----------------------------------------------------------------------------
// int64 sys_open_ro(const char *path)
// ----------------------------------------------------------------------------
.p2align 2
_sys_open_ro:
    mov     x1, #O_RDONLY
    mov     x2, #0
    mov     x16, #SYS_open
    svc     #0x80
    b.cc    1f
    neg     x0, x0
1:  ret

// ----------------------------------------------------------------------------
// int64 sys_open_wr(const char *path)
// ----------------------------------------------------------------------------
.p2align 2
_sys_open_wr:
    mov     x1, #O_WR_CREAT_TR
    mov     x2, #MODE_0644
    mov     x16, #SYS_open
    svc     #0x80
    b.cc    1f
    neg     x0, x0
1:  ret

// ----------------------------------------------------------------------------
// int64 sys_close(int fd)
// ----------------------------------------------------------------------------
.p2align 2
_sys_close:
    mov     x16, #SYS_close
    svc     #0x80
    b.cc    1f
    neg     x0, x0
1:  ret

// ----------------------------------------------------------------------------
// int64 sys_file_size(int fd)
// ----------------------------------------------------------------------------
.p2align 2
_sys_file_size:
    mov     x1, #0
    mov     x2, #SEEK_END
    mov     x16, #SYS_lseek
    svc     #0x80
    b.cc    1f
    neg     x0, x0
1:  ret

// ----------------------------------------------------------------------------
// void *sys_mmap_file(uint64 size, int fd)
// ----------------------------------------------------------------------------
.p2align 2
_sys_mmap_file:
    mov     x4, x1                  // fd
    mov     x1, x0                  // length
    mov     x0, #0                  // addr = NULL
    mov     x2, #PROT_READ
    mov     x3, #MAP_PRIVATE
    mov     x5, #0                  // offset
    mov     x16, #SYS_mmap
    svc     #0x80
    b.cc    1f
    neg     x0, x0
1:  ret

// ----------------------------------------------------------------------------
// void *sys_mmap_anon(uint64 size)
// ----------------------------------------------------------------------------
.p2align 2
_sys_mmap_anon:
    mov     x1, x0                  // length
    mov     x0, #0                  // addr = NULL
    mov     x2, #PROT_RW
    mov     x3, #MAP_PRIV_ANON
    mov     x4, #-1                 // fd = -1
    mov     x5, #0                  // offset
    mov     x16, #SYS_mmap
    svc     #0x80
    b.cc    1f
    neg     x0, x0
1:  ret

// ----------------------------------------------------------------------------
// int64 sys_munmap(void *addr, uint64 size)
// ----------------------------------------------------------------------------
.p2align 2
_sys_munmap:
    mov     x16, #SYS_munmap
    svc     #0x80
    b.cc    1f
    neg     x0, x0
1:  ret

// ----------------------------------------------------------------------------
// int64 sys_write_all(int fd, const void *buf, uint64 len)
// Handles partial writes and EINTR. Returns 0 on success, <0 on error.
// ----------------------------------------------------------------------------
.p2align 2
_sys_write_all:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0                 // fd
    mov     x20, x1                 // buf
    mov     x21, x2                 // remaining
L_wa_loop:
    cbz     x21, L_wa_done
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x16, #SYS_write
    svc     #0x80
    b.cc    L_wa_ok
    cmp     x0, #EINTR
    b.eq    L_wa_loop
    neg     x0, x0
    b       L_wa_out
L_wa_ok:
    cbz     x0, L_wa_done
    add     x20, x20, x0
    sub     x21, x21, x0
    b       L_wa_loop
L_wa_done:
    mov     x0, #0
L_wa_out:
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// int64 sys_read(int fd, void *buf, uint64 len)
// ----------------------------------------------------------------------------
.p2align 2
_sys_read:
    mov     x16, #SYS_read
    svc     #0x80
    b.cc    1f
    neg     x0, x0
1:  ret

// ----------------------------------------------------------------------------
// uint64 sys_clock_ns(void)
// gettimeofday -> nanoseconds
// ----------------------------------------------------------------------------
.p2align 2
_sys_clock_ns:
    sub     sp, sp, #32
    mov     x0, sp
    mov     x1, #0
    mov     x16, #SYS_gettimeofday
    svc     #0x80
    ldr     x0, [sp]                // tv_sec
    ldr     w1, [sp, #8]            // tv_usec
    movz    x2, #0x4240
    movk    x2, #0xF, lsl #16
    mul     x0, x0, x2
    add     x0, x0, x1
    mov     x2, #1000
    mul     x0, x0, x2
    add     sp, sp, #32
    ret

// ----------------------------------------------------------------------------
// void sys_exit(int code)
// ----------------------------------------------------------------------------
.p2align 2
_sys_exit:
    mov     x16, #SYS_exit
    svc     #0x80
1:  b       1b

// ----------------------------------------------------------------------------
// uint64 str_len(const char *s)
// ----------------------------------------------------------------------------
.p2align 2
_str_len:
    mov     x1, #0
1:  ldrb    w2, [x0, x1]
    cbz     w2, 2f
    add     x1, x1, #1
    b       1b
2:  mov     x0, x1
    ret

// ----------------------------------------------------------------------------
// int str_eq(const char *a, const char *b)
// ----------------------------------------------------------------------------
.p2align 2
_str_eq:
1:  ldrb    w2, [x0]
    ldrb    w3, [x1]
    cmp     w2, w3
    b.ne    3f
    cbz     w2, 2f
    add     x0, x0, #1
    add     x1, x1, #1
    b       1b
2:  mov     w0, #1
    ret
3:  mov     w0, #0
    ret

// ----------------------------------------------------------------------------
// uint64 parse_u64(const char *s)
// ----------------------------------------------------------------------------
.p2align 2
_parse_u64:
    mov     x1, #0
    mov     x2, #10
1:  ldrb    w3, [x0]
    sub     w3, w3, #'0'
    cmp     w3, #9
    b.hi    2f
    mul     x1, x1, x2
    add     x1, x1, x3
    add     x0, x0, #1
    b       1b
2:  mov     x0, x1
    ret

// ----------------------------------------------------------------------------
// float parse_f32(const char *s) -> s0
// ----------------------------------------------------------------------------
.p2align 2
_parse_f32:
    mov     x2, #0                  // sign flag
    ldrb    w1, [x0]
    cmp     w1, #'-'
    b.ne    1f
    mov     x2, #1
    add     x0, x0, #1
1:
    adrp    x9, L_d_zero@PAGE
    add     x9, x9, L_d_zero@PAGEOFF
    ldr     d0, [x9]
    adrp    x9, L_d_ten@PAGE
    add     x9, x9, L_d_ten@PAGEOFF
    ldr     d4, [x9]
2:  ldrb    w1, [x0]
    sub     w1, w1, #'0'
    cmp     w1, #9
    b.hi    3f
    scvtf   d1, w1
    fmul    d0, d0, d4
    fadd    d0, d0, d1
    add     x0, x0, #1
    b       2b
3:  ldrb    w1, [x0]
    cmp     w1, #'.'
    b.ne    6f
    add     x0, x0, #1
    adrp    x9, L_d_tenth@PAGE
    add     x9, x9, L_d_tenth@PAGEOFF
    ldr     d3, [x9]                // weight = 0.1
4:  ldrb    w1, [x0]
    sub     w1, w1, #'0'
    cmp     w1, #9
    b.hi    6f
    scvtf   d1, w1
    fmul    d1, d1, d3
    fadd    d0, d0, d1
    adrp    x9, L_d_tenth@PAGE
    add     x9, x9, L_d_tenth@PAGEOFF
    ldr     d2, [x9]
    fmul    d3, d3, d2
    add     x0, x0, #1
    b       4b
6:  cbz     x2, 7f
    fneg    d0, d0
7:  fcvt    s0, d0
    ret

// ----------------------------------------------------------------------------
// void write_cstr(int fd, const char *s)
// ----------------------------------------------------------------------------
.p2align 2
_write_cstr:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    mov     x0, x1
    bl      _str_len
    mov     x2, x0
    mov     x0, x19
    mov     x1, x20
    bl      _sys_write_all
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// ----------------------------------------------------------------------------
// void write_u64(int fd, uint64 val)
// ----------------------------------------------------------------------------
.p2align 2
_write_u64:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0                 // fd
    mov     x20, x1                 // val
    add     x9, sp, #63             // write backwards (buffer sp+32..63)
    mov     x10, x9                 // end ptr
    mov     x11, #10
    cbnz    x20, 1f
    sub     x9, x9, #1
    mov     w12, #'0'
    strb    w12, [x9]
    b       2f
1:  udiv    x12, x20, x11
    msub    x13, x12, x11, x20
    add     w13, w13, #'0'
    sub     x9, x9, #1
    strb    w13, [x9]
    mov     x20, x12
    cbnz    x20, 1b
2:  mov     x0, x19
    mov     x1, x9
    sub     x2, x10, x9
    bl      _sys_write_all
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// ----------------------------------------------------------------------------
// void write_f64_2dp(int fd, double val)
// ----------------------------------------------------------------------------
.p2align 2
_write_f64_2dp:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    adrp    x9, L_d_100@PAGE
    add     x9, x9, L_d_100@PAGEOFF
    ldr     d1, [x9]
    fmul    d0, d0, d1
    adrp    x9, L_d_half@PAGE
    add     x9, x9, L_d_half@PAGEOFF
    ldr     d1, [x9]
    fadd    d0, d0, d1
    fcvtzs  x20, d0
    cmp     x20, #0
    b.ge    1f
    mov     x20, #0
1:  mov     x9, #100
    udiv    x21, x20, x9            // int part
    msub    x22, x21, x9, x20       // frac 0..99
    mov     x0, x19
    mov     x1, x21
    bl      _write_u64
    add     x9, sp, #48
    mov     w10, #'.'
    strb    w10, [x9]
    mov     x10, #10
    udiv    x11, x22, x10
    msub    x12, x11, x10, x22
    add     w11, w11, #'0'
    add     w12, w12, #'0'
    strb    w11, [x9, #1]
    strb    w12, [x9, #2]
    mov     x0, x19
    add     x1, sp, #48
    mov     x2, #3
    bl      _sys_write_all
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

.section __TEXT,__const
.p2align 3
L_d_zero:  .double 0.0
L_d_ten:   .double 10.0
L_d_tenth: .double 0.1
L_d_100:   .double 100.0
L_d_half:  .double 0.5
