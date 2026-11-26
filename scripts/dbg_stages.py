#!/usr/bin/env python3
"""Compare arm64 forward-pass intermediate buffers (dumped by the -DDBG_STAGE
build to /tmp/asm_stages.bin) with the NumPy .asmbin reference, stage by
stage, for a single token at pos 0.

Dump file layout (bytes):
    emb(4096)
    layer 0: qkv(16384) qkvrope(16384) kcache(ms*hd*4) vcache(ms*hd*4) att(8192) x(4096) silu(12288)
    layers>: qkv(16384) qkvrope(16384)                              att(8192) x(4096) silu(12288)
"""
import math
import sys

import numpy as np

sys.path.insert(0, "scripts")
import verify_ref as vr

MODEL = sys.argv[1] if len(sys.argv) > 1 else "models/qwen3-0.6b-q8_0.asmbin"
TOK = int(sys.argv[2]) if len(sys.argv) > 2 else 40
NLAYER = int(sys.argv[3]) if len(sys.argv) > 3 else 28


def cmp(name, a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = np.abs(a - b)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    i = int(np.argmax(d))
    ok = "OK" if cos > 0.9999 else ("NEAR" if cos > 0.99 else "BAD")
    print(
        f"{name:10s} max_abs={d.max():.4e} @idx{i} asm={a[i]:+.6f} ref={b[i]:+.6f} "
        f"cos={cos:.8f} {ok}"
    )


def main():
    m = vr.AsmBinModel(MODEL)
    # runtime max_seq is the -c override (2048), not the header's 40960
    ms, hd, kvd = 2048, m.head_dim, m.n_kv_heads * m.head_dim
    raw = np.fromfile("/tmp/asm_stages.bin", dtype=np.float32)
    per0 = 4096 + 4096 + 2 * ms * hd + 2048 + 2048 + 1024 + 3072
    per = 4096 + 4096 + 2048 + 1024 + 3072
    assert len(raw) == 1024 + per0 + (NLAYER - 1) * per, f"dump size {len(raw)}"

    emb_asm = raw[:1024]
    p = 1024
    qkv_a = raw[p : p + 4096]; p += 4096
    qkr_a = raw[p : p + 4096]; p += 4096
    ksl_a = raw[p : p + ms * hd]; p += ms * hd
    vsl_a = raw[p : p + ms * hd]; p += ms * hd
    scr_a = raw[p : p + 2048]; p += 2048
    att_a = raw[p : p + 2048]; p += 2048
    x_a = raw[p : p + 1024]; p += 1024
    sil_a = raw[p : p + 3072]; p += 3072
    print(f"scr[0:4] = {scr_a[:4]}  sum={scr_a.sum():.6f}")

    # reference chain, layer 0
    x = (m.emb_q[TOK].reshape(-1, 32).astype(np.float32) * m.emb_s[TOK][:, None]).reshape(-1)
    cmp("emb", emb_asm, x)

    L = m.layers[0]
    h = m.rmsnorm(x, L["in_norm"], m.rms_norm_eps)
    q = m.matvec_q8_f32(*L["q_proj"], h).reshape(m.n_heads, m.head_dim)
    k = m.matvec_q8_f32(*L["k_proj"], h).reshape(m.n_kv_heads, m.head_dim)
    v = m.matvec_q8_f32(*L["v_proj"], h).reshape(m.n_kv_heads, m.head_dim)
    qn = m.rmsnorm(q, L["q_norm"], m.rms_norm_eps)
    kn = m.rmsnorm(k, L["k_norm"], m.rms_norm_eps)
    cmp("qkv", qkv_a, np.concatenate([q.reshape(-1), k.reshape(-1), v.reshape(-1)]))
    cmp("qkvrope", qkr_a, np.concatenate([qn.reshape(-1), kn.reshape(-1), v.reshape(-1)]))

    # head-major cache slice for kv_h 0: row t at t*head_dim; only t=0 nonzero here
    cmp("kcache0", ksl_a[: m.head_dim], kn[0])
    nz_k = np.flatnonzero(np.abs(ksl_a[m.head_dim :]) > 1e-20)
    nz_v = np.flatnonzero(np.abs(vsl_a[m.head_dim :]) > 1e-20)
    print(f"kcache tail nonzero floats: {nz_k.size}  vcache tail nonzero floats: {nz_v.size}")
    cmp("vcache0", vsl_a[: m.head_dim], v[0])

    gqa_group = m.n_heads // m.n_kv_heads
    ref_att = np.concatenate([v[h_ // gqa_group] for h_ in range(m.n_heads)])
    cmp("att", att_a, ref_att)

    x1 = x + m.matvec_q8_f32(*L["o_proj"], ref_att)
    cmp("x_attn", x_a, x1)

    h2 = m.rmsnorm(x1, L["post_norm"], m.rms_norm_eps)
    gate = m.matvec_q8_f32(*L["gate_proj"], h2)
    up = m.matvec_q8_f32(*L["up_proj"], h2)
    cmp("silu", sil_a, m.silu_mul(gate, up))


if __name__ == "__main__":
    main()
