"""Custom GPU kernels (Triton) for BudgetPix MiniT2I-L, with PyTorch self-tests.

All kernels work on the packed representation used by `engine.py`:
rows of a `(R, C)` bf16 matrix ordered `[txt rows | img rows]`.

  rmsnorm      : (optional in-place residual add `x += pending`) + RMSNorm with a per-stream weight
  pack_qkv     : QK RMSNorm(52) + split-half RoPE + zero-pad 52->64 + scatter into the joint
                 attention layout (flash varlen `(T, 24, 64)` or SDPA `(S, 24, N, 64)`)
  unpack_attn  : gather the attention output back to `(R, 1248)` (drops the pad)
  swiglu       : silu(a) * b on the merged `w13` GEMM output

Rounding points mirror the reference forward under bf16 autocast: norms and RoPE are evaluated in fp32
and rounded once, silu(a) is rounded to bf16 before the product, residual adds are bf16 adds.
"""
import os

import torch
import torch.nn.functional as F

HEADS = 24
HEAD_DIM = 52
HEAD_PAD = 64


def _setup_toolchain():
    """Triton on this host has no bundled cuda.h / ptxas; point it at the installed CUDA toolkit."""
    homes = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"]
    home = next((h for h in homes if h and os.path.isfile(os.path.join(h, "bin", "ptxas"))), None)
    if home is None:
        return
    for tool in ("ptxas", "cuobjdump", "nvdisasm"):
        path = os.path.join(home, "bin", tool)
        if os.path.isfile(path):
            os.environ.setdefault(f"TRITON_{tool.upper()}_PATH", path)
    inc = os.path.join(home, "include")
    if os.path.isfile(os.path.join(inc, "cuda.h")):
        cur = os.environ.get("C_INCLUDE_PATH", "")
        if inc not in cur.split(":"):
            os.environ["C_INCLUDE_PATH"] = inc + (":" + cur if cur else "")


try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:  # pragma: no cover
    HAVE_TRITON = False


# --------------------------------------------------------------------------------------
# PyTorch reference implementations (fallback + self-test oracle)
# --------------------------------------------------------------------------------------
def rmsnorm_torch(x, w2, split, add=None, eps=1e-6):
    """x (R, D) bf16; w2 (2, D); rows < split use w2[0], the rest w2[1].

    With `add`, first applies the pending residual in place (`x += add`, rounded to bf16 exactly like the
    reference `x + f(x)`), then normalises the updated rows. The norm itself runs in fp32 with one final
    rounding, which is what the reference RMSNorm does under bf16 autocast."""
    if add is not None:
        x += add
    x32 = x.float()
    y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    y[:split] *= w2[0].float()
    y[split:] *= w2[1].float()
    return y.to(x.dtype)


def _qk_torch(x, w, cos, sin, eps):
    x32 = x.float()
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    a, b = x32.chunk(2, dim=-1)
    return x32 * cos.float()[:, None, :] + torch.cat([-b, a], dim=-1) * sin.float()[:, None, :]


def pack_qkv_torch(qkv, cos, sin, wq, wk, jrow, n_joint, eps=1e-6):
    """Returns q, k, v of shape (n_joint, 24, 64) in joint-row order."""
    R = qkv.shape[0]
    qkv = qkv.view(R, 3, HEADS, HEAD_DIM)
    out = []
    for i, w in ((0, wq), (1, wk), (2, None)):
        t = qkv[:, i] if w is None else _qk_torch(qkv[:, i], w, cos, sin, eps).to(qkv.dtype)
        buf = qkv.new_zeros(n_joint, HEADS, HEAD_PAD)
        buf[jrow, :, :HEAD_DIM] = t
        out.append(buf)
    return out


def unpack_attn_torch(o, jrow):
    """o (n_joint, 24, 64) -> (R, 1248)."""
    return o[jrow][:, :, :HEAD_DIM].reshape(jrow.shape[0], HEADS * HEAD_DIM)


def swiglu_torch(h13):
    """bf16 silu(a) (rounded) * b, the reference rounding order."""
    a, b = h13.chunk(2, dim=-1)
    return F.silu(a) * b


# --------------------------------------------------------------------------------------
# Triton kernels
# --------------------------------------------------------------------------------------
if HAVE_TRITON:

    @triton.jit
    def _rmsnorm_kernel(x_ptr, w_ptr, p_ptr, y_ptr, split, eps,
                        D: tl.constexpr, BLOCK: tl.constexpr, HAS_ADD: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        m = cols < D
        sel = (row >= split).to(tl.int64) * D
        x = tl.load(x_ptr + row * D + cols, mask=m, other=0.0).to(tl.float32)
        if HAS_ADD:
            p = tl.load(p_ptr + row * D + cols, mask=m, other=0.0).to(tl.float32)
            xb = (x + p).to(tl.bfloat16)
            tl.store(x_ptr + row * D + cols, xb, mask=m)
            x = xb.to(tl.float32)
        w = tl.load(w_ptr + sel + cols, mask=m, other=0.0).to(tl.float32)
        ms = tl.sum(x * x, axis=0) / D
        y = x * tl.rsqrt(ms + eps) * w
        tl.store(y_ptr + row * D + cols, y.to(tl.bfloat16), mask=m)

    @triton.jit
    def _pack_kernel(qkv_ptr, cos_ptr, sin_ptr, wq_ptr, wk_ptr, base_ptr, hs_ptr, q_ptr, k_ptr, v_ptr, eps, qmark, hs,
                     src_ptr,
                     H: tl.constexpr, D: tl.constexpr, HB: tl.constexpr, DB: tl.constexpr,
                     MARK: tl.constexpr, UNIFORM: tl.constexpr, SRC: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        if SRC:  # read row `src[row]` of qkv (several output rows may share one qkv row)
            srow = tl.load(src_ptr + row).to(tl.int64)
        else:
            srow = row
        h = tl.arange(0, HB)[:, None]
        c = tl.arange(0, DB)[None, :]
        half = D // 2
        cmask = c < D
        m = (h < H) & cmask
        mo = (h < H) & (c < DB)
        cp = tl.where(c < half, c + half, c - half)
        sgn = tl.where(c < half, -1.0, 1.0)
        src = qkv_ptr + srow * (3 * H * D) + h * D
        base = tl.load(base_ptr + row).to(tl.int64)
        if UNIFORM:
            hstride = hs
        else:
            hstride = tl.load(hs_ptr + row).to(tl.int64)
        dst = base + h.to(tl.int64) * hstride + c
        cosv = tl.load(cos_ptr + row * D + c, mask=cmask, other=0.0).to(tl.float32)
        sinv = tl.load(sin_ptr + row * D + c, mask=cmask, other=0.0).to(tl.float32)

        # q
        x = tl.load(src + c, mask=m, other=0.0).to(tl.float32)
        xp = tl.load(src + cp, mask=m, other=0.0).to(tl.float32)
        w = tl.load(wq_ptr + c, mask=cmask, other=0.0).to(tl.float32)
        wp = tl.load(wq_ptr + cp, mask=cmask, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)[:, None]
        out = (x * w * cosv + sgn * (xp * wp) * sinv) * r
        if MARK:  # first pad channel of q carries the key-mask probe (see `pack_qkv_triton`)
            out = tl.where(c == D, qmark, out)
        tl.store(q_ptr + dst, out.to(tl.bfloat16), mask=mo)

        # k
        src_k = src + H * D
        x = tl.load(src_k + c, mask=m, other=0.0).to(tl.float32)
        xp = tl.load(src_k + cp, mask=m, other=0.0).to(tl.float32)
        w = tl.load(wk_ptr + c, mask=cmask, other=0.0).to(tl.float32)
        wp = tl.load(wk_ptr + cp, mask=cmask, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)[:, None]
        out = (x * w * cosv + sgn * (xp * wp) * sinv) * r
        tl.store(k_ptr + dst, out.to(tl.bfloat16), mask=mo)

        # v (copy + zero pad)
        xv = tl.load(src + 2 * H * D + c, mask=m, other=0.0)
        tl.store(v_ptr + dst, xv, mask=mo)

    @triton.jit
    def _unpack_kernel(o_ptr, rows_ptr, base_ptr, hs_ptr, out_ptr, hs,
                       H: tl.constexpr, D: tl.constexpr, HB: tl.constexpr, DB: tl.constexpr,
                       INDIRECT: tl.constexpr, UNIFORM: tl.constexpr):
        if INDIRECT:
            row = tl.load(rows_ptr + tl.program_id(0)).to(tl.int64)
        else:
            row = tl.program_id(0).to(tl.int64)
        h = tl.arange(0, HB)[:, None]
        c = tl.arange(0, DB)[None, :]
        m = (h < H) & (c < D)
        base = tl.load(base_ptr + row).to(tl.int64)
        if UNIFORM:
            hstride = hs
        else:
            hstride = tl.load(hs_ptr + row).to(tl.int64)
        x = tl.load(o_ptr + base + h.to(tl.int64) * hstride + c, mask=m, other=0.0)
        tl.store(out_ptr + row * (H * D) + h * D + c, x, mask=m)

    @triton.jit
    def _swiglu_kernel(h_ptr, out_ptr, HID: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = cols < HID
        a = tl.load(h_ptr + row * (2 * HID) + cols, mask=m, other=0.0).to(tl.float32)
        b = tl.load(h_ptr + row * (2 * HID) + HID + cols, mask=m, other=0.0).to(tl.float32)
        s = (a / (1.0 + tl.exp(-a))).to(tl.bfloat16).to(tl.float32)  # reference rounds silu(a) to bf16 first
        tl.store(out_ptr + row * HID + cols, (s * b).to(tl.bfloat16), mask=m)


def _pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def rmsnorm_triton(x, w2, split, add=None, eps=1e-6, out=None):
    R, D = x.shape
    y = torch.empty_like(x) if out is None else out
    if R:
        _rmsnorm_kernel[(R,)](x, w2, add if add is not None else x, y, split, eps,
                              D=D, BLOCK=_pow2(D), HAS_ADD=add is not None, num_warps=4)
    return y


def pack_qkv_triton(qkv, cos, sin, wq, wk, base, hs, q, k, v, eps=1e-6, qmark=0.0, src=None):
    """Row r of `qkv` is written at element offset `base[r] + h * hs[r] + c` of q / k / v (int32 maps).
    `hs` may be a per-row int32 tensor or a plain int when every row shares the head stride.
    With `src` (int32, one entry per output row) row r is read from `qkv[src[r]]` instead of `qkv[r]`.

    `qmark` is stored in pad channel 52 of every written q row. With `qmark = 1` a key row whose channel 52
    holds a large negative value gets an (underflowing, exactly zero) softmax weight, while real keys
    (channel 52 == 0) see their logits unchanged: an exact key-padding mask without a mask tensor.
    All 64 channels are stored: masked 52-channel stores measured 40% slower than full-width ones, and
    one program per row with a [32, 64] block at 4 warps was the fastest launch shape tried.
    """
    R = cos.shape[0]
    uniform = isinstance(hs, int)
    _pack_kernel[(R,)](qkv, cos, sin, wq, wk, base, base if uniform else hs, q, k, v, eps, qmark,
                       hs if uniform else 0, base if src is None else src,
                       H=HEADS, D=HEAD_DIM, HB=32, DB=HEAD_PAD, MARK=qmark != 0.0, UNIFORM=uniform,
                       SRC=src is not None, num_warps=4)


def unpack_attn_triton(o, rows, base, hs, out):
    """out[r] = o[base[r] + h * hs[r] + c] (pad dropped) for every r in `rows` (int32), or for every row
    of `out` when `rows` is None. `hs` may be a per-row int32 tensor or a plain int."""
    n = out.shape[0] if rows is None else rows.shape[0]
    uniform = isinstance(hs, int)
    if n:
        _unpack_kernel[(n,)](o, base if rows is None else rows, base, base if uniform else hs, out,
                             hs if uniform else 0, H=HEADS, D=HEAD_DIM, HB=32, DB=HEAD_PAD,
                             INDIRECT=rows is not None, UNIFORM=uniform, num_warps=4)
    return out


def swiglu_triton(h13, out=None):
    R, C = h13.shape
    hid = C // 2
    if out is None:
        out = torch.empty(R, hid, device=h13.device, dtype=h13.dtype)
    block = 1024
    _swiglu_kernel[(R, (hid + block - 1) // block)](h13, out, HID=hid, BLOCK=block, num_warps=4)
    return out


def selftest(device="cuda"):
    """Compile every Triton kernel and compare it with the PyTorch oracle. Returns True if usable."""
    if not HAVE_TRITON:
        return False
    _setup_toolchain()
    g = torch.Generator(device="cpu").manual_seed(1234)
    bf = torch.bfloat16
    R, split, D = 37, 11, HEADS * HEAD_DIM
    rnd = lambda *s: torch.randn(*s, generator=g).to(device=device, dtype=bf)
    x, w2, b2 = rnd(R, D), rnd(2, D), rnd(R, D)
    ok = True
    for bias in (None, b2):
        xa, xb = x.clone(), x.clone()
        ya = rmsnorm_triton(xa, w2, split, bias)
        yb = rmsnorm_torch(xb, w2, split, bias)
        ok &= bool((ya.float() - yb.float()).abs().max() < 0.05 * yb.float().abs().max())
        ok &= bool(torch.equal(xa, xb))
    qkv, cos, sin = rnd(R, 3 * D), rnd(R, HEAD_DIM).float(), rnd(R, HEAD_DIM).float()
    wq, wk = rnd(HEAD_DIM), rnd(HEAD_DIM)
    n_joint = R + 5
    jrow = torch.randperm(n_joint, generator=g)[:R].to(device)
    ref = pack_qkv_torch(qkv, cos, sin, wq, wk, jrow, n_joint)
    got = [torch.zeros(n_joint, HEADS, HEAD_PAD, device=device, dtype=bf) for _ in range(3)]
    base = (jrow * (HEADS * HEAD_PAD)).to(torch.int32)
    hs = torch.full((R,), HEAD_PAD, dtype=torch.int32, device=device)
    rows = torch.arange(R, dtype=torch.int32, device=device)
    pack_qkv_triton(qkv, cos, sin, wq, wk, base, hs, *got, qmark=1.0)
    ok &= bool((got[0][jrow][:, :, HEAD_DIM] == 1).all()) and bool((got[0][jrow][:, :, HEAD_DIM + 1:] == 0).all())
    got[0][:, :, HEAD_DIM] = 0
    for a, b in zip(got, ref):
        ok &= bool((a.float() - b.float()).abs().max() < 0.05 * b.float().abs().max())
    ok &= bool(torch.equal(got[2], ref[2]))
    ua = unpack_attn_triton(ref[0], rows, base, hs, torch.empty(R, D, device=device, dtype=bf))
    ok &= bool(torch.equal(ua, unpack_attn_torch(ref[0], jrow)))
    # uniform-stride / direct-row variants (single-call layouts)
    got2 = [torch.zeros(n_joint, HEADS, HEAD_PAD, device=device, dtype=bf) for _ in range(3)]
    pack_qkv_triton(qkv, cos, sin, wq, wk, base, HEAD_PAD, *got2)
    ok &= all(bool(torch.equal(a, b)) for a, b in zip(got2, got))
    ub = unpack_attn_triton(ref[0], None, base, HEAD_PAD, torch.empty(R, D, device=device, dtype=bf))
    ok &= bool(torch.equal(ua, ub))
    # row-indirect source variant: reading a permuted copy through the inverse map gives the same result
    perm = torch.randperm(R, generator=g).to(device)
    got3 = [torch.zeros(n_joint, HEADS, HEAD_PAD, device=device, dtype=bf) for _ in range(3)]
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(R, device=device)
    pack_qkv_triton(qkv[perm].contiguous(), cos, sin, wq, wk, base, HEAD_PAD, *got3, src=inv.to(torch.int32))
    ok &= all(bool(torch.equal(a, b)) for a, b in zip(got3, got2))
    h13 = rnd(R, 2 * 3376)
    sa, sb = swiglu_triton(h13), swiglu_torch(h13)
    ok &= bool((sa.float() - sb.float()).abs().max() < 0.05 * sb.float().abs().max())
    return bool(ok)
