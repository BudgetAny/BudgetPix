"""Fused Triton kernels for the PixelDiT refiner (16 sub-patch tokens x 64 channels per coarse token).

They replace the elementwise chains between the refiner's small GEMMs and keep every rounding point of
the reference module as it runs under bf16 autocast:

  rnorm : optional pending add (`x += pos`, or gated residual `x += g * u`, each rounded to bf16 like the
          module's bf16 adds / muls), then RMSNorm computed in fp32 and cast to bf16, times the bf16 weight,
          then the optional adaLN modulate `* (1 + scale) + shift` in bf16.
  rattn : q / k RMSNorm(16) (fp32 -> bf16 -> * weight), 4-head attention over 16 tokens with fp32 logits
          and one bf16 rounding of the output (what SDPA does).
  rout  : pixel-shuffle index math + bilinear 16->s upsample (torch's align_corners=False formula, fp32)
          + refiner output, rounded once to bf16 and written channel-last as fp32 into the pixel buffer.
"""
import torch

from . import HAVE_TRITON

P_TOK, WIDTH, HEADS, HEAD_DIM = 16, 64, 4, 16

if HAVE_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _rb(x):
        """Round fp32 to the nearest bf16 value (ties to even), returned as fp32.

        Done with integer ops on purpose: Triton drops an fp32 -> bf16 -> fp32 cast pair that sits between
        a multiply and a following add (the pair gets contracted into one fused multiply-add), which would
        remove a rounding point the reference module has.
        """
        b = x.to(tl.int32, bitcast=True)
        b = (b + 0x7FFF + ((b >> 16) & 1)) & -65536
        return b.to(tl.float32, bitcast=True)

    @triton.jit
    def _rnorm_kernel(x_ptr, u_ptr, ada_ptr, pos_ptr, w_ptr, y_ptr, eps, goff, scoff, shoff, ADA,
                      P: tl.constexpr, W: tl.constexpr, PEND: tl.constexpr, MOD: tl.constexpr):
        tok = tl.program_id(0).to(tl.int64)
        p = tl.arange(0, P)[:, None]
        c = tl.arange(0, W)[None, :]
        off = tok * (P * W) + p * W + c
        x = tl.load(x_ptr + off).to(tl.float32)
        if PEND == 1:  # x = x + pos
            x = _rb(x + tl.load(pos_ptr + p * W + c).to(tl.float32))
            tl.store(x_ptr + off, x.to(tl.bfloat16))
        if PEND == 2:  # x = x + g * u
            u = tl.load(u_ptr + off).to(tl.float32)
            g = tl.load(ada_ptr + tok * ADA + goff + c).to(tl.float32)
            x = _rb(x + _rb(g * u))
            tl.store(x_ptr + off, x.to(tl.bfloat16))
        r = tl.rsqrt(tl.sum(x * x, axis=1) / W + eps)[:, None]
        n = _rb(_rb(x * r) * tl.load(w_ptr + c).to(tl.float32))
        if MOD:
            sc = tl.load(ada_ptr + tok * ADA + scoff + c).to(tl.float32)
            sh = tl.load(ada_ptr + tok * ADA + shoff + c).to(tl.float32)
            n = _rb(_rb(n * _rb(1.0 + sc)) + sh)
        tl.store(y_ptr + off, n.to(tl.bfloat16))

    @triton.jit
    def _rattn_kernel(qkv_ptr, wq_ptr, wk_ptr, out_ptr, eps, scale,
                      P: tl.constexpr, W: tl.constexpr, NH: tl.constexpr, HD: tl.constexpr):
        tok = tl.program_id(0).to(tl.int64)
        i = tl.arange(0, P)[:, None]
        d = tl.arange(0, HD)[None, :]
        wq = tl.load(wq_ptr + d).to(tl.float32)
        wk = tl.load(wk_ptr + d).to(tl.float32)
        src = qkv_ptr + tok * (P * 3 * W) + i * (3 * W) + d
        dst = out_ptr + tok * (P * W) + i * W + d
        for hh in tl.static_range(NH):
            q = tl.load(src + hh * HD).to(tl.float32)
            k = tl.load(src + W + hh * HD).to(tl.float32)
            v = tl.load(src + 2 * W + hh * HD).to(tl.float32)
            rq = tl.rsqrt(tl.sum(q * q, axis=1) / HD + eps)[:, None]
            rk = tl.rsqrt(tl.sum(k * k, axis=1) / HD + eps)[:, None]
            q = _rb(_rb(q * rq) * wq)
            k = _rb(_rb(k * rk) * wk)
            logits = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * scale
            e = tl.exp(logits - tl.max(logits, axis=1)[:, None])
            pr = e / tl.sum(e, axis=1)[:, None]
            o = tl.sum(pr[:, :, None] * v[None, :, :], axis=1)
            tl.store(dst + hh * HD, o.to(tl.bfloat16))

    @triton.jit
    def _rout_kernel(px_ptr, o_ptr, buf_ptr, ts, npix, off,
                     S: tl.constexpr, R: tl.constexpr, B: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr):
        # B = base patch (16), G = sub-patch size (4); o rows are (token, B/G x B/G grid), cols (py, px, R*R*3)
        tok = tl.program_id(0).to(tl.int64)
        pix = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        Y = pix // S
        X = pix % S
        c = tl.arange(0, 4)[None, :]
        cm = c < 3
        # refiner output through the reshape / permute / pixel-shuffle index map
        y = Y // R
        x = X // R
        row = tok * ((B // G) * (B // G)) + (y // G) * (B // G) + (x // G)
        col = ((y % G) * G + (x % G)) * (R * R * 3) + (Y % R) * R + (X % R)
        ref = tl.load(o_ptr + row[:, None] * (G * G * R * R * 3) + col[:, None] + c * (R * R), mask=cm, other=0.0).to(tl.float32)
        # bilinear upsample of the base patch (align_corners=False)
        sy = tl.maximum((Y.to(tl.float32) + 0.5) * (1.0 / R) - 0.5, 0.0)
        sx = tl.maximum((X.to(tl.float32) + 0.5) * (1.0 / R) - 0.5, 0.0)
        y0 = sy.to(tl.int32)
        x0 = sx.to(tl.int32)
        y1 = tl.minimum(y0 + 1, B - 1)
        x1 = tl.minimum(x0 + 1, B - 1)
        ly1 = (sy - y0.to(tl.float32))[:, None]
        lx1 = (sx - x0.to(tl.float32))[:, None]
        ly0 = 1.0 - ly1
        lx0 = 1.0 - lx1
        pb = px_ptr + tok * (B * B * 3) + c
        p00 = tl.load(pb + ((y0 * B + x0) * 3)[:, None], mask=cm, other=0.0).to(tl.float32)
        p01 = tl.load(pb + ((y0 * B + x1) * 3)[:, None], mask=cm, other=0.0).to(tl.float32)
        p10 = tl.load(pb + ((y1 * B + x0) * 3)[:, None], mask=cm, other=0.0).to(tl.float32)
        p11 = tl.load(pb + ((y1 * B + x1) * 3)[:, None], mask=cm, other=0.0).to(tl.float32)
        up = ly0 * (lx0 * p00 + lx1 * p01) + ly1 * (lx0 * p10 + lx1 * p11)
        out = _rb(up + ref)
        dst = (tok // ts) * npix + off + (tok % ts) * (S * S) + pix
        tl.store(buf_ptr + dst[:, None] * 3 + c, out, mask=cm)

    @triton.jit
    def _emit_kernel(buf_ptr, cell_ptr, out_ptr, cfg, npix, ncell, zero,
                     IMG: tl.constexpr, G: tl.constexpr, CS: tl.constexpr, REPS: tl.constexpr):
        # one program per image row: gather the row's pixels from the token pixel buffer through the
        # per-cell (offset, log2 size) table, apply CFG, write NCHW
        pid = tl.program_id(0)
        b = pid // IMG
        y = pid % IMG
        x = tl.arange(0, IMG)
        cell = b * (G * G) + (y // CS) * G + x // CS
        off = tl.load(cell_ptr + cell).to(tl.int64)
        sh = tl.load(cell_ptr + ncell + cell)
        m1 = (1 << sh) - 1
        src = off + (((y & m1) << sh) + (x & m1)).to(tl.int64)
        c = tl.arange(0, 4)[None, :]
        cm = c < 3
        a = tl.load(buf_ptr + src[:, None] * 3 + c, mask=cm, other=0.0)
        if REPS == 2:
            u = tl.load(buf_ptr + (src[:, None] + npix) * 3 + c, mask=cm, other=0.0)
            # uncond + (cond - uncond) * cfg as two separately rounded fp32 ops, like the reference: the
            # runtime-zero integer add keeps the multiply and the add from being contracted into an FMA
            d = (((a - u) * cfg).to(tl.int32, bitcast=True) + zero).to(tl.float32, bitcast=True)
            a = u + d
        dst = out_ptr + ((b * 3 + c).to(tl.int64) * IMG + y) * IMG + x[:, None]
        tl.store(dst, a, mask=cm)


def rnorm(x, w, y, *, pend=0, u=None, pos=None, ada=None, goff=0, mod=None, eps=1e-6):
    """x (M*16, 64) bf16 updated in place when `pend` != 0; y receives the (modulated) norm.

    pend=1: x += pos (16, 64).  pend=2: x += ada[tok, goff:goff+64] * u.
    mod=(scale_off, shift_off) into `ada` applies `* (1 + scale) + shift`.
    """
    M = x.shape[0] // P_TOK
    dummy = x
    sc, sh = mod if mod is not None else (0, 0)
    _rnorm_kernel[(M,)](x, u if u is not None else dummy, ada if ada is not None else dummy,
                        pos if pos is not None else dummy, w, y, eps, goff, sc, sh,
                        ada.shape[1] if ada is not None else 0,
                        P=P_TOK, W=WIDTH, PEND=pend, MOD=mod is not None, num_warps=4)
    return y


def rattn(qkv, wq, wk, out, eps=1e-6):
    """qkv (M*16, 192) bf16 -> attention output (M*16, 64) bf16."""
    M = qkv.shape[0] // P_TOK
    _rattn_kernel[(M,)](qkv, wq, wk, out, eps, float(HEAD_DIM) ** -0.5,
                        P=P_TOK, W=WIDTH, NH=HEADS, HD=HEAD_DIM, num_warps=4)
    return out


def rout(px, o, buf, ts, npix, off, s, base=16, sub=4):
    """px (M, 768) bf16 base patches (y, x, c); o (M*16, 48*r*r) bf16 refiner output; buf (reps, npix, 3) fp32.

    Token m writes pixels `[m // ts, off + (m % ts) * s*s + Y*s + X, :]`.
    """
    M = px.shape[0]
    block = 256
    _rout_kernel[(M, s * s // block)](px, o, buf, ts, npix, off,
                                      S=s, R=s // base, B=base, G=sub, BLOCK=block, num_warps=4)


def emit(buf, cell, out, cfg, base=16):
    """buf (reps, npix, 3) fp32 token pixel buffer -> out (B, 3, img, img) fp32, with CFG when reps == 2.

    cell (2, B, g, g) int32: buffer offset of the token covering each base cell and log2 of its size.
    """
    reps, npix, _ = buf.shape
    B, _, img, _ = out.shape
    g = img // base
    _emit_kernel[(B * img,)](buf, cell, out, float(cfg), npix, B * g * g, 0,
                             IMG=img, G=g, CS=base, REPS=reps, num_warps=8)
    return out
