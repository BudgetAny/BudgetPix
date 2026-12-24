"""Packed, zero-padding BudgetPix MiniT2I forward.

Hidden state is one contiguous bf16 matrix `X (R, 1248)` with rows ordered
`[txt rows (S*256) | img rows (reps*T)]`, where `S = reps * B` sequences (`reps = 2` for CFG:
cond sequences first, then uncond). Every GEMM runs on a row slice with no copies; the joint
`[txt_s, img_s]` sequence layout exists only inside attention and is produced / consumed by the
fused pack / unpack kernels in `ops`.

Same math and the same bf16 rounding points as the reference forward under autocast (fp32 RMSNorm /
QK-norm / RoPE with a single rounding, bf16 SwiGLU and residual adds); only attention is reordered.
"""
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import ops
from .ops import refine as refine_ops
from ..model import rope_1d, rope_2d, sincos_2d


_TILE = 128          # cuDNN SDPA key tile: cost is a step function of ceil(N / 128)
_KEY_MASK = 8192.0   # |pad-channel value| of masked keys: logit -8192 * 52**-0.5 underflows exp() to exactly 0
_SDPA_A = 1.5e-8     # ms per (query, key) pair per sequence (measured, sustained)
_SDPA_C0 = 0.0065    # ms fixed cost per SDPA call (measured)


class _Block:
    __slots__ = ("n1", "n2", "bq_t", "bq_i", "Wq_t", "Wq_i", "Wp_t", "Wp_i", "bp_t", "bp_i", "W13_t", "W13_i",
                 "W2_t", "W2_i", "qn", "kn")


class Engine:
    def __init__(self, model, device):
        net = model.net
        self.model, self.net, self.geo, self.device = model, net, model.geo, device
        self.dim, self.head_dim, self.heads = model.dim, model.head_dim, net.cfg.num_heads
        if (self.heads, self.head_dim, net.cfg.prompt_length) != (ops.HEADS, ops.HEAD_DIM, 256):
            raise ValueError("Hopper kernels require MiniT2I-L/16 with 256 text tokens")
        self.scale = float(self.head_dim) ** -0.5
        self.dtype = torch.bfloat16
        self.txt_len = net.cfg.prompt_length
        if not ops.selftest(device):
            raise RuntimeError("Hopper requires Triton and a passing kernel self-test; check the CUDA toolkit")
        # Attention runs as a few equal-length cuDNN SDPA calls whose batch sizes come from this menu
        # (plus one call covering all sequences when they share a length class).
        self._menu = (1, 2, 4, 8, 16, 32)
        self.out_mode = "kernel"  # "torch": elementwise CFG combine + index_select through L.src_map
        self.blocks = [self._prep_block(b) for b in net.double_blocks]
        fl = net.final_layer
        self.nf = torch.stack([fl.norm_final.weight, fl.norm_final.weight]).contiguous()
        self.Wf, self.bf = fl.linear.weight.t(), fl.linear.bias
        g = self.geo.img // self.geo.base_patch
        self.mix_pos = {
            s: model.mixers[str(s)].pos.repeat(1, 1, g // (s // self.geo.base_patch), g // (s // self.geo.base_patch))
            for s in self.geo.scales[1:]
        }
        # Bilinear 16x16 -> sxs upsampling (align_corners=False) is a fixed linear map; take its exact
        # matrix from F.interpolate once so the per-step work is a single small GEMM.
        b = self.geo.base_patch
        eye = torch.eye(b * b, device=device, dtype=torch.float32).view(b * b, 1, b, b)
        self.up_mat = {
            s: F.interpolate(eye, size=(s, s), mode="bilinear", align_corners=False).reshape(b * b, s * s).contiguous()
            for s in self.geo.scales[1:]
        }
        self._refine_backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        self.rf = {s: self._prep_refine(model.refines[str(s)]) for s in self.geo.scales[1:]}
        self.em = self._prep_embed()
        self.embed_mode = "rows" if self.em.ok else "conv"  # "conv": reference Conv2d patch embed
        # "fused": Triton refiner kernels (ops/refine.py); "module": reference nn.Module path
        self.refine_mode = "fused" if b == 16 and all(r.ok for r in self.rf.values()) else "module"
        ang = rope_1d(self.txt_len, self.head_dim, device)
        self.txt_cos, self.txt_sin = ang.cos(), ang.sin()  # fp32, as in the reference under autocast
        self._prebuild_plans()

    @staticmethod
    def _prep_block(b):
        o = _Block()
        o.n1 = torch.stack([b.txt_norm1.weight, b.img_norm1.weight]).contiguous()
        o.n2 = torch.stack([b.txt_norm2.weight, b.img_norm2.weight]).contiguous()
        o.Wq_t, o.bq_t = b.txt_qkv.weight.t(), b.txt_qkv.bias
        o.Wq_i, o.bq_i = b.img_qkv.weight.t(), b.img_qkv.bias
        o.Wp_t, o.Wp_i = b.txt_attn_proj.weight.t(), b.img_attn_proj.weight.t()
        o.bp_t, o.bp_i = b.txt_attn_proj.bias, b.img_attn_proj.bias
        o.W13_t = torch.cat([b.txt_mlp.w1.weight, b.txt_mlp.w3.weight], dim=0).t()
        o.W13_i = torch.cat([b.img_mlp.w1.weight, b.img_mlp.w3.weight], dim=0).t()
        o.W2_t, o.W2_i = b.txt_mlp.w2.weight.t(), b.img_mlp.w2.weight.t()
        o.qn, o.kn = b.q_norm.weight.contiguous(), b.k_norm.weight.contiguous()
        return o

    # ------------------------------------------------------------------ text (once per batch)
    @torch.no_grad()
    def encode_text(self, text, mask):
        """Step-invariant text stream after the preamble: returns (2B*256, D) rows `[cond | uncond]`."""
        net, B = self.net, text.shape[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tok = net.mask_token.to(dtype=text.dtype)
            ctx = torch.where(mask[:, :, None] > 0.5, text, tok)
            txt = net.txt_embedder(ctx.to(dtype=net.txt_embedder.weight.dtype))
            null = net.txt_embedder(tok.expand(1, text.shape[1], -1).to(dtype=net.txt_embedder.weight.dtype))
            for block in net.txt_preamble_blocks:
                txt, null = block(txt), block(null)
        return torch.cat([txt, null.expand(B, -1, -1)], dim=0).reshape(2 * B * self.txt_len, self.dim).contiguous()

    # ------------------------------------------------------------------ per-layout tables
    def prepare_layout(self, L):
        L.pos = sincos_2d(L.coords, self.dim).to(self.dtype)
        ang = rope_2d(L.coords, self.head_dim)
        L.cos, L.sin = ang.cos(), ang.sin()
        return L

    def _maps(self, L, reps):
        m = L.cache.get(reps)
        if m is not None:
            return m
        d = L.attn_maps(reps, self.txt_len)
        S = d["S"]
        m = {"S": S, "Rt": S * self.txt_len, "n_joint": d["n_joint"], "max_len": d["max_len"]}
        self._tiled_maps(m, d)
        m["cos"] = torch.cat([self.txt_cos.repeat(S, 1), L.cos.repeat(reps, 1)], dim=0).contiguous()
        m["sin"] = torch.cat([self.txt_sin.repeat(S, 1), L.sin.repeat(reps, 1)], dim=0).contiguous()
        m["groups"] = {
            s: torch.cat([idx + r * L.T for r in range(reps)]) for s, idx in L.groups.items()
        }
        # block-0 QKV source rows inside the per-batch buffer of `block0_text`
        m["T"], m["q0_off"] = L.T, 2 * L.B * self.txt_len
        m["src0"] = torch.from_numpy(np.concatenate([
            np.arange(m["Rt"]), m["q0_off"] + np.tile(np.arange(L.T), reps)]).astype(np.int32)).to(self.device)
        L.cache[reps] = m
        return m

    def _plan_chunks(self, nq):
        """Split sequences (tile-rounded lengths `nq`, sorted descending) into consecutive SDPA calls.

        Each call pads its sequences to the longest one; sizes come from a fixed menu (so every cuDNN plan
        already exists). Minimises `calls * C0 + sum(size * A * N^2)` by dynamic programming.
        """
        S = len(nq)
        menu = sorted(set(self._menu) | {S})
        best, choice = [0.0] * (S + 1), [1] * (S + 1)
        for i in range(S - 1, -1, -1):
            b, n2 = float("inf"), float(nq[i]) ** 2
            for g in menu:
                if i + g > S:
                    break
                c = _SDPA_C0 + g * _SDPA_A * n2 + best[i + g]
                if c < b:
                    b, choice[i] = c, g
            best[i] = b
        out, i = [], 0
        while i < S:
            out.append((i, choice[i]))
            i += choice[i]
        return out

    def _tiled_maps(self, m, d):
        """Attention layout for cuDNN SDPA: sequences grouped into equal-length calls whose length is a
        multiple of 128 (cuDNN's key tile; partial tiles cost a full one plus ~8%). Padded key rows are
        masked exactly through the first spare head-pad channel (see `ops.pack_qkv_triton`)."""
        dev, H, P, D = self.device, self.heads, ops.HEAD_PAD, self.head_dim
        S = m["S"]
        lens = np.diff(d["cu"])
        nq = ((lens + _TILE - 1) // _TILE) * _TILE
        order = np.argsort(-nq, kind="stable")
        chunk_of, slot_of = np.empty(S, np.int64), np.empty(S, np.int64)
        n_of, off_of = np.empty(S, np.int64), np.empty(S, np.int64)
        specs, off = [], 0
        for i, g in self._plan_chunks(nq[order]):
            ids, N = order[i:i + g], int(nq[order[i]])
            chunk_of[ids], slot_of[ids], n_of[ids], off_of[ids] = len(specs), np.arange(g), N, off
            specs.append((off, g, N))
            off += g * H * N * P
        seq, pos = d["seq"], d["pos"]
        rbase = (slot_of[seq] * (H * n_of[seq]) + pos) * P
        ck = chunk_of[seq]
        rows = np.argsort(ck, kind="stable")
        bounds = np.concatenate([[0], np.cumsum(np.bincount(ck, minlength=len(specs)))])
        pad_idx = [
            (off_of[s] + ((slot_of[s] * H + np.arange(H))[:, None] * n_of[s] + np.arange(lens[s], n_of[s])[None, :]) * P + D).reshape(-1)
            for s in range(S) if lens[s] < n_of[s]
        ]
        i32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.int32)).to(dev)
        single = len(specs) == 1  # one call: uniform head stride, rows in natural order, no indirection
        m["base"], m["rbase"] = i32(off_of[seq] + rbase), i32(rbase)
        m["hs"] = int(specs[0][2] * P) if single else i32(n_of[seq] * P)
        m["mark"] = 1.0 if pad_idx else 0.0
        rows_t = None if single else i32(rows)
        q, k, v = (torch.zeros(off, dtype=self.dtype, device=dev) for _ in range(3))
        if pad_idx:
            k.index_fill_(0, torch.from_numpy(np.concatenate(pad_idx)).to(dev), -_KEY_MASK)
        m["q"], m["k"], m["v"] = q, k, v
        m["chunks"] = [
            (q[o:o + g * H * N * P].view(g, H, N, P), k[o:o + g * H * N * P].view(g, H, N, P),
             v[o:o + g * H * N * P].view(g, H, N, P), None if single else rows_t[bounds[j]:bounds[j + 1]])
            for j, (o, g, N) in enumerate(specs)
        ]
        m["specs"] = specs

    def _prebuild_plans(self):
        """cuDNN SDPA builds a ~28 ms plan per new tensor shape; build every menu shape once at start-up."""
        H, P = self.heads, ops.HEAD_PAD
        for g in self._menu:
            for N in range(_TILE * 3, self.txt_len + self.geo.n_dense + 1, _TILE):
                z = torch.zeros(g, H, N, P, dtype=self.dtype, device=self.device)
                F.scaled_dot_product_attention(z, z, z, scale=self.scale)

    # ------------------------------------------------------------------ embed
    def _prep_embed(self):
        """Patch embed + ScaleMixer weights as row GEMMs (channel-last), so no NCHW<->rows copies are needed."""
        pe, geo, D = self.net.img_embedder, self.geo, self.dim
        b, g = geo.base_patch, geo.img // geo.base_patch
        o = SimpleNamespace(ok=pe.proj1.bias is None and pe.proj1.stride == (b, b) and pe.proj2.kernel_size == (1, 1))
        o.W1 = pe.proj1.weight.reshape(pe.proj1.weight.shape[0], -1).t()      # (3*b*b, pca), cols ordered (c, ky, kx)
        o.W2, o.b2 = pe.proj2.weight.reshape(D, -1).t(), pe.proj2.bias
        o.mix = {}
        for s in geo.scales[1:]:
            mx = self.model.mixers[str(s)]
            o.mix[s] = SimpleNamespace(
                pos=self.mix_pos[s].permute(0, 2, 3, 1).reshape(g * g, D).contiguous(),
                down_W=mx.down.weight.reshape(mx.down.weight.shape[0], D).t(), down_b=mx.down.bias,
                up_W=mx.up.weight.t(), up_b=mx.up.bias, dw=mx.dw)
            o.ok = o.ok and mx.down.kernel_size == (1, 1)
        return o

    def _embed_rows(self, img, L):
        """Same math as `_embed_conv`, evaluated on `(B*g*g, C)` rows: the stride-16 patch conv and the 1x1
        convs are GEMMs (fp32 accumulation, one bf16 rounding, like the convs), the depthwise conv and the
        mean run on channels-last views. Tables come out row-major with no transposed copies."""
        geo, D, em = self.geo, self.dim, self.em
        b, B = geo.base_patch, img.shape[0]
        g = geo.img // b
        patches = img.view(B, 3, g, b, g, b).permute(0, 2, 4, 1, 3, 5).reshape(B * g * g, 3 * b * b)
        cells = torch.addmm(em.b2, torch.mm(patches, em.W1), em.W2)           # (B*g*g, D), row = b*g*g + gy*g + gx
        if not L.has_coarse:
            return (cells if L.emb_identity else cells.index_select(0, L.emb_idx)) + L.pos
        tabs, c4 = [cells], cells.view(B, g, g, D)
        nchw = c4.permute(0, 3, 1, 2)                                         # channels-last view, no copy
        for s in geo.scales[1:]:
            k, mx = s // b, em.mix[s]
            d = torch.addmm(mx.down_b, (cells.view(B, g * g, D) + mx.pos).view(-1, D), mx.down_W)
            z = F.conv2d(d.view(B, g, g, -1).permute(0, 3, 1, 2), mx.dw.weight, mx.dw.bias, stride=k, groups=mx.dw.groups)
            up = torch.addmm(mx.up_b, z.permute(0, 2, 3, 1).reshape(-1, z.shape[1]), mx.up_W)
            tabs.append(F.avg_pool2d(nchw, k).permute(0, 2, 3, 1).reshape(-1, D) + up)
        return torch.cat(tabs, dim=0).index_select(0, L.emb_idx) + L.pos

    def embed(self, img, L):
        if self.embed_mode == "rows":
            return self._embed_rows(img, L)
        return self._embed_conv(img, L)

    def _embed_conv(self, img, L):
        net, model, geo = self.net, self.model, self.geo
        b, D = geo.base_patch, self.dim
        cells = net.img_embedder.proj2(net.img_embedder.proj1(img))
        B, _, g, _ = cells.shape
        tabs = [cells.flatten(2).transpose(1, 2).reshape(-1, D)]
        if L.has_coarse:
            for s in geo.scales[1:]:
                k, mx = s // b, model.mixers[str(s)]
                d = mx.down(cells + self.mix_pos[s])
                z = F.conv2d(d, mx.dw.weight, mx.dw.bias, stride=k, groups=mx.dw.groups)
                # avg_pool2d on bf16 is bitwise equal to the reference `sub.mean(dim=(2, 3))` (fp32 sum, exact /k^2)
                e = F.avg_pool2d(cells, k) + mx.up(z.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                tabs.append(e.flatten(2).transpose(1, 2).reshape(-1, D))
        table = torch.cat(tabs, dim=0) if len(tabs) > 1 else tabs[0]
        return table.index_select(0, L.emb_idx) + L.pos

    # ------------------------------------------------------------------ fused primitives
    def _norm(self, x, w2, split, add=None, out=None):
        """(optional in-place residual `x += add`) then RMSNorm; rows < split use w2[0], others w2[1]."""
        return ops.rmsnorm_triton(x, w2, split, add, out=out)

    def _attention(self, QKV, blk, m, A, src=None):
        ops.pack_qkv_triton(QKV, m["cos"], m["sin"], blk.qn, blk.kn, m["base"], m["hs"],
                            m["q"], m["k"], m["v"], qmark=m["mark"], src=src)
        for q, k, v, rows in m["chunks"]:
            o = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
            ops.unpack_attn_triton(o, rows, m["rbase"], m["hs"], A)

    def _swiglu(self, H13, G):
        ops.swiglu_triton(H13, out=G)

    # ------------------------------------------------------------------ backbone
    def block0_text(self, txt_rows, B):
        """Block-0 text QKV for a batch: `[QKV(txt rows) (2B*256) | room for one copy of the image rows]`.

        The text rows entering block 0 are the cached preamble output, so their norm1 + QKV GEMM are the
        same at every step; the image-row QKV of block 0 is the same for the cond and uncond halves and is
        written behind them once per forward (see `run_blocks`).
        """
        blk, n = self.blocks[0], txt_rows.shape[0]
        q0 = torch.empty(n + B * self.geo.n_dense, 3 * self.dim, dtype=self.dtype, device=txt_rows.device)
        torch.addmm(blk.bq_t, ops.rmsnorm_triton(txt_rows, blk.n1, n), blk.Wq_t, out=q0[:n])
        return q0

    def run_blocks(self, X, m, q0=None):
        """Runs all double blocks in place on X. Returns (h, y): final image rows and their `norm_final`.

        Rounding points follow the reference under bf16 autocast: every GEMM output is rounded to bf16 and
        each residual is a separate bf16 add (fused into the following norm kernel as `x += pending`).
        """
        R, D = X.shape
        Rt, dt, dev = m["Rt"], X.dtype, X.device
        U = torch.empty_like(X)
        W = torch.empty_like(X)
        QKV = torch.empty(R, 3 * D, dtype=dt, device=dev)
        hid = self.blocks[0].W2_i.shape[0]
        H13 = torch.empty(R, 2 * hid, dtype=dt, device=dev)
        G = torch.empty(R, hid, dtype=dt, device=dev)
        Xi = X[Rt:]
        last = len(self.blocks) - 1
        pend = None  # MLP output of the previous block, not yet added to X (lives in U)
        for i, blk in enumerate(self.blocks):
            if i == 0 and q0 is not None:
                # block 0: text QKV is cached in q0; cond and uncond image rows are identical, so one
                # T-row norm + GEMM serves both (the pack kernel reads through the row map m["src0"])
                T, o = m["T"], m["q0_off"]
                self._norm(X[Rt:Rt + T], blk.n1, 0, out=W[Rt:Rt + T])
                torch.addmm(blk.bq_i, W[Rt:Rt + T], blk.Wq_i, out=q0[o:o + T])
                self._attention(q0, blk, m, U, src=m["src0"])
            else:
                self._norm(X, blk.n1, Rt, add=pend, out=W)                  # X += mlp_prev ; W = norm1(X)
                torch.addmm(blk.bq_t, W[:Rt], blk.Wq_t, out=QKV[:Rt])
                torch.addmm(blk.bq_i, W[Rt:], blk.Wq_i, out=QKV[Rt:])
                self._attention(QKV, blk, m, U)                             # U = attention output
            if i != last:
                torch.addmm(blk.bp_t, U[:Rt], blk.Wp_t, out=W[:Rt])         # W = proj(attn)
                torch.addmm(blk.bp_i, U[Rt:], blk.Wp_i, out=W[Rt:])
                self._norm(X, blk.n2, Rt, add=W, out=U)                     # X += proj ; U = norm2(X)
                torch.mm(U[:Rt], blk.W13_t, out=H13[:Rt])
                torch.mm(U[Rt:], blk.W13_i, out=H13[Rt:])
                self._swiglu(H13, G)
                torch.mm(G[:Rt], blk.W2_t, out=W[:Rt])                      # W = mlp output (pending)
                torch.mm(G[Rt:], blk.W2_i, out=W[Rt:])
                U, W = W, U
                pend = U
            else:  # the text stream after the last attention is never read
                Ui, Wi, H13i, Gi = U[Rt:], W[Rt:], H13[Rt:], G[Rt:]
                torch.addmm(blk.bp_i, Ui, blk.Wp_i, out=Wi)
                self._norm(Xi, blk.n2, 0, add=Wi, out=Ui)
                torch.mm(Ui, blk.W13_i, out=H13i)
                self._swiglu(H13i, Gi)
                torch.mm(Gi, blk.W2_i, out=Wi)
                self._norm(Xi, self.nf, 0, add=Wi, out=Ui)                  # X += mlp ; Ui = norm_final(X)
                return Xi, Ui

    # ------------------------------------------------------------------ pixels
    @staticmethod
    def _prep_refine(rh):
        """Weights of one PixelDiTRefineHead in the layout the fused path consumes."""
        o = SimpleNamespace()
        o.ada_W = torch.cat([b.adaLN[1].weight for b in rh.blocks], dim=0).t()  # both blocks in one GEMM
        o.ada_b = torch.cat([b.adaLN[1].bias for b in rh.blocks], dim=0)
        o.ada_w = rh.blocks[0].adaLN[1].weight.shape[0]
        o.tok_W, o.tok_b = rh.tokenize.weight.t(), rh.tokenize.bias
        o.pos = rh.pos.reshape(rh.grid ** 2, -1).contiguous()
        o.blocks = [SimpleNamespace(
            n1=b.norm1.w, n2=b.norm2.w, qn=b.qn.w, kn=b.kn.w,
            qkv_W=b.qkv.weight.t(), qkv_b=b.qkv.bias, proj_W=b.proj.weight.t(), proj_b=b.proj.bias,
            m1_W=b.mlp[0].weight.t(), m1_b=b.mlp[0].bias, m2_W=b.mlp[2].weight.t(), m2_b=b.mlp[2].bias,
        ) for b in rh.blocks]
        o.nw, o.out_W, o.out_b = rh.norm.w, rh.out.weight.t(), rh.out.bias
        o.ok = (rh.patch == 4 and rh.grid == 4 and rh.pos.shape[-1] == refine_ops.WIDTH
                and rh.blocks[0].heads == refine_ops.HEADS and rh.norm.eps == 1e-6)
        return o

    def _refine_fused(self, s, px, hrows, buf, ts, npix, off):
        """PixelDiTRefineHead + bilinear upsample for the tokens of scale `s`, written into `buf`.

        px (M, 768) bf16 base patches `(y, x, c)`, hrows (M, 1248) bf16 hidden states. Same GEMMs as the
        module (both blocks' adaLN linears merged into one); everything between them runs in the fused
        kernels of `ops.refine`, which keep the module's bf16 / fp32 rounding points.
        """
        rf, M, g = self.rf[s], px.shape[0], 4
        tok_in = px.view(M, g, 4, g, 4, 3).permute(0, 1, 3, 2, 4, 5).reshape(M * g * g, 48)
        ada = torch.addmm(rf.ada_b, F.silu(hrows), rf.ada_W)
        x = torch.addmm(rf.tok_b, tok_in, rf.tok_W)
        y, a = torch.empty_like(x), torch.empty_like(x)
        u, goff = None, 0
        for i, bk in enumerate(rf.blocks):
            a0 = i * rf.ada_w  # adaLN chunk order: shift1, scale1, gate1, shift2, scale2, gate2 (64 each)
            if i == 0:
                refine_ops.rnorm(x, bk.n1, y, pend=1, pos=rf.pos, ada=ada, mod=(a0 + 64, a0))
            else:
                refine_ops.rnorm(x, bk.n1, y, pend=2, u=u, ada=ada, goff=goff, mod=(a0 + 64, a0))
            qkv = torch.addmm(bk.qkv_b, y, bk.qkv_W)
            refine_ops.rattn(qkv, bk.qn, bk.kn, a)
            u = torch.addmm(bk.proj_b, a, bk.proj_W)
            refine_ops.rnorm(x, bk.n2, y, pend=2, u=u, ada=ada, goff=a0 + 128, mod=(a0 + 256, a0 + 192))
            u = torch.addmm(bk.m2_b, F.silu(torch.addmm(bk.m1_b, y, bk.m1_W), inplace=True), bk.m2_W)
            goff = a0 + 320
        refine_ops.rnorm(x, rf.nw, y, pend=2, u=u, ada=ada, goff=goff)
        o = torch.addmm(rf.out_b, y, rf.out_W)
        refine_ops.rout(px, o, buf, ts, npix, off, s, base=self.geo.base_patch)

    def assemble(self, base_out, h, L, m, reps, cfg):
        if self.refine_mode != "fused":
            return self._assemble_module(base_out, h, L, m, reps, cfg)
        geo = self.geo
        b, img, B = geo.base_patch, geo.img, L.B
        npix = B * img * img
        buf = torch.empty(reps, npix, 3, dtype=torch.float32, device=base_out.device)
        off = 0
        for s in geo.scales:
            idx = m["groups"].get(s)
            if idx is None:
                continue
            px = base_out.index_select(0, idx)
            ts = idx.shape[0] // reps
            if s == b:
                buf[:, off:off + ts * b * b] = px.view(reps, ts * b * b, 3)
            else:
                self._refine_fused(s, px, h.index_select(0, idx), buf, ts, npix, off)
            off += ts * s * s
        if self.out_mode == "kernel":  # CFG combine + pixel gather + NCHW write in one pass
            out = torch.empty(B, 3, img, img, dtype=torch.float32, device=buf.device)
            return refine_ops.emit(buf, L.cell, out, cfg, base=b)
        if reps == 2:
            cond, uncond = buf[0], buf[1]
            buf = uncond + (cond - uncond) * cfg
        else:
            buf = buf[0]
        return buf.index_select(0, L.src_map).view(B, img, img, 3).permute(0, 3, 1, 2).contiguous()

    def _assemble_module(self, base_out, h, L, m, reps, cfg):
        """Reference-module refiner path (PyTorch fallback and oracle for the fused path)."""
        geo, model = self.geo, self.model
        b, img, B = geo.base_patch, geo.img, L.B
        pieces = []
        for s in geo.scales:
            idx = m["groups"].get(s)
            if idx is None:
                continue
            px = base_out.index_select(0, idx)
            if s == b:
                pieces.append(px.float().view(reps, -1, 3))
            else:
                p = px.view(-1, b, b, 3).permute(0, 3, 1, 2).float()
                hh = h.index_select(0, idx).float()
                M = p.shape[0]
                up = torch.mm(p.reshape(M * 3, b * b), self.up_mat[s]).view(M, 3, s, s)
                # flash SDPA: the refiner batch size changes at every relayout (no cuDNN plan rebuilds)
                with torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(self._refine_backends):
                    up = up + model.refines[str(s)](p, hh)
                up = up.to(base_out.dtype).permute(0, 2, 3, 1).float()
                pieces.append(up.reshape(reps, -1, 3))
        buf = torch.cat(pieces, dim=1) if len(pieces) > 1 else pieces[0]
        if reps == 2:
            cond, uncond = buf[0], buf[1]
            buf = uncond + (cond - uncond) * cfg
        else:
            buf = buf[0]
        return buf.index_select(0, L.src_map).view(B, img, img, 3).permute(0, 3, 1, 2).contiguous()

    # ------------------------------------------------------------------ full forward
    @torch.no_grad()
    def forward(self, x, txt_rows, L, reps, cfg=1.0, q0=None):
        """x (B,3,H,W); txt_rows (2B*256, D) `[cond | uncond]`; q0 from `block0_text`; returns (B,3,H,W) float32."""
        m = self._maps(L, reps)
        Rt, T, D = m["Rt"], L.T, self.dim
        xi = self.embed(x.to(self.dtype), L)
        X = torch.empty(Rt + reps * T, D, dtype=self.dtype, device=xi.device)
        X[:Rt] = txt_rows[:Rt]
        for r in range(reps):
            X[Rt + r * T: Rt + (r + 1) * T] = xi
        h, y = self.run_blocks(X, m, q0)
        base_out = torch.addmm(self.bf, y, self.Wf)
        return self.assemble(base_out, h, L, m, reps, cfg)
