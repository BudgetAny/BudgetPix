"""Pack the reference quadtree in image-major order, including pooled budgets."""
import math

import numpy as np
import torch

from ..layout import _as_numpy, _count, _leaf_masks, _morton


def _token_arrays(masks, geo):
    """Vectorised `_tokens` for the whole batch: packed (sizes, y, x, batch id, n_per) arrays in exactly the
    order `[_tokens(masks, i, geo) for i in range(B)]` would produce (image-major; coarse to fine;
    row-major for the coarsest scale, Morton order within the parent otherwise)."""
    B = next(iter(masks.values())).shape[0]
    bs, ds, ks, ss, ys, xs = [], [], [], [], [], []
    for depth, s in enumerate(reversed(geo.scales)):
        b, r, c = np.nonzero(masks[s])
        if len(b) == 0:
            continue
        key = _morton(r, c, depth - 1) if depth > 0 else r * masks[s].shape[2] + c
        bs.append(b); ds.append(np.full(len(b), depth, dtype=np.int64)); ks.append(key)
        ss.append(np.full(len(b), s, dtype=np.int64)); ys.append(r * s); xs.append(c * s)
    b, d, k = np.concatenate(bs), np.concatenate(ds), np.concatenate(ks)
    order = np.lexsort((k, d, b))
    b = b[order].astype(np.int64)
    return (np.concatenate(ss)[order], np.concatenate(ys)[order].astype(np.int64),
            np.concatenate(xs)[order].astype(np.int64), b, np.bincount(b, minlength=B).astype(np.int64))


def layouts_for_budget(pyr, geo, budget, iters=24):
    """Per-image layouts with the largest token count that does not exceed `budget`."""
    if budget < geo.n_min:
        raise ValueError(f"budget {budget} is below the coarsest layout ({geo.n_min} tokens)")
    maps = _as_numpy(pyr)
    B = next(iter(maps.values())).shape[0]
    span = math.log2(geo.entropy_bins) + max(geo.thresholds)
    lo, hi = np.full(B, -span), np.full(B, span)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        too_many = _count(maps, mid, geo) > budget
        lo, hi = np.where(too_many, mid, lo), np.where(too_many, hi, mid)
    masks = _leaf_masks(maps, hi, geo)
    return _token_arrays(masks, geo)


def layouts_for_pooled_budget(pyr, geo, mean_budget, iters=24):
    """App. D.9 pooled budget: one shared offset per batch so batch mean tokens <= mean_budget."""
    if mean_budget < geo.n_min:
        raise ValueError(f"mean_budget {mean_budget} is below coarsest layout ({geo.n_min})")
    maps = _as_numpy(pyr)
    B = next(iter(maps.values())).shape[0]
    target_total = int(mean_budget) * B
    span = math.log2(geo.entropy_bins) + max(geo.thresholds)
    lo, hi = -span, span
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if int(_count(maps, np.full(B, mid, dtype=np.float64), geo).sum()) > target_total:
            lo = mid
        else:
            hi = mid
    masks = _leaf_masks(maps, np.full(B, hi, dtype=np.float64), geo)
    return _token_arrays(masks, geo)


class PackedLayout:
    """Zero-padding packed layout: every tensor is indexed by packed token id (image-major order).

    np_*      : CPU copies (sizes, y, x, batch id, n_per) used for metadata and index construction
    coords    : (T, 2) float32 token centres in base-patch units (same values as the reference `pack`)
    emb_idx   : (T,) row of the per-scale embedding table `[E16 | E32 | E64]`
    groups    : {scale: (T_s,) packed token ids of that scale}
    cell      : (2, B, g, g) int32 per base cell: pixel-buffer offset of its token and log2(token size);
                the pixel buffer is `[px16 | px32 | px64]` (channel-last). `src_map` is the lazy per-pixel form.
    """

    def __init__(self, tokens, geo, device):
        b, img = geo.base_patch, geo.img
        if isinstance(tokens, tuple):  # packed arrays from `_token_arrays`
            s_, y_, x_, tok_b, n_per = tokens
            B = len(n_per)
        else:  # list of per-image `(size, y, x)` lists
            B = len(tokens)
            arrs = [np.asarray(t, dtype=np.int64).reshape(-1, 3) for t in tokens]
            n_per = np.array([len(a) for a in arrs], dtype=np.int64)
            a = np.concatenate(arrs, axis=0)
            s_, y_, x_ = a[:, 0], a[:, 1], a[:, 2]
            tok_b = np.repeat(np.arange(B, dtype=np.int64), n_per)
        a = s_
        start = np.concatenate([[0], np.cumsum(n_per)]).astype(np.int64)
        k = s_ / b
        coords = np.stack([(y_ / b) + (k - 1) / 2.0, (x_ / b) + (k - 1) / 2.0], axis=1).astype(np.float32)

        emb_idx = np.zeros(len(a), dtype=np.int64)
        off = 0
        for s in geo.scales:
            g = img // s
            m = s_ == s
            emb_idx[m] = off + tok_b[m] * (g * g) + (y_[m] // s) * g + (x_[m] // s)
            off += B * g * g

        self.geo, self.device, self.B, self.T = geo, device, B, int(len(a))
        self.np_sizes, self.np_y, self.np_x, self.np_b, self.np_n, self.np_start = s_, y_, x_, tok_b, n_per, start
        self.equal = bool(n_per.min() == n_per.max())
        self.has_coarse = bool((s_ != b).any())
        self.coords = torch.from_numpy(coords).to(device)
        self.emb_idx = torch.from_numpy(emb_idx).to(device)
        self.emb_identity = bool(np.array_equal(emb_idx, np.arange(len(emb_idx))))  # dense layout: no gather

        # Pixel buffer order: scales ascending, tokens of a scale in packed order, s*s pixels each.
        # `cell` (2, B, g, g) int32: for every base cell, the buffer offset of its token's first pixel and
        # log2(token size). Tokens are scale-aligned, so pixel (y, x) of the image lives at
        # offset + (y % s) * s + (x % s); this replaces a per-pixel index map.
        self.groups, self._np_groups = {}, {}
        g = img // b
        cell = np.zeros((2, B, g, g), dtype=np.int32)
        off = 0
        for s in geo.scales:
            idx_np = np.nonzero(s_ == s)[0]
            if len(idx_np) == 0:
                continue
            self.groups[s] = torch.from_numpy(idx_np).to(device)
            self._np_groups[s] = (idx_np, off)
            k, n = s // b, len(idx_np)
            tok_off = off + np.arange(n, dtype=np.int64) * (s * s)
            bb, gy, gx = tok_b[idx_np], y_[idx_np] // b, x_[idx_np] // b
            for dy in range(k):
                for dx in range(k):
                    cell[0, bb, gy + dy, gx + dx] = tok_off
                    cell[1, bb, gy + dy, gx + dx] = s.bit_length() - 1
            off += n * s * s
        assert off == B * img * img, "layout does not tile the image"
        self.cell = torch.from_numpy(cell).to(device)
        self._src_map = None
        self.cache = {}

    @property
    def src_map(self):
        """(B*img*img,) int64 pixel -> buffer index map (only the PyTorch fallback tail needs it)."""
        if self._src_map is None:
            img, dev = self.geo.img, self.device
            src_map = torch.empty(self.B * img * img, dtype=torch.long, device=dev)
            for s, (idx_np, off) in self._np_groups.items():
                tb, ty, tx = (torch.from_numpy(a[idx_np]).to(dev) for a in (self.np_b, self.np_y, self.np_x))
                o = torch.arange(s, device=dev)
                dst = (tb * (img * img) + ty * img + tx)[:, None, None] + o[:, None] * img + o[None, :]
                src_map[dst.reshape(-1)] = torch.arange(off, off + dst.numel(), device=dev)
            self._src_map = src_map
        return self._src_map

    def attn_maps(self, reps, txt_len):
        """Row maps between the `[txt rows | img rows]` matrix and the joint attention layout (numpy)."""
        B, T = self.B, self.T
        S = reps * B
        seq_len = txt_len + self.np_n[np.arange(S) % B]
        cu = np.concatenate([[0], np.cumsum(seq_len)]).astype(np.int64)
        s_t = np.repeat(np.arange(S, dtype=np.int64), txt_len)
        p_t = np.tile(np.arange(txt_len, dtype=np.int64), S)
        pos_in = np.arange(T, dtype=np.int64) - self.np_start[self.np_b]
        s_i = (np.arange(reps, dtype=np.int64)[:, None] * B + self.np_b[None, :]).reshape(-1)
        p_i = np.tile(txt_len + pos_in, reps)
        s_all, p_all = np.concatenate([s_t, s_i]), np.concatenate([p_t, p_i])
        return {"S": S, "cu": cu, "jrow": cu[s_all] + p_all, "seq": s_all, "pos": p_all,
                "max_len": int(seq_len.max()), "n_joint": int(cu[-1])}

    def metadata(self, multiple=64):
        B = self.B
        N = int(math.ceil(int(self.np_n.max()) / multiple) * multiple)
        sizes = torch.zeros(B, N, dtype=torch.long)
        tl = torch.zeros(B, N, 2, dtype=torch.long)
        valid = torch.zeros(B, N, dtype=torch.bool)
        pos = torch.from_numpy(np.arange(self.T, dtype=np.int64) - self.np_start[self.np_b])
        bb = torch.from_numpy(self.np_b)
        sizes[bb, pos] = torch.from_numpy(self.np_sizes)
        tl[bb, pos, 0] = torch.from_numpy(self.np_y)
        tl[bb, pos, 1] = torch.from_numpy(self.np_x)
        valid[bb, pos] = True
        d = self.device
        return {"sizes": sizes.to(d), "top_left": tl.to(d), "valid": valid.to(d),
                "n_per": torch.from_numpy(self.np_n.copy()).to(d)}


def pack(token_lists, geo, device):
    return PackedLayout(token_lists, geo, device)
