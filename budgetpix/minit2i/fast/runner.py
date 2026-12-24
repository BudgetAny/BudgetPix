"""Hopper inference for BudgetPix MiniT2I-L/16."""
from __future__ import annotations

import numpy as np
import torch

from ..layout import all_base_tokens, detail_pyramid
from ..model import load_budgetpix
from .engine import Engine
from .layout import layouts_for_budget, layouts_for_pooled_budget, pack


class FastMiniT2IRunner:
    """One checkpoint per runner. Reuse sequentially across batches."""

    @torch.no_grad()
    def __init__(self, ckpt_path: str, device: str = "cuda"):
        if (torch.device(device).type != "cuda" or not torch.cuda.is_available()
                or torch.cuda.get_device_capability(device) != (9, 0)):
            raise RuntimeError("--hopper requires an NVIDIA Hopper GPU (sm_90) and CUDA-enabled PyTorch")
        self.device = device
        self.model, self.cfg = load_budgetpix(ckpt_path, device="cpu")
        if self.model.geo.img != 512 or self.model.geo.scales != (16, 32, 64):
            raise ValueError("--hopper requires a BudgetPix MiniT2I-L/16 512x512 checkpoint")
        self.model.to(device=device, dtype=torch.bfloat16).requires_grad_(False)
        self.geo = self.model.geo
        self.dtype = torch.bfloat16
        self.engine = Engine(self.model, device)
        self._dense = None

    @torch.no_grad()
    def prepare_condition(self, text: torch.Tensor, mask: torch.Tensor, cfg: float) -> dict:
        text = text.to(device=self.device, dtype=self.dtype)
        mask = mask.to(device=self.device, dtype=self.dtype)
        txt = self.engine.encode_text(text, mask)
        return {
            "txt": txt,
            "q0": self.engine.block0_text(txt, text.shape[0]),
            "B": text.shape[0],
            "cfg": float(cfg),
        }

    def _finish(self, token_lists):
        return self.engine.prepare_layout(pack(token_lists, self.geo, self.device))

    @torch.no_grad()
    def dense_layout(self, batch_size: int):
        # Layouts own the attention work buffers. Keep only the current batch size.
        if self._dense is None or self._dense.B != batch_size:
            self._dense = None  # release the old buffers before allocating the next layout
            self._dense = self._finish([all_base_tokens(self.geo)] * batch_size)
        return self._dense

    @torch.no_grad()
    def build_layout(self, x0: torch.Tensor, *, budget: int, pooled: bool = False):
        u8 = ((x0.float().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8)
        pyr = detail_pyramid(u8, self.geo)
        toks = (
            layouts_for_pooled_budget(pyr, self.geo, budget)
            if pooled
            else layouts_for_budget(pyr, self.geo, budget)
        )
        return self._finish(toks)

    @torch.no_grad()
    def layout_metadata(self, layout) -> dict[str, torch.Tensor]:
        return layout.metadata()

    @torch.no_grad()
    def predict_x0_cond(self, x: torch.Tensor, t: torch.Tensor, cond_state: dict, layout) -> torch.Tensor:
        return self.engine.forward(x, cond_state["txt"], layout, 1, q0=cond_state["q0"])

    @torch.no_grad()
    def predict_x0_cfg(
        self, x: torch.Tensor, t: torch.Tensor, cond_state: dict, layout, cfg: float
    ) -> torch.Tensor:
        if cfg == 1.0:
            return self.engine.forward(x, cond_state["txt"], layout, 1, q0=cond_state["q0"])
        return self.engine.forward(x, cond_state["txt"], layout, 2, float(cfg), q0=cond_state["q0"])

    @torch.no_grad()
    def generate(
        self,
        text: torch.Tensor,
        mask: torch.Tensor,
        noise: torch.Tensor,
        *,
        budget: int | None = None,
        steps: int = 100,
        cfg: float = 5.0,
        pooled: bool = False,
        warmup: int = 5,
        relayout_every: int = 5,
        t_eps: float = 0.05,
        return_last_layout: bool = False,
    ):
        """Return FP32 images and trajectory token counts, optionally the last packed layout."""
        if budget is not None and not self.geo.n_min <= budget <= self.geo.n_dense:
            raise ValueError(f"budget must be in [{self.geo.n_min}, {self.geo.n_dense}]")
        if steps < 1 or warmup < 0 or relayout_every < 1:
            raise ValueError("steps and relayout_every must be positive; warmup must be nonnegative")
        if text.shape != (noise.shape[0], 256, 1024) or mask.shape != text.shape[:2]:
            raise ValueError("expected text [B,256,1024] and mask [B,256] matching the noise batch")
        if noise.shape[1:] != (3, 512, 512) or not noise.shape[0]:
            raise ValueError("expected a non-empty noise batch [B,3,512,512]")
        noise = noise.to(self.device)
        with torch.autocast(device_type=torch.device(self.device).type, enabled=False):
            B = text.shape[0]
            device = noise.device
            ts = torch.linspace(0, 1, steps + 1, device=device)
            adaptive = budget is not None and budget < self.geo.n_dense

            cond_state = self.prepare_condition(text, mask, cfg=cfg)
            layout = self.dense_layout(B)
            x = noise.float().clone()

            trace_mean = []
            trace_min = []
            trace_max = []

            for i in range(steps):
                t = ts[i].expand(B)
                if adaptive and i >= warmup and (i - warmup) % relayout_every == 0:
                    x0_c = self.predict_x0_cond(x, t, cond_state, layout)
                    layout = self.build_layout(x0_c, budget=budget, pooled=pooled)
                n_per = layout.np_n
                trace_mean.append(float(n_per.mean()))
                trace_min.append(float(n_per.min()))
                trace_max.append(float(n_per.max()))
                pred = self.predict_x0_cfg(x, t, cond_state, layout, cfg=cfg)
                v = (pred - x) / (1.0 - ts[i]).clamp_min(t_eps)
                x = x + (ts[i + 1] - ts[i]) * v

            stats = {
                "mean_tokens": float(np.mean(trace_mean)),
                "adaptive_mean_tokens": (
                    float(np.mean(trace_mean[warmup:])) if steps > warmup else float(np.mean(trace_mean))
                ),
                "adaptive_min_tokens": (
                    float(np.min(trace_min[warmup:])) if steps > warmup else float(np.min(trace_min))
                ),
                "adaptive_max_tokens": (
                    float(np.max(trace_max[warmup:])) if steps > warmup else float(np.max(trace_max))
                ),
            }
            if return_last_layout:
                return x, stats, layout
            return x, stats


def load_fast_runner(ckpt: str, *, device: str = "cuda"):
    runner = FastMiniT2IRunner(ckpt, device=device)
    return runner, runner.cfg
