"""CPU packing invariants; pass --ckpt to compare a real Hopper forward."""
import argparse
import sys
import weakref
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budgetpix.minit2i import layout as ref
from budgetpix.minit2i.fast import FastMiniT2IRunner, layout


def check_layouts():
    geo = ref.Geometry()
    pixels = torch.randint(256, (3, 3, 512, 512), dtype=torch.uint8)
    pixels[0].zero_()
    pyramid = ref.detail_pyramid(pixels, geo)
    for budget in (64, 256, 512, 1024):
        expected = ref.pack(ref.layouts_for_budget(pyramid, geo, budget), geo, "cpu")
        for pooled in (False, True):
            build = layout.layouts_for_pooled_budget if pooled else layout.layouts_for_budget
            packed = layout.pack(build(pyramid, geo, budget), geo, "cpu")
            assert packed.T <= budget * 3
            assert torch.equal(packed.src_map.sort().values, torch.arange(3 * 512**2))
            if not pooled:
                for key, tensor in packed.metadata().items():
                    assert torch.equal(tensor, expected[key]), (budget, key)
            elif budget == 512:
                assert packed.np_n.max() > budget


@torch.no_grad()
def check_forward(ckpt):
    runner = FastMiniT2IRunner(ckpt)
    x = torch.randn(2, 3, 512, 512, device="cuda")
    t = torch.full((2,), 0.5, device="cuda")
    text = torch.randn(2, 256, 1024, device="cuda", dtype=torch.bfloat16)
    mask = torch.ones(2, 256, device="cuda", dtype=torch.bfloat16)
    state = runner.prepare_condition(text, mask, 5.0)
    dense = runner.dense_layout(2)
    assert runner.dense_layout(2) is dense
    runner.predict_x0_cfg(x, t, state, dense, cfg=5.0)
    old_layout = weakref.ref(dense)
    del dense
    runner.dense_layout(1)
    assert old_layout() is None, "the runner retained the previous batch's attention buffers"
    heterogeneous = x.clone()
    heterogeneous[0].zero_()
    pooled = runner.build_layout(heterogeneous, budget=256, pooled=True)
    assert pooled.np_n[0] != pooled.np_n[1]
    for packed in (runner.dense_layout(2), runner.build_layout(x, budget=512), pooled):
        meta = packed.metadata()
        tokens = [[(int(s), int(y), int(col)) for s, (y, col) in zip(sizes, coords) if s]
                  for sizes, coords in zip(meta["sizes"].tolist(), meta["top_left"].tolist())]
        original = ref.pack(tokens, runner.geo, "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cond = runner.model(x, t, text, mask, original)
            null = runner.model(x, t, text, torch.zeros_like(mask), original)
        for cfg, expected in [(1.0, cond), (5.0, null + 5 * (cond - null))]:
            actual = runner.predict_x0_cfg(x, t, state, packed, cfg)
            rmse = (actual.float() - expected.float()).square().mean().sqrt().item()
            print(packed.np_n, cfg, "RMSE", rmse)
            assert rmse < 0.05, rmse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt")
    args = parser.parse_args()
    torch.manual_seed(42)
    check_layouts()
    if args.ckpt:
        check_forward(args.ckpt)
    print("Hopper checks passed")
