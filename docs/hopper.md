# MiniT2I-L/16 on Hopper

This opt-in path targets the released 512 × 512 BudgetPix checkpoint on a CUDA
sm_90 GPU. Follow the [normal setup](../README.md#-usage), including the
MiniT2I checkout. Use a CUDA-enabled PyTorch installation with matching Triton
and a working `ptxas`. Check `requirements-hopper.txt` before adding packages to
a vendor container. Tested on GH200 with Python 3.12, PyTorch 2.15.0a0 (NVIDIA
26.10), CUDA 13.4 and Triton 3.8. Avocado was used to develop the kernels. The
sampler runs independently of Avocado.

```bash
export MINIT2I_ROOT=$PWD/upstream/minit2i-torch
ckpt=checkpoints/budgetpix_minit2i_l_512.pt
python -m budgetpix.minit2i.sample --ckpt "$ckpt" --hopper --budget 512 \
    --prompts 'A red fox in snow' --out samples.png --benchmark-runs 5
python -m budgetpix.minit2i.sample --ckpt "$ckpt" --hopper --budget 512 --pooled \
    --prompts 'A red fox in snow' 'A wooden sailboat' --out samples-pooled.png
```

Budget is an integer in [64, 1024]. The default is dense. Fixed layouts cap
each image independently. Pooled layouts cap the batch total at batch size
times budget; changing batch composition can change the result. The default
100 Euler steps, guidance 5, five dense warm-up steps and five-step layout
refresh interval are preserved. The text preamble and the first block's text
projections are cached. Linear layers operate on packed rows; joint attention
uses masked 128-token buckets with 52 channels padded to 64 and the original
attention scale. BF16 rounding and reduction order can change images.

```python
from budgetpix.minit2i.fast import load_fast_runner

runner, config = load_fast_runner(ckpt)
# text [B,256,1024], mask [B,256]; noise [B,3,512,512] scaled by config['noise_scale']
images, stats = runner.generate(text, mask, noise, budget=512, pooled=True)
```

The runner reuses dense attention buffers for the current batch size only.
Switching batch sizes releases the runner's reference to the previous layout.
If you request `return_last_layout=True`, the returned layout keeps its own
buffers alive until you release it.

## Check the result

`bash tests/run_cpu.sh` checks tiling, budget constraints and agreement with the
reference layout. `python tests/test_hopper.py --ckpt "$ckpt"` also compares the
conditional and guided predictions with the BF16 reference on identical layouts.
It checks one forward per case; long trajectories can diverge further.

`--benchmark-runs N` discards one full call, synchronizes CUDA at each boundary
and reports median wall time per image and peak PyTorch allocation. It excludes
loading, text encoding and PNG output. Use an idle GPU. The first command above
measured **1.2454 s/image, 2.63 GiB** at batch 1 on GH200. This is a repeated
single-input smoke measurement. Omit `--hopper` to time the standard CLI, which
loads the checkpoint in its original precision.
