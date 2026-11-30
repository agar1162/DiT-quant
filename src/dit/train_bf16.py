"""lerobot-train with BF16 mixed precision: FP32 master weights, gradients and optimizer state; BF16 math.

In lerobot 0.7 the precision comes from `--accelerator.mixed_precision` (default "no" = full FP32); the launcher
passes `--accelerator.mixed_precision=bf16`, so Accelerate autocasts the forward to BF16: matmuls and convolutions
(CLIP towers, DiT attention / MLP, adaLN linears) run in BF16, autocast keeps LayerNorm, softmax and the loss in
FP32, and every update is applied to the FP32 weights. (`policy.use_amp` does not select precision in lerobot 0.7.)

This wrapper also pins torch's default CUDA autocast dtype to bfloat16, so no code path that autocasts without an
explicit dtype can fall back to float16, and refuses to start unless --accelerator.mixed_precision=bf16 is given.
The checkpoints lerobot writes are FP32; src/dit/to_bf16_checkpoint.py turns one into the BF16 model.

usage: python train_bf16.py <lerobot-train arguments, including --accelerator.mixed_precision=bf16>
"""
import sys

import torch

if "--accelerator.mixed_precision=bf16" not in sys.argv:
    raise SystemExit("train_bf16.py: pass --accelerator.mixed_precision=bf16 (lerobot 0.7 trains in FP32 otherwise)")
torch.set_autocast_dtype("cuda", torch.bfloat16)
assert torch.get_autocast_dtype("cuda") == torch.bfloat16
print("train_bf16: BF16 mixed precision (FP32 master weights, BF16 autocast via accelerator.mixed_precision=bf16)",
      flush=True)

import lerobot.scripts.lerobot_train as lt  # noqa: E402

if __name__ == "__main__":
    lt.main()
