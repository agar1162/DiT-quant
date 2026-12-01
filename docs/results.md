# Multi-Task DiT on LIBERO-Spatial: setup, results and how to read them

Status as of 2026-11-30. Numbers marked *running* are partial; update them when the runs finish. The final comparison (BF16 vs FP8 AWQ+GPTQ vs FP8 + QAFT on the 30k model, seeded) is in "Final 30k comparison" below.

## TL;DR

| Model | LIBERO-Spatial success, 50 / task (500 ep) | same 10 / task (100 ep) |
|---|---|---|
| TRI checkpoint, not fine-tuned (zero-shot) | **0.0%** (0/500) | 0% |
| Fine-tuned DiT, step 2,000 (FP32 ckpt, BF16 autocast) | **59.8%** (299/500) | 62% |
| Fine-tuned DiT, step 18,000 (FP32 ckpt, BF16 autocast) | | 96% |
| **Fine-tuned DiT, step 30,000, final BF16** | **95.2%** (476/500) | 95% |
| Fine-tuned DiT, FP8 AWQ+GPTQ export (`ref_conv` emulation) | | *running*: ~98% after 57/100 |
| Fast-WAM (Wan2.1 video DiT, this repo), for reference | 75.8% (379/500) | 79% |

Per task, 50 / task (t0 to t9):

| Model | t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7 | t8 | t9 |
|---|---|---|---|---|---|---|---|---|---|---|
| TRI zero-shot | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| step 2k | 34 | 31 | 41 | 30 | 28 | 22 | 39 | 13 | 33 | 28 |
| step 30k BF16 | 45 | 48 | 50 | 47 | 46 | 48 | 49 | 45 | 50 | 48 |

Chart: `figures/dit_spatial_before_after.png` (left: overall success per stage with 95% intervals; right: 30k BF16 vs FP8 RTN per task, paired; `dit/eval/plot_progress.py`).

## What was trained

- **Starting checkpoint:** `TRI-ML/multitask-dit-robosuite-wrist-diffusion-064000` (LeRobot `multi_task_dit`, 249.8M parameters: CLIP ViT-B/16 vision + CLIP text encoders, a 6-layer DiT with adaLN, DDPM with 100 denoising steps).
  - Loaded through atlas-torchao's `load_policy`, which repairs misplaced CLIP checkpoint keys or refuses. On lerobot 0.7.0 / transformers 5.22.2 there was nothing to repair (`checkpoint_key_repair.json`: 0 keys remapped).
- **What TRI's checkpoint was trained on** (its README, and `TRI-ML/PretrainFinetune` metadata):
  - 3 robosuite tasks: "lift the red cube off the table", "pick the coke can and place it in the bin", "pick up the square nut and place it on the square peg"
  - 600 episodes / 63,027 frames, agentview + wrist cameras at 84×84
  - 32-dimensional state (`s0..s31`), 7-dimensional actions, 20 Hz
  - 64k of 100k planned steps, batch 64
  - TRI's own result: 95.6% on those 3 tasks
- **Fine-tuning data:** this repo's local LIBERO-Spatial copy (`/scratch/agarcia05/data/LIBERO-fastwam/lerobot_v30/libero_spatial_no_noops_lerobot`)
  - 434 episodes, 10 tasks, 20 fps, 512×512 cameras, 8-dimensional state
  - Copied with the state zero-padded to 32 (`dit/finetune/make_padded_dataset.py`) to `$HF_HOME/lerobot/local/libero_spatial_pad32`. The 8 real values come first; padded dims get stats min −1 / max 1 so they normalize to 0.
  - 5 episodes held out (24, 27, 234, 310, 423: the 5 test episodes atlas-torchao's `eval_policy.py` picks with seed 0), so **429 episodes / 52,681 frames** were trained on (`runs/dit_spatial/episode_split.json`).
- **Training:** `scripts/train.sh` → `lerobot-train` (lerobot 0.7.0) through `dit/finetune/train_bf16.py`
  - 30,000 steps, batch 64 (~1.9M samples, ~36 passes over the data)
  - lr 1e-4 with the vision encoder at 0.1×, decayed by the checkpoint's scheduler to ~0 at 30k
  - BF16 mixed precision (`--accelerator.mixed_precision=bf16`: FP32 master weights, BF16 math)
  - ~0.27 s/step on an RTX PRO 6000, ~2.3 h
  - Loss: 0.21 → 0.053 (1k) → 0.035 (10k) → 0.019 (20k) → 0.014 (30k)
  - Checkpoints every 2k steps in `runs/dit_spatial/train/checkpoints/`. The final model is converted to pure BF16 in `runs/dit_spatial/train/final_bf16` (`dit/finetune/to_bf16_checkpoint.py`).
- **Why 30,000 steps:** not tuned. It was a round default chosen from LeRobot's guidance (">30k steps" for a single task) and TRI's 100k, and it fit an overnight run once the smoke test measured the speed. No learning-curve study was done before choosing it. The 2k and 18k checkpoints are the only intermediate ones evaluated so far.

## How it is evaluated

`dit/eval/eval_libero.py` (the LIBERO protocol of Fast-WAM's official eval):
- LIBERO's standard initial states per task; trial *k* of a task always uses initial state *k*
- env seed 42; 30 no-op settle steps; 400-step limit for Spatial
- both cameras rotated 180° (dataset convention); state = end-effector position + axis-angle + 2 gripper joints, zero-padded to 32
- the policy's own observation history (2 frames) and action chunking (16 of 24 predicted actions executed)
- DDPM with 100 denoising steps
- **Success = LIBERO's own goal check.** LIBERO's `step()` sets `done = self._check_success()` (`bddl_base_domain.py:807`), which evaluates the task's BDDL goal (task 4: `(On akita_black_bowl_1 plate_1)`). Time-outs never count as success.
- Videos: two per task in each `evals/*/videos/`.

Because trial *k* always uses the same initial state, **the first 10 trials of a 50-per-task run are exactly the episodes of a 10-per-task run**. That's how the "same 10 / task" column above was computed without rerunning.

**What the eval does and does not show:** the model is trained on demonstrations of these same 10 tasks and evaluated on them, from LIBERO's benchmark initial states. That is the standard LIBERO protocol (OpenVLA, π0 and LeRobot's own DiT results use it). It measures **in-distribution** performance on the tasks, not generalization to unseen tasks.

**Are the evaluation starts copies of the training starts? No** (`dit/eval/check_init_overlap.py`, `evals/init_state_overlap.json`). For every task, the 50 benchmark initial states were rendered and compared with the first frame of every training demonstration of that task (same orientation, 128×128, pixel MSE), and the robot's initial joint angles were compared the same way:

| Same task | Image distance (median MSE) | Joint distance (median, rad) |
|---|---|---|
| training demo → nearest *other* training demo | 0.0025 | 0.015 |
| **evaluation start → nearest training demo** | **0.0060** | **0.039** |

- In every task, the evaluation starts sit further from the training demos than the demos sit from each other.
- **0 of 500** evaluation states come closer to a training start than the closest pair of training starts.
- The joint angles are not affected by rendering differences (simulator render vs the dataset's compressed video) and show the same pattern.

So the success rate is not from replaying memorized demonstrations: every evaluation episode starts from a configuration the model was not trained on.

**Per-episode seeds (2026-11-30 runs):** `--episode-seed S` seeds the policy's diffusion noise with S + 1000·task + trial before each episode, so two models evaluated with the same S see the same noise in every episode (paired comparisons), and the result does not depend on how the run is sharded (`scripts/eval_sharded.sh`, 5 parallel shards).

### Sanity checks done on the 95%
- Success is LIBERO's goal predicate (above), not a time-out or a proxy.
- Rollout videos match: successes end with the bowl on the plate; failures end with the bowl left in place (e.g. task 4 trial 0: the arm hovers over the plate empty, with the bowl still in the drawer).
- The same harness gives 0% for the TRI checkpoint and 75.8% for Fast-WAM, so it does not pass everything.
- The 2k-step checkpoint is much lower (59.8%) than 30k (95.2%), as expected for a model still learning.
- At the same training length, task 4 is comparable to Loren's SmolVLA: **28/50 (56%) at 2k steps vs his 58% (BF16) at 2k steps**.

## Why the zero-shot baseline is 0%

0/500 is real: all 500 episodes ran the full 400 steps, the right checkpoint was loaded, and no errors occurred. In the videos the arm moves at once but swings off to the side and up, away from every object; the wrist camera ends up facing the wall or the table edge. It never attempts the task and misses.

Several mismatches, roughly in order of how much they likely matter:
1. **New tasks and scenes.** TRI's model knows 3 plain robosuite tasks (cube, can, nut). LIBERO-Spatial is "black bowl → plate" in kitchen scenes with a cabinet, drawers and a stove: objects and instructions it has never seen.
2. **Robot-state layout ("padding").** TRI's state is 32 unnamed numbers; LIBERO's is 8 (end-effector position, rotation, 2 gripper fingers). Putting LIBERO's 8 into the first 8 slots with zeros elsewhere feeds the model numbers that mean something else than what it learned.
3. **Normalization.** The as-is checkpoint scales inputs and outputs with statistics measured on TRI's data, so LIBERO's state and actions are scaled wrongly on the way in and out.
4. **Cameras.** TRI trained on 84×84 images; LIBERO renders at 256×256 (and the dataset at 512×512), with different viewpoints.

The arm flying away from the scene fits 2 and 3 (acting on inputs it does not understand). The factors were not separated experimentally, so "it's the padding" alone is not a supported claim.

**Is it a fair baseline?** It is a fair *zero-shot* baseline ("TRI's model as-is on LIBERO") and should be labelled that way. It is not "the model's ability before fine-tuning with the inputs set up correctly." Fairer options:
- **A. Step-0 baseline:** same TRI weights with LIBERO's normalization statistics (exactly the model at the start of fine-tuning). Removes the "wrong units" objection; probably still near 0%. Not run yet.
- **B. Learning curve:** saved checkpoints (2k done: 59.8%; 4k to 28k available).
- **C. A DiT already trained on LIBERO** (the same kind of starting point as Loren's `smolvla_libero`, 38% on task 4), e.g. a community LIBERO Multi-Task DiT.
- **D. The same DiT trained from scratch** on LIBERO-Spatial, to measure how much TRI's pre-training helps.

## Why it still does so well after fine-tuning

- **Fine-tuning removes the mismatches.**
  - The normalizer switches to LIBERO's statistics before training starts.
  - The model's input layer learns what the 8 state values mean in their slots; the 24 zero slots contribute nothing.
  - 429 demonstrations of exactly these 10 tasks and scenes, seen ~36 times each, teach the tasks.
- **The useful parts transfer from pre-training.**
  - LIBERO is built on robosuite: the same Franka arm, the same kind of 7-number end-effector action, the same 20 Hz control. So the model already knows how to move this arm smoothly and how to grasp.
  - TRI's tasks are pick-and-place, like LIBERO-Spatial.
  - The CLIP encoders were pre-trained on internet images and text, so "black bowl", "plate" and "drawer" are visual and language concepts they already represent.
- **The eval is in-distribution:** the same 10 tasks and scenes as training.
- **The learning curve fits this:** 0% → 59.8% after only 2k steps (~2.4 passes over the data) → 95% at 30k. The fast early jump suggests the pre-trained "how to move and grasp" prior does much of the work and fine-tuning mostly teaches which object and where. That is an interpretation, not a measurement; option D above would test it.

One-line version: *"Zero-shot it fails because the inputs and tasks are unfamiliar, but it already knows how to control this arm and grasp, so fine-tuning on LIBERO demos adapts it quickly: about 60% after 2k steps, 95% after 30k."*

## Comparison with Loren's SmolVLA flow

| | This DiT | Loren's SmolVLA |
|---|---|---|
| Starting point | robosuite-pretrained, never saw LIBERO (0% zero-shot) | `smolvla_libero`, already LIBERO-capable (38% on task 4) |
| Fine-tune | 30k steps on all 10 Spatial tasks | 2k steps on all 10 Spatial tasks |
| Reported | whole-suite average (95.2%) | task 4 case study (58% BF16) |
| Eval | `dit/eval/eval_libero.py`, env seed 42 | his harness, noise seeds 7 and 8, 50 / task |
| Task 4 at 2k steps | 56% | 58% |

One sign the two eval harnesses differ: his chart calls task 5 a "simulator problem" (≤10/50 for SmolVLA before and after fine-tuning). This DiT gets 48/50 on task 5 at 30k steps (22/50 at 2k). Running both models through one harness would settle it.

## Final 30k comparison (2026-11-30): BF16 vs FP8 AWQ+GPTQ vs FP8 + QAFT

All rows: the 30k model, LIBERO-Spatial 50 / task, **the same per-episode seeds (S = 0)**, FP8 rows in `native_fp8` (same FP8 codes and scales as the chip, matmuls on FP8 tensor cores).

| Row | What | LIBERO success (500 ep) | Action MSE vs ground truth (200 held-out frames) | Action change vs its BF16 (rel L2) |
|---|---|---|---|---|
| BF16 | `runs/dit_spatial/train/final_bf16` | **96.8%** (484) | 0.0227 | – |
| FP8 RTN (plain round-to-nearest, no AWQ/GPTQ) | `runs/dit30k/rtn/export` | **96.8%** (484) | 0.0221 | 6.8% (cosine 0.9977) |
| FP8 AWQ+GPTQ | `runs/dit30k/awq/awq_gptq_export`: AWQ now actually applied (see below) + GPTQ | **96.4%** (482) | 0.0225 | 5.8% (cosine 0.9983) |
| **Chip-exact** (FP8 GPTQ export, every action chunk on the chip executor) | `evals/dit30k_chip_exact_seed0_50trials`: `--chip` (see "Chip-exact work") | **96.0%** (480) | – | – |
| FP8 + QAFT | Loren's QAFT, 1,000 steps from the 30k model | **95.8%** (479) | 0.0220 | 7.2% vs the QAFT model's own BF16 |
| control | the same 1,000 steps, BF16, no FP8 | 95.6% (478) | – | – |

Per task (t0..t9, of 50):

| Row | t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7 | t8 | t9 |
|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 50 | 48 | 50 | 48 | 47 | 47 | 49 | 49 | 49 | 47 |
| FP8 RTN | 49 | 49 | 48 | 50 | 46 | 49 | 49 | 46 | 49 | 49 |
| chip-exact | 50 | 46 | 49 | 49 | 49 | 46 | 50 | 44 | 49 | 48 |
| FP8 AWQ+GPTQ | 49 | 48 | 50 | 49 | 46 | 46 | 50 | 47 | 49 | 48 |
| FP8 + QAFT | 49 | 48 | 49 | 48 | 47 | 48 | 49 | 48 | 47 | 46 |
| control | 50 | 49 | 49 | 49 | 47 | 42 | 48 | 47 | 49 | 48 |

**Paired tests** (same task, trial and noise seed; exact McNemar on the episodes where the two rows disagree):

| Comparison | Only A succeeded | Only B succeeded | p |
|---|---|---|---|
| BF16 vs FP8 RTN | 10 | 10 | 1.00 |
| BF16 vs chip-exact | 17 | 13 | 0.58 |
| FP8 (GPTQ emulation, RTN row) vs chip-exact | 16 | 12 | 0.57 |
| FP8 RTN vs FP8 AWQ+GPTQ | 12 | 10 | 0.83 |
| BF16 vs FP8 AWQ+GPTQ | 11 | 9 | 0.82 |
| BF16 vs FP8 + QAFT | 13 | 8 | 0.38 |
| FP8 AWQ+GPTQ vs FP8 + QAFT | 14 | 11 | 0.69 |
| control vs FP8 + QAFT | 14 | 15 | 1.00 |

Each rate's 95% interval is about ±1.6 points.

**Reading:**
- **On the chip's exact arithmetic the policy still succeeds 96.0% of the time** (480/500). That's within noise of BF16 (p = 0.58) and of the FP8 emulations. All 3,828 action chunks of the 500 episodes were computed by the chip executor (encode_vision ×4, encode_text, modulate, 100× step per chunk; each phase verified 0 mismatches vs atlascc's reference), at 9.5 s per chunk with 5 evals sharing one GPU. The model is the FP8 GPTQ export the phases were compiled from (AWQ was a no-op in it).
- **Even plain round-to-nearest FP8 costs nothing measurable** (96.8% = BF16, p = 1.00). AWQ+GPTQ keeps the actions closer to BF16 (5.8% vs 6.8% change), which is what it optimizes, but that does not translate into task success.
- On the 30k model, **FP8 with AWQ+GPTQ costs nothing measurable**: −0.4 points, p = 0.82. Its actions differ from BF16's by ~6% (relative L2), but they are as close to the demonstrations as BF16's (MSE 0.0225 vs 0.0227).
- **QAFT is not distinguishable** from AWQ+GPTQ, from BF16, or from the same training without FP8. There is no PTQ loss here for it to recover.
- The expected "PTQ hurts, QAFT recovers" pattern does not appear at 30k. A 96.8% model sits near the ceiling of this benchmark, where small numerical changes rarely flip an episode.

### AWQ on the DiT (atlas-torchao branch `dit-awq-folds`, not committed)
Before this, atlas-torchao's AWQ applied **nothing** to the DiT: its fold map only knows Llama/Gemma layer names (`input_layernorm`, `post_attention_layernorm`, …), so every earlier "AWQ+GPTQ" export was GPTQ only (export record `weights: {"gptq": 179}`, `awq_folded: []`). New opt-in parameter `gptq_awq:...,folds=dit` (default unchanged, so existing recipe names keep their meaning) adds:
- **CLIP vision and text layers:** `layer_norm1 → q/k/v_proj`, `layer_norm2 → fc1`, folding 1/s into the LayerNorm's weight **and bias**.
- **DiT blocks (AdaLN-Zero):** the consumer input is `LN(x)·(1+scale)+shift`, with shift/scale chunks of the `adaLN_modulation` Linear. 1/s is folded into those rows: `W/s`, shift bias `b/s`, scale bias `b/s + 1/s − 1`, which is exact in real arithmetic. Consumers: `attn.qkv_proj` and `mlp.0`.
- Every fold is verified on calibration data before use (atlas-torchao's existing self-check, plus a new one for the adaLN form).

Checks: all **60 groups fold, none refused**; the folded model before quantization gives the same actions as the original to **relative L2 1.3e-7** (FP32 rounding; `dit/quantize/check_awq_folds.py`, `runs/dit30k/awq/fold_check_fp32.json`). The 30k export uses AWQ+GPTQ on 108 layers and GPTQ on the 71 with nothing to fold into (attention out_proj, MLP fc2, adaLN itself).

### QAFT (Loren's `qaft` repo, branch `dit` in `/scratch/agarcia05/projects/qaft`, not committed)
Loren's flow unchanged in method: the forward pass sees the exact FP8 casts of the export (straight-through gradients), FP32 master weights, activation scales pinned from a calibration export (his recipe + `keep_bf16:rule=input_conv` so the model stays compilable), 1,000 steps at LR 1e-5 (his sweep's pick), 50 warmup, batch 64, seed 1000. DiT port: `qaft/dtype.py` (the DiT's evaluation dtypes), `qaft/recipe.py`, `qaft/export.py`, `tests/qaft/check_parity_dit.py`. **Step-0 gate:** before training, the QAFT model gives byte-identical outputs to the calibration export, both as evaluated and as training sees it (`runs/dit30k/qaft/parity_step0.json`).

## Quantization (FP8), earlier runs

- **Export:** `runs/dit_spatial/ptq/atlas_v1_awq_tile_static_keepconv/export`, atlas-torchao `6400f12`
  - Recipe `atlas_v1_awq_tile_static+keep_bf16:rule=input_conv`: AWQ + GPTQ (`actorder`), per-32-channel weight scales, static activation scales
  - 32 calibration frames from training episodes
  - 209 FP8 sites; the CLIP patch-embedding conv is kept BF16 (policy status `host`)
  - AWQ folded nothing (`awq_folded: []`); GPTQ did the work, as atlas-torchao's docs report for TRI's DiT
- **Offline action error, 8 held-out frames:** FP8 `ref_conv` differs from BF16 by 9.6% relative L2 (cosine 0.995), with no loss against the true actions (MSE 0.0245 vs BF16 0.0266). `native_fp8` (same codes, FP8 tensor cores) gives 9.8% at ~3× the speed. The 200-frame run (`ptq_accuracy.json`, BF16 / `ref_conv` / chip arithmetic) is still running.
- **LIBERO with the FP8 model** (`ref_conv`, 10 / task): *running*, ~98% so far vs 95% BF16 on the same episodes. So far quantization costs nothing measurable.

## Chip-exact work (atlascc + GPU executor)

**Goal:** run the policy on the GPU with exactly the chip's arithmetic. atlascc's compiled plan decides where each operation runs (MXU, VPU or host) and atlascc's own reference checker defines the correct result of every node; the GPU executor computes each node in that unit's arithmetic (npu_model `b97b2f5` MXU/VPU models, atlascc's host math) and must match the reference with **0 mismatched values**. Only numerics are modeled (no timing or memory).

The DiT runs as four phases per action chunk:
- `encode_vision` ×4 (2 cameras × 2 frames)
- `encode_text` ×1
- `modulate` ×1 (adaLN rows for all 100 steps)
- `step` ×100 (one denoising step each)

Host glue between phases (image resize and the BF16 patch conv, token lookup, concat, DDPM update) runs in PyTorch.

atlascc-20261128 refused all original phases on compiler gaps (Nicolas Reed is fixing them). The rewritten phases (`dit/compile/capture_phases.py`) compute bit-identical outputs to the original model on every capture case.

| Phase | atlascc | GPU chip executor: 0 mismatches vs atlascc's reference | Per call (CUDA graph) |
|---|---|---|---|
| `step` | reference passes; link 800 B over the host budget | 659 nodes, 24.7M values | 17 ms |
| `modulate` | **PACKAGED** | 281 nodes, 105.5M values | 48 ms |
| `encode_vision` | **PACKAGED** | 1,249 nodes, 255.9M values | 102 ms |
| `encode_text` | compiles (both builds); the reference checker refuses 24 promoted F32 multiplies (a checker gap), evaluated as the plan places them (host F32 multiply, `ref_dump.py --dictate`) | 1,573 nodes, 78.0M values | 107 ms |

**Full action chunk, every phase on the chip executor** (`verify_chunk.sh`, CUDA graphs): every recorded call inside a real 100-step chunk (`encode_vision` ×2, `encode_text`, `modulate`, `step` ×5) matches atlascc's reference on exactly the inputs the loop produced, **0 mismatches**. **5.6 s per chunk** on a loaded machine, down from ~20 min at first.

Speed came from:
- Loren's newest `fx_executor` (`exec/numerics-edge`): CUDA kernels and fused GPU host layer norm/softmax that are bit-identical to atlascc's CPU definition
- single-threaded CPU host ops
- CUDA-graph replay (Loren's `PhaseRunner`)

Every step was re-verified at 0 mismatches. No LIBERO episode has been run on the chip executor yet.

**What the encode rewrites work around:**
- atlascc has no convolution (patch embed on the host)
- the 1M-instruction region bound (per image, MLP in 2 chunks)
- the VPU's admitted BF16 operand range (the text GELU multiply in FP32)
- a compiler bug that merges identical constants across layers and then fails its own check (per-layer reshapes / chunk sizes)

All are reported to, or being reported to, Nicolas.
