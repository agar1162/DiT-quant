"""Closed-loop LIBERO evaluation (success rate) of the Multi-Task DiT: BF16 checkpoint, FP8 export, or chip-exact.

Observation / action handling (dit/eval/libero_io.py): render at 256x256, both cameras rotated 180 deg, LIBERO's fixed
init states, env seed 42, 30 no-op settle steps, step limits per suite; success = LIBERO's own goal check. LeRobot's
select_action is called every env step (it keeps the 2-frame observation history and replans every n_action_steps).

    python dit/eval/eval_libero.py --ckpt CKPT_DIR ...                  # BF16 (dit/eval/policy.py)
    python dit/eval/eval_libero.py --export EXPORT_DIR ...              # FP8 export (ref_conv or --fp8-mode native)
    python dit/eval/eval_libero.py --export E --chip PTQ_DIR ...        # chip-exact action chunks (GPU numerics model)
    python dit/eval/eval_libero.py --ckpt ... --tasks 0 --trials 2      # quick smoke test
Parallel shards with per-episode seeds: scripts/eval_sharded.sh.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (holds the dit package)
from dit import config  # noqa: E402
config.setup_paths()          # HF_HOME, LIBERO_CONFIG_PATH (the repo's .libero: paths into third_party/LIBERO)

import imageio
import numpy as np
import torch

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from dit.eval.libero_io import (DUMMY_ACTION, ENV_SEED, MAX_STEPS, NUM_STEPS_WAIT, RENDER_RES,  # noqa: E402
                       obs_images, obs_state, to_env_actions)


# ---------------------------------------------------------------- rollout
def run_episode(env, init_state, policy, instruction, max_steps):
    """One episode; the policy returns one action per env step."""
    env.reset()
    if hasattr(policy, "reset"):
        policy.reset()
    obs = env.set_init_state(init_state)
    frames, pending, done = [], [], False
    for t in range(max_steps + NUM_STEPS_WAIT):
        if t < NUM_STEPS_WAIT:
            obs, _, done, _ = env.step(DUMMY_ACTION)
            continue
        if not pending:
            chunk, (agent, wrist) = policy.act(obs, instruction)
            pending = list(chunk[:1])
        else:
            agent, wrist = obs_images(obs, policy.size)
        frames.append(np.concatenate([agent, wrist], axis=1))
        obs, _, done, _ = env.step(pending.pop(0).tolist())
        if done:
            break
    return bool(done), frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--export", default=None,
                   help="dit: an atlas-torchao FP8 export dir; the quantized model (ref_conv replay) is evaluated and "
                        "--ckpt is ignored (the export names its checkpoint)")
    p.add_argument("--chip", default=None, metavar="PTQ_DIR",
                   help="with --export: chip-exact action chunks from PTQ_DIR's atlascc deployments and references "
                        "(atlascc_v2/<phase>, chipexact/<phase>_ref); see dit/eval/policy.py ChipActions")
    p.add_argument("--fp8-mode", choices=("ref_conv", "native"), default="ref_conv",
                   help="with --export: ref_conv (atlas-torchao's reference emulation) or native (same codes and "
                        "exponents, matmuls on FP8 tensor cores; ~3x faster)")
    p.add_argument("--ckpt", default=None, help="a LeRobot Multi-Task DiT pretrained_model directory (BF16)")
    p.add_argument("--suite", default="libero_spatial", choices=list(MAX_STEPS))
    p.add_argument("--tasks", type=int, nargs="*", default=None, help="task ids (default: all)")
    p.add_argument("--episode-seed", type=int, default=None,
                   help="seed torch before every episode with this + 1000 * task + trial (policy noise per episode)")
    p.add_argument("--trials", type=int, default=50, help="episodes per task (LIBERO standard: 50)")
    p.add_argument("--n-action-steps", type=int, default=None,
                   help="actions executed per policy call (default: the checkpoint's n_action_steps; the DiT's is 16). "
                        "At most horizon - n_obs_steps + 1 (23 for the DiT: the chunk's first action belongs to the "
                        "previous observation frame)")
    p.add_argument("--gripper", choices=("auto", "zero_one", "env"), default="auto",
                   help="the training data's gripper convention: auto (from the checkpoint's action statistics), "
                        "zero_one (0 close / 1 open: the no-noops copy) or env (-1 open / +1 close: lerobot/libero)")
    p.add_argument("--first-trial", type=int, default=0,
                   help="start at this episode (resume a shard: with --episode-seed every episode is reproduced exactly)")
    p.add_argument("--videos-per-task", type=int, default=2, help="save this many rollout videos per task")
    p.add_argument("--out", default=None)
    p.add_argument("--fp32", action="store_true", help="BF16 checkpoint: run inference in FP32 instead of BF16 autocast")
    args = p.parse_args()
    if (args.ckpt is None) == (args.export is None):
        p.error("give exactly one of --ckpt (BF16) or --export (FP8)")

    device = "cuda"
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task_ids = args.tasks if args.tasks is not None else list(range(suite.n_tasks))
    tasks = {i: suite.get_task(i) for i in task_ids}
    model = Path(args.export or args.ckpt)
    out = Path(args.out or f"evals/{model.parent.name}_{model.name}_{args.suite}")
    (out / "videos").mkdir(parents=True, exist_ok=True)

    from dit.eval.policy import DiTPolicy
    policy = DiTPolicy(args.ckpt, device, bf16=not args.fp32, export_dir=args.export, fp8_mode=args.fp8_mode,
                       chip_dir=args.chip)
    if args.n_action_steps is not None:
        c = policy.policy.config
        usable = c.horizon - c.n_obs_steps + 1
        if not 1 <= args.n_action_steps <= usable:
            p.error(f"--n-action-steps must be in 1..{usable} (horizon {c.horizon}, n_obs_steps {c.n_obs_steps})")
        c.n_action_steps = args.n_action_steps          # used by reset() (queue size) and the chunk slice
    if args.gripper != "auto":
        policy.gripper = args.gripper
    print(f"actions per policy call: {policy.policy.config.n_action_steps}; gripper convention: {policy.gripper}"
          f"{' (from the checkpoint)' if args.gripper == 'auto' else ''}", flush=True)
    print(f"model: {model}\nsuite: {args.suite}  tasks: {task_ids}  trials/task: {args.trials}", flush=True)

    results = {}
    t0 = time.time()
    for tid, task in tasks.items():
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=RENDER_RES, camera_widths=RENDER_RES)
        env.seed(ENV_SEED)
        init_states = torch.load(os.path.join(get_libero_path("init_states"), task.problem_folder,
                                              task.init_states_file), weights_only=False)
        succ, refused = [], []
        for trial in range(args.first_trial, args.trials):
            if args.episode_seed is not None:
                # per-episode policy noise: the same draws for (task, trial) whatever ran before or in which shard
                torch.manual_seed(args.episode_seed + 1000 * tid + trial)
            try:
                ok, frames = run_episode(env, init_states[trial], policy, task.language,
                                         MAX_STEPS[args.suite])
            except Exception as e:
                # --chip: the compiled program refuses an input of this episode (a domain guard of a selected route,
                # as atlascc's reference_eval would). Not a success and not a failure: recorded, reported, skipped.
                if type(e).__name__ != "NodeError":
                    raise
                refused.append({"trial": trial, "error": str(e)})
                print(f"task {tid} trial {trial}: refused by the chip program ({e})  "
                      f"({time.time() - t0:.0f}s elapsed)", flush=True)
                continue
            succ.append(ok)
            if trial < args.videos_per_task:
                imageio.mimsave(out / "videos" / f"task{tid}_trial{trial}_success={ok}.mp4", frames, fps=24)
            print(f"task {tid} trial {trial}: {'success' if ok else 'fail'}  "
                  f"({sum(succ)}/{len(succ)} so far, {time.time() - t0:.0f}s elapsed)", flush=True)
        env.close()
        results[tid] = {"task": task.language, "successes": int(sum(succ)), "trials": len(succ),
                        "success_rate": float(np.mean(succ)) if succ else None, "refused": refused}
        print(f"== task {tid}: {results[tid]['success_rate'] * 100:.1f}%  {task.language}", flush=True)

    total = sum(r["successes"] for r in results.values())
    n = sum(r["trials"] for r in results.values())
    summary = {"ckpt": args.ckpt, "export": getattr(policy, "export", None), "suite": args.suite,
               "chip": getattr(policy, "chip_stats", None),
               "overall_success_rate": total / n,
               "successes": total, "episodes": n, "refused": sum(len(r["refused"]) for r in results.values()),
               "per_task": results, "args": vars(args)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nOVERALL {args.suite}: {100 * total / n:.1f}% ({total}/{n})  -> {out / 'summary.json'}")


if __name__ == "__main__":
    main()
