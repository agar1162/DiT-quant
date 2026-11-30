"""Evaluate one of OUR FastWAM checkpoints in the LIBERO simulator (closed loop, success rate).

Observation/action handling is copied from Fast-WAM's official LIBERO eval
(FastWAM/experiments/libero/{eval_libero_single,libero_utils}.py) so results are directly comparable:
  - render at 256x256, rotate both cameras 180 deg, resize to 224, cameras side by side
  - state = eef position (3) + eef axis-angle (3) + gripper joint positions (2)
  - 30 no-op steps first, then predict a chunk and execute the first `replan` actions
  - gripper: dataset uses 0=close/1=open -> map to [-1, 1], flip sign, binarise
  - same LIBERO init states, env seed 42, step limits per suite

    python src/eval_libero.py --ckpt runs/final_spatial/ckpt_001000.pt --trials 50 --out evals/final_1000
    python src/eval_libero.py --ckpt ... --tasks 0 --trials 2            # quick smoke test
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import numpy as np
import torch
from PIL import Image

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

RENDER_RES = 256                      # resolution LIBERO training data was rendered at
NUM_STEPS_WAIT = 30                   # no-op steps so objects settle (Fast-WAM default)
ENV_SEED = 42                         # Fast-WAM's default seed
MAX_STEPS = {"libero_spatial": 400, "libero_object": 400, "libero_goal": 400,
             "libero_10": 700, "libero_90": 700}
DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]


# ---------------------------------------------------------------- observation / action conversion
def quat2axisangle(quat):
    """robosuite's conversion (copied, as in Fast-WAM's libero_utils)."""
    quat = np.array(quat, dtype=np.float64)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def center_crop_resize(image, width, height):
    pil = Image.fromarray(image)
    w, h = pil.size
    s = max(width / w, height / h)
    pil = pil.resize((round(w * s), round(h * s)), resample=Image.BILINEAR)
    rw, rh = pil.size
    left, top = max((rw - width) // 2, 0), max((rh - height) // 2, 0)
    return np.asarray(pil.crop((left, top, left + width, top + height)), dtype=np.uint8)


def obs_images(obs, size):
    """Both cameras rotated 180 deg (matches the training data), resized to size x size."""
    agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    return center_crop_resize(agent, size, size), center_crop_resize(wrist, size, size)


def obs_state(obs):
    return np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                           obs["robot0_gripper_qpos"]]).astype(np.float32)


def to_env_actions(actions):
    """Model actions (robot units, gripper 0=close/1=open) -> LIBERO env actions."""
    a = actions.copy()
    a[..., -1] = a[..., -1] * 2 - 1          # [0, 1] -> [-1, 1]
    a[..., -1] = -a[..., -1]                 # dataset convention -> env convention (-1 open, +1 close)
    a[..., -1] = np.sign(a[..., -1])         # binarise
    return a


# ---------------------------------------------------------------- policy wrapper
class Policy:
    """Fast-WAM (Wan2.1 video DiT + action expert). Its imports are local so the DiT path runs without them."""
    def __init__(self, ckpt_path, device, text_prompts, denoise_steps=10, img_size=224):
        global CAMS, encode_video
        from models import load_dit, load_vae
        from train import CAMS, build_text_cache, encode_video
        from wam import FastWAM
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        a = ck["args"]
        self.model = FastWAM(load_dit(device), chunk=a["chunk"], act_hidden=a["act_hidden"],
                             lam_video=a["lam_video"]).to(device).float()
        self.model.load_state_dict(ck["model"], strict=True)   # includes action/state norm stats
        self.model.eval()
        del ck
        self.vae = load_vae(device)
        self.text = build_text_cache(text_prompts, device)
        self.device, self.steps, self.size = device, denoise_steps, img_size

    @torch.no_grad()
    def act(self, obs, instruction):
        agent, wrist = obs_images(obs, self.size)
        to_t = lambda im: torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div(255)[None, None]  # (1,1,3,H,W)
        z = encode_video(self.vae, {CAMS[0]: to_t(agent), CAMS[1]: to_t(wrist)}, self.device)
        text = self.text[instruction][None].float()
        state = torch.from_numpy(obs_state(obs))[None].to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actions = self.model.sample_actions(z, text, state, steps=self.steps)        # (1, chunk, 7)
        return to_env_actions(actions[0].float().cpu().numpy()), (agent, wrist)


class DiTPolicy:
    """LeRobot Multi-Task DiT (fine-tuned from TRI's checkpoint on local/libero_spatial_pad32).

    Inputs as in training: both cameras rotated 180 deg (the dataset convention) under the checkpoint's camera names,
    the 8-value LIBERO state zero-padded to the checkpoint's state width, the task instruction as text. The saved
    pre/post-processors normalize with the training dataset's stats. select_action keeps lerobot's own observation
    history (n_obs_steps) and action queue (n_action_steps), so it is called every env step (replan is forced to 1)
    and reset() is called at the start of every episode. Inference runs under BF16 autocast, as training did.
    """
    CAMERA_KEYS = ("observation.images.agentview", "observation.images.wrist")

    def __init__(self, ckpt_path, device, img_size=224, bf16=True, export_dir=None):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        if export_dir is not None:
            # FP8: the atlas-torchao export (its recipe, codes and scales) rebuilt exactly as atlas-torchao's own tools
            # rebuild it (policy_fx_capture_phases.load_dit -> eval_policy.load_policy + load_quantized, ref_conv
            # replay, no recalibration); the processors come from the checkpoint the export was made from
            import json as _json
            sys.path.insert(0, "/scratch/agarcia05/projects/atlas-torchao/src")
            sys.path.insert(0, "/scratch/agarcia05/projects/atlas-torchao/src/scripts/tile_flow")
            import policy_fx_capture_phases as cap
            manifest = _json.loads((Path(export_dir) / "manifest.json").read_text())
            ckpt_path = manifest["model"]["id"]
            self.policy, cfg = cap.load_dit(export_dir, device)
            self.policy.eval()
            self.export = {"dir": str(export_dir), "recipe": manifest["recipe"]["algo"], "mode": "ref_conv"}
            bf16 = False                     # the quantized replay sets its own dtypes
        else:
            cfg = PreTrainedConfig.from_pretrained(ckpt_path)
            cfg.device = device
            self.policy = get_policy_class(cfg.type).from_pretrained(ckpt_path, config=cfg).to(device).eval()
            self.export = None
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=ckpt_path)
        self.state_dim = cfg.robot_state_feature.shape[0]
        missing = [k for k in self.CAMERA_KEYS if k not in cfg.image_features]
        if missing:
            raise ValueError(f"checkpoint has no camera {missing}; it has {list(cfg.image_features)}")
        self.device, self.size, self.bf16 = device, img_size, bf16

    def reset(self):
        self.policy.reset()

    @torch.no_grad()
    def act(self, obs, instruction):
        agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        to_t = lambda im: torch.from_numpy(im).permute(2, 0, 1).float().div(255)[None]   # (1,3,H,W) in [0,1]
        state = np.zeros(self.state_dim, dtype=np.float32)
        real = obs_state(obs)
        state[:len(real)] = real
        batch = {self.CAMERA_KEYS[0]: to_t(agent), self.CAMERA_KEYS[1]: to_t(wrist),
                 "observation.state": torch.from_numpy(state)[None], "task": [instruction]}
        batch = self.pre(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            action = self.policy.select_action(batch)
        action = self.post(action)
        frames = (center_crop_resize(agent, self.size, self.size), center_crop_resize(wrist, self.size, self.size))
        return to_env_actions(action.float().cpu().numpy().reshape(1, -1)), frames


# ---------------------------------------------------------------- rollout
def run_episode(env, init_state, policy, instruction, max_steps, replan):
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
            pending = list(chunk[:replan])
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
    p.add_argument("--policy", choices=("fastwam", "dit"), default="fastwam",
                   help="fastwam: a .pt from src/train.py; dit: a LeRobot Multi-Task DiT pretrained_model directory")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--suite", default="libero_spatial", choices=list(MAX_STEPS))
    p.add_argument("--tasks", type=int, nargs="*", default=None, help="task ids (default: all)")
    p.add_argument("--trials", type=int, default=50, help="episodes per task (LIBERO standard: 50)")
    p.add_argument("--replan", type=int, default=10, help="actions executed per predicted chunk")
    p.add_argument("--denoise-steps", type=int, default=10)
    p.add_argument("--videos-per-task", type=int, default=2, help="save this many rollout videos per task")
    p.add_argument("--out", default=None)
    p.add_argument("--fp32", action="store_true", help="dit: run inference in FP32 instead of BF16 autocast")
    args = p.parse_args()
    if args.policy == "dit":
        args.replan = 1   # lerobot's select_action owns the action chunking (n_action_steps)

    device = "cuda"
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task_ids = args.tasks if args.tasks is not None else list(range(suite.n_tasks))
    tasks = {i: suite.get_task(i) for i in task_ids}
    out = Path(args.out or f"evals/{Path(args.ckpt).parent.name}_{Path(args.ckpt).stem}_{args.suite}")
    (out / "videos").mkdir(parents=True, exist_ok=True)

    if args.policy == "dit":
        policy = DiTPolicy(args.ckpt, device, bf16=not args.fp32, export_dir=args.export)
    else:
        policy = Policy(args.ckpt, device, [t.language for t in tasks.values()], args.denoise_steps)
    print(f"checkpoint: {args.ckpt}\nsuite: {args.suite}  tasks: {task_ids}  trials/task: {args.trials}", flush=True)

    results = {}
    t0 = time.time()
    for tid, task in tasks.items():
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=RENDER_RES, camera_widths=RENDER_RES)
        env.seed(ENV_SEED)
        init_states = torch.load(os.path.join(get_libero_path("init_states"), task.problem_folder,
                                              task.init_states_file), weights_only=False)
        succ = []
        for trial in range(args.trials):
            ok, frames = run_episode(env, init_states[trial], policy, task.language,
                                     MAX_STEPS[args.suite], args.replan)
            succ.append(ok)
            if trial < args.videos_per_task:
                imageio.mimsave(out / "videos" / f"task{tid}_trial{trial}_success={ok}.mp4", frames, fps=24)
            print(f"task {tid} trial {trial}: {'success' if ok else 'fail'}  "
                  f"({sum(succ)}/{len(succ)} so far, {time.time() - t0:.0f}s elapsed)", flush=True)
        env.close()
        results[tid] = {"task": task.language, "successes": int(sum(succ)), "trials": len(succ),
                        "success_rate": float(np.mean(succ))}
        print(f"== task {tid}: {results[tid]['success_rate'] * 100:.1f}%  {task.language}", flush=True)

    total = sum(r["successes"] for r in results.values())
    n = sum(r["trials"] for r in results.values())
    summary = {"ckpt": args.ckpt, "export": getattr(policy, "export", None), "suite": args.suite,
               "overall_success_rate": total / n,
               "successes": total, "episodes": n, "per_task": results, "args": vars(args)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nOVERALL {args.suite}: {100 * total / n:.1f}% ({total}/{n})  -> {out / 'summary.json'}")


if __name__ == "__main__":
    main()
