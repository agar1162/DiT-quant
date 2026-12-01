"""The Multi-Task DiT as a LIBERO policy (used by dit/eval/eval_libero.py), in one of three numerics:

  bf16   the fine-tuned checkpoint (lerobot from_pretrained), BF16 autocast as in training
  fp8    an atlas-torchao FP8 export, rebuilt exactly as atlas-torchao's own tools rebuild it
         (policy_fx_capture_phases.load_dit: load_policy + load_quantized, no recalibration);
         fp8_mode "ref_conv" (reference emulation) or "native" (same codes and exponents, FP8 tensor-core matmuls)
  chip   fp8 + every action chunk computed by the chip executor (ChipActions below): encode_vision x4, encode_text,
         modulate, 100 x step under atlascc's compiled decisions, each phase verified 0 mismatches vs atlascc

In all three, lerobot's own preprocessing, observation history (n_obs_steps), action queue (n_action_steps) and
postprocessing are used unchanged: act() is called every env step and reset() at the start of every episode.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from dit import config
from dit.eval.libero_io import center_crop_resize, detect_gripper, obs_state, rotated_cameras, to_env_actions

CAMERA_KEYS = ("observation.images.agentview", "observation.images.wrist")


def load_bf16(ckpt_path, device):
    """(policy, cfg, ckpt_path) of a lerobot pretrained_model directory."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class
    cfg = PreTrainedConfig.from_pretrained(ckpt_path)
    cfg.device = device
    return get_policy_class(cfg.type).from_pretrained(ckpt_path, config=cfg).to(device).eval(), cfg, ckpt_path


def load_fp8(export_dir, device, fp8_mode="ref_conv"):
    """(policy, cfg, ckpt_path, record) of an atlas-torchao export; ckpt_path is the checkpoint the export names."""
    config.setup_paths(atlas=True)
    import policy_fx_capture_phases as cap
    manifest = json.loads((Path(export_dir) / "manifest.json").read_text())
    policy, cfg = cap.load_dit(export_dir, device)
    policy.eval()
    if fp8_mode == "native":
        import quant_modes                         # atlas-torchao's own ref_conv -> native_fp8 switch
        quant_modes.share_native(policy, {}, None)
    record = {"dir": str(export_dir), "recipe": manifest["recipe"]["algo"],
              "mode": "native_fp8" if fp8_mode == "native" else "ref_conv"}
    return policy, cfg, manifest["model"]["id"], record


class ChipActions:
    """Replaces a lerobot DiT policy's _generate_actions with chip-exact action chunks (chunk_dit.ChipDiT, CUDA
    graphs). Each call: the observation batch -> the 24-step trajectory under a seed drawn from torch's global RNG
    (so --episode-seed fixes it) -> lerobot's own slice of n_action_steps."""

    def __init__(self, policy, export_dir, ptq_dir=None):
        config.setup_paths(atlas=True)
        import policy_fx_capture_phases as cap
        from dit.numerics.chunk_dit import ChipDiT
        P = Path(ptq_dir or config.PHASES)
        host_policy, _ = cap.load_dit(export_dir, "cpu")      # the same export on the CPU for the host glue
        host_policy.eval()
        lm = P / "phases_v2" / "modulate"
        self.dit = ChipDiT(lm / "loop_manifest.json", config.phase_dirs(P), lm / "host_time_embedding.npy",
                           policy=host_policy, device="cuda", cuda_graph=True)
        self.cfg = policy.config
        self.stats = {"chunks": 0, "seconds": 0.0, "chip_phases": self.dit.chip_phases, "ptq_dir": str(P)}
        policy._generate_actions = self

    def __call__(self, batch, noise=None):
        from lerobot.utils.constants import OBS_IMAGES, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
        n_obs = batch[OBS_STATE].shape[1]
        seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
        t0 = time.time()
        x, _ = self.dit.action_chunk(batch[OBS_STATE].float().cpu(), batch[OBS_IMAGES].float().cpu(),
                                     batch[OBS_LANGUAGE_TOKENS].cpu(), batch[OBS_LANGUAGE_ATTENTION_MASK].cpu(),
                                     seed=seed)
        self.stats["chunks"] += 1
        self.stats["seconds"] += time.time() - t0
        start = n_obs - 1
        return x[:, start:start + self.cfg.n_action_steps].float().to(batch[OBS_STATE].device)


class DiTPolicy:
    """bf16: DiTPolicy(ckpt); fp8: DiTPolicy(None, export_dir=E[, fp8_mode]); chip: DiTPolicy(None, export_dir=E,
    chip_dir=PTQ_DIR) where PTQ_DIR holds the compiled phases of that export (atlascc_v2/, chipexact/, phases_v2/)."""

    def __init__(self, ckpt_path, device, img_size=224, bf16=True, export_dir=None, fp8_mode="ref_conv",
                 chip_dir=None):
        from lerobot.policies.factory import make_pre_post_processors
        self.export, self.chip_stats = None, None
        if export_dir is not None:
            self.policy, cfg, ckpt_path, self.export = load_fp8(export_dir, device, fp8_mode)
            bf16 = False                                   # the quantized replay sets its own dtypes
        else:
            self.policy, cfg, ckpt_path = load_bf16(ckpt_path, device)
        if chip_dir is not None:
            if export_dir is None:
                raise ValueError("the chip path needs the export its phases were compiled from (--export)")
            self.chip_stats = ChipActions(self.policy, export_dir, chip_dir).stats
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=ckpt_path)
        self.state_dim = cfg.robot_state_feature.shape[0]
        missing = [k for k in CAMERA_KEYS if k not in cfg.image_features]
        if missing:
            raise ValueError(f"checkpoint has no camera {missing}; it has {list(cfg.image_features)}")
        self.device, self.size, self.bf16 = device, img_size, bf16
        self.ckpt_path = ckpt_path
        self.gripper = detect_gripper(ckpt_path)        # eval_libero.py --gripper overrides

    def reset(self):
        self.policy.reset()

    @torch.no_grad()
    def act(self, obs, instruction):
        agent, wrist = rotated_cameras(obs)
        to_t = lambda im: torch.from_numpy(im).permute(2, 0, 1).float().div(255)[None]   # (1,3,H,W) in [0,1]
        state = np.zeros(self.state_dim, dtype=np.float32)
        real = obs_state(obs)
        state[:len(real)] = real                                                         # zero-padded to 32
        batch = {CAMERA_KEYS[0]: to_t(agent), CAMERA_KEYS[1]: to_t(wrist),
                 "observation.state": torch.from_numpy(state)[None], "task": [instruction]}
        batch = self.pre(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            action = self.policy.select_action(batch)
        action = self.post(action)
        frames = (center_crop_resize(agent, self.size, self.size), center_crop_resize(wrist, self.size, self.size))
        return to_env_actions(action.float().cpu().numpy().reshape(1, -1), self.gripper), frames
