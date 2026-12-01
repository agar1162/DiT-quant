"""LIBERO observation / action conversion for dit/eval/eval_libero.py.

The standard LIBERO evaluation settings (the same as atlas-ft's spatial30k_eval.sh):
  - both cameras rotated 180 deg (the training-data convention), center-cropped and resized
  - state = eef position (3) + eef axis-angle (3) + gripper joint positions (2)
  - gripper: the env's -1 = open / +1 = close (lerobot/libero), passed through and binarised; checkpoints trained on
    0 = close / 1 = open are mapped first (to_env_actions, detect_gripper)
"""
import math

import numpy as np
from PIL import Image

RENDER_RES = 256                      # resolution LIBERO training data was rendered at
NUM_STEPS_WAIT = 30                   # no-op steps so objects settle
ENV_SEED = 42                         # env seed for every episode
MAX_STEPS = {"libero_spatial": 400, "libero_object": 400, "libero_goal": 400,
             "libero_10": 700, "libero_90": 700}
DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]


def quat2axisangle(quat):
    """robosuite's quaternion -> axis-angle conversion."""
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


def rotated_cameras(obs):
    """(agentview, wrist) rotated 180 deg, full resolution."""
    return (np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
            np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]))


def obs_images(obs, size):
    """Both cameras rotated 180 deg (matches the training data), resized to size x size."""
    agent, wrist = rotated_cameras(obs)
    return center_crop_resize(agent, size, size), center_crop_resize(wrist, size, size)


def obs_state(obs):
    return np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                           obs["robot0_gripper_qpos"]]).astype(np.float32)


def to_env_actions(actions, gripper="zero_one"):
    """Model actions -> LIBERO env actions, gripper binarised.
    gripper="zero_one": trained on 0 = close / 1 = open (the no-noops LIBERO-Spatial copy) -> mapped and flipped.
    gripper="env": trained on the env's own -1 = open / +1 = close (lerobot/libero) -> only binarised."""
    a = actions.copy()
    if gripper == "zero_one":
        a[..., -1] = a[..., -1] * 2 - 1      # [0, 1] -> [-1, 1]
        a[..., -1] = -a[..., -1]             # dataset convention -> env convention (-1 open, +1 close)
    elif gripper != "env":
        raise ValueError(f"unknown gripper convention {gripper!r}")
    a[..., -1] = np.sign(a[..., -1])         # binarise
    return a


def detect_gripper(ckpt_dir):
    """The gripper convention a checkpoint was trained on, from its saved action statistics (the unnormalizer of its
    postprocessor): minimum < -0.5 -> "env" (-1 / +1, lerobot/libero), else "zero_one" (0 / 1, the no-noops copy)."""
    from pathlib import Path
    from safetensors.torch import load_file
    f = Path(ckpt_dir) / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    if not f.is_file():
        raise FileNotFoundError(f"no action statistics to detect the gripper convention: {f} (pass --gripper)")
    return "env" if float(load_file(str(f))["action.min"][-1]) < -0.5 else "zero_one"
