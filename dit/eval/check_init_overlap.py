"""Are LIBERO-Spatial's evaluation initial states copies of the training demonstrations' initial states?

    python dit/check_init_overlap.py --out evals/init_state_overlap.json

For every task: render the 50 benchmark initial states (the ones dit/eval/eval_libero.py evaluates from) and take the
first frame of every training episode of that task from the fine-tuning dataset. Both agent-view images are put in
the same orientation and resolution (the eval's [::-1, ::-1] flip, area-resized to 128x128) and compared by mean
squared pixel difference (in [0, 1] units):
  eval -> nearest train   distance from each evaluation start to the closest training start of the same task
  train -> nearest train  distance from each training start to the closest OTHER training start (natural spread)
If evaluation starts were copies of training starts, eval -> nearest train would sit far below train -> train.
The robot's initial joint positions (7) are compared the same way.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))   # repo root (holds the dit package)


def img128(x):
    """HWC uint8/float -> [3,128,128] float in [0,1]."""
    t = torch.as_tensor(np.ascontiguousarray(x)).float()
    if t.max() > 1.5:
        t = t / 255.0
    if t.shape[-1] == 3:
        t = t.permute(2, 0, 1)
    return F.interpolate(t[None], size=(128, 128), mode="area")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="local/libero_spatial_pad32")   # the original recipe's dataset
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    ds = LeRobotDataset(a.dataset, video_backend="pyav")
    tasks = ds.meta.tasks                       # DataFrame indexed by task text, column task_index
    idx_to_text = {int(r.task_index): t for t, r in tasks.iterrows()}
    ep = ds.meta.episodes
    train_imgs, train_joints = {}, {}
    for e in range(ds.meta.total_episodes):
        start = int(ep["dataset_from_index"][e])
        item = ds[start]
        text = idx_to_text[int(item["task_index"])]
        im = item["observation.images.image"]                      # [3,H,W] float in [0,1]
        train_imgs.setdefault(text, []).append(F.interpolate(im[None].float(), size=(128, 128), mode="area")[0])
        train_joints.setdefault(text, []).append(item["observation.states.joint_state"].float())

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    res = {"tasks": {}}
    all_eval, all_tt, all_ej, all_tj = [], [], [], []
    for tid in range(suite.n_tasks):
        task = suite.get_task(tid)
        text = task.language
        key = next((t for t in train_imgs if t.strip().lower() == text.strip().lower()), None)
        if key is None:
            res["tasks"][tid] = {"task": text, "error": "no training episodes with this instruction"}
            continue
        T = torch.stack(train_imgs[key])                            # [N,3,128,128]
        TJ = torch.stack(train_joints[key])
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(42)
        env.reset()
        init = torch.load(os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file),
                          weights_only=False)
        E, EJ = [], []
        for k in range(len(init)):
            obs = env.set_init_state(init[k])
            E.append(img128(obs["agentview_image"][::-1, ::-1]))
            EJ.append(torch.as_tensor(obs["robot0_joint_pos"]).float())
        env.close()
        E, EJ = torch.stack(E), torch.stack(EJ)
        d_et = ((E[:, None] - T[None]) ** 2).mean(dim=(2, 3, 4))   # [50, N]
        d_tt = ((T[:, None] - T[None]) ** 2).mean(dim=(2, 3, 4))
        d_tt.fill_diagonal_(float("inf"))
        j_et = (EJ[:, None] - TJ[None]).norm(dim=-1)
        j_tt = (TJ[:, None] - TJ[None]).norm(dim=-1)
        j_tt.fill_diagonal_(float("inf"))
        et, tt = d_et.min(1).values, d_tt.min(1).values
        res["tasks"][tid] = {
            "task": text, "eval_states": len(E), "train_episodes": len(T),
            "img_eval_to_nearest_train": {"min": float(et.min()), "median": float(et.median())},
            "img_train_to_nearest_other_train": {"min": float(tt.min()), "median": float(tt.median())},
            "joint_eval_to_nearest_train": {"min": float(j_et.min(1).values.min()),
                                            "median": float(j_et.min(1).values.median())},
            "joint_train_to_nearest_other_train": {"median": float(j_tt.min(1).values.median())},
            "eval_states_closer_than_closest_train_pair": int((et < tt.min()).sum()),
        }
        all_eval.append(et); all_tt.append(tt)
        print(json.dumps({tid: res["tasks"][tid]}), flush=True)
    et, tt = torch.cat(all_eval), torch.cat(all_tt)
    res["overall"] = {"img_eval_to_nearest_train_median": float(et.median()),
                      "img_train_to_nearest_other_train_median": float(tt.median()),
                      "img_eval_to_nearest_train_min": float(et.min()),
                      "img_train_to_nearest_other_train_min": float(tt.min())}
    print(json.dumps(res["overall"], indent=1))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
