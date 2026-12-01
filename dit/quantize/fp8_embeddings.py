"""Copy a checkpoint with its embedding tables rounded to the FP8 E4M3 grid (atlas-torchao's reference cast: one
power-of-two scale per row, rule as the weight panels', round to nearest), so an RTN export of it has every weight in
FP8: the Linear / attention / conv sites through atlas-torchao, the lookup tables here.
    python dit/fp8_embeddings.py SRC_CKPT DST_CKPT"""
import json, shutil, sys
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (holds the dit package)
from dit import config  # noqa: E402
config.setup_paths(atlas=True)
from algos.granularity import scale_exp
import reference.ref_numerics as rn

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
t = load_file(str(src / "model.safetensors"))
names = [k for k in t if k.endswith("embedding.weight") and "patch_embedding" not in k and t[k].dim() == 2]
rec = {}
for k in names:
    w = t[k].to(torch.bfloat16)
    e = scale_exp(w, (-1,), "nc")                      # per-row exponent, never-clip rule
    q = rn.dequantize(rn.e4m3_vpack(w, e), e)          # exact F32 of the FP8 values
    rec[k] = {"shape": list(w.shape), "rel_change": float((q - w.float()).norm() / w.float().norm())}
    t[k] = q.to(t[k].dtype)
dst.mkdir(parents=True)
for p in src.iterdir():
    if p.name != "model.safetensors":
        (shutil.copytree if p.is_dir() else shutil.copy2)(p, dst / p.name)
save_file(t, str(dst / "model.safetensors"))
(dst / "fp8_embeddings.json").write_text(json.dumps(rec, indent=1))
print(json.dumps(rec, indent=1))
