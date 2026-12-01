"""QAFT on top of AWQ+GPTQ: the float32 starting checkpoint whose weights ARE the export's.

    python dit/quantize/qaft_init_checkpoint.py --checkpoint PARENT_PRETRAINED_MODEL --export AWQ_GPTQ_EXPORT --out DIR

Every quantized Linear weight becomes e4m3(code) * 2^exp of the export (exact in float32 and in BF16); every other
tensor the export stores (biases, norms, possibly AWQ-folded norms, the BF16-kept conv) becomes the export's BF16
value in float32; tensors the export does not store keep the parent's value. The rest of the checkpoint folder
(config, processors, tokenizer) is copied. Quantizing this checkpoint with qaft.recipe.pinned_export_stack
reproduces the export's codes (dit/quantize/qaft_check_parity.py checks the model end to end)."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (holds the dit package)
from dit import config  # noqa: E402
config.setup_paths(qaft=True)                                   # third_party/qaft (with patches/qaft-dit.patch)
from qaft import use_torchao  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--export", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    use_torchao()
    from reference import ref_numerics as rn

    ck, ex, out = Path(a.checkpoint), Path(a.export), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    parent = load_file(str(ck / "model.safetensors"))
    et = load_file(str(ex / "model.safetensors"))
    policy = json.loads((ex / "policy.json").read_text())
    new = {k: v.clone() for k, v in parent.items()}
    rec = {"dequantized_weights": 0, "from_export_bf16": 0, "kept_parent": 0, "export_only": []}
    used = set()
    for name, site in policy["sites"].items():
        if site.get("kind") == "linear" and site.get("status") == "quantized" and "weight" in site:
            codes, sexp = et[site["weight"]["codes"]], et[site["weight"]["scale_exp"]]
            w = rn.dequantize(codes, sexp).float()
            key = name + ".weight"
            if key not in new or new[key].shape != w.shape:
                raise SystemExit(f"{key}: not in the parent checkpoint with shape {tuple(w.shape)}")
            if not torch.equal(w.to(torch.bfloat16).float(), w):
                raise SystemExit(f"{key}: dequantized weight not exact in BF16")
            new[key] = w.contiguous()
            used.update([site["weight"]["codes"], site["weight"]["scale_exp"]])
            rec["dequantized_weights"] += 1
    for k, v in et.items():
        if k in used:
            continue
        if k in new and new[k].shape == v.shape and v.is_floating_point():
            new[k] = v.float().contiguous()
            rec["from_export_bf16"] += 1
        elif k not in new:
            rec["export_only"].append(k)
    rec["kept_parent"] = len(new) - rec["dequantized_weights"] - rec["from_export_bf16"]
    out.mkdir(parents=True)
    for p in ck.iterdir():
        if p.name == "model.safetensors":
            continue
        (shutil.copytree if p.is_dir() else shutil.copy2)(p, out / p.name)
    save_file(new, str(out / "model.safetensors"))
    rec.update({"parent": str(ck), "export": str(ex), "export_only": rec["export_only"][:20],
                "export_only_count": len(rec["export_only"])})
    (out / "qaft_init.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
