"""Gate 1 for the Multi-Task DiT, QAFT on top of an AWQ+GPTQ export: step-0 parity.

    python dit/quantize/qaft_check_parity.py --init INIT_CKPT --export AWQ_GPTQ_EXPORT --single-step SINGLE_STEP_BUNDLE

Reference: the export loaded by atlas-torchao's load_quantized (ref_conv), the model every FP8 evaluation runs.
QAFT side: INIT_CKPT (dit/quantize/qaft_init_checkpoint.py) with qaft.numerics.apply_qaft under
qaft.recipe.pinned_export_stack(export), (1) in BF16 as the evaluation loads it, (1b) as training sees it: float32
masters through qaft.dtype's evaluation-dtype view and DiT hooks. Compared on the single-step bundle's held-out
cases (encode -> step, every quantized site), at every scheduler timestep the cases hold plus 3 more, byte for
byte. Also: every QAFT weight code / exponent equals the export's. Exit 1 if anything differs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (holds the dit package)
from dit import config  # noqa: E402
config.setup_paths(qaft=True)                                   # third_party/qaft (with patches/qaft-dit.patch)
from qaft import use_torchao  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True)
    ap.add_argument("--export", required=True)
    ap.add_argument("--single-step", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--recipe", choices=("on_export", "calib"), default="on_export",
                    help="on_export: QAFT on top of an AWQ+GPTQ export (pinned weight grids); calib: Loren's flow, "
                         "--export is the QAFT-recipe calibration export and --init the parent checkpoint")
    a = ap.parse_args()
    src = use_torchao()
    sys.path.insert(0, str(src / "scripts" / "tile_flow"))
    import eval_policy
    import policy_fx_capture_phases as cap
    from qaft.dtype import eval_dtype_view, _dit_eval_hooks
    from qaft.numerics import apply_qaft, disable_attention_ste, QAFTLinear
    from qaft.recipe import pinned_export_stack, export_weight_exponents, pinned_stack

    def make_stack():
        return pinned_export_stack(a.export) if a.recipe == "on_export" else pinned_stack(Path(a.export) / "policy.json")

    dev = a.device
    cases, _ = cap.fixture_cases(a.single_step, dev)
    extra_t = [10, 50, 90]
    cases = cases + [c[:5] + (torch.full_like(c[5], t),) for c in cases[:1] for t in extra_t]

    def predict(policy, view=None):
        outs = []
        with torch.no_grad():
            for c in cases:
                ctx = eval_dtype_view(policy) if view else torch.autograd.graph.save_on_cpu(False) if False else None
                if ctx is not None:
                    with ctx:
                        cond = cap.DiTEncode(policy).eval()(*c[:4])
                        outs.append(cap.DiTStep(policy).eval()(cond, c[4].to(torch.bfloat16), c[5]).float().cpu())
                else:
                    cond = cap.DiTEncode(policy).eval()(*c[:4])
                    outs.append(cap.DiTStep(policy).eval()(cond, c[4], c[5]).float().cpu())
        return outs

    def diff(x, y):
        d = [(p - q).abs().max().item() for p, q in zip(x, y)]
        return {"bytes_equal": all(torch.equal(p, q) for p, q in zip(x, y)), "max_abs": max(d)}

    res = {"init": a.init, "export": a.export, "cases": len(cases)}
    disable_attention_ste()
    ref, _ = cap.load_dit(a.export, dev)
    ref.eval()
    out_ref = predict(ref)
    res["reference_repeat"] = diff(out_ref, predict(ref))
    del ref
    torch.cuda.empty_cache()

    stack = make_stack()
    res["spec"] = stack.spec
    q, _ = eval_policy.load_policy(a.init, dev, torch.bfloat16)
    q.eval()
    res["qaft_report"] = apply_qaft(q, stack)["qaft"]
    # codes and exponents as the QAFT modules cast them
    wexp = export_weight_exponents(a.export)
    from safetensors.torch import load_file
    et = load_file(str(Path(a.export) / "model.safetensors"))
    pol = json.loads((Path(a.export) / "policy.json").read_text())
    bad = []
    for name, m in q.named_modules():
        if isinstance(m, QAFTLinear) and name in wexp:
            m._weight_hat(torch.bfloat16)
            site = pol["sites"][name]["weight"]
            if not (torch.equal(m.weight_codes.cpu(), et[site["codes"]]) and
                    torch.equal(m.weight_scale_exp.cpu().to(torch.int32).reshape(-1), et[site["scale_exp"]].reshape(-1))):
                bad.append(name)
    res["weight_grid_mismatches"] = bad
    res["weight_sites_checked"] = sum(1 for n, m in q.named_modules() if isinstance(m, QAFTLinear) and n in wexp)
    res["gate1_bf16_qaft_vs_export"] = diff(predict(q), out_ref)
    del q
    torch.cuda.empty_cache()

    v, _ = eval_policy.load_policy(a.init, dev, torch.float32)
    v.eval()
    apply_qaft(v, make_stack())
    _dit_eval_hooks(v)
    res["gate1b_training_view_vs_export"] = diff(predict(v, view=True), out_ref)
    res["gate1_pass"] = (not bad and res["gate1_bf16_qaft_vs_export"]["bytes_equal"]
                         and res["gate1b_training_view_vs_export"]["bytes_equal"])
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    sys.exit(0 if res["gate1_pass"] else 1)


if __name__ == "__main__":
    main()
