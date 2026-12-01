"""Per-node reference dump of an atlascc deployment, for the GPU executor's byte-for-byte checks.

Evaluates the deployment's capture exactly as `atlascc deploy`'s reference stage does (atlas_mlir.deployment_stages
._evaluate -> python -m atlas_mlir_native.reference_eval CAPTURE --capture --selected-application APP
--target-rules target-rules.json): the same authenticated capture, the same SelectedDecisions from the compiled
application, the same rules. reference_eval is used unmodified, as a library. Two observers are added:
  * values: every node's result words (values.npz + index.json, the layout fx_executor.verify.Reference reads)
  * routes: the rules SelectedDecisions returns for every node (routes.json: execution, selected_routes,
    numerical_stages, softmax, compile-time constant), i.e. how the compiled program computes that node
Finally the evaluated outputs are compared with the deployment's own reference/expected.npz; any difference refuses.

Run with atlascc's Python (after `source <atlascc>/activate`).
usage: python ref_dump.py DEPLOY_DIR OUT [--inputs inputs.npz]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from atlas_mlir_native.reference_eval import EvaluationError, Tensor, evaluate
from atlas_mlir_native.reference_eval.decisions import SelectedDecisions
from atlas_mlir_native.reference_eval.source_io import (capture_inputs, capture_sources, checked_path, digest,
                                                        safetensor_constants)


class RecordingDecisions:
    """SelectedDecisions, unchanged, with every node's returned rules recorded."""

    def __init__(self, inner, dictate=()):
        self.inner, self.routes, self.dictate = inner, {}, tuple(dictate)
        self.dictated = {}

    supplied = None          # target -> reason, set by main() for --supply (harness-supplied layout ops)

    def node_rules(self, node, base_rules, *, input_free=False):
        if self.supplied and node.get("target") in self.supplied:
            # a pure layout op reference_eval has no handler for: no arithmetic placement exists; it is evaluated by
            # the harness from reference_eval's own layout primitives (see SUPPLY) and recorded
            self.dictated[node["id"]] = "supplied: " + self.supplied[node["target"]]
            self.routes[node["id"]] = {"target": node.get("target"), "execution": None, "selected_routes": None,
                                       "numerical_stages": None, "softmax": None, "input_free": bool(input_free),
                                       "supplied": self.supplied[node["target"]]}
            return dict(base_rules)
        try:
            rules = self.inner.node_rules(node, base_rules, input_free=input_free)
        except ValueError as error:
            # --dictate: a promoted F32 multiply whose selected stages reference_eval refuses to bind ("selected
            # promoted arithmetic edges differ from source operands") is evaluated as the plan places it: one IEEE F32
            # multiply on the host of the exactly widened operands (the plan's widen + float_arithmetic stages)
            if node.get("target") in self.dictate and "promoted arithmetic edges" in str(error):
                rules = {**base_rules, "execution": "host", "selected_routes": ["source_float_arithmetic"]}
                self.dictated[node["id"]] = str(error)
                self.routes[node["id"]] = {"target": node.get("target"), "execution": "host",
                                           "selected_routes": ["source_float_arithmetic"], "numerical_stages": None,
                                           "softmax": None, "input_free": bool(input_free), "dictated": str(error)}
                return rules
            self.routes[node["id"]] = {"target": node.get("target"), "error": str(error)}
            raise
        self.routes[node["id"]] = {
            "target": node.get("target"), "execution": rules.get("execution"),
            "selected_routes": rules.get("selected_routes"), "numerical_stages": rules.get("numerical_stages"),
            "softmax": rules.get("softmax"), "input_free": bool(input_free)}
        return rules

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _chunk(args, kwargs, rules):
    """aten.chunk(x, chunks, dim): torch's split sizes (ceil(n / chunks)), evaluated by reference_eval's own
    aten.split.Tensor handler (a view, no arithmetic)."""
    from atlas_mlir_native.reference_eval import host
    x, chunks = args[0], int(args[1])
    dim = int(args[2]) if len(args) > 2 else int(kwargs.get("dim", 0))
    n = x.raw.shape[dim]
    return host.call("aten.split.Tensor", [x, -(-n // chunks), dim], {}, rules)


# harness-supplied ops (Loren's fx_executor/refeval/run_ref.py approach): target -> (evaluator, reason)
SUPPLY = {"aten.chunk.default": (_chunk, "layout: torch.chunk as reference_eval's aten.split.Tensor (no arithmetic)")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("deploy", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--selection-only", metavar="TARGET_RULES_JSON", default=None,
                    help="Loren's selection-only decisions (fx_executor/refeval/run_ref_cc.py SelectionOnlyDecisions): "
                         "the plan in --app without its compiled-application manifest digests, rules from this file; "
                         "used to reuse a compiled plan for new weights of the same graph")
    ap.add_argument("--app", type=Path, default=None, help="application directory (default DEPLOY/compiled/application)")
    ap.add_argument("--supply", nargs="*", default=(), choices=sorted(SUPPLY),
                    help="ops reference_eval has no handler for, evaluated by the harness from its own primitives "
                         "and recorded as supplied (their nodes and everything downstream are diagnostic_only)")
    ap.add_argument("--dictate", nargs="*", default=(),
                    help="source targets (e.g. aten.mul.Tensor) whose refused promoted stages are evaluated as the plan "
                         "places them (host F32 arithmetic); recorded as dictated in routes.json and record.json")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"output exists, refusing to overwrite: {a.out}")
    capture = a.deploy / "capture"
    app = a.app or a.deploy / "compiled" / "application"
    receipt = digest(capture / "capture_receipt.json")
    root, nodes, _ = capture_sources(capture, receipt_sha256=receipt)
    if a.selection_only:
        import os
        sys.path.insert(0, str(Path(os.environ.get("FX_EXECUTOR_ROOT", Path(__file__).resolve().parents[2] /
                                                   "third_party" / "smolVLA-quant")) / "fx_executor" / "refeval"))
        from run_ref_cc import SelectionOnlyDecisions
        rules = json.loads(Path(a.selection_only).read_text())
        inner = SelectionOnlyDecisions(app, root, receipt)
    else:
        rules = json.loads(checked_path(a.deploy / "target-rules.json").read_text())
        inner = SelectedDecisions(app, digest(app / "manifest.json"), root, receipt)
    decisions = RecordingDecisions(inner, a.dictate)
    if a.supply:
        import atlas_mlir_native.reference_eval.evaluator as E
        decisions.supplied = {t: SUPPLY[t][1] for t in a.supply}
        original_call, original_unsupported = E._call, E._unsupported

        def call(target, args, kwargs, rules=None):
            if target in decisions.supplied:
                return SUPPLY[target][0](args, kwargs, rules)
            return original_call(target, args, kwargs, rules)

        E._call = call
        E._unsupported = lambda node: None if node.get("target") in decisions.supplied else original_unsupported(node)
    constants = safetensor_constants(root / "weights.safetensors")
    inputs = capture_inputs(root, nodes, a.inputs)
    values, index = {}, {}

    def observer(node, value):
        key = f"v{len(index)}"
        if isinstance(value, Tensor):
            values[key] = np.array(value.raw, copy=True, order="C")
            index[node["id"]] = {"key": key, "dtype": value.dtype, "shape": list(value.raw.shape)}
        elif isinstance(value, (tuple, list)) and value and all(isinstance(v, Tensor) for v in value):
            index[node["id"]] = {"keys": []}
            for i, v in enumerate(value):
                k = f"{key}_{i}"
                values[k] = np.array(v.raw, copy=True, order="C")
                index[node["id"]]["keys"].append({"key": k, "dtype": v.dtype, "shape": list(v.raw.shape)})

    record = {"deploy": str(a.deploy.resolve()), "capture_receipt_sha256": receipt, "application": str(app),
              "decisions": "selection-only (reused plan)" if a.selection_only else "SelectedDecisions",
              "application_manifest_sha256": digest(app / "manifest.json"),
              "target_rules_sha256": digest(Path(a.selection_only) if a.selection_only else a.deploy / "target-rules.json"),
              "inputs": str(a.inputs) if a.inputs else "capture", "nodes": len(nodes),
              "output_node": next(n["id"] for n in nodes if n["op"] == "output")}
    t0 = time.time()
    try:
        result = evaluate(nodes, constants, inputs, rules, observer=observer, decisions=decisions)
        record.update(status="EXPECTED", completed=len(result.completed_node_ids))
        outs = result.outputs if isinstance(result.outputs, (list, tuple)) else [result.outputs]
        expected = a.deploy / "reference" / "expected.npz"
        if a.inputs is None and expected.is_file():
            exp = np.load(expected)
            same = [bool(np.array_equal(np.asarray(o.raw), exp[f"output_{i}"])) for i, o in enumerate(outs)]
            record["matches_deploy_reference"] = same
            if not all(same):
                record["status"] = "DIFFERS_FROM_DEPLOY_REFERENCE"
    except EvaluationError as error:
        record.update(status="REFUSED", node_id=error.node_id, target=error.target, reason=error.reason,
                      completed=len(error.completed_node_ids))
    except BaseException as error:   # keep the partial dump
        record.update(status="CRASHED", reason=f"{type(error).__name__}: {error}", completed=len(index))
    record["seconds"] = round(time.time() - t0, 1)
    if decisions.dictated:
        record["dictated_nodes"] = decisions.dictated      # dictated placements and harness-supplied ops
    a.out.mkdir(parents=True)
    np.savez(a.out / "values.npz", **values)
    (a.out / "index.json").write_text(json.dumps(index))
    (a.out / "routes.json").write_text(json.dumps(decisions.routes, indent=0))
    (a.out / "record.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))
    raise SystemExit(0 if record["status"] == "EXPECTED" else 1)


if __name__ == "__main__":
    main()
