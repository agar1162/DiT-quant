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
import time
from pathlib import Path

import numpy as np

from atlas_mlir_native.reference_eval import EvaluationError, Tensor, evaluate
from atlas_mlir_native.reference_eval.decisions import SelectedDecisions
from atlas_mlir_native.reference_eval.source_io import (capture_inputs, capture_sources, checked_path, digest,
                                                        safetensor_constants)


class RecordingDecisions:
    """SelectedDecisions, unchanged, with every node's returned rules recorded."""

    def __init__(self, inner):
        self.inner, self.routes = inner, {}

    def node_rules(self, node, base_rules, *, input_free=False):
        try:
            rules = self.inner.node_rules(node, base_rules, input_free=input_free)
        except ValueError as error:
            self.routes[node["id"]] = {"target": node.get("target"), "error": str(error)}
            raise
        self.routes[node["id"]] = {
            "target": node.get("target"), "execution": rules.get("execution"),
            "selected_routes": rules.get("selected_routes"), "numerical_stages": rules.get("numerical_stages"),
            "softmax": rules.get("softmax"), "input_free": bool(input_free)}
        return rules

    def __getattr__(self, name):
        return getattr(self.inner, name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("deploy", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--inputs", type=Path)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"output exists, refusing to overwrite: {a.out}")
    capture, app = a.deploy / "capture", a.deploy / "compiled" / "application"
    receipt = digest(capture / "capture_receipt.json")
    rules = json.loads(checked_path(a.deploy / "target-rules.json").read_text())
    root, nodes, _ = capture_sources(capture, receipt_sha256=receipt)
    decisions = RecordingDecisions(SelectedDecisions(app, digest(app / "manifest.json"), root, receipt))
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

    record = {"deploy": str(a.deploy.resolve()), "capture_receipt_sha256": receipt,
              "application_manifest_sha256": digest(app / "manifest.json"),
              "target_rules_sha256": digest(a.deploy / "target-rules.json"),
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
    a.out.mkdir(parents=True)
    np.savez(a.out / "values.npz", **values)
    (a.out / "index.json").write_text(json.dumps(index))
    (a.out / "routes.json").write_text(json.dumps(decisions.routes, indent=0))
    (a.out / "record.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))
    raise SystemExit(0 if record["status"] == "EXPECTED" else 1)


if __name__ == "__main__":
    main()
