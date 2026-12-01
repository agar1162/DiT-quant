"""Can a compiled phase's plan be reused for a new capture of the same graph? (dit/compile/reuse_plan.sh)

    python plan_reuse_gate.py NEW/capture/model.mlir OLD/capture/model.mlir   -> prints SAME | EXPONENTS ... | DIFFERS

Equal after masking only (a) the static activation exponents (calibration constants; AWQ / QAFT shift them) and
(b) provenance attributes (prov.*: the weights path, the quantization manifest hash). Everything else (ops, order,
shapes, dtypes, every other attribute) must be byte-identical. atlascc's checker then re-validates every node,
admitted exponent ranges included, under the reused plan."""
import re
import sys

EXP = re.compile(r"static_exp = -?\d+ : i32")
PROV = re.compile(r'prov\.[A-Za-z0-9_]+ = "[^"]*"')
new, old = (open(f).read() for f in sys.argv[1:3])
mask = lambda t: PROV.sub("prov=X", EXP.sub("static_exp = X", t))
if mask(new) != mask(old):
    print("DIFFERS")
else:
    en, eo = (re.findall(r"static_exp = (-?\d+) : i32", t) for t in (new, old))
    n = sum(x != y for x, y in zip(en, eo))
    print("SAME" if n == 0 else f"EXPONENTS {n} of {len(en)} static activation exponents differ")
