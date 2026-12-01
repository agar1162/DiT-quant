"""Paths and constants of the DiT flow (Python side of dit/config.sh: the same .env.local and environment overrides).

    from dit import config            # with the repo root on sys.path
    config.setup_paths(atlas=True, fx_executor=True)   # put atlas-torchao / smolVLA-quant's fx_executor on sys.path
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

DIT_SRC = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("REPO_ROOT", DIT_SRC.parent))


def _read_env_local():
    """KEY=VALUE lines of .env.local into os.environ (values already set win), as config.sh does."""
    f = REPO_ROOT / ".env.local"
    if not f.is_file():
        return
    for line in f.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), os.path.expandvars(v.strip().strip('"\'')))


_read_env_local()


def _p(name, default):
    return Path(os.environ.get(name) or default)


HF_HOME = _p("HF_HOME", REPO_ROOT / ".cache/hf")
THIRD_PARTY = REPO_ROOT / "third_party"
ATLAS_TORCHAO = _p("ATLAS_TORCHAO", THIRD_PARTY / "atlas-torchao")
QAFT_REPO = _p("QAFT_REPO", THIRD_PARTY / "qaft")
FX_EXECUTOR_ROOT = _p("FX_EXECUTOR_ROOT", THIRD_PARTY / "smolVLA-quant")
LIBERO_ROOT = _p("LIBERO_ROOT", THIRD_PARTY / "LIBERO")
LIBERO_CONFIG_PATH = _p("LIBERO_CONFIG_PATH", REPO_ROOT / ".libero")
ATLASCC_PREFIX = _p("ATLASCC_PREFIX", Path(os.environ.get("ATLASCC_ACTIVATE") or "/nonexistent/activate").parent / ".atlascc")

DIT_RUNS = _p("DIT_RUNS", REPO_ROOT / "runs")
RECIPE = os.environ.get("DIT_RECIPE", "loren")        # loren (atlas-ft-matched, default) | original (see config.sh)
if RECIPE == "loren":
    DATASET = os.environ.get("DIT_DATASET", "local/libero_lerobot_pad32")
    RENAME = ('{"observation.images.image": "observation.images.agentview", '
              '"observation.images.image2": "observation.images.wrist"}')
    TRAIN_DIR = _p("DIT_TRAIN_DIR", DIT_RUNS / "dit_spatial_lerobot/train")
elif RECIPE == "original":
    DATASET = os.environ.get("DIT_DATASET", "local/libero_spatial_pad32")
    RENAME = ('{"observation.images.image": "observation.images.agentview", '
              '"observation.images.wrist_image": "observation.images.wrist"}')
    TRAIN_DIR = _p("DIT_TRAIN_DIR", DIT_RUNS / "dit_spatial/train")
else:
    raise ValueError(f"DIT_RECIPE must be loren or original, not {RECIPE!r}")
FINAL = _p("DIT_FINAL", TRAIN_DIR / "final_bf16")
PHASES = _p("DIT_PHASES", DIT_RUNS / "dit_spatial/ptq/atlas_v1_awq_tile_static_keepconv")
PHASE_NAMES = ("encode_vision", "encode_text", "modulate", "step")


def _add(p):
    p = str(p)
    if p not in sys.path:
        sys.path.insert(0, p)


def setup_paths(atlas: bool = False, fx_executor: bool = False, qaft: bool = False):
    """atlas: atlas-torchao's src and its tile_flow scripts (policy_fx_capture_phases, ...). fx_executor: the
    smolVLA-quant checkout (fx_executor, funct_models_*). qaft: the qaft checkout (the qaft package)."""
    _add(REPO_ROOT)
    os.environ.setdefault("HF_HOME", str(HF_HOME))
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(LIBERO_CONFIG_PATH))
    if atlas:
        _add(ATLAS_TORCHAO / "src" / "scripts" / "tile_flow")
        _add(ATLAS_TORCHAO / "src")
    if fx_executor:
        os.environ.setdefault("FX_EXECUTOR_ROOT", str(FX_EXECUTOR_ROOT))
        _add(FX_EXECUTOR_ROOT)
    if qaft:
        os.environ.setdefault("ARMSIM_ATLAS_TORCHAO_SRC", str(ATLAS_TORCHAO / "src"))
        _add(QAFT_REPO)


def phase_dirs(ptq_dir: Path | None = None, names=PHASE_NAMES):
    """{phase: (atlascc deployment, reference dump)} of a compiled PTQ directory (default: PHASES)."""
    P = Path(ptq_dir or PHASES)
    return {n: (P / "atlascc_v2" / n, P / "chipexact" / f"{n}_ref") for n in names}
