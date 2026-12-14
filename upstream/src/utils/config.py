"""Config loading and run snapshots."""

import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _ns(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in obj.items()})
    return obj


def resolve(p: str | None) -> Path | None:
    """Resolve a config path; relative paths are relative to the repo root."""
    if p is None:
        return None
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_config(path: str | Path = ROOT / "config" / "config.yaml") -> SimpleNamespace:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = _ns(raw)
    cfg._raw = raw
    cfg._path = Path(path)
    return cfg


def git_hash() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def start_run(cfg: SimpleNamespace, name: str) -> Path:
    """Create outputs/runs/<timestamp>_<name>/ with config snapshot, git hash and env."""
    run_dir = resolve(cfg.paths.runs) / f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg._path, run_dir / "config.yaml")
    meta = {
        "argv": sys.argv,
        "git_hash": git_hash(),
        "python": sys.version,
        "platform": platform.platform(),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    try:
        freeze = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True
        ).stdout
        (run_dir / "requirements.freeze.txt").write_text(freeze)
    except OSError:
        pass
    return run_dir
