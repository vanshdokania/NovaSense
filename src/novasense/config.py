from pathlib import Path
from typing import Any
import yaml

ROOT = Path(__file__).resolve().parents[2]

def load_config(path: Path | str | None = None) -> dict[str, Any]:
    if path:
        cfg_path = Path(path)
    else:
        cfg_path = ROOT / "configs" / "default.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(ROOT)
    return cfg


def resolve_path(cfg: dict[str, Any], relative: str) -> Path:
    return ROOT / relative
