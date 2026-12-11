"""生产融合权重的落地文件（tuning.json）"""
import json
from pathlib import Path

from .config import DATA_DIR

TUNING_PATH = DATA_DIR / "tuning.json"


def load_tuning(path: Path = None) -> dict | None:
    p = path or TUNING_PATH
    try:
        return json.loads(Path(p).read_text("utf-8"))
    except (OSError, ValueError):
        return None


def write_tuning(config: dict, path: Path = None) -> None:
    p = Path(path or TUNING_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(config, ensure_ascii=False, indent=2), "utf-8")


def resolve_weights(cli_weights: dict | None, tuning: dict | None):
    """返回 (红球权重, 蓝球权重)；CLI 只覆盖红球，蓝球始终取 tuning"""
    red = cli_weights if cli_weights else (tuning or {}).get("red")
    blue = (tuning or {}).get("blue")
    return red, blue
