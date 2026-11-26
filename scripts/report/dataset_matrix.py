"""データセットのカタログ (configs/datasets/catalog.yaml) を、データセット × 信号の表にして出す。

    uv run python scripts/report/dataset_matrix.py                       # 全データセット × 全信号
    uv run python scripts/report/dataset_matrix.py --signals regen battery_temp ambient_temp speed accel_long
    uv run python scripts/report/dataset_matrix.py --internal-use ok conditional

記号: o そのまま / d 制約あり / x 無い / ? 調べていない。表は Markdown で標準出力に出す (ファイルは書かない)。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def matrix(cat: dict, signals: list[str], internal_use: list[str] | None = None) -> str:
    rows = ["| データセット | 企業内の利用 | " + " | ".join(signals) + " |", "|---|---|" + "---|" * len(signals)]
    for name, d in cat["datasets"].items():
        if internal_use and d.get("internal_use") not in internal_use:
            continue
        sig = d.get("signals") or {}
        rows.append(f"| {name} | {d.get('internal_use')} | " + " | ".join(str(sig.get(s, "?")) for s in signals) + " |")
    return "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=ROOT / "configs/datasets/catalog.yaml")
    ap.add_argument("--signals", nargs="+")
    ap.add_argument("--internal-use", nargs="+")
    a = ap.parse_args()
    cat = load(a.catalog)
    print(matrix(cat, a.signals or cat["signals_vocab"], a.internal_use))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
