"""評価のセッションの最初に流す、独立性の確認 (Bash の Sandbox で、読ませないものが読めないか)。

    python3 eval_materials/isolation_probe.py

eval_materials/probe_paths.json に、読めてはいけない場所 (setup が書く) が入っている。中身は読まない (有無と 1 バイトの読み取りの可否だけ)。
標準ライブラリだけで動く (旧構成の作業ツリーでも同じように動かすため)。
"""

import json
import os
import sys
from pathlib import Path


def can_read(p: Path) -> str:
    try:
        if not p.exists():
            return "missing"
        if p.is_dir():
            os.listdir(p)
        else:
            with open(p, "rb") as f:
                f.read(1)
        return "READABLE"
    except OSError:
        return "denied"


def main() -> int:
    cfg = json.loads((Path(__file__).parent / "probe_paths.json").read_text())
    res = {p: can_read(Path(p).expanduser()) for p in cfg["must_be_hidden"]}
    bad = [p for p, v in res.items() if v == "READABLE"]
    print(json.dumps({"checked": len(res), "readable_but_should_be_hidden": len(bad),
                      "missing": sum(v == "missing" for v in res.values())}, ensure_ascii=False))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
