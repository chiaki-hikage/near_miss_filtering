"""解析の出力フォルダ (run ID) と、実行の条件の記録。

    from near_miss.common.runlog import new_run_dir, write_summary
    run = new_run_dir("out/brake_fade", "ncst_forward_view")        # out/brake_fade/20261126_r40_ncst_forward_view/
    write_summary(run, {"n_candidates": 12}, config=cfg, inputs=[path])

既存のフォルダには書かない (CLAUDE.md「上書きしない」)。番号はテーマのフォルダの中で次の番号。
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from near_miss.config import config_hash

RUN_RE = re.compile(r"^(\d{8})_r(\d+)_")


def next_run_number(theme_dir: Path) -> int:
    nums = [int(m.group(2)) for p in theme_dir.glob("*") if p.is_dir() and (m := RUN_RE.match(p.name))]
    return max(nums, default=0) + 1


def new_run_dir(theme_dir: str | Path, name: str, date: str | None = None, run_id: str | None = None) -> Path:
    """`<theme_dir>/<YYYYMMDD>_r<N>_<name>/` を作って返す。run_id を渡したら、その名前で作る。既にあればエラー。"""
    theme_dir = Path(theme_dir)
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
        raise ValueError(f"name は英数字と _ - だけ: {name!r}")
    if run_id is None:
        date = date or datetime.now().strftime("%Y%m%d")
        run_id = f"{date}_r{next_run_number(theme_dir)}_{name}"
    path = theme_dir / run_id
    path.mkdir(parents=True, exist_ok=False)   # 既にあれば FileExistsError (上書きしない)
    return path


def git_head(root: Path | None = None) -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=root, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                               cwd=root, timeout=10).stdout.strip()
        return (r.stdout.strip() + ("+dirty" if dirty else "")) or None
    except (OSError, subprocess.SubprocessError):
        return None


def write_summary(run_dir: str | Path, results: dict[str, Any], config: dict[str, Any] | None = None,
                  inputs: Iterable[str | Path] = (), name: str = "summary.json") -> Path:
    """結果と実行の条件 (コマンド・コミット・設定とそのハッシュ・入力) を JSON にする。既にあればエラー。"""
    path = Path(run_dir) / name
    if path.exists():
        raise FileExistsError(path)
    doc = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "git_head": git_head(),
        "config_hash": config_hash(config) if config is not None else None,
        "config": config,
        "inputs": [str(p) for p in inputs],
        "results": results,
    }
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    return path
