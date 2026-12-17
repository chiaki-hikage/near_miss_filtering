"""本の一覧を、別々のプロセスで流せるように分ける (ProcessPool を使わない分割)。

各プロセスに --part p --nparts N を渡し、通しの番号 idx の剰余で本を分ける。出力のファイル名は通しの番号のままなので、
分割の数を変えても、途中で止めて流し直しても、同じ本は同じファイルになる (既にあれば飛ばす)。
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

COLS = ["make", "key", "dongle", "seg"]


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--segments", default="", help="本の一覧の CSV (make,key,dongle,seg)。省くと設定の segments_csv")
    ap.add_argument("--exclude", default="", help="飛ばす本の一覧の CSV (seg の列)。例: 処理済みの標本")
    ap.add_argument("--include", default="", help="この一覧の本だけを流す CSV (seg の列)。番号は --segments の一覧の通しのまま")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)


def select(repo: Path, default_csv: str, a: argparse.Namespace) -> pd.DataFrame:
    """通しの番号 idx を付けた一覧から、この分割の分を返す。idx は除外の前の一覧の行番号 (標本の既存の番号と一致させるため)。"""
    segs = pd.read_csv(repo / (a.segments or default_csv), low_memory=False)[COLS].reset_index(drop=True)
    segs["idx"] = segs.index
    if a.include:
        segs = segs[segs.seg.isin(set(pd.read_csv(repo / a.include, usecols=["seg"]).seg))]
    if a.exclude:
        segs = segs[~segs.seg.isin(set(pd.read_csv(repo / a.exclude, usecols=["seg"]).seg))]
    if not 0 <= a.part < a.nparts:
        raise SystemExit(f"--part {a.part} は 0..{a.nparts - 1} の外")
    return segs[segs.idx % a.nparts == a.part]


def suffix(a: argparse.Namespace) -> str:
    """分割ごとの一覧・進みの記録のファイル名の後ろ (分割しないときは空で、前と同じ名前)。"""
    return f"_part{a.part}" if a.nparts > 1 else ""


def atomic_savez(path: Path, **arrs) -> None:
    """npz を一時の名前に書いてから置き換える (途中で止まっても、壊れた npz を「処理済み」と見なさないため)。"""
    import os
    import numpy as np
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, path)


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    import os
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def previous_rows(path: Path) -> dict:
    """前の実行の本ごとの記録 (idx → 行)。再開のときに、処理済みの本の情報 (車種・panda の型・長さなど) を失わないため。"""
    if not path.exists():
        return {}
    P = pd.read_csv(path, low_memory=False)
    return {int(r["idx"]): r for r in P.to_dict("records") if str(r.get("status", "")).startswith(("ok", "no_can"))}
