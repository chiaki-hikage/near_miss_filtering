#!/usr/bin/env python3
"""分割で流した抽出の記録 (segments_part*.csv) をまとめ、失敗・重複・未処理を確かめる。

  uv run python scripts/electrical/merge_parts.py --run out/electrical/<run> --segments out/electrical/20261216_r72_full_segment_list/segments_full.csv

出力 (run の下): segments.csv (まとめた一覧。後の処理はこれを読む)、merge_check.json (件数と確かめた結果)、
not_done.csv (一覧にあって ok でない本: 失敗・未処理)
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--segments", required=True)
    a = ap.parse_args(); run = REPO / a.run
    L = pd.read_csv(REPO / a.segments, low_memory=False); L["idx"] = L.index
    parts = sorted(run.glob("segments_part*.csv"))
    R = pd.concat([pd.read_csv(p, low_memory=False).assign(part=p.stem) for p in parts], ignore_index=True)
    dup = R[R.duplicated("idx", keep=False)]
    R1 = R.drop_duplicates("idx", keep="last")
    files = {f.name for f in (run / "seg").glob("*.npz") if not f.name.endswith(".tmp.npz")}
    tmp = sorted(f.name for f in (run / "seg").glob("*.tmp.npz"))
    ok = R1[R1.status.astype(str).str.startswith("ok")]
    miss_file = ok[~ok.file.str.removeprefix("seg/").isin(files)]
    seg_mismatch = R1.merge(L[["idx", "seg"]], on="idx", suffixes=("", "_list")).query("seg != seg_list")
    not_done = L[~L.idx.isin(set(ok.idx))].merge(R1[["idx", "status"]], on="idx", how="left").fillna({"status": "未処理"})
    orphan = sorted(files - {f.removeprefix("seg/") for f in ok.file})
    chk = dict(list_n=len(L), parts=len(parts), rows=len(R), dup_idx_rows=len(dup), ok=len(ok), status=R1.status.astype(str).str.split(":").str[0].value_counts().to_dict(),
               not_done=len(not_done), not_done_by_status=not_done.status.astype(str).str.split(":").str[0].value_counts().to_dict(),
               ok_without_file=len(miss_file), seg_name_mismatch=len(seg_mismatch), npz_files=len(files), orphan_npz=len(orphan), tmp_npz=len(tmp),
               size_gb=round(sum((run / "seg" / f).stat().st_size for f in files) / 1e9, 2))
    R1.sort_values("idx").to_csv(run / "segments.csv", index=False)
    not_done.to_csv(run / "not_done.csv", index=False)
    json.dump(chk, open(run / "merge_check.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(chk, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
