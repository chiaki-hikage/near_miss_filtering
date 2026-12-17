#!/usr/bin/env python3
"""全量 43,684 本の一覧 (make・key・dongle・seg・標本か) を、12/8 の全量の走査の一覧から作る。rlog は読まない。

  uv run python scripts/electrical/full_segment_list.py --out out/electrical/<run>
入力: トヨタ out/acc_handover/20261208_r2・r7_toyota_scan/shard_*/segments.csv、VW out/electrical/20261208_r4・r5_vw_scan/part_*/segments.csv、
標本 out/electrical/20261209_r27_transient_margin_survey/segments.csv。出力 segments_full.csv、segments_bench.csv (標本の外から無作為 300 本)
"""
from __future__ import annotations
import argparse, glob
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--bench_n", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    T = pd.concat([pd.read_csv(f, usecols=["key", "seg"]) for f in glob.glob(str(REPO / "out/acc_handover/20261208_r[27]_toyota_scan/shard_*/segments.csv"))])
    T["make"] = "TOYOTA"
    V = pd.concat([pd.read_csv(f, usecols=["seg", "fingerprint"]) for f in glob.glob(str(REPO / "out/electrical/20261208_r[45]_vw_scan/part_*/segments.csv"))]).rename(columns={"fingerprint": "key"})
    V["make"] = "VW"
    A = pd.concat([T, V]); A["seg"] = A.seg.str.replace(r"/s$", "", regex=True); A["dongle"] = A.seg.str.split("/").str[0]
    n0 = len(A); A = A.drop_duplicates("seg")
    S = pd.read_csv(REPO / "out/electrical/20261209_r27_transient_margin_survey/segments.csv", usecols=["seg"])
    A["in_sample"] = A.seg.isin(set(S.seg))
    A = A[["make", "key", "dongle", "seg", "in_sample"]].sort_values(["make", "seg"]).reset_index(drop=True)
    out.mkdir(parents=True); A.to_csv(out / "segments_full.csv", index=False)
    B = A[~A.in_sample].sample(a.bench_n, random_state=a.seed); B.to_csv(out / "segments_bench.csv", index=False)
    print(n0, len(A), A.groupby(["make", "in_sample"]).size().to_dict(), "sample matched", int(A.in_sample.sum()), "/", len(S))


if __name__ == "__main__":
    main()
