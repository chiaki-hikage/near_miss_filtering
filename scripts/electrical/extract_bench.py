#!/usr/bin/env python3
"""抽出の処理時間・メモリ・容量と、プロセスの数による速さを測る (全量の処理の前の測定)。

本の組ごとに、抽出のスクリプトを N 個の独立したプロセス (--part p --nparts N) で起動し、os.wait4 で各プロセスの最大 RSS を受け取る。
ProcessPool は使わない。番号は全量の一覧の通しのまま (--segments 全量 --include 組) なので、出力は全量の処理で再利用できる。
  uv run python scripts/electrical/extract_bench.py --out out/electrical/<run> --full <segments_full.csv> --groups g1:1 g4:4 g8:8
"""
from __future__ import annotations
import argparse, os, subprocess, sys, time
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
EXTRACTORS = {
    "p1": ("scripts/electrical/additional_extract.py", "configs/electrical/additional_survey.yaml"),
    "comm": ("scripts/electrical/can_comm_extract.py", "configs/electrical/can_comm_survey.yaml"),
}


def run_group(ext: str, out: Path, full: str, include: Path, nprocs: int) -> dict:
    script, cfg = EXTRACTORS[ext]
    od = out / f"{ext}_{include.stem}"
    t0 = time.time(); procs = {}
    for p in range(nprocs):
        cmd = [sys.executable, str(REPO / script), "--config", cfg, "--out", str(od.relative_to(REPO)), "--segments", full,
               "--include", str(include.relative_to(REPO)), "--part", str(p), "--nparts", str(nprocs)]
        procs[subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.DEVNULL, stderr=open(out / f"{ext}_{include.stem}_{p}.err", "w")).pid] = p
    rss, rc = [], []
    while procs:
        pid, status, ru = os.wait4(-1, 0)
        if pid in procs:
            procs.pop(pid); rss.append(ru.ru_maxrss / 2**20); rc.append(os.waitstatus_to_exitcode(status))   # macOS: ru_maxrss はバイト
    wall = time.time() - t0
    S = pd.concat([pd.read_csv(f) for f in od.glob("segments*.csv")])
    npz = list((od / "seg").glob("*.npz")); size = sum(f.stat().st_size for f in npz)
    n = len(S)
    return dict(extractor=ext, group=include.stem, nprocs=nprocs, n_segs=n, n_ok=int(S.status.astype(str).str.startswith("ok").sum()),
                wall_s=round(wall, 1), segs_per_s=round(n / wall, 2), read_s_mean=round(S.read_s.mean(), 3) if "read_s" in S else None,
                rss_max_MB=round(max(rss), 0), rss_sum_MB=round(sum(rss), 0), exit_codes=",".join(map(str, sorted(set(rc)))),
                npz_n=len(npz), MB_per_seg=round(size / max(len(npz), 1) / 2**20, 3))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--full", required=True)
    ap.add_argument("--groups", nargs="+", required=True, help="組の名前:プロセスの数 (組の一覧は <out>/lists/<名前>.csv)")
    ap.add_argument("--extractors", nargs="+", default=list(EXTRACTORS))
    a = ap.parse_args(); out = REPO / a.out
    rows = []
    for ext in a.extractors:          # 抽出の種類・組は順に流す (同時に流すと測定が混ざる)
        for g in a.groups:
            name, n = g.split(":")
            rows.append(run_group(ext, out, a.full, out / "lists" / f"{name}.csv", int(n))); print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out / "bench.csv", index=False)


if __name__ == "__main__":
    main()
