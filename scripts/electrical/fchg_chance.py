#!/usr/bin/env python3
"""機能の経路の項目で、事象と機能の変化 (fchg) の重なりが偶然の重なりを上回るかを見る (physics-reviewer 2026-12-18 参1)。

  uv run python scripts/electrical/fchg_chance.py --stage1 out/electrical/<一次の run> --config configs/electrical/stage1_v23.yaml \
      --p1 out/electrical/20261216_r77_full_p1_extract --items low_volt sensor_stuck angle_pair abs_adas volt_dip volt_spike bus_load --out <csv>

事象の表 (一次の設定の tables) の base を満たす事象について、同じ本の機能の変化が [t + w0, t_end + w1] にある数 (観測) と、
同じ長さの区間を同じ本の中の乱数の時刻に置いたときの数 (n 回の平均・95 % 点) を比べる。規則の種類の条件 (fchg_kinds) も同じに当てる。
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]


def kinds_of(rule):
    m = re.search(r"fchg_kinds\.str\.contains\('([^']+)'\)", rule)
    return set(m.group(1).split("|")) if m else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage1", required=True); ap.add_argument("--config", required=True); ap.add_argument("--p1", required=True)
    ap.add_argument("--items", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); rng = np.random.default_rng(a.seed)
    F = pd.read_csv(REPO / a.stage1 / "fchg_events.csv"); F = F[F["pop"] == "full"] if "pop" in F else F
    P1 = pd.read_csv(REPO / a.p1 / "segments.csv", low_memory=False, usecols=["seg", "dur_s"]).set_index("seg").dur_s
    w0, w1 = cfg["function_change"]["window_s"]; rows = []
    T = {t["id"]: t for t in cfg["tables"]}
    for it in a.items:
        t = T[it]; kinds = kinds_of(t["rule"])
        Fk = F if kinds is None else F[F.kind.isin(kinds)]
        by = {s: g.t.to_numpy() for s, g in Fk.groupby("seg")}
        d = REPO / t["dir"] if "dir" in t else REPO / cfg["p2_dir"]
        if it in ("volt_dip", "volt_spike", "bus_load"):     # 全量の P2 の表 (r79)
            d = REPO / "out/electrical/20261216_r79_full_p2_screen"
        E = pd.read_csv(d / t["file"], low_memory=False).query(t["base"])
        E = E[E.seg.isin(set(P1.index))]
        te = E["t_end"].to_numpy() if (t.get("fchg_to_end") and "t_end" in E) else E.t.to_numpy()
        ln = np.maximum(te - E.t.to_numpy(), 0); segs = E.seg.to_numpy(); dur = P1.loc[segs].to_numpy()

        def count(ts):
            c = 0
            for s, x, L in zip(segs, ts, ln):
                f = by.get(s)
                if f is not None and (((f - x) >= w0) & ((f - (x + L)) <= w1)).any():
                    c += 1
            return c
        obs = count(E.t.to_numpy())
        sim = [count(rng.uniform(1.0, np.maximum(dur - ln - 1.0, 1.0001))) for _ in range(a.n)]
        rows.append(dict(item=it, n_events=len(E), fchg_kinds="any" if kinds is None else "|".join(sorted(kinds)), observed=obs,
                         chance_mean=float(np.mean(sim)), chance_p95=float(np.percentile(sim, 95)), ratio=obs / max(np.mean(sim), 1e-9)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
