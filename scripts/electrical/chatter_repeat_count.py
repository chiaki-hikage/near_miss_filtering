#!/usr/bin/env python3
"""予備調査の 0/1 の短い反転を、「短時間に ON/OFF を繰り返す」イベントにまとめて数え直す。

  uv run python scripts/electrical/chatter_repeat_count.py --config configs/electrical/chatter_repeat.yaml --out out/electrical/<run>

同じ本・同じ信号で、0.1 s 未満の反転の始まりの間隔が pair_gap_s 以下で続くものを 1 つのイベントにまとめ、
反転が min_runs 以上のイベントだけを「繰り返し」として残す。文脈 (ACC・操舵の要求・LKA・openpilot・2 s 以内の結果) は
最初の反転の候補の値を使う (予備調査で付けた値)。
出力: repeat_events.csv (イベントごと)、summary.csv (信号ごと)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]


def group_runs(c: pd.DataFrame, gap: float) -> pd.DataFrame:
    c = c.sort_values(["kind", "seg", "t"]).copy()
    c["vehicle"] = c.seg.str.split("/").str[0]  # 車両 (dongle) は本の名前の頭
    new = (c.kind != c.kind.shift()) | (c.seg != c.seg.shift()) | (c.t - c.t.shift() > gap)
    c["ev"] = new.cumsum()
    agg = c.groupby("ev").agg(
        kind=("kind", "first"), make=("make", "first"), key=("key", "first"), vehicle=("vehicle", "first"), seg=("seg", "first"),
        t_start=("t", "first"), t_last=("t", "last"), dur_last=("dur", "last"), n_runs=("t", "size"),
        values=("value", lambda v: "".join(str(int(x)) for x in v)), spd=("spd", "first"),
        acc_active=("c_acc_active", "first"), steer_req=("c_steer_req", "first"), lka=("c_lka", "first"), op=("c_op", "first"),
        brake=("c_brake", "max"), gas=("c_gas", "max"), drv_abs=("c_drv_abs", "max"),
        acc_off_2s=("o_acc_off", "max"), lka_tmpfault_2s=("o_lka_tmpfault", "max"), jerk_abs_2s=("o_jerk_abs", "max"))
    agg["span_s"] = agg.t_last + agg.dur_last - agg.t_start
    return agg.drop(columns=["t_last", "dur_last"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config))
    run = REPO / cfg["survey_run"]
    out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    ev = pd.read_csv(run / "events.csv", low_memory=False)
    ch = ev[ev.kind.str.startswith("chatter")].copy()
    sm = pd.read_csv(run / "summary_by_kind.csv")
    sm = sm[sm.kind.str.startswith("chatter")].groupby("kind").events.sum()
    kept = ch.kind.value_counts()
    lost = {k: int(sm[k] - kept.get(k, 0)) for k in sm.index if sm[k] != kept.get(k, 0)}
    print("打ち切りで落ちた候補:", lost or "なし")
    g = group_runs(ch, cfg["pair_gap_s"])
    rep = g[g.n_runs >= cfg["min_runs"]].copy()
    rep["moving"] = rep.spd >= cfg["moving_kmh"]
    rep.to_csv(out / "repeat_events.csv", index=False)
    rows = []
    for k in sorted(set(g.kind)):
        gk = g[g.kind == k]; r = rep[rep.kind == k]; rm = r[r.moving]
        rows.append(dict(
            kind=k, short_reversals=int(ch.kind.eq(k).sum()), single_events=int((gk.n_runs == 1).sum()),
            repeat_events=len(r), repeat_moving=len(rm), repeat_moving_segs=rm.seg.nunique(), repeat_moving_vehicles=rm.vehicle.nunique(),
            repeat_moving_per_h=len(rm) / cfg["toyota_moving_h"],
            n_runs_max=int(r.n_runs.max()) if len(r) else 0, n_runs_ge3=int((r.n_runs >= 3).sum()),
            span_med_s=float(rm.span_s.median()) if len(rm) else np.nan, span_max_s=float(rm.span_s.max()) if len(rm) else np.nan,
            spd_med=float(rm.spd.median()) if len(rm) else np.nan,
            moving_acc_active=int((rm.acc_active == 1).sum()), moving_op=int((rm.op == 1).sum()),
            moving_acc_off_2s=int((rm.acc_off_2s == 1).sum()), moving_lka_tmpfault_2s=int((rm.lka_tmpfault_2s == 1).sum()),
            top_vehicle_share=float(rm.vehicle.value_counts().iloc[0] / len(rm)) if len(rm) else np.nan))
    s = pd.DataFrame(rows); s.to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(s.T)


if __name__ == "__main__":
    main()
