#!/usr/bin/env python3
"""CHEVROLET_BOLT_EUV の試験取得 (200 セグメント) で、回生・操作・モード・先行車の信号を確かめる (skill signal-verify、cold_regen)。

使い方:
  uv run python scripts/cold_regen/bolt_signal_check.py --out out/cold_regen/<run_id>

  P 各メッセージのバスと周期 (どのバスで受信したか。送信フレームは除く)
  V 4 輪の車速の平均と VehicleSpeed (mph) の比
  I 高圧電池の電流の符号: 加速 (アクセルあり・dv/dt > 0.5) と減速 (アクセル・ブレーキなし・dv/dt < -0.3) の中央値
  E 電力の収支: アクセル・ブレーキなしの区間で、dv/dt を [V·I / v, 1, v²] に当てはめる。電池の電力で減速が説明できれば (R² が高い)、
    ブレーキを踏まない減速に隠れた摩擦の補償は小さい (補償されない車の手がかり。確定ではない)
  M ワンペダルのモード・回生のパドル・先行車の印の使われ方
"""
from __future__ import annotations
import argparse, collections, json
from pathlib import Path
import numpy as np, pandas as pd
import _bootstrap  # noqa: F401
from near_miss.config import REPO_ROOT, load_yaml
from near_miss.io.rlog import read_rlog
from near_miss.io.rlog_signals import decode_frame

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cold_regen" / "bolt_signals.yaml"
SEG = REPO_ROOT / "data" / "comma_car_segments_bolt" / "segments"


def buses(can, ids):
    tx = (can.src & 0x80) > 0
    bus = can.src & 0x7F
    dur = float(can.t.max() - can.t.min())
    out = {}
    for name, cid in ids.items():
        m = (can.address == cid) & ~tx
        c = collections.Counter(bus[m].tolist())
        out[name] = {int(b): round(n / dur, 1) for b, n in c.items()}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=str(DEFAULT_CONFIG)); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out)
    if out.exists(): raise SystemExit(f"{out} が既にある (上書きしない)")
    out.mkdir(parents=True)
    cfg = load_yaml(a.config); sig = cfg["signals"]
    ids = {k: v["can_id"] for k, v in sig.items()}
    files = sorted(SEG.glob("*/*/*/rlog*"))
    # 1 回目: バスを決める (最初の 20 件の多数決: 最も周期の高いバス)
    votes = collections.defaultdict(collections.Counter)
    for f in files[:20]:
        for k, d in buses(read_rlog(f).can, ids).items():
            if d: votes[k][max(d, key=d.get)] += 1
    bus_of = {k: (v.most_common(1)[0][0] if v else None) for k, v in votes.items()}
    specs = {k: {**v, "bus": bus_of.get(k)} for k, v in sig.items() if bus_of.get(k) is not None}
    rows, rates = [], []
    for f in files:
        name = "/".join(f.parts[-4:-1])
        can = read_rlog(f).can
        rates.append({"segment": name, **{k: d.get(bus_of.get(k), 0.0) if bus_of.get(k) is not None else 0.0 for k, d in buses(can, ids).items()}})
        df = decode_frame(can, specs, hz=cfg["check"]["grid_hz"])
        n = int(cfg["check"]["smooth_s"] * cfg["check"]["grid_hz"])
        ws = [c for c in ("WS_FL", "WS_FR", "WS_RL", "WS_RR") if c in df]
        df["v"] = df[ws].mean(axis=1) / 3.6 if ws else np.nan
        df["dvdt"] = np.gradient(df.v.rolling(n, center=True, min_periods=1).mean().values, 0.1)
        r = {"segment": name}
        if "VEHICLE_SPEED" in df:
            m = df.v > 3
            r["V_ratio_ws_over_vs"] = float((df.v[m] / (df.VEHICLE_SPEED[m] * 0.44704)).median()) if m.any() else np.nan
        gas = df.get("ACCEL_PEDAL", pd.Series(np.nan, index=df.index))
        brk = df.get("BRAKE_PRESSED", pd.Series(np.nan, index=df.index))
        P = df.HV_BATT_V * df.HV_BATT_A if {"HV_BATT_V", "HV_BATT_A"} <= set(df) else pd.Series(np.nan, index=df.index)
        acc = (gas > 0) & (df.dvdt > 0.5) & (df.v > 3)
        dec = (gas <= 0) & (brk == 0) & (df.dvdt < -0.3) & (df.v > 3)
        r["I_median_accel"] = float(df.HV_BATT_A[acc].median()) if acc.any() else np.nan
        r["I_median_decel_nobrake"] = float(df.HV_BATT_A[dec].median()) if dec.any() else np.nan
        r["n_accel"], r["n_decel_nobrake"] = int(acc.sum()), int(dec.sum())
        co = (gas <= 0) & (brk == 0) & (df.v > 5) & P.notna()
        if co.sum() >= 50 and P[co].std() > 0:
            X = np.c_[P[co] / df.v[co], np.ones(co.sum()), df.v[co] ** 2]; y = df.dvdt[co].values
            b, *_ = np.linalg.lstsq(X, y, rcond=None); res = y - X @ b
            r.update({"E_coef_P_over_v": b[0], "E_m_eff_kg_if_charge_positive": (1 / b[0]) if b[0] > 0 else np.nan,
                      "E_m_eff_kg_if_charge_negative": (-1 / b[0]) if b[0] < 0 else np.nan, "E_r2": 1 - res.var() / y.var(),
                      "E_resid_std": res.std(), "E_n": int(co.sum())})
        for k in ("SINGLE_PEDAL", "ACC_LEAD_CAR"):
            if k in df: r[f"M_frac_{k}"] = float((df[k] > 0).mean())
        if "REGEN_PADDLE" in df: r["M_frac_paddle_nonzero"] = float((df.REGEN_PADDLE > 0).mean())
        if "USER_BRAKE_PRESSURE" in df and brk.notna().any():
            r["B_ubp_median_pressed"] = float(df.USER_BRAKE_PRESSURE[brk == 1].median()) if (brk == 1).any() else np.nan
            r["B_ubp_frac_pos_not_pressed"] = float((df.USER_BRAKE_PRESSURE[brk == 0] > 0).mean())
        rows.append(r)
    R = pd.DataFrame(rows); Q = pd.DataFrame(rates)
    R.to_csv(out / "per_segment.csv", index=False); Q.to_csv(out / "rates.csv", index=False)
    def s(c): return [round(float(R[c].quantile(q)), 3) for q in (.25, .5, .75)] if c in R and R[c].notna().any() else None
    summ = {"n_segments": len(files), "bus_of": bus_of,
            "rate_hz_median": {k: float(Q[k].median()) for k in ids}, "frac_segments_present": {k: float((Q[k] > 0).mean()) for k in ids},
            **{c: s(c) for c in R.columns if c != "segment"}}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=str))

if __name__ == "__main__":
    main()
