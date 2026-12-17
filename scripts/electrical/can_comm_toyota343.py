#!/usr/bin/env python3
"""CAN の通信の異常の波及の調査: Toyota の 0x343 (ACC_CONTROL) の途切れとクルーズの解除の順序 (r64 の候補)。
途切れの始まり (最後のフレーム) と、パンダの状態 (controlsAllowed・safetyTxBlocked、0.1 s ごと)・運転者の操作 (ブレーキ・アクセル)・
openpilot の操舵の要求・0x343 の取り消しの要求のビット・クルーズの状態の時刻を並べる。r49 (信号・パンダの状態) と r59 (途切れ) を読む。

  uv run python scripts/electrical/can_comm_toyota343.py --config configs/electrical/can_comm_survey.yaml --out out/electrical/<run>

時刻は r49 と r59 の共通の基準 (本の最初の CAN の記録の時刻)。パンダの状態は 0.1 s ごとなので、変化は「直前の値の時刻と最初の新しい値の時刻の間」として出す。
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, yaml

REPO = Path(__file__).resolve().parents[2]


def onset(t, v, pred, t_from, t_to):
    """[t_from, t_to] の中で、pred が偽から真に変わった最初の時刻 (前の値の時刻, 新しい値の時刻)"""
    if t is None or len(t) < 2:
        return (np.nan, np.nan)
    p = pred(v)
    i = np.where(~p[:-1] & p[1:])[0] + 1
    i = i[(t[i] >= t_from) & (t[i] <= t_to)]
    return (float(t[i[0] - 1]), float(t[i[0]])) if len(i) else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); Q = cfg["toyota343"]
    out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    C = pd.read_csv(REPO / Q["candidates"]); C = C[(C.make == "TOYOTA") & C.keep_ids.fillna("").str.contains("0x343")]
    S49 = pd.read_csv(REPO / Q["p1_dir"] / "segments.csv").set_index("seg")
    S59 = pd.read_csv(REPO / Q["extract_dir"] / "segments.csv").set_index("seg")
    lo, hi = Q["win_s"]; rows = []
    for c in C.itertuples():
        z = np.load(REPO / Q["p1_dir"] / S49.loc[c.seg, "file"]); z2 = np.load(REPO / Q["extract_dir"] / S59.loc[c.seg, "file"])
        G = pd.DataFrame(z2["gaps"], columns=z2["gaps_cols"])
        g = G[(G.addr == 835) & G.src.isin([0, 128]) & ((G.t - c.t_L2).abs() < 0.3)].sort_values("t")
        tg = float(g.t.min()); srcs = ",".join(str(int(s)) for s in sorted(g.src.unique()))
        I = pd.DataFrame(z2["ids"], columns=z2["ids_cols"]); n343 = {int(r.src): int(r.n) for r in I[I.addr == 835].itertuples()}
        sg = lambda k: (z[f"s_{k}_t"].astype(float), z[f"s_{k}_v"].astype(float)) if f"s_{k}_t" in z.files and len(z[f"s_{k}_t"]) else (None, None)
        pt = z["p_t"].astype(float); ca = z["p_controlsAllowed"].astype(float); tb = z["p_safetyTxBlocked"].astype(float)
        a_, b_ = tg + lo, tg + hi
        r = dict(seg=c.seg, t_gap=round(tg, 3), gap_srcs=srcs, n343_by_src=json.dumps(n343), gap_dur=round(float(g.dur.max()), 3))
        ca_off = onset(pt, ca, lambda v: v < 0.5, a_, b_); r["ctrl_allowed_off"] = [round(x - tg, 3) for x in ca_off]
        m = (pt >= a_) & (pt <= b_); r["ctrl_allowed_before"] = float(ca[(pt < tg)][-1]) if (pt < tg).any() else np.nan
        r["tx_blocked_inc"] = float(np.nansum(np.diff(tb[m]))) if m.sum() > 1 else 0.0
        for k, pred, nm in [("brake_550", lambda v: v > 0.5, "brake_on"), ("gas_released", lambda v: v < 0.5, "gas_on"),
                            ("cruise_active", lambda v: v < 0.5, "cruise_off"), ("steer_req_tx", lambda v: v < 0.5, "op_steer_req_off"),
                            ("cancel_req_tx", lambda v: v > 0.5, "cancel_tx_on"), ("cancel_req_bus0", lambda v: v > 0.5, "cancel_bus0_on")]:
            t, v = sg(k); o = onset(t, v, pred, a_, b_); r[nm] = round(o[1] - tg, 3) if np.isfinite(o[1]) else None
            if t is not None:
                mm = t < tg; r[f"{k}_before"] = float(v[mm][-1]) if mm.any() else None
        t, v = sg("speed_kmh"); r["speed"] = round(float(np.interp(tg, t, v)), 1) if t is not None else None
        rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(out / "toyota343_timeline.csv", index=False)
    print(R.to_string())


if __name__ == "__main__":
    main()
