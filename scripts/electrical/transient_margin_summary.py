#!/usr/bin/env python3
"""transient_margin_survey の出力を集計する (種類ごとの本・台・件数・走行 1 時間あたりの率と、危険度の文脈)。

  uv run python scripts/electrical/transient_margin_summary.py --run out/electrical/<run>

見かけの扱い (README に書く):
  - 通信の候補 (ID の欠け・カウンタ・チェックサム) は、同じ時刻 (±0.2 s) に panda の取りこぼし・あふれ・CAN コアのリセット・エラーの
    増分があれば「panda 側の可能性」、記録の途切れに重なれば「記録の途切れ」として分ける
  - 同じ時刻 (±0.1 s) に同じバスでほかの ID も欠けていれば「同時に複数」(送り手の ECU やゲートウェイの単位の欠けの可能性)
  - 停車中 (車速 < 10 km/h) の候補は別に数える
出力: summary_by_kind.csv、context_by_kind.csv、voltage_load.csv、voltage_by_vehicle.csv、events_moving.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
MOVING_KMH = 10.0


def tag_comm(E: pd.DataFrame) -> pd.DataFrame:
    E = E.copy()
    comm = E.kind.str.contains("gap|counter|checksum")
    E["apparent"] = ""
    if "panda_loss" in E:
        E.loc[comm & (E.panda_loss > 0), "apparent"] = "panda側"
    if "logging_overlap" in E:
        E.loc[comm & (E.logging_overlap == 1), "apparent"] = "記録の途切れ"
    # 同時に複数の ID が欠けた
    multi = pd.Series(0, index=E.index)
    if "src" not in E:
        E["n_same_time_gaps"] = multi
        return E
    g = E[E.kind.str.startswith(("id_gap", "tx_gap"))].sort_values(["seg", "src", "t"])
    for _, h in g.groupby(["seg", "src"]):
        t = h.t.to_numpy()
        n = np.array([np.count_nonzero(np.abs(t - x) <= 0.1) - 1 for x in t])
        multi.loc[h.index] = n
    E["n_same_time_gaps"] = multi
    return E


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); a = ap.parse_args()
    run = REPO / a.run
    S = pd.read_csv(run / "segments.csv", low_memory=False); E = pd.read_csv(run / "events.csv", low_memory=False)
    E["moving"] = E.spd >= MOVING_KMH
    E["vehicle"] = E.seg.str.split("/").str[0]
    E = tag_comm(E)
    hours = S.groupby("make").moving_s.sum() / 3600
    veh = S.groupby("make").dongle.nunique()
    rows = []
    for (make, kind), g in E.groupby(["make", "kind"]):
        gm = g[g.moving]
        rows.append(dict(make=make, kind=kind, events=len(g), events_moving=len(gm),
                         moving_not_apparent=int((gm.apparent == "").sum()),
                         segs_moving=gm.seg.nunique(), vehicles_moving=gm.vehicle.nunique(), vehicles_total=int(veh.get(make, 0)),
                         per_moving_h=len(gm) / hours.get(make, np.nan),
                         top_vehicle_share=float(gm.vehicle.value_counts(normalize=True).iloc[0]) if len(gm) else np.nan))
    K = pd.DataFrame(rows).sort_values(["make", "vehicles_moving"], ascending=[True, False])
    K.to_csv(run / "summary_by_kind.csv", index=False)
    # 危険度の文脈 (トヨタ、走行中、見かけでないもの)
    T = E[(E.make == "TOYOTA") & E.moving & (E.apparent == "")]
    if "c_acc_active" in T:
        C = T.groupby("kind").agg(n=("seg", "size"), vehicles=("vehicle", "nunique"), spd_med=("c_spd", "median"),
                                  acc_active=("c_acc_active", "mean"), steer_req=("c_steer_req", "mean"),
                                  mu_use_p90=("c_mu_use", lambda x: x.quantile(0.9)), drv_involved=("c_drv_abs", lambda x: (x >= 100).mean()),
                                  acc_off_2s=("o_acc_off", "mean"), lka_tmpfault_2s=("o_lka_tmpfault", "mean"),
                                  jerk_p90=("o_jerk_abs", lambda x: x.quantile(0.9)))
        C.round(3).to_csv(run / "context_by_kind.csv")
    # 電圧: 負荷の有無 × 運転の局面 の落ち込みの率
    vr = []
    for ld in ("eps", "brake", "absvsc"):
        for c in ("acc", "dec", "cru"):
            n1, d1 = S.get(f"v_n_{ld}_{c}", pd.Series(dtype=float)).sum(), S.get(f"v_drop_{ld}_{c}", pd.Series(dtype=float)).sum()
            n0, d0 = S.get(f"v_n_no{ld}_{c}", pd.Series(dtype=float)).sum(), S.get(f"v_drop_no{ld}_{c}", pd.Series(dtype=float)).sum()
            vr.append(dict(load=ld, phase=c, n_load=n1, drop_load=d1, rate_load=d1 / n1 if n1 else np.nan,
                           n_noload=n0, drop_noload=d0, rate_noload=d0 / n0 if n0 else np.nan))
    vr.append(dict(load="engine_start", phase="all", n_load=S.get("v_n_engstart", pd.Series(dtype=float)).sum(),
                   drop_load=S.get("v_drop_engstart", pd.Series(dtype=float)).sum()))
    V = pd.DataFrame(vr); V.to_csv(run / "voltage_load.csv", index=False)
    if "v_min_moving" in S:
        VB = S[S.v_min_moving.notna()].groupby(["make", "key", "dongle"]).agg(
            segs=("seg", "size"), v_min=("v_min_moving", "min"), below_12_s=("v_below_12.0_s", "sum"), below_11p5_s=("v_below_11.5_s", "sum")).reset_index()
        VB.to_csv(run / "voltage_by_vehicle.csv", index=False)
    E[E.moving].to_csv(run / "events_moving.csv", index=False)
    err = int(S.get("error", pd.Series(dtype=object)).notna().sum())
    print(f"本 {len(S)} (エラー {err})、走行 {hours.round(1).to_dict()} h、台 {veh.to_dict()}")
    pd.set_option("display.width", 250)
    print(K.to_string(index=False))
    if "c_acc_active" in T:
        print(C.round(2).to_string())
    print(V.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
