#!/usr/bin/env python3
"""PCS の作動のうち、動く先行車での TTC ≤ 3 s が無い回 (静止物を含む物体だけで TTC ≤ 3 s、または先行物なし) について、
自車がその物体の位置を止まらずに通り過ぎたかを確かめる (physics-reviewer の結果の確認 #1)。

物体の絶対速度 ≈ 0 で、自車が作動から T 秒の間に d0 + pass_margin_m 以上進み、止まっていなければ「通り過ぎた」
= 物体は進路の上に無かった (誤作動の可能性)。自車が d0 の手前で止まった・減速して近づかなかったなら、止まった物への作動と整合。
減速は 0.3 s の移動平均の後に微分する (平滑しない微分は 13 m/s² のような物理的にありえない値になる)。

  uv run python scripts/electrical/pcs_pass_check.py --config configs/electrical/pcs_pass_check.yaml --out out/electrical/<run>
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts" / "acc_handover")]
from near_miss.io.rlog import read_rlog_ext  # noqa: E402
from toyota_scan import grid_all, lead_tracks  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); scan = yaml.safe_load(open(REPO / cfg["scan_config"])); hz = scan["grid_hz"]
    out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    R = pd.read_csv(REPO / cfg["classified_csv"])
    rows = []
    for _, e in R.iterrows():
        rx = read_rlog_ext(REPO / scan["dataset"]["root"] / e.seg.replace("/s", "") / "rlog.zst", tolerant=True)
        g, c, _ = grid_all(rx, scan); v = c["speed_kmh"] / 3.6
        c.update(lead_tracks(rx, g, v, e.key, scan))
        i0 = int(np.argmin(np.abs(g - e.t)))
        k = int(cfg["smooth_s"] * hz)
        vs = pd.Series(v).rolling(k, center=True, min_periods=k).mean().to_numpy()   # 欠測を含む窓は NaN のまま (補完しない)
        acc = np.gradient(vs, 1 / hz)
        post = slice(i0, min(i0 + int(3 * hz), g.size))
        r = {"j": e.j, "key": e.key, "v_kmh": e.v_kmh, "stk_ttc_min": e.stk_ttc_min, "any_ttc_min": e.any_ttc_min,
             "decel_max_post_smoothed": float(np.nanmax(-acc[post]))}
        for src in ("stk", "any"):
            d0 = c[f"lead_{src}_d"][i0]; vr = c[f"lead_{src}_v"][i0]
            r[f"{src}_d0"] = float(d0); r[f"{src}_obj_abs_v"] = float(v[i0] + vr) if np.isfinite(vr) else np.nan
        T = cfg["travel_s"]; i1 = min(i0 + int(T * hz), g.size - 1)
        r["travel_m"] = float(np.nansum(v[i0:i1]) / hz); r["v_end_kmh"] = float(c["speed_kmh"][i1]); r["v_min_kmh"] = float(np.nanmin(c["speed_kmh"][i0:i1 + 1]))
        r["seg_left_s"] = float(g[-1] - g[i0])
        rows.append(r)
    D = pd.DataFrame(rows)
    target = ~(D.stk_ttc_min <= cfg["ttc_ok_s"])
    D["target"] = target
    d0 = D.any_d0; static = D.any_obj_abs_v.abs() <= cfg["static_abs_v_mps"]
    passed = (D.travel_m >= d0 + cfg["pass_margin_m"]) & (D.v_min_kmh > cfg["stopped_kmh"])
    short = D.seg_left_s < cfg["travel_s"]
    D["cls"] = np.select(
        [~target, target & short, target & static & passed, target & static & ~passed, target & ~static],
        ["動く先行車で TTC ≤ 3 s", "セグメントが先に終わる (判定できない)", "静止物を止まらずに通り過ぎた (誤作動の可能性)", "静止物の手前で止まった・近づかなかった (止まった物への作動と整合)", "物体は動いている (対向・横切りなど。要確認)"], "")
    D.to_csv(out / "pcs_pass.csv", index=False)
    s = {"events": int(len(D)), "target": int(target.sum()), "by_class": D.cls.value_counts().to_dict(),
         "decel_ge_4_smoothed": int((D.decel_max_post_smoothed >= 4).sum()), "decel_max_smoothed": float(D.decel_max_post_smoothed.max()), "config": cfg}
    json.dump(s, open(out / "summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "config"}, ensure_ascii=False, indent=1))
    print(D[D.target].round(2).to_string())


if __name__ == "__main__":
    main()
