#!/usr/bin/env python3
"""VW MQB 系の試験取得で、定常の巡航の輪速の比のずれ (toyota_wheel_baseline.py と同じ指標) を、ワイパーの有無で比べる。

  uv run python scripts/hydroplaning/vw_wheel_dev.py --out out/hydroplaning/<run>

条件・窓は configs/hydroplaning/toyota_wheel_baseline.yaml の cond・window_s を使う。ブレーキは ESP_Fahrer_bremst、
直進は ESP_Gierrate、加減速は ESP_Laengsbeschl (縦加速度の確かめは未完了) で見る。ワイパーは 0.5 s ごとの状態で分ける。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vw_signal_check as V  # noqa: E402
from toyota_wheel_baseline import roll  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--baseline_config", default="configs/hydroplaning/toyota_wheel_baseline.yaml")
    a = ap.parse_args(); out = Path(a.out)
    if out.exists(): raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    bc = yaml.safe_load(open(a.baseline_config)); c = bc["cond"]; hz = bc["grid_hz"]
    sig = yaml.safe_load(open("configs/hydroplaning/vw_signals.yaml"))["signals"]
    qu = pd.read_csv("out/hydroplaning/20261202_r3_vw_signal_check/segments.csv").set_index("segment").QUATTRO_frac
    pools = {(w, q): ([], []) for w in (0, 1) for q in (0, 1)}
    rows = []
    for f in sorted(V.SEG.glob("*/*/*/rlog.zst")):
        name = "/".join(f.parts[-4:-1]); can = V.read_rlog(f).can
        bus = {}
        for s in sig.values():
            m = (can.address == s["can_id"]) & ((can.src & 0x80) == 0)
            if m.any(): bus[s["can_id"]] = int(np.bincount(can.src[m] & 0x7F).argmax())
        g = np.arange(can.t.min() + 1, can.t.max() - 1, 1 / hz)
        x = {}
        for k in ["WS_VL", "WS_VR", "WS_HL", "WS_HR", "YAW", "AX", "DRIVER_BRAKE", "WIPER_FRONT"]:
            t, v = V.decode(can, sig[k], bus.get(sig[k]["can_id"], -1))
            if len(t) < 10: x = None; break
            x[k] = np.interp(g, t, v)
        if x is None: continue
        W = np.vstack([x["WS_VL"], x["WS_VR"], x["WS_HL"], x["WS_HR"]]); v = W.mean(0)
        m = (v >= c["min_speed_kmh"]) & (np.abs(x["YAW"]) <= c["max_abs_yaw_dps"]) & (np.abs(x["AX"]) <= c["max_abs_ax"]) & (x["DRIVER_BRAKE"] < 0.5)
        if m.sum() < 10 * hz: continue
        n = int(bc["window_s"] * hz)
        fr = (W[0] + W[1]) / (W[2] + W[3])
        fd = np.abs(roll(fr / np.median(fr[m]) - 1, n))
        rel = W / v; rel = rel / np.median(rel[:, m], axis=1, keepdims=True) - 1
        wd = np.nanmax(np.abs(np.vstack([roll(r, n) for r in rel])), axis=0)
        wip = x["WIPER_FRONT"] > 0.5; q = int(qu.get(name, 0) > 0.5)
        for wflag in (0, 1):
            mm = m & (wip == bool(wflag)) & np.isfinite(fd) & np.isfinite(wd)
            if mm.any():
                pools[(wflag, q)][0].append(fd[mm]); pools[(wflag, q)][1].append(wd[mm])
        rows.append(dict(segment=name, quattro=q, cruise_s=m.sum() / hz, wiper_cruise_s=(m & wip).sum() / hz,
                         fr_dev_max=float(np.nanmax(fd[m])), wheel_dev_max=float(np.nanmax(wd[m]))))
    pd.DataFrame(rows).to_csv(out / "segments.csv", index=False)
    summ = {}
    for (w, q), (F, Wd) in pools.items():
        if not F: continue
        F, Wd = np.concatenate(F), np.concatenate(Wd)
        summ[f"wiper{w}_quattro{q}"] = dict(cruise_min=round(len(F) / hz / 60, 1),
            fr_dev_pct={p: round(float(np.percentile(F, p)) * 100, 3) for p in (50, 99, 99.9)},
            wheel_dev_pct={p: round(float(np.percentile(Wd, p)) * 100, 3) for p in (50, 99, 99.9)},
            frac_over_1pct=dict(fr=round(float((F > 0.01).mean()), 5), wheel=round(float((Wd > 0.01).mean()), 5)))
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
