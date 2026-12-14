#!/usr/bin/env python3
"""ブレーキの印 (0x226 BRAKE_PRESSED) の短い間の ON/OFF の繰り返し (2 回続いた反転) の場面を、同期した信号で確かめる。

  uv run python scripts/electrical/brake_chatter_pairs.py --config configs/electrical/brake_chatter_pairs.yaml --out out/electrical/<run>

見ること:
- 正常な操作か: 同じ時刻のペダルの変位 (0x226)・踏力の値 (0x224)・もう 1 つのブレーキの印 (0x224 bit5) が一緒に動いたか
- 電気的な揺れか: 印だけが反転し、ペダルの量が動いていない
- 影響: 反転の後 outcome_s の間の ax・ジャーク・制動力 (HV)・ACC・LKA の状態の変化
出力: pair_<番号>.png (左: 前後の窓、右: 拡大で生のフレーム)、table_pairs.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from electrical.transient_margin_detail import load  # noqa: E402
from electrical.transient_margin_survey import dec  # noqa: E402
from near_miss.io.rlog import load_schema  # noqa: E402

plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "sans-serif"]


def transitions(t, v):
    """生のフレームの値の変わり目 (時刻, 新しい値)。"""
    if t.size < 2:
        return []
    i = np.nonzero(np.diff(v) != 0)[0] + 1
    return [(float(t[k]), int(v[k])) for k in i]


def win(t, a, b):
    return (t >= a) & (t <= b)


def nmax(x):
    return float(np.nanmax(x)) if np.isfinite(x).any() else np.nan


def nmin(x):
    return float(np.nanmin(x)) if np.isfinite(x).any() else np.nan


def analyse(n, it, cfg, dcfg, scfg, schema, out):
    s, grid, G = load(it["seg"], dcfg, scfg, schema)
    C, X = scfg["toyota"], dcfg["extra_signals"]
    t0, z, pre, post, oc = it["t"], cfg["zoom_s"], cfg["pre_s"], cfg["post_s"], cfg["outcome_s"]
    raw = {k: dec(s, spec) for k, spec in [("brake_550", C["brake_550"]), ("brake_548", C["brake_548"]),
                                            ("pos_550", X["brake_pos_550"]), ("press_548", X["brake_press_548"]),
                                            ("cruise", C["cruise_active"])]}
    tb, vb = raw["brake_550"]
    trs = [(tt, vv) for tt, vv in transitions(tb, vb) if t0 - z <= tt <= t0 + z]
    tr548 = [(tt, vv) for tt, vv in transitions(*raw["brake_548"]) if t0 - z <= tt <= t0 + z] if raw["brake_548"][0].size else None
    t_first, t_last = (trs[0][0], trs[-1][0]) if trs else (t0, t0)
    seq = "".join(str(int(vb[np.searchsorted(tb, t_first) - 1]))) + "".join(str(v) for _, v in trs) if trs else ""

    def rng(key, a, b):
        t, v = raw[key]
        m = win(t, a, b)
        return (nmin(v[m].astype(float)), nmax(v[m].astype(float))) if m.any() else (np.nan, np.nan)

    pos_pre = rng("pos_550", t_first - 1.0, t_first - 0.1)
    pos_dur = rng("pos_550", t_first - 0.05, t_last + 0.05)
    pos_post = rng("pos_550", t_last + 0.1, t_last + 1.0)
    pr_pre = rng("press_548", t_first - 1.0, t_first - 0.1)
    pr_dur = rng("press_548", t_first - 0.05, t_last + 0.05)
    pr_post = rng("press_548", t_last + 0.1, t_last + 1.0)
    g = lambda a, b: win(grid, a, b)  # noqa: E731
    row = dict(
        n=n, seg=it["seg"], t=t0, spd=float(np.nanmean(G["speed_kmh"][g(t0 - 0.5, t0 + 0.5)])),
        frame_dt_med=float(np.median(np.diff(tb[win(tb, t0 - 3, t0 + 3)]))),
        brake550_seq=seq, n_flips=len(trs), span_s=t_last - t_first,
        brake548_flips=(len(tr548) if tr548 is not None else np.nan),
        brake548_seq=("".join(str(v) for _, v in tr548) if tr548 else ""),
        pos550_pre=f"{pos_pre[0]:.0f}-{pos_pre[1]:.0f}", pos550_during=f"{pos_dur[0]:.0f}-{pos_dur[1]:.0f}", pos550_post=f"{pos_post[0]:.0f}-{pos_post[1]:.0f}",
        press548_pre=f"{pr_pre[0]:.0f}-{pr_pre[1]:.0f}", press548_during=f"{pr_dur[0]:.0f}-{pr_dur[1]:.0f}", press548_post=f"{pr_post[0]:.0f}-{pr_post[1]:.0f}",
        brake_force_max_pm1=nmax(G["brake_force"][g(t0 - 1, t0 + 1)]),
        gas_max_pm05=nmax(G["gas"][g(t0 - 0.5, t0 + 0.5)]),
        ax_pre_mean=float(np.nanmean(G["ax"][g(t0 - 1, t0)])),
        ax_post_min=nmin(G["ax"][g(t0, t0 + oc)]), ax_post_max=nmax(G["ax"][g(t0, t0 + oc)]),
        jerk_abs_max_post=nmax(np.abs(G["jerk"][g(t0, t0 + oc)])),
        jerk_abs_p95_ref=float(np.nanpercentile(np.abs(G["jerk"][g(t0 - pre, t0 - 0.5)]), 95)),
        cruise_active_pm=f"{nmax(G['cruise_active'][g(t0 - 1, t0)]):.0f}->{nmin(G['cruise_active'][g(t0, t0 + oc)]):.0f}",
        lka_states=",".join(str(int(v)) for v in np.unique(G["lka_state"][g(t0 - 1, t0 + oc)][np.isfinite(G["lka_state"][g(t0 - 1, t0 + oc)])])),
        op_engaged=nmax(G["op_engaged"][g(t0 - 1, t0 + oc)]),
    )
    # 図
    fig, ax = plt.subplots(5, 2, figsize=(13, 10), gridspec_kw=dict(width_ratios=[2, 1]))
    for col, (a, b) in enumerate([(t0 - pre, t0 + post), (t0 - z, t0 + z)]):
        m = g(a, b); x = grid[m] - t0
        A = ax[:, col]
        mb = win(tb, a, b)
        A[0].step(tb[mb] - t0, vb[mb] + 0.03, where="post", color="C3", label="印 0x226 (生のフレーム)")
        A[0].plot(tb[mb] - t0, vb[mb] + 0.03, ".", color="C3", ms=4)
        if raw["brake_548"][0].size:
            t5, v5 = raw["brake_548"]; m5 = win(t5, a, b)
            A[0].step(t5[m5] - t0, v5[m5] - 0.03, where="post", color="C4", label="印 0x224 bit5")
        A[0].set_ylim(-0.2, 1.3); A[0].set_ylabel("ブレーキの印")
        for key, c, lab, axx in [("pos_550", "C0", "ペダルの変位 0x226 (単位不明)", A[1]), ("press_548", "C1", "踏力の値 0x224 (単位不明)", A[1].twinx())]:
            t, v = raw[key]; mm = win(t, a, b)
            axx.plot(t[mm] - t0, v[mm], ".-", color=c, ms=3, lw=0.8, label=lab)
            axx.legend(fontsize=7, loc="upper left" if key == "pos_550" else "upper right")
        A[2].plot(x, G["ax"][m], label="ax 0x24 [m/s²]"); A[2].set_ylabel("m/s²")
        a2 = A[2].twinx(); a2.plot(x, G["brake_force"][m], color="C2", label="制動力 0xA6 [N] (HV)"); a2.legend(fontsize=7, loc="upper right")
        A[2].legend(fontsize=7, loc="upper left")
        A[3].plot(x, G["speed_kmh"][m], label="車速 km/h"); a3 = A[3].twinx(); a3.plot(x, G["gas"][m], color="C1", label="アクセル")
        A[3].legend(fontsize=7, loc="upper left"); a3.legend(fontsize=7, loc="upper right")
        A[4].step(x, G["cruise_active"][m], where="post", label="ACC 作動"); A[4].step(x, G["lka_state"][m] / 10, where="post", label="LKA_STATE/10")
        A[4].step(x, G["op_engaged"][m] * 0.9, where="post", ls="--", label="openpilot の許可")
        A[4].legend(fontsize=7); A[4].set_xlabel("最初の反転の検出時刻からの時間 [s]")
        for aa in A:
            aa.axvline(0, color="k", lw=0.6, ls=":")
    ax[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"ブレーキの印の ON/OFF の繰り返し #{n}  {it['seg']}  {row['spd']:.0f} km/h  反転の並び {seq}", fontsize=10)
    fig.tight_layout(); fig.savefig(out / f"pair_{n}.png", dpi=100); plt.close(fig)
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config))
    dcfg = yaml.safe_load(open(REPO / cfg["detail_config"])); scfg = yaml.safe_load(open(REPO / cfg["survey_config"]))
    out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    schema = load_schema()
    rows = [analyse(n, it, cfg, dcfg, scfg, schema, out) for n, it in enumerate(cfg["items"])]
    df = pd.DataFrame(rows); df.to_csv(out / "table_pairs.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(df.drop(columns=["seg"]).T)


if __name__ == "__main__":
    main()
