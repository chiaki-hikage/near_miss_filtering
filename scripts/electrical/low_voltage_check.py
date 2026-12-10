#!/usr/bin/env python3
"""走行中に 12 V が低い値まで落ちた本 (voltage_survey の結果から選ぶ) について、同じ時刻の車両の挙動と制御の機能の状態を簡易に確かめる。

各本で、電圧・車速・前後の加速度・EPS の LKA_STATE・ACC の作動と故障の印・運転者の操舵トルクを図にし、
電圧が閾値を下回った時刻の前後 (±margin_s) で状態の変化 (値が変わった回数) と加速度の範囲を表にする。原因の推定はしない。

  uv run python scripts/electrical/low_voltage_check.py --config configs/electrical/low_voltage_check.yaml --out out/electrical/<run>
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts" / "acc_handover")]
from near_miss.io.rlog import read_rlog_ext  # noqa: E402
from toyota_scan import decode_src  # noqa: E402

NAVY, BLUE, ORANGE, RED, GREEN, GRAY = "#1f3864", "#2e75b6", "#e07b39", "#c00000", "#548235", "#7f7f7f"


def n_changes(t, v, lo, hi):
    w = (t >= lo) & (t <= hi)
    x = v[w]
    return int(np.sum(x[1:] != x[:-1])) if x.size > 1 else 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    V = pd.read_csv(REPO / cfg["survey_csv"])
    S = V[(V.make == "TOYOTA") & (V.v_mov_min < cfg["v_low"])].reset_index(drop=True)
    rows = []
    plt.rcParams["font.family"] = "YuGothic"
    for i, r in S.iterrows():
        rx = read_rlog_ext(REPO / cfg["root"] / r.seg / "rlog.zst", tolerant=True)
        sig = {k: decode_src(rx.can, s) for k, s in cfg["signals"].items()}
        pt, pv = rx.panda["t"], rx.panda["voltage_mv"] / 1000
        st, sv = sig["speed_kmh"]
        j = np.clip(np.searchsorted(st, pt), 0, st.size - 1); spd = sv[j]
        low = (pv < cfg["v_low"]) & (spd >= cfg["moving_kmh"])
        tl = pt[low]
        lo, hi = (tl.min() - cfg["margin_s"], tl.max() + cfg["margin_s"]) if tl.size else (np.nan, np.nan)
        rec = {"i": i, "key": r.key, "seg": r.seg, "n_low_samples": int(low.sum()), "low_span_s": float(tl.max() - tl.min()) if tl.size else 0.0,
               "v_min": float(pv[low].min()) if tl.size else np.nan, "speed_at_low_kmh": float(np.median(spd[low])) if tl.size else np.nan}
        for k in ("lka_state", "cruise_active", "acc_faulted", "main_on"):
            t, v = sig[k]
            rec[f"{k}_values_seg"] = " ".join(str(int(x)) for x in pd.unique(v)) if v.size else ""
            rec[f"{k}_changes_near_low"] = n_changes(t, v, lo, hi) if tl.size else 0
        t, v = sig["ax"]; w = (t >= lo) & (t <= hi)
        rec["ax_min_near_low"] = float(v[w].min()) if w.any() else np.nan; rec["ax_max_near_low"] = float(v[w].max()) if w.any() else np.nan
        t, v = sig["ax"]; rec["ax_min_seg"] = float(v.min()); rec["ax_max_seg"] = float(v.max())
        # 電圧と車速 (エンジンの負荷・回転の代わり) の関係: 走行中の電圧と車速の相関
        mv = spd >= cfg["moving_kmh"]
        rec["corr_v_speed_moving"] = float(np.corrcoef(pv[mv], spd[mv])[0, 1]) if mv.sum() > 10 else np.nan
        rows.append(rec)
        # 図
        T0 = float(rx.can.t.min())
        fig, ax = plt.subplots(5, 1, figsize=(10, 10), sharex=True)
        ax[0].plot(pt - T0, pv, color=NAVY, lw=0.8); ax[0].axhline(cfg["v_low"], color=RED, ls=":", lw=1); ax[0].set_ylabel("12 V [V]")
        ax[0].set_title("① 電源電圧 (panda の端子、10 Hz。赤点線 = 11.0 V)", fontsize=9, loc="left")
        ax[1].plot(st - T0, sv, color=NAVY); ax[1].set_ylabel("km/h"); ax[1].set_title("② 車速", fontsize=9, loc="left")
        t, v = sig["ax"]; ax[2].plot(t - T0, v, color=NAVY, lw=0.6, label="前後 ACCEL_X (符号・目盛り未確認)")
        t, v = sig["yaw"]; a2 = ax[2].twinx(); a2.plot(t - T0, v, color=ORANGE, lw=0.6, label="ヨーレート [deg/s]")
        ax[2].legend(fontsize=7, loc="upper left"); a2.legend(fontsize=7, loc="upper right"); ax[2].set_title("③ 加速度とヨーレート", fontsize=9, loc="left")
        for k, col, sc, lab in (("lka_state", NAVY, 1, "EPS の LKA_STATE"), ("cruise_active", GREEN, 4, "ACC の作動 (×4)"), ("acc_faulted", RED, 6, "ACC_FAULTED (×6)"), ("main_on", GRAY, 2, "MAIN_ON (×2)")):
            t, v = sig[k]; ax[3].step(t - T0, v * sc, where="post", color=col, lw=1, label=lab)
        pa = rx.panda["controls_allowed"]; ax[3].step(pt - T0, pa * 3, where="post", color=ORANGE, lw=1, label="controls_allowed (×3)")
        ax[3].legend(fontsize=6.5, ncol=5, loc="upper left"); ax[3].set_ylim(-0.5, 12); ax[3].set_title("④ 制御の機能の状態", fontsize=9, loc="left")
        t, v = sig["torque_drv"]; ax[4].plot(t - T0, v, color=GREEN, lw=0.6, label="運転者のトルク (生の値)")
        t, v = sig["torque_eps"]; ax[4].plot(t - T0, v, color=BLUE, lw=0.4, label="EPS のトルク (生の値)")
        ax[4].legend(fontsize=7); ax[4].set_title("⑤ 操舵トルク", fontsize=9, loc="left"); ax[4].set_xlabel("セグメントの初めからの時間 [s]")
        for x in ax:
            x.grid(alpha=0.3)
            for tt in tl:
                x.axvspan(tt - T0 - 0.05, tt - T0 + 0.05, color=RED, alpha=0.15, lw=0)
        fig.suptitle(f"{i}: {r.key} {r.seg}  走行中の最小 {rec['v_min']:.2f} V (赤の帯 = 走行中に 11.0 V 未満)", fontsize=9)
        fig.tight_layout(); fig.savefig(out / f"{i}_{r.key}.png", dpi=100); plt.close(fig)
    R = pd.DataFrame(rows); R.to_csv(out / "low_voltage.csv", index=False)
    print(R.drop(columns=["seg"]).round(2).to_string())


if __name__ == "__main__":
    main()
