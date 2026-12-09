#!/usr/bin/env python3
"""予備調査で有望とした事象の、同期した時系列の図と数値の表 (configs/electrical/transient_margin_detail.yaml)。

  uv run python scripts/electrical/transient_margin_detail.py --config configs/electrical/transient_margin_detail.yaml --out out/electrical/<run>

brake_pulse: ブレーキの印 (0x226 BRAKE_PRESSED) の短い立ち上がりと、ACC の解除。ペダルの変位・ACC のブレーキの印・加速度の指令・ax
busoff: panda のバス 2 の計数 (バスオフ・エラー・CAN コアのリセット) と、バスごとの受信の率、車の状態 (LKA・ACC・PCS)
steer_sat: openpilot の操舵の指令の上限への張り付きと、EPS・運転者のトルク・舵角・ヨーレート・横加速度
出力: <種類>_<番号>.png、table_brake_pulse.csv、table_busoff.csv、table_steer_sat.csv
"""
from __future__ import annotations

import argparse, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from electrical.transient_margin_survey import read_segment, dec, toyota_signals, on_grid, DT  # noqa: E402
from near_miss.io.rlog import load_schema  # noqa: E402

plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "sans-serif"]


def load(seg, cfg, scfg, schema):
    root = scfg["sample"]["toyota_root"]
    s = read_segment(REPO / root / seg / "rlog.zst", schema)
    grid, G = toyota_signals(s, scfg)
    for k, spec in cfg["extra_signals"].items():
        G[k] = on_grid(*dec(s, spec), grid)
    G["op_engaged"] = on_grid(s.panda.t.to_numpy(), s.panda.controls_allowed.to_numpy(float), grid, 0.3)
    return s, grid, G


def raw(s, spec):
    return dec(s, spec)


def brake_pulse(items, cfg, scfg, schema, out):
    rows = []
    C = scfg["toyota"]
    for n, it in enumerate(items):
        s, grid, G = load(it["seg"], cfg, scfg, schema)
        t0 = it["t"]; pre, post = cfg["events"]["brake_pulse"]["pre_s"], cfg["events"]["brake_pulse"]["post_s"]
        m = (grid >= t0 - pre) & (grid <= t0 + post); x = grid[m] - t0
        tb, vb = raw(s, C["brake_550"]); mb = (tb >= t0 - pre) & (tb <= t0 + post)
        tc, vc = raw(s, C["cruise_active"]); mc = (tc >= t0 - pre) & (tc <= t0 + post)
        # 数値: 印の長さ、ACC の解除の時刻、ペダルの変位の最大、ACC のブレーキの印、加速度の指令、ax
        on = tb[mb][vb[mb] > 0.5]
        off_t = tc[mc][(vc[mc] < 0.5)]
        off_after = off_t[off_t >= t0 - 0.05]
        w = (grid >= t0 - 0.5) & (grid <= t0 + 0.5)
        rows.append(dict(n=n, seg=it["seg"], key=None, t=t0, spd=float(np.nanmean(G["speed_kmh"][w])),
                         pulse_frames=int(((tb >= t0 - 0.02) & (tb <= t0 + 0.15) & (vb > 0.5)).sum()),
                         brake_on_total_in_window=int(on.size),
                         acc_off_after_s=float(off_after[0] - t0) if off_after.size else np.nan,
                         pedal_pos_max_pm05=float(np.nanmax(G["brake_pos_550"][w])), pedal_pos_med_pre=float(np.nanmedian(G["brake_pos_550"][(grid >= t0 - 3) & (grid < t0 - 0.5)])),
                         acc_braking_at=float(np.nanmax(G["acc_braking"][w])), acc_cmd_at=float(np.nanmean(G["acc_cmd"][w])), acc_cmd_src=G["acc_cmd_src"],
                         ax_at=float(np.nanmean(G["ax"][w])), gas_max=float(np.nanmax(G["gas"][w])), drv_abs_max=float(np.nanmax(np.abs(G["drv_torque"][w]))),
                         op_engaged_before=float(np.nanmean(G["op_engaged"][(grid >= t0 - 1) & (grid < t0)])) if "op_engaged" in G else np.nan))
        fig, ax = plt.subplots(5, 1, figsize=(9, 10), sharex=True)
        ax[0].step(tb[mb] - t0, vb[mb], where="post", color="C3", label="BRAKE_PRESSED (0x226、生のフレーム)")
        ax[0].plot(tb[mb] - t0, vb[mb], ".", color="C3", ms=3)
        a2 = ax[0].twinx(); a2.plot(x, G["brake_pos_550"][m], color="C0", label="ペダルの変位 (0x226、単位不明)"); a2.set_ylabel("変位")
        ax[0].set_ylabel("印"); ax[0].legend(loc="upper left", fontsize=8); a2.legend(loc="upper right", fontsize=8)
        ax[1].step(tc[mc] - t0, vc[mc] + 0.04, where="post", label="ACC 作動 (CRUISE_ACTIVE)")
        ax[1].step(x, G["acc_braking"][m] - 0.04, where="post", label="ACC のブレーキの印 (ACC_BRAKING)")
        ax[1].step(x, G["op_engaged"][m] * 0.9, where="post", ls="--", label="openpilot の許可 (panda)")
        ax[1].set_ylim(-0.2, 1.3); ax[1].legend(fontsize=8, loc="center left")
        ax[2].plot(x, G["acc_cmd"][m], label=f"加速度の指令 ({G['acc_cmd_src']})"); ax[2].plot(x, G["ax"][m], label="ax (0x24)")
        ax[2].set_ylabel("m/s²"); ax[2].legend(fontsize=8)
        ax[3].plot(x, G["speed_kmh"][m]); ax[3].set_ylabel("車速 km/h")
        ax[4].plot(x, G["gas"][m], label="アクセル (0〜1)"); a4 = ax[4].twinx(); a4.plot(x, G["drv_torque"][m], color="C2", label="運転者の操舵トルク (単位なし)")
        ax[4].legend(loc="upper left", fontsize=8); a4.legend(loc="upper right", fontsize=8); ax[4].set_xlabel("ブレーキの印の立ち上がりからの時間 [s]")
        for a in ax:
            a.axvline(0, color="k", lw=0.6, ls=":")
        fig.suptitle(f"ブレーキの印の短い立ち上がりと ACC の解除 #{n}\n{it['seg']}", fontsize=10)
        fig.tight_layout(); fig.savefig(out / f"brake_pulse_{n}.png", dpi=110); plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "table_brake_pulse.csv", index=False)


def busoff(items, cfg, scfg, schema, out):
    rows = []
    for n, it in enumerate(items):
        s, grid, G = load(it["seg"], cfg, scfg, schema)
        P = s.panda; tp = P.t.to_numpy() - grid[0]
        x = grid - grid[0]
        bins = np.arange(0, x[-1] + 0.5, 0.5)
        fig, ax = plt.subplots(5, 1, figsize=(9, 10), sharex=True)
        for k in range(3):
            tt = s.t[s.src == k] - grid[0]
            ax[0].plot(bins[:-1], np.histogram(tt, bins)[0] / 0.5, label=f"バス {k} の受信 [フレーム/s]")
            ttx = s.t[s.src == 128 + k] - grid[0]
            if ttx.size:
                ax[0].plot(bins[:-1], np.histogram(ttx, bins)[0] / 0.5, ls="--", label=f"バス {k} への openpilot の送信")
        ax[0].legend(fontsize=7, ncol=2); ax[0].set_ylabel("フレーム/s")
        for c, lab in [("c2_busOffCnt", "バス 2 のバスオフの累計"), ("c2_canCoreResetCnt", "バス 2 の CAN コアのリセットの累計")]:
            ax[1].plot(tp, P[c] - P[c].iloc[0], label=lab)
        a1 = ax[1].twinx(); a1.plot(tp, P["c2_totalErrorCnt"] - P["c2_totalErrorCnt"].iloc[0], color="C3", label="バス 2 のエラーの累計")
        ax[1].legend(fontsize=7, loc="upper left"); a1.legend(fontsize=7, loc="lower right")
        ax[2].plot(tp, P.c2_receiveErrorCnt, label="受信のエラーの数"); ax[2].plot(tp, P.c2_transmitErrorCnt, label="送信のエラーの数")
        ax[2].step(tp, P.c2_busOff * 255, where="post", label="バスオフ中 (×255)"); ax[2].legend(fontsize=7)
        ax[3].step(x, G["lka_state"], where="post", label="EPS の LKA_STATE"); ax[3].step(x, G["cruise_active"] * 10, where="post", label="ACC 作動 ×10")
        ax[3].step(x, G["pcs_state_bus0"], where="post", label="PCS の状態 (バス 0)"); ax[3].step(tp, P.controls_allowed * 12, where="post", ls="--", label="openpilot の許可 ×12")
        ax[3].legend(fontsize=7, ncol=2)
        ax[4].plot(x, G["speed_kmh"], label="車速 km/h"); a4 = ax[4].twinx(); a4.plot(tp, P.voltage / 1000, color="C1", label="電圧 V (panda)")
        ax[4].legend(loc="upper left", fontsize=7); a4.legend(loc="upper right", fontsize=7); ax[4].set_xlabel("本の始めからの時間 [s]")
        fig.suptitle(f"panda のバス 2 のバスオフ #{n}\n{it['seg']} ({P.panda_type.mode().iloc[0]})", fontsize=10)
        fig.tight_layout(); fig.savefig(out / f"busoff_{n}.png", dpi=110); plt.close(fig)
        inc = np.diff(P.c2_busOffCnt.to_numpy()); ti = tp[1:][inc > 0]
        rows.append(dict(n=n, seg=it["seg"], panda_type=P.panda_type.mode().iloc[0], busoff_total=int(inc[inc > 0].sum()),
                         first_s=float(ti[0]) if ti.size else np.nan, last_s=float(ti[-1]) if ti.size else np.nan,
                         bus2_rx_fps_med=float(np.median(np.histogram(s.t[s.src == 2] - grid[0], bins)[0] / 0.5)),
                         bus2_rx_fps_min=float(np.min(np.histogram(s.t[s.src == 2] - grid[0], bins)[0][1:-1] / 0.5)),
                         spd_med=float(np.nanmedian(G["speed_kmh"])), op_allowed_frac=float(P.controls_allowed.mean()),
                         acc_active_frac=float(np.nanmean(G["cruise_active"])), lka_states=",".join(str(int(v)) for v in np.unique(G["lka_state"][np.isfinite(G["lka_state"])])),
                         pcs_states=",".join(str(int(v)) for v in np.unique(G["pcs_state_bus0"][np.isfinite(G["pcs_state_bus0"])])),
                         acc_faulted_any=float(np.nanmax(G["acc_faulted"])) if np.isfinite(G["acc_faulted"]).any() else np.nan))
    pd.DataFrame(rows).to_csv(out / "table_busoff.csv", index=False)


def steer_sat(items, cfg, scfg, schema, out):
    rows = []
    for n, it in enumerate(items):
        s, grid, G = load(it["seg"], cfg, scfg, schema)
        t0 = it["t"]; pre, post = cfg["events"]["steer_sat"]["pre_s"], cfg["events"]["steer_sat"]["post_s"]
        m = (grid >= t0 - pre) & (grid <= t0 + post); x = grid[m] - t0
        sat = (np.abs(G["steer_cmd_tx"]) >= scfg["saturation"]["steer_cmd_abs"]) & (G["steer_req_tx"] == 1)
        fig, ax = plt.subplots(5, 1, figsize=(9, 10), sharex=True)
        ax[0].plot(x, G["steer_cmd_tx"][m], label="openpilot の操舵の指令 (単位なし、上限 ±1500 とされる)")
        ax[0].fill_between(x, -1600, 1600, where=sat[m], color="C3", alpha=0.15, label="上限に張り付き")
        ax[0].set_ylim(-1700, 1700); ax[0].legend(fontsize=8)
        ax[1].plot(x, G["eps_torque"][m], label="EPS のトルク (単位なし)"); ax[1].plot(x, G["drv_torque"][m], label="運転者のトルク (単位なし)"); ax[1].legend(fontsize=8)
        ax[2].plot(x, G["angle_37"][m], label="舵角 deg"); a2 = ax[2].twinx(); a2.plot(x, G["yaw"][m], color="C1", label="ヨーレート deg/s")
        ax[2].legend(loc="upper left", fontsize=8); a2.legend(loc="upper right", fontsize=8)
        ax[3].plot(x, G["ay"][m], label="横加速度 m/s² (0x24)"); ax[3].plot(x, G["speed_kmh"][m] / 3.6 * np.deg2rad(G["yaw"][m]), ls="--", label="v・r m/s²")
        ax[3].legend(fontsize=8)
        ax[4].plot(x, G["speed_kmh"][m], label="車速 km/h"); a4 = ax[4].twinx()
        a4.step(x, G["lka_state"][m], where="post", color="C2", label="LKA_STATE"); a4.step(x, G["cruise_active"][m] * 3, where="post", color="C4", label="ACC 作動 ×3")
        ax[4].legend(loc="upper left", fontsize=8); a4.legend(loc="upper right", fontsize=8); ax[4].set_xlabel("張り付きの始まりからの時間 [s]")
        for a in ax:
            a.axvline(0, color="k", lw=0.6, ls=":")
        fig.suptitle(f"操舵の指令の上限への張り付き #{n}\n{it['seg']}", fontsize=10)
        fig.tight_layout(); fig.savefig(out / f"steer_sat_{n}.png", dpi=110); plt.close(fig)
        w = m & sat
        rows.append(dict(n=n, seg=it["seg"], t=t0, sat_s=float(w.sum() * DT), spd=float(np.nanmean(G["speed_kmh"][w])),
                         ay_max=float(np.nanmax(np.abs(G["ay"][w]))), yaw_max=float(np.nanmax(np.abs(G["yaw"][w]))),
                         eps_max=float(np.nanmax(np.abs(G["eps_torque"][w]))), drv_max=float(np.nanmax(np.abs(G["drv_torque"][w]))),
                         drv_frac_over100=float(np.nanmean(np.abs(G["drv_torque"][w]) >= 100)),
                         lka_min=float(np.nanmin(G["lka_state"][m])), acc_off=float(np.nanmin(G["cruise_active"][m]) == 0)))
    pd.DataFrame(rows).to_csv(out / "table_steer_sat.csv", index=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); scfg = yaml.safe_load(open(REPO / cfg["survey_config"]))
    out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    schema = load_schema()
    brake_pulse(cfg["events"]["brake_pulse"]["items"], cfg, scfg, schema, out)
    busoff(cfg["events"]["busoff"]["items"], cfg, scfg, schema, out)
    steer_sat(cfg["events"]["steer_sat"]["items"], cfg, scfg, schema, out)
    print("done")


if __name__ == "__main__":
    main()
