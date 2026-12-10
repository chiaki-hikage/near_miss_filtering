#!/usr/bin/env python3
"""後付けの装置 (openpilot) の停止による電子制御の機能の喪失の場面を、信号を同期させて図にし、出来事の時刻を表にする。

出すもの:
  timeline.png        全体 (window_s): 送受信のフレームの数・EPS と ACC の状態・車速と指令・電圧・操舵トルク・舵角とヨーレート・加速度
  timeline_zoom.png   同じ図の拡大 (zoom_s)
  events.csv          出来事の時刻 (観測した事実だけ。原因の推定は書かない)
  route_segments.csv  同じルートの各本の送信のフレームの数・LKA_STATE・ACC・電圧 (装置が戻った時刻の範囲を見る)

  uv run python scripts/electrical/device_stop_event.py --config configs/electrical/device_stop_event.yaml --out out/electrical/<run>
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

NAVY, BLUE, LIGHT, ORANGE, RED, GREEN, GRAY = "#1f3864", "#2e75b6", "#9dc3e6", "#e07b39", "#c00000", "#548235", "#7f7f7f"


def load(cfg, seg):
    rx = read_rlog_ext(REPO / cfg["root"] / seg / "rlog.zst", tolerant=True)
    sig = {k: decode_src(rx.can, s) for k, s in cfg["signals"].items()}
    return rx, sig


def first(t, mask, after):
    i = np.where(mask & (t > after))[0]
    return float(t[i[0]]) if i.size else np.nan


def events(rx, sig, cfg):
    """出来事の時刻 (t_ref からの秒)。観測した事実だけ"""
    t0 = cfg["t_ref"]; c = rx.can
    ev = []
    t = np.sort(c.t); w = (t > t0 - 5) & (t < t0 + 5); g = np.diff(t[w]); i = int(np.argmax(g))
    ev += [("記録 (受信・送信のすべて) の途切れの始まり", t[w][i] - t0), ("記録の途切れの終わり", t[w][i + 1] - t0)]
    tx = np.sort(c.t[c.src >= 128])
    ev.append(("openpilot の最後の送信 (すべてのアドレス)", tx[tx < t0 + 60][-1] - t0))
    for k, name in (("cmd_torque", "操舵の指令 (0x2E4) の最後の送信"), ("accel_cmd", "加減速の指令 (0x343) の最後の送信")):
        tt = sig[k][0]; ev.append((name, tt[tt < t0 + 60][-1] - t0))
    lt, lv = sig["lka_state"]
    for v, name in ((9, "EPS の LKA_STATE が 9 (temporary_fault2)"), (11, "LKA_STATE が 11 (lka_missing_unavailable2)"), (3, "LKA_STATE が 3 (lka_missing_unavailable)")):
        ev.append((name, first(lt, lv == v, t0 - 5) - t0))
    pt, ca = rx.panda["t"], rx.panda["controls_allowed"]
    ev.append(("panda の controls_allowed が 0", first(pt, ca < 0.5, t0 - 5) - t0))
    ct, cv = sig["cruise_active"]; ev.append(("ACC の作動 (CRUISE_ACTIVE) が 0", first(ct, cv < 0.5, t0 - 5) - t0))
    dt, dv = sig["torque_drv"]
    ev.append((f"運転者のトルクの絶対値が {cfg['driver_torque_onset']} を超える (操舵の始まりの目安)", first(dt, np.abs(dv) > cfg["driver_torque_onset"], t0) - t0))
    E = pd.DataFrame(ev, columns=["event", "t_rel_s"]).sort_values("t_rel_s")
    return E


def frame_rate(times, t0, lo, hi, b):
    edges = np.arange(t0 + lo, t0 + hi + b, b)
    n, _ = np.histogram(times, edges)
    return edges[:-1] - t0 + b / 2, n / b


def plot(rx, sig, E, cfg, lo, hi, path, title):
    t0 = cfg["t_ref"]; c = rx.can; b = cfg["rate_bin_s"]
    plt.rcParams["font.family"] = "YuGothic"
    fig, ax = plt.subplots(7, 1, figsize=(10, 15), sharex=True)

    def S(a, k, **kw):
        t, v = sig[k]; w = (t > t0 + lo) & (t < t0 + hi)
        return a.plot(t[w] - t0, v[w], **kw)

    # 1 送受信
    x, r_rx = frame_rate(c.t[c.src < 128], t0, lo, hi, b); _, r_tx = frame_rate(c.t[c.src >= 128], t0, lo, hi, b)
    ax[0].step(x, r_rx, where="mid", color=GRAY, label="受信 (車のバス) [フレーム/s]")
    ax[0].step(x, r_tx, where="mid", color=RED, label="openpilot の送信 [フレーム/s]")
    ax[0].set_ylabel("フレーム/s"); ax[0].legend(fontsize=7, loc="upper right"); ax[0].set_title("① CAN の記録と送信", fontsize=9, loc="left")
    # 2 状態
    t, v = sig["lka_state"]; w = (t > t0 + lo) & (t < t0 + hi)
    ax[1].step(t[w] - t0, v[w], where="post", color=NAVY, label="EPS の LKA_STATE (5 作動、9・11・3 異常・届かない、1 待機)")
    pt, ca = rx.panda["t"], rx.panda["controls_allowed"]; w = (pt > t0 + lo) & (pt < t0 + hi)
    ax[1].step(pt[w] - t0, ca[w] * 2, where="post", color=RED, label="panda の controls_allowed (×2)")
    t, v = sig["cruise_active"]; w = (t > t0 + lo) & (t < t0 + hi)
    ax[1].step(t[w] - t0, v[w] * 4, where="post", color=GREEN, ls="--", label="ACC の作動 CRUISE_ACTIVE (×4)")
    t, v = sig["steer_req"]; w = (t > t0 + lo) & (t < t0 + hi)
    ax[1].step(t[w] - t0, v[w] * 7, where="post", color=ORANGE, lw=1, label="操舵の要求 STEER_REQUEST (送信、×7)")
    ax[1].set_ylim(-0.5, 17); ax[1].legend(fontsize=6.5, loc="upper left", ncol=2); ax[1].set_title("② EPS・ACC・装置の状態", fontsize=9, loc="left")
    # 3 車速・加減速の指令
    S(ax[2], "speed_kmh", color=NAVY, label="車速 [km/h]"); ax[2].set_ylabel("車速 [km/h]")
    a2 = ax[2].twinx(); t, v = sig["accel_cmd"]; w = (t > t0 + lo) & (t < t0 + hi)
    a2.plot(t[w] - t0, v[w], color=ORANGE, lw=1, label="加減速の指令 (送信) [m/s²]"); a2.set_ylabel("指令 [m/s²]", fontsize=8)
    ax[2].legend(fontsize=7, loc="upper left"); a2.legend(fontsize=7, loc="upper right"); ax[2].set_title("③ 車速と ACC の指令", fontsize=9, loc="left")
    # 4 電圧
    w = (pt > t0 + lo) & (pt < t0 + hi)
    ax[3].plot(pt[w] - t0, rx.panda["voltage_mv"][w] / 1000, color=NAVY, marker=".", ms=3, label="12 V (panda の端子、10 Hz)")
    ax[3].set_ylim(11, 15); ax[3].set_ylabel("V"); ax[3].legend(fontsize=7); ax[3].set_title("④ 電源電圧", fontsize=9, loc="left")
    # 5 トルク
    S(ax[4], "cmd_torque", color=RED, label="指令 STEER_TORQUE_CMD (送信)")
    S(ax[4], "torque_eps", color=BLUE, lw=0.8, label="STEER_TORQUE_EPS")
    S(ax[4], "torque_drv", color=GREEN, label="STEER_TORQUE_DRIVER (運転者)")
    ax[4].set_ylabel("生の値 (単位なし)"); ax[4].legend(fontsize=7, ncol=3, loc="upper left"); ax[4].set_title("⑤ 操舵トルク", fontsize=9, loc="left")
    # 6 舵角・ヨー
    S(ax[5], "steer_angle", color=NAVY, label="舵角 [deg] (1.5 deg 刻み)"); ax[5].set_ylabel("舵角 [deg]")
    a5 = ax[5].twinx(); t, v = sig["yaw"]; w = (t > t0 + lo) & (t < t0 + hi)
    a5.plot(t[w] - t0, v[w], color=ORANGE, lw=0.8, label="ヨーレート [deg/s] (符号未確認)"); a5.set_ylabel("deg/s", fontsize=8)
    ax[5].legend(fontsize=7, loc="upper left"); a5.legend(fontsize=7, loc="upper right"); ax[5].set_title("⑥ 舵角とヨーレート", fontsize=9, loc="left")
    # 7 加速度
    S(ax[6], "ax", color=NAVY, lw=0.8, label="前後 ACCEL_X (符号・目盛り未確認)")
    S(ax[6], "ay", color=ORANGE, lw=0.8, label="横 ACCEL_Y (符号未確認)")
    t, v = sig["speed_kmh"]; w = (t > t0 + lo - 1) & (t < t0 + hi + 1)
    vs = pd.Series(v[w] / 3.6).rolling(15, center=True, min_periods=15).mean().to_numpy()
    ax[6].plot(t[w] - t0, np.gradient(vs, t[w]), color=GRAY, lw=1, label="車速の微分 (参考)")
    ax[6].set_ylabel("m/s²"); ax[6].legend(fontsize=7, ncol=3, loc="upper left"); ax[6].set_title("⑦ 前後・横の加速度", fontsize=9, loc="left")
    ax[6].set_xlabel("EPS の LKA_STATE が 5 → 9 になった時刻からの時間 [s]")
    # 出来事の縦線
    marks = {"記録 (受信・送信のすべて) の途切れの始まり": (GRAY, ":"), "openpilot の最後の送信 (すべてのアドレス)": (RED, "--"),
             "EPS の LKA_STATE が 9 (temporary_fault2)": ("k", "-"), "ACC の作動 (CRUISE_ACTIVE) が 0": (GREEN, "--")}
    for _, e in E.iterrows():
        if e.event in marks and lo <= e.t_rel_s <= hi:
            col, ls = marks[e.event]
            for a in ax:
                a.axvline(e.t_rel_s, color=col, ls=ls, lw=1)
    for a in ax:
        a.grid(alpha=0.3); a.set_xlim(lo, hi)
    fig.suptitle(title + "\n縦線: 灰点線 記録の途切れの始まり / 赤破線 openpilot の最後の送信 / 黒 EPS の LKA_STATE が 9 / 緑破線 ACC が外れる", fontsize=9); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def route_table(cfg):
    rows = []
    base = cfg["seg"].rsplit("/", 1)[0]
    for s in cfg["route_segments"]:
        rx, sig = load(cfg, f"{base}/{s}")
        lv = sig["lka_state"][1]; sv = sig["speed_kmh"][1]; cv = sig["cruise_active"][1]
        rows.append({"segment": s, "t_start": float(rx.can.t.min()), "t_end": float(rx.can.t.max()),
                     "t_start_rel_s": float(rx.can.t.min() - cfg["t_ref"]),
                     "tx_frames": int((rx.can.src >= 128).sum()),
                     "lka_state_counts": json.dumps({int(k): int(v) for k, v in pd.Series(lv).value_counts().items()}),
                     "speed_kmh_median": float(np.median(sv)) if sv.size else np.nan,
                     "cruise_active_frac": float(np.mean(cv)) if cv.size else np.nan,
                     "controls_allowed_frac": float(np.mean(rx.panda["controls_allowed"])),
                     "voltage_v_median": float(np.median(rx.panda["voltage_mv"]) / 1000), "voltage_v_min": float(rx.panda["voltage_mv"].min() / 1000)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    rx, sig = load(cfg, cfg["seg"])
    E = events(rx, sig, cfg); E.round(3).to_csv(out / "events.csv", index=False)
    title = f"後付けの装置 (openpilot) の停止の前後 (TOYOTA_RAV4_TSS2、{cfg['seg']})"
    plot(rx, sig, E, cfg, *cfg["window_s"], out / "timeline.png", title)
    plot(rx, sig, E, cfg, *cfg["zoom_s"], out / "timeline_zoom.png", title + " 拡大")
    R = route_table(cfg); R.round(3).to_csv(out / "route_segments.csv", index=False)
    # 数値の要約 (前後の比較)
    t0 = cfg["t_ref"]; summ = {}
    for k in ("speed_kmh", "steer_angle", "yaw", "ay", "torque_drv", "torque_eps"):
        t, v = sig[k]
        for name, (lo, hi) in {"pre_-5_-1": (-5, -1), "post_0_3": (0, 3), "post_3_10": (3, 10)}.items():
            w = (t > t0 + lo) & (t < t0 + hi)
            summ[f"{k}_{name}"] = {"min": float(np.min(v[w])), "max": float(np.max(v[w])), "absmax": float(np.max(np.abs(v[w])))} if w.any() else None
    json.dump({"events": E.round(3).to_dict("records"), "ranges": summ}, open(out / "summary.json", "w"), ensure_ascii=False, indent=1)
    print(E.round(3).to_string(index=False)); print(R.drop(columns=["t_start", "t_end"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
