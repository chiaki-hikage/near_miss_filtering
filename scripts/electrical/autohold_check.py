#!/usr/bin/env python3
"""VW のブレーキ保持 (Auto Hold) の停止から、アクセルを踏む前に車が動いた発進を読み直し、状態で分ける (候補 A6)。

動き出しの直前 (pre_move_s) の状態で分ける:
  - ACC の発進: ACC_Status_ACC が制御中・override (受信のバス 0・2、または openpilot の送信 128) か、openpilot が作動中
  - 保持が先に切れていた: 保持の印が直前に 0 (運転者がブレーキで解除した、など。保持の解除による動き出しではない)
  - アクセルが閾値の下で踏まれていた
  - 保持中のまま動いた (要確認): 保持の印が 1、アクセル・ACC なし
故障の判定はしない。図は「要確認」と、ほかの分類から数件を描く。

  uv run python scripts/electrical/autohold_check.py --config configs/electrical/autohold_check.yaml --out out/electrical/<run>
"""
from __future__ import annotations

import argparse, glob, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "electrical"))
from near_miss.io.rlog_signals import Decoded, to_grid  # noqa: E402
from vw_scan import decode_src  # noqa: E402
from vw_segment_plot import load_segment  # noqa: E402

NAVY, BLUE, LIGHT, ORANGE, RED, GREEN = "#1f3864", "#2e75b6", "#9dc3e6", "#e07b39", "#c00000", "#548235"


def candidates(cfg) -> pd.DataFrame:
    L = pd.concat([pd.read_csv(f) for pat in cfg["launches_csv"] for f in sorted(glob.glob(str(REPO / pat)))])
    a = L[(L.autohold_in_stop == 1) & L.t_move.notna()]
    return a[(a.gas_to_move_s < 0) | a.t_gas.isna()].reset_index(drop=True)


def judge(grid, c, t_move, cfg, scfg):
    hz = scfg["grid_hz"]
    k = int(np.searchsorted(grid, t_move))
    w = slice(max(0, k - int(cfg["pre_move_s"] * hz)), k + 1)
    mx = lambda s: float(np.nanmax(c[s][w])) if s in c and np.isfinite(c[s][w]).any() else np.nan
    acc_vals = cfg["acc_active_values"]
    acc = any(np.isin(c[s][w], acc_vals).any() for s in ("acc_status_0", "acc_status_2", "acc_status_tx") if s in c)
    op = mx("op_engaged") > 0.5
    hold_last = c["autohold"][w]
    hold_last = float(hold_last[np.isfinite(hold_last)][-1]) if np.isfinite(hold_last).any() else np.nan
    gas = mx("gas_pct")
    # 保持の印が最後に 1 → 0 になった時刻と、その前後 (release_win_s) のアクセル・ブレーキ
    h = np.nan_to_num(c["autohold"][: k + 1], nan=-1)
    fall = np.where((h[:-1] > 0.5) & (h[1:] < 0.5) & (h[1:] >= 0))[0]
    rel = {}
    if fall.size:
        kf = int(fall[-1]) + 1
        rw = slice(max(0, kf - int(cfg["release_win_s"] * hz)), kf + int(cfg["release_win_s"] * hz) + 1)
        m = lambda s: float(np.nanmax(c[s][rw])) if s in c and np.isfinite(c[s][rw]).any() else np.nan
        rel = {"t_release_hold_to_move": float(t_move - grid[kf]), "gas_at_release": m("gas_pct"),
               "brake_at_release": m("brake_driver"), "speed_at_release": m("speed_kmh")}
    r = {**rel, "acc_active": bool(acc), "op_engaged": bool(op), "autohold_at_move": hold_last, "gas_max_pre": gas,
         "brake_driver_pre": mx("brake_driver"), "brake_bar_pre": mx("brake_bar"), "gear_pre": mx("gear")}
    if acc or op:
        r["cls"] = "ACC・openpilot の発進"
    elif not (hold_last > 0.5):
        if not rel:
            r["cls"] = "保持の切れた時刻が窓の外"
        elif rel["gas_at_release"] > 0:
            r["cls"] = "保持はアクセルで切れた"
        elif rel["brake_at_release"] > 0.5:
            r["cls"] = "保持はブレーキの操作の前後で切れた"
        else:
            r["cls"] = "保持がアクセル・ブレーキなしで切れた (要確認)"
    elif gas > 0:
        r["cls"] = "アクセルが閾値の下で踏まれていた"
    else:
        r["cls"] = "保持中のまま動いた (要確認)"
    return r


def plot(grid, c, t0, cfg, title, path):
    w = (grid >= t0 - cfg["plot_pre_s"]) & (grid <= t0 + cfg["plot_post_s"]); t = grid[w] - t0
    g = lambda k: c[k][w] if k in c else np.full(w.sum(), np.nan)
    plt.rcParams["font.family"] = "YuGothic"
    fig, ax = plt.subplots(4, 1, figsize=(8, 8), sharex=True)
    ax[0].plot(t, g("speed_kmh"), color=NAVY); ax[0].set_ylabel("車速 [km/h]")
    ax[1].plot(t, g("ax_esp"), color=NAVY); ax[1].set_ylabel("ESP の縦加速度 [m/s²]")
    ax[2].plot(t, g("brake_bar"), color=RED, label="ブレーキ圧 [bar]")
    ax2 = ax[2].twinx(); ax2.step(t, g("autohold"), where="post", color=BLUE, label="保持の印"); ax2.set_ylim(-0.1, 1.5)
    ax2.step(t, np.nan_to_num(g("brake_driver")) * 0.7, where="post", color=ORANGE, label="運転者のブレーキ")
    ax[2].set_ylabel("ブレーキ圧 [bar]"); ax[2].legend(fontsize=7, loc="upper left"); ax2.legend(fontsize=7, loc="upper right")
    ax[3].plot(t, g("gas_pct"), color=GREEN, label="アクセル [%]")
    ax3 = ax[3].twinx()
    for s, col in (("acc_status_0", BLUE), ("acc_status_2", LIGHT), ("acc_status_tx", ORANGE)):
        ax3.step(t, g(s), where="post", color=col, lw=1, label=s)
    ax3.step(t, g("gear"), where="post", color="gray", ls=":", label="ギア (8 D)")
    ax3.set_ylabel("ACC の状態・ギア"); ax3.legend(fontsize=6, loc="upper right"); ax[3].legend(fontsize=7, loc="upper left")
    ax[3].set_xlabel("動き出し (2 km/h) からの時間 [s]")
    for x in ax:
        x.axvline(0, color="k", ls=":", lw=1); x.grid(alpha=0.3)
    fig.suptitle(title, fontsize=9); fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); scfg = yaml.safe_load(open(REPO / cfg["scan_config"]))
    out = REPO / a.out; out.mkdir(parents=True, exist_ok=False); (out / "events").mkdir()
    C = candidates(cfg); rows = []
    tx = {**scfg["signals"]["acc_status_0"], "src": [128]}
    for i, r in C.iterrows():
        grid, c, rx = load_segment(scfg, r.seg)
        t, v = decode_src(rx.can, tx)
        if t.size:
            c["acc_status_tx"] = to_grid(Decoded(t, v), grid, max(scfg["max_hold_s"], 0.25))
        j = judge(grid, c, r.t_move, cfg, scfg)
        rows.append({"i": i, "seg": r.seg, "fingerprint": r.fingerprint, "stop_s": r.stop_s, "t_move": r.t_move,
                     "gas_to_move_s": r.gas_to_move_s, **j})
        if "要確認" in j["cls"] or "窓の外" in j["cls"] or i < 2:
            plot(grid, c, r.t_move, cfg, f"{i:02d} {r.fingerprint} {j['cls']}", out / "events" / f"{i:02d}.png")
    R = pd.DataFrame(rows); R.to_csv(out / "autohold_classified.csv", index=False)
    s = {"launches_autohold_moved": int(len(C)), "by_class": R.cls.value_counts().to_dict()}
    json.dump(s, open(out / "summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(s, ensure_ascii=False, indent=1))
    print(R.drop(columns=["seg"]).round(2).to_string())


if __name__ == "__main__":
    main()
