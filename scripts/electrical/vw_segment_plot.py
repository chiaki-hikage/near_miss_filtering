"""VW MQB の 1 セグメントの、指定した時刻の前後の CAN 信号を時系列の図にする (確認用)。

信号の定義は configs/electrical/vw_scan.yaml の signals (vw_scan.py と同じ読み方)。

使い方:
  uv run python scripts/electrical/vw_segment_plot.py --config configs/electrical/vw_scan.yaml \
      --seg <dongle/route/seg> --t <時刻 (rlog の時刻、秒)> --out <png> [--pre 15 --post 15] [--title ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "electrical"))
from near_miss.io.rlog import read_rlog_ext  # noqa: E402
from near_miss.io.rlog_signals import Decoded, to_grid  # noqa: E402
from vw_scan import decode_src  # noqa: E402

NAVY, BLUE, LIGHT, ORANGE, RED, GREEN = "#1f3864", "#2e75b6", "#9dc3e6", "#e07b39", "#c00000", "#548235"


def load_segment(cfg, seg):
    p = REPO / cfg["root"] / seg / "rlog.zst"
    rx = read_rlog_ext(p, tolerant=True)
    hz = cfg["grid_hz"]
    grid = np.arange(float(rx.can.t.min()), float(rx.can.t.max()), 1.0 / hz)
    c = {}
    for name, spec in cfg["signals"].items():
        if "panda" in spec and spec["panda"] == "voltage_mv":
            continue     # 電圧は panda の種類で有効かが変わるので、この図では使わない
        t, v = (rx.panda["t"], rx.panda[spec["panda"]]) if "panda" in spec else decode_src(rx.can, spec)
        c[name] = to_grid(Decoded(t, v), grid, max(cfg["max_hold_s"], 0.25))
    return grid, c, rx


def plot(grid, c, t0, pre, post, title, path, hz):
    w = (grid >= t0 - pre) & (grid <= t0 + post); t = grid[w] - t0
    get = lambda k: c[k][w] if k in c else np.full(w.sum(), np.nan)
    plt.rcParams["font.family"] = "YuGothic"
    fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    ax[0].plot(t, get("speed_kmh"), color=NAVY); ax[0].set_ylabel("車速 [km/h]")
    v = get("speed_kmh") / 3.6
    a = np.gradient(np.convolve(v, np.ones(10) / 10, mode="same"), 1 / hz)
    ax[1].plot(t, a, color=NAVY, label="車速の微分")
    ax[1].plot(t, get("ax_esp"), color=ORANGE, lw=1, label="ESP の縦加速度")
    for s, c_ in (("acc_cmd_0", BLUE), ("acc_cmd_2", LIGHT)):
        ax[1].plot(t, get(s), color=c_, ls="-.", lw=1, label=f"ACC の指令 ({s[-1] == '0' and 'バス 0' or 'バス 2'})")
    ax[1].set_ylabel("加速度 [m/s²]"); ax[1].legend(fontsize=7, ncol=2); ax[1].set_ylim(-6, 4)
    ax[2].step(t, get("acc_status_0"), where="post", color=BLUE, label="ACC_Status_ACC バス 0")
    ax[2].step(t, get("acc_status_2"), where="post", color=RED, ls="--", label="ACC_Status_ACC バス 2")
    ax[2].set_yticks(range(8)); ax[2].set_yticklabels(["0 OFF", "1 INIT", "2 待機", "3 制御中", "4 override", "5 解除の反応", "6 可逆の故障", "7 不可逆の故障"], fontsize=7)
    ax[2].legend(fontsize=7)
    ax[3].plot(t, get("gas_pct") / 100, color=GREEN, label="アクセル (0〜1)")
    ax[3].fill_between(t, 0, np.nan_to_num(get("brake_driver")) * 0.8, step="post", color=RED, alpha=0.4, label="ブレーキ")
    ax[3].step(t, np.nan_to_num(get("op_engaged")) * 0.9, where="post", color=BLUE, label="openpilot 作動")
    ax[3].step(t, np.nan_to_num(get("gra_cancel")) * 0.6, where="post", color="k", label="取消ボタン")
    ax[3].legend(fontsize=7, ncol=4); ax[3].set_xlabel("時刻 [s] (0 = 対象の時刻)")
    for x in ax:
        x.axvline(0, color="k", ls=":", lw=1); x.grid(alpha=0.3)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--seg", required=True); ap.add_argument("--t", type=float, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--pre", type=float, default=15); ap.add_argument("--post", type=float, default=15)
    ap.add_argument("--title", default="")
    a = ap.parse_args(); cfg = yaml.safe_load(open(a.config))
    grid, c, rx = load_segment(cfg, a.seg)
    plot(grid, c, a.t, a.pre, a.post, a.title or a.seg, a.out, cfg["grid_hz"])


if __name__ == "__main__":
    main()
