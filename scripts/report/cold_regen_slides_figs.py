#!/usr/bin/env python3
"""低温時の回生制限の報告 (2026-W49、5 枚) の図を作る。新しい解析はしない (結果ファイルから読んで描く)。

  uv run python scripts/report/cold_regen_slides_figs.py --out reports/weekly/2026-W49/cold_regen_fig

作る図 (9.0 × 3.9 in。build_weekly_pptx.py の「図を全幅、注釈を下」の枠に合わせた):
  fig2_temp_regen.png  左: アクセルを離した事象ごとの回生トルクの比と電池の温度 (r6 の事象の表)、層の中央値 (トルク・電池の電力、r12)
                       右: 温度の層ごとの、上限が効いた事象 (トルクの比 < 0.95) の割合 (r12)
  fig3_distance.png    左: 暖かい事象に上限を当てた反実仮想の、余分に進んだ距離 (r13、遅れ 0 s、事象の終わりまで)
                       右: アクセルを離したまま止まるまでの距離の伸び (r17、外挿)
  fig4_cg.png          運転者目線の合成の映像 (r16) の 1 コマ (低温の運転者がブレーキを踏む時刻)
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

plt.rcParams["font.family"] = ["YuGothic", "Hiragino Sans", "DejaVu Sans"]
NAVY, BLUE, SKY, PALE, STEEL, MUTED, TEXT = "#1F2A44", "#2F6FB0", "#3E9BD6", "#EAF2FB", "#8A9BB0", "#6B7280", "#222222"
RED, ORANGE = "#C0392B", "#E08A2E"
FIGSIZE = (9.0, 3.9)
DPI = 250

CR = Path("out/cold_regen")
R6 = CR / "20261127_r6_tum_i3_physics"
R12 = CR / "20261130_r12_tum_i3_regen_limit_model"
R13 = CR / "20261130_r13_tum_i3_counterfactual"
R16 = CR / "20261130_r16_prius_i3_driver_view_v2"
R17 = CR / "20261130_r17_tum_i3_coast_stop_v2"


def save(fig, path):
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print("->", path)


def inside_check(fig, ax_list):
    """文字が各パネルの枠の内側に収まっているかを確かめる (はみ出しは警告)。"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in ax_list:
        box = ax.get_window_extent(r)
        for t in ax.texts:
            b = t.get_window_extent(r)
            if b.x0 < box.x0 - 1 or b.x1 > box.x1 + 1 or b.y0 < box.y0 - 1 or b.y1 > box.y1 + 1:
                print("  注意: 枠の外の文字:", t.get_text()[:30])


def fig2(out: Path):
    s = pd.read_csv(R6 / "segments_refAB.csv")
    B = s[(s.series == "B") & s.soc_ok & (s.v_med >= 30)].dropna(subset=["r_T"]).copy()
    lay = pd.DataFrame(json.loads((R12 / "summary.json").read_text())["by_temp"])
    edges = [-10, 5, 10, 15, 21]
    centers = [2.5, 7.5, 12.5, 18.0]
    labels = ["5 ℃ 未満", "5〜10 ℃", "10〜15 ℃", "15 ℃ 以上"]
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    ax = fig.add_axes([0.07, 0.15, 0.53, 0.75])
    rng = np.random.default_rng(0)
    lim = B.r_T < 0.95
    x = B.Tb + rng.uniform(-0.3, 0.3, len(B))
    ax.scatter(x[~lim], B.r_T[~lim], s=12, color=SKY, alpha=0.7, lw=0, label="事象 (上限なし)")
    ax.scatter(x[lim], B.r_T[lim], s=14, color=ORANGE, alpha=0.85, lw=0, label="事象 (上限が効いた: 比 < 0.95)")
    ax.plot(centers, lay.r_T_med, "-o", color=NAVY, ms=5, lw=1.6, label="層の中央値: 回生トルク")
    ax.plot(centers, lay.r_P_med, "--s", color=RED, ms=4.5, lw=1.4, label="層の中央値: 電池の電力")
    for c, v, n in zip(centers, lay.r_T_med, lay.n_trips):
        ax.text(c, 1.08, f"{n} 走行", ha="center", fontsize=7, color=MUTED)
    ax.axhline(1.0, color=STEEL, lw=0.8)
    for e in edges[1:-1]:
        ax.axvline(e, color=STEEL, lw=0.5, ls=":")
    ax.set_xlim(-1, 21); ax.set_ylim(0.2, 1.15)
    ax.set_xlabel("電池の温度 [℃]", fontsize=8.5)
    ax.set_ylabel("回生の比 (暖かい基準 = 1)", fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=6.8, loc="lower right", frameon=True)
    ax.set_title("アクセルを離した事象の回生 (冬の走行、30 km/h 以上)", fontsize=9, color=NAVY, loc="left")
    ax2 = fig.add_axes([0.69, 0.15, 0.29, 0.75])
    fr = lay.frac_limited.values * 100
    bars = ax2.bar(range(4), fr, color=[RED, ORANGE, SKY, SKY], width=0.65)
    for i, (v, n) in enumerate(zip(fr, lay.n_events)):
        ax2.text(i, v + 2, f"{v:.0f} %", ha="center", fontsize=8, color=TEXT)
        ax2.text(i, -12, f"{n} 事象", ha="center", fontsize=6.5, color=MUTED)
    ax2.set_xticks(range(4)); ax2.set_xticklabels(labels, fontsize=7)
    ax2.set_ylim(0, 100); ax2.set_ylabel("上限が効いた事象の割合 [%]", fontsize=8)
    ax2.tick_params(axis="y", labelsize=7)
    ax2.set_title("温度の層ごとの割合", fontsize=9, color=NAVY, loc="left")
    for a in (ax, ax2):
        a.spines[["top", "right"]].set_visible(False)
    inside_check(fig, [ax])
    save(fig, out / "fig2_temp_regen.png")


def fig3(out: Path):
    c = pd.read_csv(R13 / "counterfactual_summary.csv")
    c = c[c.delay_s == 0.0]
    d = pd.read_csv(R17 / "coast_stop_v2.csv")
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    axL = fig.add_axes([0.07, 0.17, 0.38, 0.70])
    axR = fig.add_axes([0.58, 0.17, 0.40, 0.70])
    w = 0.36
    for j, (ax, bins, getter, title) in enumerate((
            (axL, ["(30, 50]", "(50, 70]"], lambda p, k, b: float(c[(c.p_bat_kw == p) & (c.k == k) & (c.v0_bin == b)].ds_end_med.iloc[0]),
             "暖かい事象に上限を当てた反実仮想\n(運転者が次の操作をするまで、中央値 3.1 s)"),
            (axR, [30, 50, 70], lambda p, k, b: float(d[(d.p_bat_kw == p) & (d.k == k) & (d.v0_kmh == b)].extra_m.iloc[0]),
             "アクセルを離したまま止まるまで (外挿)"))):
        for i, (p, col) in enumerate(((18.0, BLUE), (11.0, RED))):
            hi = [getter(p, "model_k_drive" if j == 0 else "model", b) for b in bins]
            lo = [getter(p, "observed_0.35" if j == 0 else "observed", b) for b in bins]
            xs = np.arange(len(bins)) + (i - 0.5) * w
            ax.bar(xs, hi, width=w, color=col, alpha=0.35, hatch="//" if j == 1 else None, edgecolor=col, lw=0.6,
                   label=f"上限 {p:g} kW (幅: 観測に合わせた換算〜モデル)")
            ax.bar(xs, lo, width=w, color=col, alpha=0.9, lw=0)
            for xx, h, l in zip(xs, hi, lo):
                ax.text(xx, h + (0.04 if j == 0 else 1.5), f"{l:.1f}〜{h:.1f}" if j == 0 else f"{l:.0f}〜{h:.0f}", ha="center", fontsize=6.6)
        ax.set_xticks(range(len(bins)))
        ax.set_xticklabels(["30〜50 km/h", "50〜70 km/h"] if j == 0 else ["30 km/h", "50 km/h", "70 km/h"], fontsize=7.5)
        ax.set_xlabel("アクセルを離したときの車速", fontsize=8)
        ax.set_ylabel("余分に進む距離 [m]", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(title, fontsize=8.5, color=NAVY, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axL.set_ylim(0, max(axL.get_ylim()[1], 3.6))
    axR.set_ylim(0, 95)
    axL.legend(fontsize=6.3, loc="upper left")
    warm = d.drop_duplicates("v0_kmh").set_index("v0_kmh").warm_stop_m
    axR.text(0.02, 0.97, "暖かいときの止まるまでの距離: " + "、".join(f"{v} km/h で {warm[v]:.0f} m" for v in (30, 50, 70)),
             transform=axR.transAxes, fontsize=6.5, color=MUTED, va="top")
    save(fig, out / "fig3_distance.png")


def fig4(out: Path):
    tmp = out / "_frame_r16.png"
    summ = json.loads((R16 / "summary.json").read_text())
    t_brake = summ["cold"]["brake_start_s"]
    t_video = t_brake + 1.5                    # 映像は離す 1.5 s 前から始まる (prius_i3_driver_view.yaml の t_before_s)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t_video:.2f}", "-i", str(R16 / "driver_view_v2.mp4"), "-frames:v", "1", str(tmp)], check=True)
    im = Image.open(tmp)
    W, H = im.size
    crop = im.crop((0, 0, W, int(0.575 * H)))   # 表題・注意書きの帯、上の 2 画面、車間の時系列 (時間の軸まで)
    tmp.unlink()
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.imshow(crop)                            # 縦横比は保つ (枠より細い分は左右に余白)
    ax.set_xlim(-0.5, crop.size[0] - 0.5); ax.set_ylim(crop.size[1] - 0.5, -0.5)
    save(fig, out / "fig4_cg.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig2(out); fig3(out); fig4(out)


if __name__ == "__main__":
    main()
