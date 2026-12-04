#!/usr/bin/env python3
"""ハイドロプレーニングが信号にどう出るかの説明の図 (イラスト)。動画の冒頭の説明のカードにも使う。

  uv run python scripts/hydroplaning/hydro_explainer.py --out out/hydroplaning/<run>/explainer.png

3 つの現れ方 (Fichtinger ら 2022 の §3。どれもハイドロプレーニングに固有ではない):
  A. 自由転動の車輪 (駆動も制動もしていない) の spin-down: 深い水が前から車輪を押し、接地が減って回転が落ちる
  B. 駆動輪の spin-up: 水膜で接地力が下がり、同じ駆動トルクでも車輪が空転して速くなる
  C. 操舵の応答の低下: 舵を切っても、前輪の横の力が出ずヨーが出ない (輪速が無いデータ (ZOD) で見える量)
数値の形は模式 (実データではない) と図に明記する。
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyArrowPatch, Rectangle
plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "DejaVu Sans"]
NAVY, BLUE, SKY, RED, ORANGE, GRAY = "#1F2A44", "#2F6FB0", "#9CC9EE", "#C0392B", "#E08A2E", "#7F8C8D"


def arrow(ax, p, q, col, lw=2.2, ms=14):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=col))


def tyre(ax, c, r, spin_col, spin_dir):
    ax.add_patch(Circle(c, r, color="#333", zorder=3)); ax.add_patch(Circle(c, r * 0.55, color="#BBB", zorder=4))
    for a in np.linspace(0, 2 * np.pi, 6, endpoint=False):
        ax.plot([c[0], c[0] + r * 0.5 * np.cos(a)], [c[1], c[1] + r * 0.5 * np.sin(a)], color="#666", lw=1.5, zorder=5)
    th = np.linspace(0.3, 1.4, 20) * spin_dir
    ax.plot(c[0] + r * 1.25 * np.cos(th + np.pi / 2), c[1] + r * 1.25 * np.sin(th + np.pi / 2), color=spin_col, lw=3, zorder=6)


def panel_tyre(ax, kind):
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-1.0, 2.2); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((-2.2, -1.0), 4.4, 0.75, color="#555"))                          # 路面
    ax.add_patch(Polygon([[-2.2, -0.25], [-0.1, -0.25], [-0.55, 0.15], [-2.2, 0.05]], color=SKY, alpha=0.9))   # 水 (前に溜まる)
    c, r = (0.15, 0.75), 0.95
    if kind == "down":
        tyre(ax, c, r, BLUE, 1)
        arrow(ax, (-1.6, 0.0), (-0.75, 0.25), BLUE); ax.text(-2.15, 0.5, "水の圧力\n(持ち上げ・押し戻し)", fontsize=7.5, color=BLUE)
        ax.text(1.25, 1.75, "回転が\n落ちる", fontsize=11, color=BLUE, weight="bold", ha="center")
        ax.text(0, -0.75, "駆動も制動もしていない車輪", fontsize=8, color="white", ha="center")
    else:
        tyre(ax, c, r, RED, -1)
        arrow(ax, (0.15, 0.75), (1.35, 0.75), ORANGE); ax.text(1.45, 0.65, "駆動\nトルク", fontsize=8, color=ORANGE)
        ax.text(1.25, 1.75, "空転して\n速くなる", fontsize=11, color=RED, weight="bold", ha="center")
        ax.text(0, -0.75, "エンジンが回している車輪 (駆動輪)", fontsize=8, color="white", ha="center")
    ax.text(-1.9, -0.12, "水膜", fontsize=8, color=NAVY)


def panel_curve(ax, kind):
    t = np.linspace(0, 4, 200); v = np.full_like(t, 100.0)
    bump = np.exp(-((t - 2) / 0.35) ** 2)
    w = v - 6 * bump if kind == "down" else v + 6 * bump
    ax.plot(t, v, color=GRAY, lw=2, ls="--", label="車体の速さ")
    ax.plot(t, w, color=BLUE if kind == "down" else RED, lw=2.5, label="その車輪の速さ")
    ax.axvspan(1.5, 2.5, color=SKY, alpha=0.35); ax.text(2, 107.5 if kind == "up" else 108, "深い水 / 水膜", ha="center", fontsize=8, color=NAVY)
    ax.set_ylim(90, 110); ax.set_yticks([]); ax.set_xticks([]); ax.set_xlabel("時間 →", fontsize=8)
    ax.legend(fontsize=7, loc="lower left" if kind == "up" else "upper left", frameon=False)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)


def panel_steer(ax_top, ax_curve):
    ax = ax_top; ax.set_xlim(-2.2, 2.2); ax.set_ylim(-1.2, 3.0); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((-0.4, -0.85), 0.8, 1.7, color=NAVY, zorder=2))                    # 車 (上から)
    for x_, y_, ang in [(-0.52, 0.55, 20), (0.52, 0.55, 20), (-0.52, -0.55, 0), (0.52, -0.55, 0)]:
        ax.add_patch(Rectangle((x_ - 0.08, y_ - 0.22), 0.16, 0.44, color="#333", zorder=3,
                               transform=matplotlib.transforms.Affine2D().rotate_deg_around(x_, y_, ang) + ax.transData))
    ax.add_patch(Polygon([[-2.2, 1.3], [2.2, 1.3], [2.2, 0.1], [-2.2, 0.1]], color=SKY, alpha=0.35, zorder=1)); ax.text(1.4, 0.2, "水膜", fontsize=8, color=NAVY)
    arrow(ax, (0, 0.95), (-1.3, 2.3), GRAY); ax.text(-2.15, 2.45, "舵から期待する向き", fontsize=8.5, color=GRAY)
    arrow(ax, (0, 0.95), (-0.3, 2.5), RED); ax.text(0.15, 2.45, "実際の向き (曲がらない)", fontsize=8.5, color=RED)
    ax.text(0, -1.15, "前輪が水膜の上で横の力を出せない", fontsize=8, ha="center", color=NAVY)
    t = np.linspace(0, 4, 200); exp_ = 3 * np.exp(-((t - 2) / 0.8) ** 2); act = exp_ * (1 - 0.55 * np.exp(-((t - 2.1) / 0.7) ** 2))
    ax_curve.plot(t, exp_, color=GRAY, lw=2, ls="--", label="舵から期待するヨー"); ax_curve.plot(t, act, color=RED, lw=2.5, label="実際のヨー")
    ax_curve.axvspan(1.5, 2.5, color=SKY, alpha=0.35); ax_curve.set_xticks([]); ax_curve.set_yticks([]); ax_curve.set_xlabel("時間 →", fontsize=8)
    ax_curve.legend(fontsize=7, loc="upper left", frameon=False)
    for s_ in ("top", "right"): ax_curve.spines[s_].set_visible(False)


def draw(path, W=12.8, H=7.2):
    fig = plt.figure(figsize=(W, H), dpi=100); fig.patch.set_facecolor("white")
    fig.text(0.02, 0.955, "ハイドロプレーニングは信号にどう出るか", fontsize=20, weight="bold", color=NAVY)
    fig.text(0.02, 0.915, "タイヤと路面の間に水が入り、接地力が下がる。輪速が取れるデータでは A・B、輪速が無いデータでは C が主な手がかり (Fichtinger ら 2022)",
             fontsize=10.5, color=NAVY)
    titles = [("A. spin-down (回転の落ち込み)", BLUE, "深い水で、自由転動の車輪の回転が車体より遅くなる。\n薄い水膜ではほとんど出ない"),
              ("B. spin-up (空転)", RED, "水膜で接地力が下がり、駆動輪が車体より速く回る。\n定速 (小さい駆動力) で出れば強い手がかり"),
              ("C. 操舵の応答の低下", ORANGE, "舵を切ってもヨー (向きの変わり) が出ない。\n輪速の無い ZOD ではこれを見る")]
    for i, (ti, col, desc) in enumerate(titles):
        x = 0.02 + i * 0.33
        fig.text(x, 0.855, ti, fontsize=13, weight="bold", color=col)
        a1 = fig.add_axes([x, 0.44, 0.3, 0.4]); a2 = fig.add_axes([x + 0.02, 0.2, 0.27, 0.2])
        if i == 0: panel_tyre(a1, "down"); panel_curve(a2, "down")
        elif i == 1: panel_tyre(a1, "up"); panel_curve(a2, "up")
        else: panel_steer(a1, a2)
        fig.text(x, 0.125, desc, fontsize=9.5, color=NAVY, va="top")
    fig.add_artist(Rectangle((0.0, 0.0), 1, 0.055, transform=fig.transFigure, color="#FDECEA"))
    fig.text(0.02, 0.018, "注意: どれもハイドロプレーニングだけに固有ではない (雪・氷・普段の駆動のすべり・段差・変速でも似た形)。図の曲線は模式で、実データではない",
             fontsize=10, color=RED)
    fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); draw(a.out); print("->", a.out)
