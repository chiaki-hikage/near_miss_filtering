#!/usr/bin/env python3
"""ハイドロプレーニングのリスクの報告 (2026-W49、3 枚) の図を作る。新しい解析はしない (結果ファイル・信号から読んで描く)。

  uv run --with h5py python scripts/report/hydro_slides_figs.py --out reports/weekly/2026-W49/hydro_fig

作る図 (幅 9.0 in。build_weekly_pptx.py の「図を全幅、注釈を下」の枠に合わせた):
  fig1_datasets.png  データセットの比較の表 (列 = データセット、行 = 項目)。値は現象カード §6・§7、カタログ、r14・r23・r24 の結果から
                     (下の DATA に根拠を書いた)。選定の決め手の行を太字、ZOD の列を薄い水色に
  fig2_theory.png    左: タイヤと水膜の模式 (接地面の 3 つの領域、Fichtinger ら 2022 §1)、中: 摩擦円と 000776 の実測の点 (zod_long_risk.seq_long)、
                     右: 車載信号から見積もる量と式
  fig3_scene.png     000776 の動画 (r30) の 1 コマ (7.4 s: バンが前に入り、右にトラック、自車は減速中)
"""
from __future__ import annotations
import argparse, re, subprocess, sys, textwrap
from pathlib import Path
import numpy as np, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E401
from matplotlib.patches import Circle, Polygon, Rectangle, FancyArrowPatch, FancyBboxPatch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hydroplaning"))
plt.rcParams["font.family"] = ["YuGothic", "Hiragino Sans", "DejaVu Sans"]
NAVY, BLUE, SKY, PALE, STEEL, MUTED, TEXT = "#1F2A44", "#2F6FB0", "#3E9BD6", "#EAF2FB", "#8A9BB0", "#6B7280", "#222222"
RED, ORANGE, GREEN, WATER = "#C0392B", "#E08A2E", "#16a34a", "#9CC9EE"
DPI = 250

# 表の値と根拠 (手で書いたもの。根拠のパスは各行の注記)
COLS = ["ZOD", "commaCar-\nSegments VW", "comma2k19", "A2D2", "OpenLKA", "nuScenes"]
DATA = [
    # (行の名前, 値 × 6, 太字)
    ("収集したグループ・目的", ["Zenseact・自動運転の認識の開発", "comma.ai・運転支援の車種対応の CAN", "comma.ai・自己位置推定の研究",
                       "Audi・自動運転の認識の研究", "研究グループ・車線維持支援の評価", "Motional・自動運転の認識の研究"], False),
    ("地域・時期", ["欧州 6 か国・2022 年など", "一般ユーザーの車 221 台・地域と日付なし", "米 SF〜\nSan Jose の通勤路・2018 年 5〜11 月",
                "南ドイツ・2018〜19 年", "米 Tampa 中心", "Boston・\nSingapore の市街地"], False),
    ("全体の規模", ["8.2 h (20 s × 1,473 本)", "141 h", "約 33 h (公称)", "3 走行", "約 389 h (公称)", "約 5.5 h (公称)"], False),
    ("雨天の量", ["0.4 h (降水の観測)、うち 0.1 h は映像で濡れを確認", "8.2 h (高速 3.7 h)", "0.5 h (霧雨の痕跡のみ)", "0 h",
              "未公表 (豪雨の記載あり)", "約 1 h (公称)"], False),
    ("雨天の判別方法", ["近くの観測所の降水 + 映像", "ワイパーの作動", "空港の気象通報 + 映像", "映像の抜き取り", "映像の天候のラベル", "シーンの注釈"], False),
    ("前方映像", ["○", "×", "○", "○", "○", "○"], False),
    ("4 輪の輪速", ["×", "○ 100 Hz", "○", "○ 車輪のパルス", "△ 生の CAN のみ (要契約)", "○"], False),
    ("操作・挙動の信号", ["○ ペダル・舵角・加速度・ヨー", "○ ペダル・ブレーキ圧・ESC", "○", "○ ブレーキ圧ほか", "○ 車速・アクセル・舵角", "○"], False),
    ("映像・信号・雨天の高速が\n同じ走行でそろう", ["○ (唯一)", "× 映像なし", "△ 水の多い路面なし", "× 雨なし", "△ 未確認", "× 低速のみ"], True),
    ("企業内の利用", ["○ 承認済み", "○", "○", "○", "△ 要確認", "× 非商用"], False),
    ("選定", ["◎ 主データ: 場面を映像で説明できる", "○ 補助: 輪速で空転を検出", "見送り", "見送り", "次の候補 (申請を検討)", "見送り"], True),
]


def wrap(s, n):
    """日本語は 1 文字ずつ、英数字は単語ごとに、幅 n (全角 1・半角 0.55) で折り返す。改行はそのまま"""
    out = []
    for part in s.split("\n"):
        toks = re.findall(r"[A-Za-z0-9.,~%()+\-/×]+ ?|.", part)
        line, w = "", 0.0
        for tk in toks:
            tw = sum(0.55 if ord(ch) < 128 else 1.0 for ch in tk)
            if w + tw > n and line.strip():
                out.append(line.rstrip()); line, w = "", 0.0
                if tk == " ": continue
            line += tk; w += tw
        out.append(line.rstrip())
    return out


def fig1(out: Path):
    W = 9.0; lw, cw = 1.55, (9.0 - 1.55) / 6; fs = 6.6; nchar = 13
    rows = [("", COLS, False)] + DATA
    heights = [max([len(wrap(v, nchar)) for v in vals] + [len(wrap(nm, 12))]) * 0.135 + 0.08 for nm, vals, _ in rows]
    heights[0] = 0.36
    H = sum(heights) + 0.05
    fig = plt.figure(figsize=(W, H), dpi=DPI); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    ax.add_patch(Rectangle((lw, 0), cw, sum(heights), fc=PALE, ec="none"))   # ZOD の列
    y = 0
    for r, (name, vals, bold) in enumerate(rows):
        h = heights[r]
        if r == 0:
            ax.add_patch(Rectangle((0, 0), W, h, fc="#E8EEF6", ec="none"))
        if bold and r > 0:
            ax.add_patch(Rectangle((0, y), W, h, fc="none", ec=BLUE, lw=1.4))
        ax.text(0.06, y + h / 2, "\n".join(wrap(name, 12)), fontsize=fs, color=NAVY, va="center", fontweight="bold")
        for j, v in enumerate(vals):
            x = lw + j * cw + cw / 2
            col = TEXT
            if r > 0 and v.startswith("◎"): col = RED
            elif r > 0 and v.startswith("×"): col = MUTED
            ax.text(x, y + h / 2, "\n".join(wrap(v, 99 if r == 0 else nchar)), fontsize=fs + (0.6 if r == 0 else 0), color=NAVY if r == 0 else col,
                    ha="center", va="center", fontweight="bold" if (bold or r == 0) else "normal", linespacing=1.15)
        y += h
        ax.plot([0, W], [y, y], color="#CBD5E1", lw=0.6)
    for j in range(7):
        x = lw + j * cw if j < 7 else W
        ax.plot([x, x], [0, y], color="#CBD5E1", lw=0.6)
    fig.savefig(out / "fig1_datasets.png"); plt.close(fig)
    print("fig1", round(H, 2), "in")


def fig2(out: Path):
    import zod_long_risk as L
    lc = yaml.safe_load(open("configs/hydroplaning/zod_long_risk.yaml")); rv = yaml.safe_load(open(lc["review_config"]))
    d = L.seq_long(Path(rv["seq_root"]), "000776", rv, lc); m = (d["t"] >= 4) & (d["t"] <= 20)
    fig = plt.figure(figsize=(9.0, 3.9), dpi=DPI)
    # 左: タイヤと水膜
    a = fig.add_axes([0.0, 0.08, 0.33, 0.80]); a.set_xlim(-2.2, 2.2); a.set_ylim(-1.6, 2.6); a.set_aspect("equal"); a.axis("off")
    fig.text(0.015, 0.94, "① 水膜で摩擦の上限 μ が下がる", fontsize=9.5, color=NAVY, fontweight="bold")
    a.add_patch(Rectangle((-2.2, -1.0), 4.4, 0.5, fc="#5B6472"))
    a.add_patch(Polygon([[-2.2, -0.5], [0.95, -0.5], [0.55, -0.35], [0.1, -0.18], [-2.2, -0.2]], fc=WATER, ec="none"))
    a.add_patch(Circle((0.55, 0.62), 1.12, fc="#2B2F36")); a.add_patch(Circle((0.55, 0.62), 0.6, fc="#B8BEC8"))
    for x0, x1, lab, c in [(-0.45, 0.25, "A 水の塊", BLUE), (0.25, 0.75, "B 水膜", SKY), (0.75, 1.25, "C 接触", ORANGE)]:
        a.plot([x0, x1], [-0.56, -0.56], color=c, lw=4); a.text((x0 + x1) / 2, -0.66, lab, fontsize=6.3, color="white", ha="center", va="top", fontweight="bold")
    a.add_patch(FancyArrowPatch((-0.9, 2.25), (-1.9, 2.25), arrowstyle="-|>", mutation_scale=10, color=MUTED)); a.text(-1.9, 2.4, "進行方向", fontsize=6.5, color=MUTED)
    a.text(-2.1, 0.05, "水のくさび", fontsize=6.3, color=BLUE)
    a.text(-2.15, -1.25, "速度・水深が増す → 接触 C が狭まり μ が下がる\n全面のハイドロプレーニングでは μ ≈ 0", fontsize=7, color=NAVY, va="top")
    fig.text(0.015, 0.035, "実車の試験 (水深 1.2 mm): 駆動力の係数 0.15 (部分)・0.05 未満 (全面)", fontsize=6.3, color=MUTED)
    # 中: 摩擦円
    b = fig.add_axes([0.37, 0.17, 0.25, 0.68]); R = 0.55
    fig.text(0.36, 0.94, "② 加減速で使うグリップ ≦ μ", fontsize=9.5, color=NAVY, fontweight="bold")
    for mu, c, nm in [(0.5, GREEN, "滑りにくい 0.5"), (0.3, ORANGE, "滑りやすい 0.3"), (0.1, RED, "非常に滑りやすい 0.1")]:
        b.add_patch(Circle((0, 0), mu, fc="none", ec=c, ls="--", lw=1.1, label=f"μ {nm}"))
    b.axhline(0, color="#CBD5E1", lw=0.7); b.axvline(0, color="#CBD5E1", lw=0.7)
    gx, gy = d["ax"][m] / 9.81, d["ay"][m] / 9.81
    b.plot(gy[::5], gx[::5], ".", ms=1.6, color=BLUE, alpha=0.6)
    k = int(np.nanargmax(d["mu"][m])); b.plot([gy[k]], [gx[k]], "o", ms=5, color=RED)
    b.annotate(f"000776 の最大 {d['mu'][m][k]:.2f} G\n(減速中)", (gy[k], gx[k]), (0.12, -0.24), fontsize=6.3, color=RED, arrowprops=dict(arrowstyle="-", color=RED, lw=0.7), bbox=dict(fc="white", ec="none", pad=0.5))
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=5.2, frameon=False, handlelength=1.4, columnspacing=0.7, handletextpad=0.3)
    b.text(0, R * 0.95, "加速", fontsize=6.3, color=MUTED, ha="center"); b.text(0, -R * 1.02, "減速", fontsize=6.3, color=MUTED, ha="center", va="top")
    b.text(R * 0.98, 0.015, "横", fontsize=6.3, color=MUTED, ha="right")
    b.set_xlim(-R, R); b.set_ylim(-R, R); b.set_aspect("equal"); b.axis("off")
    fig.text(0.36, 0.035, "点 = 000776 の実測 (前後・横の加速度 / g、16 s)", fontsize=6.3, color=MUTED)
    # 右: 見積もる量と式
    c = fig.add_axes([0.64, 0.06, 0.355, 0.82]); c.set_xlim(0, 1); c.set_ylim(0, 1); c.axis("off")
    fig.text(0.64, 0.94, "③ 車載信号での見積もり", fontsize=9.5, color=NAVY, fontweight="bold")
    rows = [("使っているグリップ", r"$\mu_{used}=\sqrt{a_x^2+a_y^2}\,/\,g$", "車速の微分・ヨー × 車速"),
            ("止まるまでの距離", r"$d=v^2/(2\mu g)$", "車速 (μ は仮定)"),
            ("タイヤの滑り (空転)", r"$s=(\omega r - v)/v$", "4 輪の輪速 (VW)"),
            ("曲がりにくさ", "期待のヨー − 実際のヨー", "舵角・ヨーレート")]
    for n, (nm, eq, src) in enumerate(rows):
        y = 0.95 - n * 0.185
        c.add_patch(FancyBboxPatch((0.0, y - 0.155), 1.0, 0.15, boxstyle="round,pad=0.004", fc=PALE, ec="none"))
        c.text(0.03, y - 0.04, nm, fontsize=7.2, color=NAVY, fontweight="bold", va="center")
        c.text(0.03, y - 0.112, src, fontsize=6.2, color=MUTED, va="center")
        c.text(0.97, y - 0.075, eq, fontsize=8.2, color=TEXT, va="center", ha="right")
    c.add_patch(FancyBboxPatch((0.0, 0.0), 1.0, 0.17, boxstyle="round,pad=0.004", fc=BLUE, ec="none"))
    c.text(0.5, 0.085, "路面の水 × 速度 × 使っているグリップ\n→ リスクの段階 (低・中・高)", fontsize=7.6, color="white", ha="center", va="center", fontweight="bold")
    fig.savefig(out / "fig2_theory.png"); plt.close(fig); print("fig2")


def fig3(out: Path, video: Path, t_s: float, t0: float):
    tmp = out / "_f3.png"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t_s - t0:.2f}", "-i", str(video), "-frames:v", "1", str(tmp)], check=True)
    from PIL import Image
    im = Image.open(tmp).convert("RGB"); tmp.unlink()
    im.save(out / "fig3_scene.png", dpi=(200, 200)); print("fig3", im.size)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig1(out); fig2(out)
    fig3(out, Path("out/hydroplaning/20261204_r30_zod_000776_video/zod_000776_waterfilm_decel.mp4"), 7.4, 4.0)


if __name__ == "__main__":
    main()
