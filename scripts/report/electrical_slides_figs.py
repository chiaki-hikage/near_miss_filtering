#!/usr/bin/env python3
"""電気・電子制御系のヒヤリハット調査の報告スライドの図 (reports/weekly/2026-W50/electrical_outline.yaml)。

新しい解析はしない。数値は既存の結果ファイルか、既存の解析と同じ関数・定義で rlog から読み直した値を使う。
  fig1_candidates.png  1 枚目: 調査の対象 (主対象・主対象外) と、大分類ごとの想定事象・場面・信号・指標
  fig3_results.png     3 枚目: 事象ごとの判定 (6 区分)
  fig4_steer_sat.png   4 枚目: 操舵の指令の上限への張り付き (左 模式図、右 実測)
  fig5_acc_limit.png   5 枚目: ACC の減速の指令の上限と運転者のブレーキ (左 模式図、右 実測)
  fig6_device_stop.png 6 枚目: 後付けの装置の通信の途絶 (左 模式図、右 実測)
  fig_values.json      図に書いた数値 (注釈の出典)

  uv run python scripts/report/electrical_slides_figs.py --config configs/electrical/slides_figs.yaml --out reports/weekly/2026-W50/electrical_fig
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon, Arc
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(REPO / "scripts" / "acc_handover"), str(REPO / "scripts" / "electrical")]

TH = yaml.safe_load(open(REPO / "configs/report_weekly.yaml"))["theme"]
C = {k: "#" + TH[k] for k in ("color_title", "color_blue", "color_sky", "color_pale", "color_steel", "color_emph_red", "color_emph_orange", "color_text", "color_muted")}
NAVY, BLUE, SKY, PALE, STEEL, RED, ORANGE = (C["color_title"], C["color_blue"], C["color_sky"], C["color_pale"], C["color_steel"],
                                             C["color_emph_red"], C["color_emph_orange"])
GREEN = "#4E8F3A"
plt.rcParams.update({"font.family": [TH["font_figure"], "Hiragino Sans", "sans-serif"], "font.size": 10,
                     "axes.edgecolor": STEEL, "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY})
VAL: dict = {}


def box(ax, x, y, w, h, fc, ec=None, lw=1.0, r=0.02, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec or fc, lw=lw, zorder=z,
                                transform=ax.transAxes))


def fit_check(fig, ax, cells):
    """表の文字が右の列にはみ出していないかを確かめる"""
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    bad = [t.get_text()[:15] for t, xr in cells if ax.transAxes.inverted().transform((t.get_window_extent(r).x1, 0))[0] > xr - 0.003]
    if bad:
        raise SystemExit(f"列の幅を超えた文字: {bad}")


def inside_check(fig, ax_list):
    """文字が図の外にはみ出していないかを確かめる (描いた後)。はみ出しがあれば例外"""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W, H = fig.bbox.width, fig.bbox.height; bad = []
    for a in ax_list:
        for t in a.texts:
            if not t.get_visible() or not t.get_text().strip():
                continue
            b = t.get_window_extent(r)
            if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1:
                bad.append(t.get_text()[:20])
    if bad:
        raise SystemExit(f"図の外にはみ出した文字: {bad}")


# ---------------------------------------------------------------- 1 枚目
ROWS1 = [
    ("切替の過渡", "ACC の解除・引き継ぎ\n回生↔摩擦、エンジン始動", "減速が一瞬抜ける\n引き継ぎが遅れる", "ACC 状態・指令・ブレーキ\n駆動力・制動力・先行車", "必要減速度・TTC\n減速の落ち込み"),
    ("限界・競合", "操舵・減速の指令が上限に張り付く\nADAS と運転者の操作がぶつかる", "カーブ・急減速で\n制御が追いつかない", "指令値・EPS トルク\n運転者トルク・横加速度", "上限に対する指令の比\n競合の続く時間"),
    ("電源系", "大負荷・再始動での 12 V 低下\n走行中の低電圧", "電圧低下で EPS・\nブレーキ制御が乱れる", "12 V (10 Hz)\nEPS トルク・エンジン", "落ち込みの深さ\n負荷との同期"),
    ("信号・通信", "0/1 のチャタリング・CAN の欠落\nセンサの固着・冗長信号の不一致", "制御が古い値・\n誤った値で動く", "全 CAN フレーム\n通信の誤り・輪速・舵角", "欠けの長さ\n2 系統の差・固着"),
    ("干渉・誤作動", "ABS・VSC と ACC・LKA の重なり\nPCS の不要な作動", "制動力が急に変わる\n不要な警報・制動", "ABS・VSC・PCS の作動\nACC・LKA の状態", "介入の重なり\n2 s 以内の解除"),
]


def fig1(cfg, out):
    fig = plt.figure(figsize=cfg["fig_size_in"]); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    # 上段: 主対象と主対象外
    box(ax, 0.005, 0.83, 0.64, 0.16, BLUE)
    ax.text(0.02, 0.935, "主対象", color="white", fontsize=11, weight="bold", va="center", transform=ax.transAxes)
    ax.text(0.10, 0.91, "正常に作動している中で、過渡応答や制御の限界によって\n安全の余裕が一時的に下がる場面",
            color="white", fontsize=11.5, va="center", transform=ax.transAxes, linespacing=1.3)
    box(ax, 0.655, 0.83, 0.34, 0.16, "#E9ECF1")
    ax.text(0.67, 0.935, "主対象外 (参考扱い)", color=NAVY, fontsize=10.5, weight="bold", va="center", transform=ax.transAxes)
    ax.text(0.67, 0.87, "完全故障・既存のダイアグで\n検出できる異常", color=NAVY, fontsize=10.5, va="center", transform=ax.transAxes, linespacing=1.25)
    # 表
    cells = []
    cols = ["大分類", "想定する事象", "ヒヤリハットの場面", "必要な車載信号", "物理モデル・評価指標"]
    xs = [0.005, 0.125, 0.425, 0.615, 0.815, 0.995]
    y0, hh, rh = 0.80, 0.075, 0.143
    for j, c in enumerate(cols):
        box(ax, xs[j] + 0.002, y0 - hh, xs[j + 1] - xs[j] - 0.004, hh, NAVY, r=0.005)
        ax.text((xs[j] + xs[j + 1]) / 2, y0 - hh / 2, c, color="white", fontsize=10.5, weight="bold", ha="center", va="center", transform=ax.transAxes)
    for i, row in enumerate(ROWS1):
        yt = y0 - hh - (i + 1) * rh
        for j, txt in enumerate(row):
            fc = PALE if j == 0 else ("white" if i % 2 == 0 else "#F6F9FD")
            box(ax, xs[j] + 0.002, yt + 0.004, xs[j + 1] - xs[j] - 0.004, rh - 0.008, fc, ec="#D5DEEA", lw=0.6, r=0.005)
            tt = ax.text(xs[j] + 0.01, yt + rh / 2, txt, fontsize=10.5 if j == 0 else 9.6, color=NAVY if j == 0 else C["color_text"],
                         weight="bold" if j == 0 else "normal", va="center", transform=ax.transAxes, linespacing=1.25)
            cells.append((tt, xs[j + 1]))
    fit_check(fig, ax, cells); inside_check(fig, [ax]); fig.savefig(out / "fig1_candidates.png", dpi=cfg["dpi"]); plt.close(fig)


# ---------------------------------------------------------------- 3 枚目
BOXES3 = [
    ("候補を抽出 (主な成果)", RED, "white", [
        ("ACC の制動の限界での引き継ぎ", "解除 4,685 場面 → 候補 24 (上限と整合 2)"),
        ("操舵の指令の上限への張り付き", "標本 6,066 本 → 49 回・37 台")]),
    ("参考事例 (主な成果から除く)", ORANGE, "white", [
        ("後付けの装置の通信の途絶", "作動中 1 場面・非作動の走行中 2 場面"),
        ("PCS の静止物への作動", "37 回のうち通り過ぎ 4 回 (映像なし)")]),
    ("正常動作と判断", BLUE, "white", [
        ("ACC の指令への追従", "117.5 h、不足 4 回はすべて操作の直後"),
        ("HV のエンジン始動", "940 回、揺れは比較と同じ分布"),
        ("ADAS と運転者の操舵の競合", "277 回、78 % でウインカー"),
        ("EPS の印・ブレーキ印の短い立ち上がり", "保護動作・足の接触と整合")]),
    ("異常を検出せず", NAVY, "white", [
        ("回生↔摩擦ブレーキの掛け替え", "止まるまでの制動 2,994 区間"),
        ("走行中の低電圧", "3,908 本、外れた車両なし"),
        ("ブレーキ保持の解除", "376 回で勝手な解除 0"),
        ("センサの固着・舵角 2 系統", "標本 6,066 本で 0 回")]),
    ("観測できたが未評価", STEEL, "white", [
        ("ヨーレートと横加速度の差", "110 回 (片勾配・横すべりと未分離)"),
        ("前後加速度 2 系統", "422 回 (信号の意味が未確認)"),
        ("転送の取りこぼし・VW のバス負荷", "影響を見ていない")]),
    ("観測困難 (起きなかったとは言えない)", "#B8C2CF", NAVY, [
        ("CAN の ms 単位のジッタ", "バス上の時刻が記録に無い"),
        ("0.1 s 未満の電圧の落ち込み", "電圧は 10 Hz"),
        ("ECU の内部状態・HV の高電圧側", "信号が記録に無い")]),
]


def fig3(cfg, out):
    fig = plt.figure(figsize=cfg["fig_size_in"]); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    W, Hh, gx, gy = 0.322, 0.475, 0.012, 0.035
    for n, (head, col, tc, items) in enumerate(BOXES3):
        i, j = divmod(n, 3); x = 0.005 + j * (W + gx); y = 0.995 - (i + 1) * Hh - i * gy
        box(ax, x, y, W, Hh, "white", ec=col, lw=1.6, r=0.01)
        box(ax, x, y + Hh - 0.095, W, 0.095, col, r=0.01)
        ax.text(x + 0.012, y + Hh - 0.048, head, color=tc, fontsize=10.5, weight="bold", va="center", transform=ax.transAxes)
        step = (Hh - 0.11) / max(len(items), 3)
        for k, (name, detail) in enumerate(items):
            yy = y + Hh - 0.115 - k * step
            ax.text(x + 0.012, yy, "・" + name, fontsize=9.6, color=NAVY, weight="bold", va="top", transform=ax.transAxes)
            ax.text(x + 0.03, yy - 0.05, detail, fontsize=8.8, color=C["color_text"], va="top", transform=ax.transAxes)
    inside_check(fig, [ax]); fig.savefig(out / "fig3_results.png", dpi=cfg["dpi"]); plt.close(fig)


# ---------------------------------------------------------------- 共通: 右の時系列
def mark(axs, x, color, ls="-", lw=1.3):
    for a in axs:
        a.axvline(x, color=color, ls=ls, lw=lw, zorder=3)


def tag(ax, x, text, color, y=1.02, ha="center"):
    ax.text(x, y, text, color=color, fontsize=8.6, weight="bold", ha=ha, va="bottom", transform=ax.get_xaxis_transform())


def layout_lr(cfg, n_right, ratios=None):
    fig = plt.figure(figsize=cfg["fig_size_in"])
    il = fig.add_axes([0.0, 0.0, 0.36, 1.0]); il.axis("off"); il.set_xlim(0, 1); il.set_ylim(0, 1)
    gs = fig.add_gridspec(n_right, 1, left=0.45, right=0.985, top=0.90, bottom=0.12, hspace=0.42, height_ratios=ratios)
    axs = [fig.add_subplot(gs[i]) for i in range(n_right)]
    for a in axs[1:]:
        a.sharex(axs[0])
    for a in axs[:-1]:
        a.tick_params(labelbottom=False)
    for a in axs:
        a.grid(alpha=0.25); a.tick_params(labelsize=8.5)
    return fig, il, axs


def car(ax, x, y, w=0.11, h=0.06, color=BLUE, ang=0):
    import matplotlib.transforms as mt
    tr = mt.Affine2D().rotate_deg_around(x, y, ang) + ax.transData
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.015", fc=color, ec="white", lw=1, transform=tr, zorder=5))


# ---------------------------------------------------------------- 4 枚目
def fig4(cfg, out):
    from electrical.transient_margin_detail import load as dload
    from near_miss.io.rlog import load_schema
    c = cfg["steer_sat"]; dcfg = yaml.safe_load(open(REPO / c["detail_config"])); scfg = yaml.safe_load(open(REPO / dcfg["survey_config"]))
    s, grid, G = dload(c["seg"], dcfg, scfg, load_schema())
    t0 = c["t"]; lo, hi = c["window_s"]; m = (grid >= t0 + lo) & (grid <= t0 + hi); x = grid[m] - t0
    lim = c["cmd_limit"]; cmd = G["steer_cmd_tx"]; req = G["steer_req_tx"] == 1
    ratio = np.abs(cmd) / lim * 100
    sat = (np.abs(cmd) >= scfg["saturation"]["steer_cmd_abs"]) & req
    # 張り付きの続いた区間 (t0 を含むもの)
    ss = sat[m]; i0 = int(np.argmin(np.abs(x))); a = i0
    while a > 0 and ss[a - 1]:
        a -= 1
    b = i0
    while b < len(ss) - 1 and ss[b + 1]:
        b += 1
    xs, xe = float(x[a]), float(x[b])
    v = G["speed_kmh"][m]; ay = G["ay"][m]; vr = v / 3.6 * np.deg2rad(G["yaw"][m]); drv = G["drv_torque"][m]; eps = G["eps_torque"][m]
    w = ss.copy()
    VAL["steer_sat"] = dict(seg=c["seg"], sat_start_s=xs, sat_end_s=xe, sat_cont_s=round(xe - xs + float(np.diff(grid[:2])[0]), 2),
                            sat_total_in_window_s=round(float(ss.sum() * np.diff(grid[:2])[0]), 2), cmd_at_sat=float(np.nanmedian(cmd[m][w])),
                            ratio_min_in_sat_pct=float(np.nanmin(ratio[m][w])), speed_kmh_mean_sat=float(np.nanmean(v[w])),
                            ay_absmax_sat=float(np.nanmax(np.abs(ay[w]))), drv_absmax_sat=float(np.nanmax(np.abs(drv[w]))),
                            drv_frac_over100_sat=float(np.nanmean(np.abs(drv[w]) >= 100)), eps_absmedian_sat=float(np.nanmedian(np.abs(eps[w]))),
                            lka_state_min=float(np.nanmin(G["lka_state"][m])), cruise_active_min=float(np.nanmin(G["cruise_active"][m])))
    fig, il, axs = layout_lr(cfg, 3, [1.25, 1.0, 1.0])
    # 左: 模式図 (カーブ・指令の頭打ち)
    il.text(0.04, 0.95, "場面と仕組み (模式図)", fontsize=10.5, weight="bold", color=NAVY)
    th = np.linspace(np.pi * 0.52, np.pi * 0.98, 60); R = 0.78; cx, cy = 1.24, 0.30
    for dr, col, lw in ((-0.09, STEEL, 2), (0.09, STEEL, 2), (0, "#C9D3E0", 0.8)):
        il.plot(cx + (R + dr) * np.cos(th), cy + (R + dr) * np.sin(th) * 0.78, color=col, lw=lw, ls="--" if dr == 0 else "-")
    pth = 0.74 * np.pi; px, py = cx + R * np.cos(pth), cy + R * np.sin(pth) * 0.78
    ux, uy = (px - cx), (py - cy) / 0.78; n = np.hypot(ux, uy); ux, uy = ux / n, uy / n * 0.78
    car(il, px, py, ang=np.degrees(np.arctan2(uy, ux)) + 90)
    il.annotate("", xy=(px - 0.17 * ux, py - 0.17 * uy), xytext=(px - 0.03 * ux, py - 0.03 * uy), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2))
    il.text(0.03, 0.42, "必要な横加速度\n(中心向き)\na_y ≈ v²/R", fontsize=8.6, color=BLUE)
    il.annotate("", xy=(px + 0.17 * ux, py + 0.17 * uy), xytext=(px + 0.04 * ux, py + 0.04 * uy), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2, ls="--"))
    il.text(0.03, 0.78, "余裕が無いと外側へ\n寄りうる (想定・未観測)", fontsize=8.6, color=RED)
    # 指令のバー
    bx, by, bw, bh = 0.06, 0.10, 0.46, 0.06
    il.text(bx, by + bh + 0.10, "openpilot の操舵の指令", fontsize=9, color=NAVY, weight="bold")
    il.add_patch(Rectangle((bx, by), bw, bh, fc="#E9ECF1", ec=STEEL))
    il.add_patch(Rectangle((bx, by), bw, bh, fc=RED, alpha=0.85))
    il.text(bx + bw + 0.02, by + bh / 2, "上限 1500\n= 100 %", fontsize=8.6, color=RED, va="center", weight="bold")
    il.text(bx, by - 0.055, "上限に張り付くと、追加で出せる指令は 0", fontsize=8.6, color=NAVY)
    il.text(bx, by + bh + 0.035, "※ 上限はソフトの設定値。EPS の物理的な出力の限界ではない", fontsize=7.6, color=C["color_muted"])
    # 右: 実測
    a0, a1, a2 = axs
    a0.plot(x, ratio[m], color=BLUE, lw=1.6); a0.axhline(100, color=RED, lw=1.2, ls="--")
    a0.fill_between(x, 0, 105, where=ss, color=RED, alpha=0.13, lw=0)
    a0.set_ylim(0, 108); a0.set_ylabel("指令 / 上限\n[%]", fontsize=8.8)
    a0.text(lo + 0.1, 96, "上限 ±1500", color=RED, fontsize=8.2, va="top", ha="left")
    a1.plot(x, eps, color=BLUE, lw=1.2, label="EPS のトルク"); a1.plot(x, drv, color=ORANGE, lw=1.4, label="運転者のトルク")
    a1.set_ylabel("生の値\n(単位なし)", fontsize=8.8); a1.set_ylim(-3300, 1300)
    a1.text(lo + 0.1, 280, "運転者のトルク (小さい)", color=ORANGE, fontsize=8.2, va="bottom", weight="bold")
    a1.text(lo + 0.1, -2500, "EPS のトルク", color=BLUE, fontsize=8.2, va="center", weight="bold")
    a2.plot(x, np.abs(ay), color=NAVY, lw=1.1, label="|横加速度|"); a2.plot(x, np.abs(vr), color=SKY, lw=1.3, ls="--", label="|v·r| (補助)")
    a2.set_ylabel("m/s²", fontsize=8.8); a2.legend(fontsize=7.8, loc="upper left", ncol=2, framealpha=0.85); a2.set_xlabel("張り付きの始まりからの時間 [s]", fontsize=9)
    a2.set_xlim(lo, hi)
    mark(axs, xs, RED, "-"); mark(axs, xe, RED, ":")
    tag(a0, (xs + xe) / 2, f"上限に張り付き 続けて {VAL['steer_sat']['sat_cont_s']:.1f} s (余裕 0)", RED, y=1.04)
    fig.text(0.45, 0.955, f"実測 (Prius、約 {VAL['steer_sat']['speed_kmh_mean_sat']:.0f} km/h、ACC・車線維持の作動中)", fontsize=10.5, weight="bold", color=NAVY)
    inside_check(fig, [il] + axs); fig.savefig(out / "fig4_steer_sat.png", dpi=cfg["dpi"]); plt.close(fig)


# ---------------------------------------------------------------- 5 枚目
def fig5(cfg, out):
    import handover_metrics as HM
    c = cfg["acc_limit"]; mcfg = yaml.safe_load(open(REPO / c["metrics_config"]))
    cand = pd.read_csv(REPO / c["candidate_csv"], index_col=0); r = cand.loc[c["row"]]
    meta, A = _load_shard(HM, REPO / r.shard)
    k = int(meta.index[(meta.seg == r.seg) & np.isclose(meta.t0, r.t0)][0])
    M = HM.row_metrics(A, k, r, mcfg, mcfg["d0_m"]); hz = mcfg["grid_hz"]; c0 = M["c0"]
    t = (np.arange(A["speed_kmh"].shape[1]) - c0) / hz; lo, hi = c["window_s"]; w = (t >= lo) & (t <= hi)
    cmd = HM.cmd_series(A, k, r)
    brk = np.fmax(np.nan_to_num(A["brake_pressed_550"][k], nan=0), np.nan_to_num(A["brake_pressed_548"][k], nan=0))
    ca = np.nan_to_num(A["cruise_active"][k], nan=0) > 0.5; op = np.nan_to_num(A["op_engaged"][k], nan=0) > 0.5
    floor = -c["cmd_floor_mps2"]
    over = (M["a_req"] > floor) & w
    tb = t[w][np.argmax(brk[w] > 0.5)] if (brk[w] > 0.5).any() else np.nan
    t_cmd_floor = t[w][np.argmax(cmd[w] <= c["cmd_floor_mps2"] + 1e-6)] if (cmd[w] <= c["cmd_floor_mps2"] + 1e-6).any() else np.nan
    VAL["acc_limit"] = dict(row=int(c["row"]), seg=r.seg, key=r.key, controller=r.controller, v0_kmh=float(r.v0_kmh),
                            cmd_min_observed=float(np.nanmin(cmd[w])), t_cmd_reaches_floor_s=float(t_cmd_floor),
                            a_req_max=float(np.nanmax(M["a_req"][w])), a_req_over_floor_max=float(np.nanmax(M["a_req"][w]) - floor),
                            a_req_over_floor_s=float(over.sum() / hz), t_brake_s=float(tb), a_act_max_after=float(np.nanmax(M["a_act"][w & (t >= 0)])),
                            ttc_min=float(np.nanmin(M["ttc"][w])), lead_decel_max=float(r.lead_decel_max_eval), t_risk_onset=float(r.t_risk_onset_rel),
                            lead_jump_in_eval=bool(r.lead_jump_in_eval))
    fig, il, axs = layout_lr(cfg, 3, [1.0, 1.35, 0.55])
    # 左: 模式図
    il.text(0.04, 0.95, "場面と仕組み (模式図)", fontsize=10.5, weight="bold", color=NAVY)
    il.add_patch(Rectangle((0.03, 0.62), 0.94, 0.17, fc="#EEF1F5", ec="none"))
    il.plot([0.03, 0.97], [0.705, 0.705], color="white", lw=2, ls=(0, (6, 5)))
    car(il, 0.20, 0.665, color=BLUE); il.text(0.14, 0.565, "自車 (ACC)", fontsize=8.6, color=BLUE)
    car(il, 0.74, 0.665, color=STEEL); il.text(0.66, 0.565, "先行車が急減速", fontsize=8.6, color=NAVY)
    for dx in (0.81, 0.84):
        il.plot([dx, dx], [0.645, 0.685], color=RED, lw=2)
    il.annotate("", xy=(0.62, 0.665), xytext=(0.28, 0.665), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1))
    il.text(0.36, 0.68, "車間が詰まる", fontsize=8.4, color=NAVY)
    yb = 0.44
    steps = [("必要な減速", "a_req が増える", BLUE), ("指令の上限", f"−{floor:.1f} m/s²\nで頭打ち", RED), ("運転者が", "ブレーキで補う", ORANGE)]
    for n, (h1, h2, col) in enumerate(steps):
        x0 = 0.03 + n * 0.33
        box(il, x0, yb - 0.13, 0.28, 0.17, "white", ec=col, lw=1.6, r=0.02)
        il.text(x0 + 0.14, yb - 0.01, h1, fontsize=8.6, color=col, weight="bold", ha="center", va="center", transform=il.transAxes)
        il.text(x0 + 0.14, yb - 0.09, h2, fontsize=8.4, color=NAVY, ha="center", va="center", transform=il.transAxes)
        if n < 2:
            il.annotate("", xy=(x0 + 0.325, yb - 0.045), xytext=(x0 + 0.285, yb - 0.045), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.2))
    il.text(0.04, 0.17, "・上限は openpilot の指令の値で、ブレーキの\n  物理的な能力ではない (運転者は更に強く減速)\n・故障や誤作動ではなく、性能の限界での引き継ぎ",
            fontsize=8.4, color=NAVY, linespacing=1.35)
    # 右: 実測
    a0, a1, a2 = axs
    for a in axs:
        a.fill_between(t[w], 0, 1, where=ca[w], color=PALE, alpha=0.9, transform=a.get_xaxis_transform(), lw=0, zorder=0)
    a0.plot(t[w], M["v"][w] * 3.6, color=NAVY, lw=1.8, label="自車"); a0.plot(t[w], (M["v"] + M["vr"])[w] * 3.6, color=ORANGE, lw=1.5, label="先行車")
    a0.set_ylabel("速度\n[km/h]", fontsize=8.8); a0.legend(fontsize=7.8, loc="lower left", ncol=2, framealpha=0.85)
    a1.plot(t[w], M["a_req"][w], color=BLUE, lw=1.8, label="必要な減速 a_req")
    a1.plot(t[w], -cmd[w], color=RED, lw=1.5, ls="-.", label="openpilot の減速の指令")
    a1.plot(t[w], M["a_act"][w], color=NAVY, lw=1.3, label="実際の減速")
    a1.axhline(floor, color=RED, lw=1, ls="--", label=f"指令の上限 {floor:.1f} m/s² (観測)")
    a1.fill_between(t[w], floor, M["a_req"][w], where=over[w], color=RED, alpha=0.15, lw=0)
    a1.set_ylabel("減速\n[m/s²]", fontsize=8.8); a1.set_ylim(-1.5, 10); a1.legend(fontsize=7.6, loc="upper left", ncol=1, framealpha=0.85)
    a2.fill_between(t[w], 0, brk[w], step="mid", color=ORANGE, alpha=0.7, lw=0)
    a2.set_yticks([]); a2.set_ylim(0, 1.2); a2.set_ylabel("ブレーキ", fontsize=8.8)
    a2.set_xlabel("ACC の解除からの時間 [s] (水色 = ACC 作動中)", fontsize=9); a2.set_xlim(lo, hi)
    mark(axs, 0, NAVY, "--")
    tag(a0, 0, "ACC 解除・運転者のブレーキ", ORANGE, y=1.04)
    if np.isfinite(t_cmd_floor):
        mark([a1], t_cmd_floor, RED, ":"); tag(a1, t_cmd_floor, "指令が上限に到達", RED, y=1.02, ha="right")
    fig.text(0.45, 0.955, f"実測 (Prius、{r.v0_kmh:.0f} km/h、縦の制御は openpilot)", fontsize=10.5, weight="bold", color=NAVY)
    inside_check(fig, [il] + axs); fig.savefig(out / "fig5_acc_limit.png", dpi=cfg["dpi"]); plt.close(fig)


def _load_shard(HM, sh: Path):
    """handover_metrics.load と同じ読み方で、1 つの shard だけを読む"""
    m = pd.read_csv(sh / "windows_meta.csv"); chunks = {int(f.stem.split("_")[1]): np.load(f) for f in sorted(sh.glob("windows_*.npz"))}
    m = m[m.chunk.isin(chunks)].reset_index(drop=True)
    A = {k: np.stack([chunks[c][k][i] for c, i in zip(m.chunk, m.idx)]) for k in chunks[next(iter(chunks))].files}
    return m, A


# ---------------------------------------------------------------- 6 枚目
def fig6(cfg, out):
    import device_stop_event as DS
    c = cfg["device_stop"]; ecfg = yaml.safe_load(open(REPO / c["event_config"])); E = pd.read_csv(REPO / c["events_csv"])
    ev = dict(zip(E.event, E.t_rel_s))
    rx, sig = DS.load(ecfg, ecfg["seg"]); t0 = ecfg["t_ref"]; lo, hi = c["window_s"]
    P = pd.read_csv(REPO / c["panda_csv"]); cs = c["camera_canstate"]
    P = P[(P.t_rel > lo - 0.3) & (P.t_rel < hi + 0.3)].copy()
    P["err_rate"] = P[f"{cs}_totalErr"].diff() / P.t_rel.diff()
    first_err = float(P.t_rel[P[f"{cs}_totalErr"].diff() > 0].iloc[0]); prev_ok = float(P.t_rel[P.t_rel < first_err].iloc[-1])
    x_tx, r_tx = DS.frame_rate(rx.can.t[rx.can.src >= 128], t0, lo, hi, c["rate_bin_s"])
    t_last_tx = ev["openpilot の最後の送信 (すべてのアドレス)"]; t_gap0 = ev["記録 (受信・送信のすべて) の途切れの始まり"]
    t_lka = ev["EPS の LKA_STATE が 9 (temporary_fault2)"]; t_acc = ev["ACC の作動 (CRUISE_ACTIVE) が 0"]
    t_drv = [v for k, v in ev.items() if k.startswith("運転者のトルク")][0]
    VAL["device_stop"] = dict(seg=ecfg["seg"], err_first_between=[prev_ok, first_err], last_tx_s=t_last_tx, log_gap=[t_gap0, 0.0],
                              lka_fault_s=t_lka, acc_off_s=t_acc, driver_torque_onset_s=t_drv,
                              err_rate_median_after=float(np.nanmedian(P.err_rate[P.t_rel > first_err])))
    fig, il, axs = layout_lr(cfg, 3, [1.1, 1.0, 1.0])
    # 左: 模式図 (装置の構成と途絶の流れ)
    il.text(0.04, 0.95, "構成と出来事の順 (模式図)", fontsize=10.5, weight="bold", color=NAVY)
    box(il, 0.03, 0.68, 0.26, 0.16, PALE, ec=BLUE, lw=1.2); il.text(0.16, 0.76, "前方カメラ\n(純正 ADAS)", fontsize=8.6, ha="center", va="center", color=NAVY)
    box(il, 0.37, 0.68, 0.26, 0.16, "#FFF1E3", ec=ORANGE, lw=1.4); il.text(0.50, 0.76, "後付けの装置\n(openpilot)", fontsize=8.6, ha="center", va="center", color=NAVY)
    box(il, 0.71, 0.68, 0.26, 0.16, PALE, ec=BLUE, lw=1.2); il.text(0.84, 0.76, "車の CAN\n(EPS・ACC)", fontsize=8.6, ha="center", va="center", color=NAVY)
    il.plot([0.29, 0.37], [0.76, 0.76], color=STEEL, lw=3); il.plot([0.63, 0.71], [0.76, 0.76], color=STEEL, lw=3)
    il.text(0.33, 0.775, "×", color=RED, fontsize=16, weight="bold", ha="center", va="center")
    il.text(0.20, 0.625, "カメラ側の CAN にエラー", fontsize=8.2, color=RED)
    flow = [("① カメラ側の CAN でエラーが始まる", RED), ("② 装置の送信がすべて止まる", RED), ("③ EPS が「指令が届かない」を示し\n    操舵支援が外れる", NAVY),
            ("④ 約 0.6 s 後に ACC も外れる", NAVY), ("⑤ 約 2 s 後に運転者が操舵", ORANGE)]
    yy = 0.53
    for txt, col in flow:
        il.text(0.05, yy, txt, fontsize=8.7, color=col, va="top", weight="bold" if col == RED else "normal", linespacing=1.2)
        yy -= 0.105 if "\n" not in txt else 0.14
    # 右: 実測
    a0, a1, a2 = axs
    a0.step(P.t_rel, P.err_rate / 1000, where="post", color=RED, lw=1.6, label="カメラ側 CAN のエラー [千回/s]")
    a0.step(x_tx, r_tx / 1000, where="mid", color=BLUE, lw=1.4, label="装置の送信 [千フレーム/s]")
    a0.set_ylabel("千 / s", fontsize=8.8); a0.legend(fontsize=7.6, loc="center right", framealpha=0.9)
    a0.axvspan(prev_ok, first_err, color=RED, alpha=0.15, lw=0)
    tl, lv = sig["lka_state"]; ww = (tl > t0 + lo) & (tl < t0 + hi)
    a1.step(tl[ww] - t0, (lv[ww] == 5).astype(float) + 0.04, where="post", color=NAVY, lw=1.8, label="操舵支援 (LKA_STATE が作動)")
    tc, cv = sig["cruise_active"]; ww = (tc > t0 + lo) & (tc < t0 + hi)
    a1.step(tc[ww] - t0, cv[ww] - 0.04, where="post", color=GREEN, lw=1.8, ls="--", label="ACC の作動")
    a1.set_ylim(-0.25, 1.35); a1.set_yticks([0, 1]); a1.set_yticklabels(["解除", "作動"], fontsize=8.4)
    a1.legend(fontsize=7.6, loc="center right", framealpha=0.9, ncol=1)
    td, dv = sig["torque_drv"]; ww = (td > t0 + lo) & (td < t0 + hi)
    a2.plot(td[ww] - t0, dv[ww], color=ORANGE, lw=1.4, label="運転者のトルク (生の値)")
    ts, sv = sig["speed_kmh"]; ww = (ts > t0 + lo) & (ts < t0 + hi)
    a2.set_ylabel("運転者の\nトルク", fontsize=8.8, color=ORANGE); a2.set_xlabel("EPS が異常を示した時刻 (LKA_STATE 5→9) からの時間 [s]", fontsize=9)
    a2.set_xlim(lo, hi)
    for a in axs:
        a.axvspan(t_gap0, 0, color=STEEL, alpha=0.18, lw=0)
    mark(axs, t_last_tx, RED, ":"); mark(axs, t_lka, NAVY, "-"); mark(axs, t_acc, GREEN, "--"); mark(axs, t_drv, ORANGE, ":")
    tag(a0, (prev_ok + first_err) / 2, "①", RED, y=1.03); tag(a0, t_last_tx, "②", RED, y=1.03)
    tag(a0, t_lka, "③", NAVY, y=1.03); tag(a0, t_acc, "④", GREEN, y=1.03); tag(a0, t_drv, "⑤", ORANGE, y=1.03)
    a1.text((t_gap0 + 0) / 2, 0.5, "記録の\n途切れ", fontsize=7.4, color=C["color_muted"], ha="center", va="center")
    fig.text(0.45, 0.955, "実測 (RAV4、約 116 km/h、openpilot の作動中)", fontsize=10.5, weight="bold", color=NAVY)
    inside_check(fig, [il] + axs); fig.savefig(out / "fig6_device_stop.png", dpi=cfg["dpi"]); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out; out.mkdir(parents=True, exist_ok=True)
    for name, f in (("1", fig1), ("3", fig3), ("4", fig4), ("5", fig5), ("6", fig6)):
        if not a.only or name in a.only:
            f(cfg, out); print("fig", name)
    p = out / "fig_values.json"
    old = json.load(open(p)) if p.exists() else {}
    old.update(VAL); json.dump(old, open(p, "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
