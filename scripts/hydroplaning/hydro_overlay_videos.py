#!/usr/bin/env python3
"""ハイドロプレーニングのリスクの場面を、オフロードの動画 (out/offroad/tartandrive2/20261118_r13、scripts/offroad/td2_review_overlay.py)
と同じ構成の動画にする: 左上 = 前方の映像、右上 = 車とタイヤのイラスト・速度計・ペダル・状況の欄・メーター、下 = 時系列 5 段。

  uv run --extra viz --with "zod==0.8.0" --with "dataclass-wizard==0.39.1" python scripts/hydroplaning/hydro_overlay_videos.py \\
      --config configs/hydroplaning/hydro_overlay_videos.yaml --out out/hydroplaning/<run>

- VW (commaCarSegments): 前方の映像が無いので、左上は信号から描いた「上から見た濡れた道路と車」(タイヤの色 = 4 輪平均に対する回転の差、
  空転した輪から水しぶき)。右上はタイヤと水膜の横からの図 (前輪の空転の弧) と 4 輪の回転の差の棒
- ZOD: 左上は前方の映像。右上はタイヤと水膜の図 (横滑り角) と、上から見た車の向き (舵から期待するヨーと実際のヨーの矢印)
- 状況の欄は信号からの自動の検出 (設定の閾値)。te は場面の基準の時刻 (VW: 輪速のずれのピーク、ZOD: 注目の区間のヨーの残差の最大)
速度計・状況の欄・ペダルの描き方は td2_review_overlay.py から写した (rosbag の依存を持ち込まないため)。
"""
import argparse, io, json, math, subprocess, shutil, sys, textwrap
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge, FancyArrowPatch, Arc
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vw_rain_features as VF  # noqa: E402
plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "DejaVu Sans"]
NAVY, MUTED, RED, ORANGE, SKY, TEAL, BLUE = "#1F2A44", "#6B7280", "#C0392B", "#E08A2E", "#3E9BD6", "#0F766E", "#2F6FB0"
WATER = "#9CC9EE"


# ---- td2_review_overlay.py から写した部品 ----
def speedometer(ax, kmh, acc, vmax, decel_thr):
    ax.add_patch(Wedge((0, 0), 1.0, 0, 180, width=0.16, fc="#EEF2F7", ec="#9AA5B4", lw=1))
    frac = float(np.clip(kmh / vmax, 0, 1))
    ax.add_patch(Wedge((0, 0), 1.0, 180 - 180 * frac, 180, width=0.16, fc=SKY, ec="none"))
    for v in range(0, int(vmax) + 1, 20):
        a = math.radians(180 - 180 * v / vmax)
        ax.plot([0.80 * math.cos(a), 0.86 * math.cos(a)], [0.80 * math.sin(a), 0.86 * math.sin(a)], color=MUTED, lw=1)
        ax.text(0.68 * math.cos(a), 0.68 * math.sin(a), f"{v}", fontsize=6.5, color=MUTED, ha="center", va="center")
    a = math.radians(180 - 180 * frac)
    ax.plot([0, 0.92 * math.cos(a)], [0, 0.92 * math.sin(a)], color=RED, lw=2.5)
    ax.add_patch(Circle((0, 0), 0.06, fc=NAVY))
    ax.text(0, -0.22, f"{kmh:.0f} km/h", fontsize=13, color=NAVY, ha="center", fontweight="bold")
    hard = abs(acc) >= decel_thr
    ax.text(0, -0.48, f"前後 {acc:+.1f} m/s² ({acc / 9.81:+.2f} G)", fontsize=8, color=RED if hard else MUTED, ha="center",
            fontweight="bold" if hard else "normal")
    ax.set_xlim(-1.1, 1.1); ax.set_ylim(-0.6, 1.08); ax.set_aspect("equal"); ax.axis("off")


def status_box(ax, items, now):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0, 0.97, "状況 (信号から自動で検出)", fontsize=7.5, color=NAVY, va="top", fontweight="bold")
    for n, (name, t0, t1, desc, col) in enumerate(items[:4]):
        y = 0.86 - n * 0.215; on = t0 <= now <= t1; past = now > t1
        fc = col if on else ("#F3F4F6" if not past else "#FFFFFF")
        ax.add_patch(Rectangle((0, y - 0.195), 1, 0.195, fc=fc, ec=col, lw=1.2, alpha=0.9 if on else 1))
        tc_ = "white" if on else (col if past else MUTED)
        ax.text(0.03, y - 0.055, name, fontsize=7, color=tc_, va="center", fontweight="bold")
        ax.text(0.06, y - 0.14, desc, fontsize=6.2, color=tc_, va="center")


def pedal(ax, frac, label, color):
    ax.add_patch(Rectangle((0, 0), 1, 1, fc="#EEF2F7", ec="#9AA5B4"))
    if frac is None:
        ax.text(0.5, 0.5, "なし", fontsize=8, color=MUTED, ha="center", va="center", rotation=90)
    else:
        ax.add_patch(Rectangle((0, 0), 1, float(np.clip(frac, 0, 1)), fc=color, ec="none"))
    ax.text(0.5, -0.12, label, fontsize=7.5, color=NAVY, ha="center", va="top")
    ax.set_xlim(-0.1, 1.1); ax.set_ylim(-0.35, 1.05); ax.axis("off")


def segments(mask, t, gap=0.3, min_len=0.1):
    idx = np.flatnonzero(mask)
    if not len(idx): return []
    out, s0, prev = [], t[idx[0]], t[idx[0]]
    for k in idx[1:]:
        if t[k] - prev > gap: out.append((s0, prev)); s0 = t[k]
        prev = t[k]
    out.append((s0, prev))
    return [(a, b) for a, b in out if b - a >= min_len]


# ---- ハイドロプレーニングの図 ----
def slip_color(dv, full):
    q = float(np.clip(abs(dv) / full, 0, 1))
    base = np.array([60, 66, 78]); tgt = np.array([192, 57, 43]) if dv > 0 else np.array([47, 111, 176])
    return tuple((base + (tgt - base) * q) / 255)


def tyre_water(ax, slip_pct, beta_deg, wet, title_val, full):
    """タイヤと水膜を横から (右が前)。slip_pct: 車体に対する回転の差 [%] (正 = 空転)。弧の長さと色で表す"""
    ax.add_patch(Rectangle((-1.6, -1.0), 3.2, 0.62, color="#5B6472"))
    if wet:
        ax.add_patch(Polygon([[-1.6, -0.38], [1.6, -0.38], [1.6, -0.26], [0.75, -0.24], [0.45, -0.06], [0.25, -0.24], [-1.6, -0.3]], color=WATER))
    ax.add_patch(Circle((0, 0.45), 0.72, color="#2B2F36")); ax.add_patch(Circle((0, 0.45), 0.38, color="#B8BEC8"))
    if slip_pct is not None and np.isfinite(slip_pct):
        ext = float(np.clip(abs(slip_pct) / full, 0.05, 1)) * 300; col = RED if slip_pct > 0 else BLUE
        ax.add_patch(Arc((0, 0.45), 1.75, 1.75, theta1=120 - ext if slip_pct > 0 else 60, theta2=120 if slip_pct > 0 else 60 + ext, color=col, lw=4))
    ax.annotate("", xy=(1.55, 1.35), xytext=(1.0, 1.35), arrowprops=dict(arrowstyle="-|>", color=MUTED)); ax.text(0.95, 1.45, "進行方向", fontsize=6.5, color=MUTED)
    ax.text(-1.55, 1.42, title_val, fontsize=8.5, color=NAVY, fontweight="bold")
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.0, 1.7); ax.set_aspect("equal"); ax.axis("off")


def rear_ruts(ax, ay, gain):
    """後ろから見た車。路面のわだち 2 本に水が溜まり、タイヤがその上。車体の中心から横の加速度の矢印 (左が正、誇張)"""
    ax.add_patch(Rectangle((-1.6, -0.9), 3.2, 0.55, color="#5B6472"))
    for xc in (-0.62, 0.62):
        ax.add_patch(Polygon([[xc - 0.32, -0.35], [xc - 0.18, -0.47], [xc + 0.18, -0.47], [xc + 0.32, -0.35]], color="#4A525E"))
        ax.add_patch(Polygon([[xc - 0.3, -0.36], [xc - 0.18, -0.45], [xc + 0.18, -0.45], [xc + 0.3, -0.36]], color=WATER))
        ax.add_patch(Rectangle((xc - 0.14, -0.42), 0.28, 0.5, color="#2B2F36"))
        for sx in (-1, 1): ax.plot([xc + sx * 0.18, xc + sx * 0.38], [-0.38, -0.25], color=WATER, lw=2)   # 水しぶき
    ax.add_patch(Polygon([[-0.85, 0.0], [0.85, 0.0], [0.85, 0.45], [0.6, 0.5], [0.45, 0.95], [-0.45, 0.95], [-0.6, 0.5], [-0.85, 0.45]], fc="#DCE6F2", ec=NAVY, lw=2))
    L = float(np.clip(ay * gain, -1.3, 1.3))
    if abs(L) > 0.03: ax.add_patch(FancyArrowPatch((0, 0.35), (-L, 0.35), arrowstyle="-|>", mutation_scale=14, lw=3, color=RED))
    ax.text(0, 1.15, f"横の加速度 {ay:+.2f} m/s² ({'左' if ay > 0 else '右'}へ)", fontsize=8, color=RED, ha="center", fontweight="bold")
    ax.text(-1.55, -0.85, "左", fontsize=7, color="white"); ax.text(1.4, -0.85, "右", fontsize=7, color="white")
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-0.9, 1.35); ax.set_aspect("equal"); ax.axis("off")


def wheel_bars(ax, devs, full):
    names = ["前左", "前右", "後左", "後右"]
    for j, (nm, d) in enumerate(zip(names, devs)):
        y = 3 - j; c = slip_color(d, full) if np.isfinite(d) else (0.6, 0.6, 0.6)
        ax.add_patch(Rectangle((0, y - 0.35), float(np.clip(np.nan_to_num(d), -full, full)), 0.7, color=c))
        ax.text(-full * 1.02, y, nm, fontsize=7, color=NAVY, ha="right", va="center")
        ax.text(full * 1.02, y, f"{d:+.2f}%", fontsize=7.5, color=c if abs(np.nan_to_num(d)) > full * 0.25 else NAVY, va="center")
    ax.axvline(0, color=MUTED, lw=1); ax.set_xlim(-full * 1.6, full * 1.6); ax.set_ylim(-0.6, 3.6); ax.axis("off")
    ax.text(0, -0.55, "← 遅い   4 輪平均   速い →", fontsize=6.5, color=MUTED, ha="center")


def top_yaw(ax, yaw, yaw_exp, beta, gain):
    """上から見た車 (前が上)。車体は横滑り角だけ傾け (誇張)、舵から期待するヨーと実際のヨーを曲がった矢印で"""
    c = np.array([0, 0.0]); a = math.radians(-beta * gain)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    body = (np.array([[-0.32, -0.75], [0.32, -0.75], [0.32, 0.6], [0.2, 0.78], [-0.2, 0.78], [-0.32, 0.6]]) @ R.T) + c
    ax.add_patch(Polygon(body, fc="#DCE6F2", ec=NAVY, lw=2))
    for val, col, lab, dx in [(yaw_exp, MUTED, "舵から期待", -0.05), (yaw, RED, "実際", 0.05)]:
        ang = math.radians(90 + float(np.clip(val, -4, 4)) * 14)
        ax.add_patch(FancyArrowPatch((dx, 0.85), (dx + 1.0 * math.cos(ang), 0.85 + 1.0 * math.sin(ang)), arrowstyle="-|>", mutation_scale=14, lw=2.5, color=col))
    ax.text(-1.25, 2.0, f"舵から期待 {yaw_exp:+.1f} deg/s", fontsize=7, color=MUTED); ax.text(-1.25, 1.78, f"実際のヨー {yaw:+.1f} deg/s", fontsize=7, color=RED)
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-0.95, 2.2); ax.set_aspect("equal"); ax.axis("off")


def road_topview(W, H, k, tt, v, devs, wet, phase, full, F, note):
    """VW の左上: 上から見た濡れた道路と車 (前が上)。車線の破線は車速で流れ、空転した輪の後ろに水しぶき"""
    im = Image.new("RGB", (W, H), (88, 94, 104)); d = ImageDraw.Draw(im)
    for x0 in (W * 0.18, W * 0.82): d.line([(x0, 0), (x0, H)], fill=(235, 235, 235), width=6)
    for x0 in (W * 0.5,):
        for y0 in range(-120, H + 120, 120):
            yy = (y0 + phase) % (H + 120) - 60; d.line([(x0, yy), (x0, yy + 60)], fill=(240, 240, 240), width=6)
    if wet:   # 水膜の反射の筋と雨
        for x0 in (W * 0.38, W * 0.62):
            d.rectangle([x0 - 34, 0, x0 + 34, H], fill=(104, 128, 152))
        rng = np.random.default_rng(int(phase) % 997)
        for _ in range(120):
            x, y = rng.uniform(0, W), rng.uniform(0, H); d.line([(x, y), (x - 6, y + 18)], fill=(190, 215, 235), width=1)
    cx, cy, bw, bh = W * 0.5, H * 0.55, 150, 290
    pos = [(cx - bw / 2 - 6, cy - 85), (cx + bw / 2 + 6, cy - 85), (cx - bw / 2 - 6, cy + 85), (cx + bw / 2 + 6, cy + 85)]
    for (px, py), dv in zip(pos, devs):   # 水しぶき (回転の差が大きい輪ほど長い)
        if wet:
            L = 40 + 160 * float(np.clip(abs(np.nan_to_num(dv)) / full, 0, 1))
            d.polygon([(px - 14, py + 40), (px + 14, py + 40), (px + 34, py + 40 + L), (px - 34, py + 40 + L)], fill=(205, 226, 242))
    d.rounded_rectangle([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], radius=34, fill=(31, 42, 68))
    d.polygon([(cx - 55, cy - 95), (cx + 55, cy - 95), (cx + 46, cy - 45), (cx - 46, cy - 45)], fill=(93, 127, 168))
    for (px, py), dv in zip(pos, devs):
        c = tuple(int(255 * x) for x in slip_color(np.nan_to_num(dv), full))
        d.rectangle([px - 20, py - 42, px + 20, py + 42], fill=c)
    d.text((16, 12), note, fill=(235, 235, 235), font=F(18))
    d.text((16, H - 34), f"{v:5.1f} km/h", fill="white", font=F(24))
    return im


def make(sc, cfg, out, F):
    oc = cfg["overlay"]; kind = sc["kind"]
    if kind == "vw":
        scfg = yaml.safe_load(open("configs/hydroplaning/vw_screen.yaml")); sig = yaml.safe_load(open(scfg["signals_config"]))["signals"]; hz = scfg["grid_hz"]
        K = pd.read_csv(cfg["vw_rank"]); e = K[(K.segment == sc["segment"]) & ((K.t_peak - sc["t_peak"]).abs() < 0.2)].iloc[0]
        dd = VF.load(sc["segment"], sig, scfg, hz); x = dd["x"]; t = dd["tt"]; te = float(e.t_peak)
        geo = np.vstack([s * (e.k1_geo * dd["rv"] + e.k2_geo * dd["ay"]) * 100 for s in (1, -1, 1, -1)]); wg = dd["wdev"] - geo
        fr = dd["fr_dev"]; v = dd["v"]; ax_ = x["AX"]; wet = x["WIPER_FRONT"] > 0.5
        lo, hi = max(t[0], te - sc["before_s"]), min(t[-1], te + sc["after_s"])
        frames_t = np.arange(lo, hi, 0.1); cam = None
        items = []
        for a0, a1 in segments(wet & (t >= lo) & (t <= hi), t, 1.0, 0.5)[:1]: items.append(("雨 (ワイパー作動)", a0 - te, a1 - te, "路面が濡れている", SKY))
        sg = segments((fr >= oc["slip_pct"]) & (t >= lo) & (t <= hi), t, 0.5, 0.1)
        sg = sorted(sg, key=lambda ab: -np.nanmax(fr[(t >= ab[0]) & (t <= ab[1])]))   # いちばん大きい区間
        for a0, a1 in sg[:1]:
            mm = (t >= a0) & (t <= a1); items.append(("前輪の空転 (前後の回転の差)", a0 - te, a1 - te, f"最大 {np.nanmax(fr[mm]):+.1f}%・{a1 - a0:.1f} s", RED))
        for a0, a1 in segments((x["ASR_REQ"] > 0.5) & (t >= lo) & (t <= hi), t, 0.3, 0.0)[:1]: items.append(("トラクション制御 (ASR) 作動", a0 - te, a1 - te + 0.5, "空転を抑える制御が働いた", ORANGE))
        for a0, a1 in segments((ax_ >= oc["accel_ms2"]) & (t >= lo) & (t <= hi), t, 0.5, 0.5)[:1]: items.append(("強い加速", a0 - te, a1 - te, f"最大 {np.nanmax(ax_[(t >= a0) & (t <= a1)]):.1f} m/s²", TEAL))
        items.sort(key=lambda r: r[1]); items = [(f"{'①②③④'[n]} {r[0]}", *r[1:]) for n, r in enumerate(items[:4])]
        m = (t >= lo) & (t <= hi); xx = t[m] - te
        figT, axT = plt.subplots(5, 1, figsize=(16.64, 4.2), dpi=100, sharex=True)
        for j, (nm, c) in enumerate(zip(["前左", "前右", "後左", "後右"], ["#1F2A44", "#2F6FB0", "#E08A2E", "#C0392B"])): axT[0].plot(xx, wg[j][m], color=c, lw=0.9, label=nm)
        axT[0].plot(xx, fr[m], color=RED, lw=1.8, ls="--", label="前後の回転の差 [%]"); axT[0].set_ylabel("回転の差 [%]", fontsize=6)
        axT[1].plot(xx, v[m], color="#111827", label="速度 [km/h]"); b = axT[1].twinx(); b.plot(xx, ax_[m], color=ORANGE, lw=1, label="前後の加速度 [m/s²]"); b.legend(fontsize=6, loc="upper right"); b.tick_params(labelsize=6)
        axT[2].plot(xx, x["ENG_TORQUE"][m], color=BLUE, label="エンジントルク [Nm]"); axT[2].plot(xx, x["ACCEL_PEDAL"][m], color="#16a34a", label="アクセル [%]"); axT[2].plot(xx, x["BRAKE_P"][m], color="#7c3aed", label="ブレーキ圧 [bar]")
        axT[3].plot(xx, x["STEER"][m], color=BLUE, label="舵角 [deg]"); axT[3].plot(xx, x["YAW"][m] * 5, color=RED, label="ヨー角速度 ×5 [deg/s]")
        for kk, (key, nm, c) in enumerate([("WIPER_FRONT", "ワイパー", SKY), ("ASR_REQ", "ASR", ORANGE), ("ESP_ACTIVE", "ESC", RED), ("ABS_ACTIVE", "ABS", "#7B241C")]):
            axT[4].plot(xx, np.nan_to_num(x[key][m]) * 0.8 + kk, color=c, label=nm)
        axT[4].set_yticks([])
        xlabel = "te からの秒 (te = 前後の回転の差のピーク)"
        def at(tk):
            i = int(np.clip(np.searchsorted(t, tk), 0, len(t) - 1)); return i
        def panel(tk):
            i = at(tk); devs = wg[:, i]
            figP = plt.figure(figsize=(6.4, 5.44), dpi=100)
            figP.text(0.02, 0.975, sc["label"], fontsize=8.5, color=NAVY, va="top", fontweight="bold")
            figP.text(0.98, 0.975, f"te {tk - te:+.1f} s", fontsize=11, color=RED, va="top", ha="right", fontweight="bold")
            a1 = figP.add_axes([0.0, 0.52, 0.46, 0.36]); tyre_water(a1, fr[i], None, bool(wet[i]), f"前輪 (駆動輪) {fr[i]:+.1f}%", oc["slip_full_pct"])
            a1.set_title("横から: 前輪と水膜 (弧 = 空転)", fontsize=7.5, color=NAVY)
            a2 = figP.add_axes([0.52, 0.53, 0.46, 0.33]); wheel_bars(a2, devs, oc["slip_full_pct"]); a2.set_title("4 輪の回転の差 (4 輪平均に対して)", fontsize=7.5, color=NAVY)
            figP.text(0.02, 0.505, f"色: 速く回る = 赤 (空転)・遅く回る = 青。{oc['slip_full_pct']:.0f}% で最も濃い", fontsize=6.3, color=MUTED)
            a4 = figP.add_axes([0.01, 0.17, 0.38, 0.30]); speedometer(a4, v[i], ax_[i], oc["speed_max_kmh"], oc["accel_ms2"])
            a6 = figP.add_axes([0.41, 0.22, 0.07, 0.22]); pedal(a6, np.nan_to_num(x["BRAKE_P"][i]) / oc["brake_full_bar"], "ブレーキ", "#7c3aed")
            a7 = figP.add_axes([0.50, 0.22, 0.07, 0.22]); pedal(a7, np.nan_to_num(x["ACCEL_PEDAL"][i]) / 100, "アクセル", "#16a34a")
            figP.text(0.40, 0.465, "ペダル", fontsize=6, color=NAVY)
            a8 = figP.add_axes([0.60, 0.14, 0.39, 0.36]); status_box(a8, items, tk - te)
            meter(figP, abs(np.nan_to_num(fr[i])), float(np.nanmax(np.abs(fr[m]))), oc["meter_max_pct"], "前後輪の回転の差", "%")
            return figP
        left = lambda tk, ph: road_topview(1024, 544, at(tk), t, v[at(tk)], wg[:, at(tk)], bool(wet[at(tk)]), ph, oc["slip_full_pct"], F, sc["left_note"])
        foot = sc["footnote"]
    else:
        import zod_rain_review as Z
        rv = yaml.safe_load(open("configs/hydroplaning/zod_rain_review.yaml")); root = Path(rv["seq_root"])
        inv = pd.read_csv(rv["inventory"], dtype={"id": str}).set_index("id")
        hiq = inv[(inv.oxts_speed_kmh_p50 >= rv["high_speed_kmh"]) & inv.excited.astype(bool) & (inv.yaw_fit_R2 > 0.9)]
        coef = hiq.groupby("car")[["model_a", "model_b"]].median(); sid = sc["id"]; s = inv.loc[sid]
        info = json.loads((root / sid / "info.json").read_text())["camera_frames"]["front_blur"]
        imgdir = next(Path(r) / sid / "camera_front_blur" for r in rv["img_roots"] if (Path(r) / sid / "camera_front_blur").exists())
        ft = np.array([pd.Timestamp(f_["time"]).timestamp() for f_ in info]); fp = [imgdir / Path(f_["filepath"]).name for f_ in info]
        t0, steer, torque, v_ms, r, beta = Z.seq_arrays(root, sid, rv)
        _, res = Z.metrics(t0, steer, torque, v_ms, r, beta, coef.loc[s.car, "model_a"], coef.loc[s.car, "model_b"], s.model_c_deg, rv)
        ay = -Z.S.moving(Z.S.load_oxts(root / sid / "oxts.hdf5").accelerationY.to_numpy(float), 20)   # 左が正 (zod_water_entry.py と同じ。向きは未確認)
        t = t0 - ft[0]; v = v_ms * 3.6; yaw = np.degrees(r); yaw_exp = yaw - res; ax_ = np.gradient(pd.Series(v_ms).rolling(50, center=True, min_periods=1).mean().to_numpy(), t)
        f0, f1 = sc["focus_s"]; mf = (t >= f0) & (t <= f1); te = float(t[mf][np.nanargmax(np.abs(res[mf]))])
        lo, hi = max(0.0, te - sc["before_s"]), min(20.0, te + sc["after_s"])
        cam_t = ft - ft[0]; sel = (cam_t >= lo) & (cam_t <= hi); frames_t = cam_t[sel]; cam = [p for p, ok in zip(fp, sel) if ok]
        dsteer = np.abs(steer - np.roll(steer, 100))
        items = [("濡れた路面 (わだちの水)", lo - te, hi - te, "前方の映像で確認", SKY)]
        for a0, a1 in segments((dsteer >= oc["steer_change_deg"]) & (t >= lo) & (t <= hi), t, 0.5, 0.2)[:2]:
            items.append(("大きな修正操舵", a0 - 1 - te, a1 - te, f"1 s で舵角 {np.nanmax(dsteer[(t >= a0) & (t <= a1)]):.0f}° 変化", RED))
        for a0, a1 in segments((ax_ <= -oc["decel_ms2"]) & (t >= lo) & (t <= hi), t, 0.5, 1.0)[:1]:
            items.append(("減速", a0 - te, a1 - te, f"{v[np.searchsorted(t, a0)]:.0f} → {v[np.searchsorted(t, a1)]:.0f} km/h", TEAL))
        items.sort(key=lambda r_: r_[1]); items = [(f"{'①②③④'[n]} {r_[0]}", *r_[1:]) for n, r_ in enumerate(items[:4])]
        m = (t >= lo - 2) & (t <= hi + 2); xx = t[m] - te
        figT, axT = plt.subplots(5, 1, figsize=(16.64, 4.2), dpi=100, sharex=True)
        axT[0].plot(xx, v[m], color="#111827", label="速度 [km/h]")
        axT[1].plot(xx, steer[m], color=BLUE, label="舵角 [deg]")
        axT[2].plot(xx, yaw_exp[m], color=MUTED, ls="--", label="舵から期待するヨー [deg/s]"); axT[2].plot(xx, yaw[m], color=RED, label="実際のヨー [deg/s]")
        axT[3].plot(xx, beta[m], color=ORANGE, label="横滑り角 [deg]")
        axT[4].plot(xx, np.abs(res[m]), color="#7c3aed", label="ヨーのずれ |実際 − 期待| [deg/s]")
        xlabel = "te からの秒 (te = 注目の区間でヨーのずれが最大の時刻)"
        def at(tk): return int(np.clip(np.searchsorted(t, tk), 0, len(t) - 1))
        def panel(tk):
            i = at(tk)
            figP = plt.figure(figsize=(6.4, 5.44), dpi=100)
            figP.text(0.02, 0.975, sc["label"], fontsize=8.5, color=NAVY, va="top", fontweight="bold")
            figP.text(0.98, 0.975, f"te {tk - te:+.1f} s", fontsize=11, color=RED, va="top", ha="right", fontweight="bold")
            a1 = figP.add_axes([0.0, 0.52, 0.48, 0.36]); rear_ruts(a1, ay[i], oc["ay_gain"])
            a1.set_title("後ろから: わだちの水とタイヤ (矢印 = 横の加速度)", fontsize=7.5, color=NAVY)
            a2 = figP.add_axes([0.52, 0.52, 0.46, 0.36]); top_yaw(a2, yaw[i], yaw_exp[i], beta[i], oc["beta_gain"])
            a2.set_title("上から: 車の向きの変わり (傾きは横滑り角を誇張)", fontsize=7.5, color=NAVY)
            a4 = figP.add_axes([0.01, 0.17, 0.38, 0.30]); speedometer(a4, v[i], ax_[i], oc["speed_max_kmh"], oc["decel_ms2"])
            a6 = figP.add_axes([0.42, 0.20, 0.16, 0.26]); steering_wheel(a6, steer[i])
            a8 = figP.add_axes([0.60, 0.14, 0.39, 0.36]); status_box(a8, items, tk - te)
            meter(figP, abs(res[i]), float(np.nanmax(np.abs(res[(t >= lo) & (t <= hi)]))), oc["meter_max_yaw"], "ヨーのずれ (実際 − 舵から期待)", "deg/s")
            return figP
        left = lambda tk, ph: Image.open(cam[int(np.argmin(np.abs(frames_t - tk)))]).convert("RGB").resize((1024, 544))
        foot = sc["footnote"]
    for ax__ in axT:
        ax__.legend(fontsize=6, loc="upper left", ncol=4); ax__.grid(alpha=0.3); ax__.tick_params(labelsize=6)
        for name, a0, a1, desc, col in items:
            if col != SKY: ax__.axvspan(a0, max(a1, a0 + 0.1), color=col, alpha=0.12, lw=0)   # 場面全体の「雨・濡れた路面」は塗らない
    axT[-1].set_xlabel(xlabel, fontsize=7); axT[0].set_xlim((lo - te), (hi - te)); figT.tight_layout(pad=0.4)
    curT = [a.axvline(0, color="#f59e0b", lw=2) for a in axT]
    fdir = out / f"{sc['name']}_frames"; fdir.mkdir(exist_ok=True); font = ImageFont.truetype(cfg["font"], 13); ph = 0.0
    for n, tk in enumerate(frames_t):
        ph = (ph + v[at(tk)] / 3.6 * 0.1 * oc["road_px_per_m"]) % 664
        figP = panel(tk); buf = io.BytesIO(); figP.savefig(buf, format="png"); plt.close(figP); pnl = Image.open(buf).convert("RGB")
        for l_ in curT: l_.set_xdata([tk - te, tk - te])
        buf2 = io.BytesIO(); figT.savefig(buf2, format="png"); tsimg = Image.open(buf2).convert("RGB")
        frame = Image.new("RGB", (1664, 544 + tsimg.height + 34), "white")
        frame.paste(left(tk, ph), (0, 0)); frame.paste(pnl, (1024, 0)); frame.paste(tsimg, (0, 544))
        ImageDraw.Draw(frame).multiline_text((10, 544 + tsimg.height + 6), "\n".join(textwrap.wrap(foot, 130)), fill=(107, 114, 128), font=font, spacing=4)
        frame.save(fdir / f"{n:03d}.png")
    plt.close(figT)
    for suffix, rate in (("", 10), ("_slow3x", 10 / 3)):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{rate}", "-i", str(fdir / "%03d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30", "-movflags", "+faststart", str(out / f"{sc['name']}_overlay{suffix}.mp4")], check=True)
    k0 = int(np.argmin(np.abs(frames_t - te))); shutil.copy(fdir / f"{k0:03d}.png", out / f"{sc['name']}_overlay_te.png"); shutil.rmtree(fdir)
    print("->", out / f"{sc['name']}_overlay.mp4")


def meter(figP, cur, peak, vmax, label, unit):
    am = figP.add_axes([0.06, 0.035, 0.90, 0.045])
    am.barh([0], [vmax], color="#EEF2F7", height=0.8); am.barh([0], [min(cur, vmax)], color=RED if cur >= 0.6 * peak else ORANGE, height=0.8)
    am.axvline(min(peak, vmax), color=RED, lw=1.2, ls="--")
    am.set_xlim(0, vmax); am.set_ylim(-0.6, 1.5); am.set_yticks([]); am.tick_params(labelsize=6)
    for s_ in ("top", "right", "left"): am.spines[s_].set_visible(False)
    figP.text(0.06, 0.088, f"{label}: いま {cur:.2f} {unit} (赤の破線 = この場面の最大)", fontsize=6.8, color=NAVY)


def steering_wheel(ax, deg):
    a = math.radians(deg)
    ax.add_patch(Circle((0, 0), 1.0, fc="none", ec=NAVY, lw=4))
    for base in (90, 210, 330):
        b = math.radians(base) + a; ax.plot([0, 0.95 * math.cos(b)], [0, 0.95 * math.sin(b)], color=NAVY, lw=3)
    ax.plot([0.95 * math.cos(math.radians(90) + a)], [0.95 * math.sin(math.radians(90) + a)], "o", color=RED, ms=7)
    ax.text(0, -1.35, f"舵角 {deg:+.0f}°", fontsize=8, color=NAVY, ha="center")
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.6, 1.2); ax.set_aspect("equal"); ax.axis("off")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out)
    if out.exists(): raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    cfg = yaml.safe_load(open(a.config)); F = lambda s: ImageFont.truetype(cfg["font"], s)
    for sc in cfg["scenes"]: make(sc, cfg, out, F)


if __name__ == "__main__":
    main()
