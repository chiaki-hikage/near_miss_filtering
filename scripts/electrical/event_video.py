#!/usr/bin/env python3
"""報告スライドの代表イベントの動画。左に模式の動き、右に実測の CAN の時系列 (再生の時刻のカーソル付き)。

  uv run python scripts/electrical/event_video.py --config configs/electrical/event_videos.yaml --event steer_sat --out out/electrical/<run>

steer_sat: 操舵の指令の上限への張り付き。左は CAN の車速と |ヨーレート| を積分した上から見た走行 (推定の軌跡。道路の帯は模式で、
           車線の位置は観測していない。ヨーレートの符号は確かめていないので左カーブとして描く) と、指令・トルクのメーター
acc_limit_v2: 5 枚目の作り直し。左の約 6 割に斜め後方から見下ろす簡易な透視の走行場面 (模式。車間・速度は実測)、4 段階の見出し、減速のゲージ。
              再生の速さは区間ごと (設定の speed_segments)。出力は acc_limit_v2.mp4、frame_*.png、acc_limit_v2_values.json
acc_limit_v3: 5 枚目の 2 回目の作り直し。右を減速の 3 本の線 (必要・ACC の指令・実際) の時系列 1 枚にし、ACC の解除とブレーキの開始を別のイベントで示す。
              ペダルの絵 (模式) と踏み込みの棒 (brake_pos_550、単位不明の相対値)
acc_limit_v4: 5 枚目の 3 回目の作り直し。足とペダルの絵 (模式)、ペダル変位の信号は生の値 (単位不明)、運転者のブレーキで実減速度が
              ACC の上限・必要減速度を超えた区間の強調、観測と未確定の区別
steer_sat_v2: 4 枚目の作り直し。5 枚目と同じ構成 (共通の部品は src/near_miss/story_video.py)。曲がった道路の透視、指令と上限、実測の舵角のステアリング、
              指令の使用率と余裕、CAN と整合する想定リスク場面 (道路の曲率を飽和の間だけ (1 + x) 倍と仮定した軌道の偏差)
steer_sat_v3: 4 枚目の 2 回目の作り直し。途中で止めない (0.5 倍で流し、止めるのはまとめだけ)。飽和の後も仮定の道路と車の軌道を連続に描き、
              偏差をリセットしない (道路の曲率の差は滑らかにつなぎ、向きの差が 0 に戻った後もずれは残る)。想定の表示はまとめまで残す
steer_sat_v4: v3 の文字を減らした版 (ポップアップ・大きい札をやめ、設定した場面であることは ④ の説明文と画面下の注記で伝える)
device_stop_v2: 6 枚目の作り直し (4・5 枚目と同じ構成。直線の道路の走行場面と構成図、右に実測のグラフ。ポップアップなし、文字を減らす)
acc_limit_v6: acc_limit_v5 と同じ関数で、終わりのまとめの見出しを出さず ④ の見出しを残す (設定の end_head: false)
acc_limit_v5: 5 枚目の 4 回目の作り直し (ポップアップ・途中の静止をやめ、文字を減らした。4・6 枚目と同じ方針)
input_conflict_v1: S041 (RAV4) の ADAS と運転者の加減速入力の対立。acc_limit_v6 と同じ構成で、右は 4 枚のグラフとアクセルのペダル (模式)・相対操作量のゲージ
steer_conflict_v1: S069 (RAV4) の ADAS と運転者の操舵入力の対立。軌跡は車速とヨーレートの積分 (車線は描かない)、ステアリングと向きの矢印
steer_conflict_v3: v2 と同じ関数。走行場面に想定の軌跡 (模式)・車間・舵角速度とヨーレートの札 (設定の main_risk)
steer_conflict_v2: S069 の作り直し。他の車はレーダーの位置 (位置のつながりで物体にまとめる)、道路は他の車に当てた直線の 2 車線 (想定)、
                   走行場面の向きの矢印と対立の札、俯瞰 (縦横同じ縮尺) と ④ からの想定のリスクの軌跡 (模式)
input_conflict_v2: v1 と同じ関数。先行車の欠けを同じレーダーのトラックで埋め (設定の lead_fill)、区画線・路側の柱を密にした
出力: <event>.mp4、<event>_frames.png (代表のコマ 3 枚)、<event>_values.json (動画に書いた数値)
新しい解析はしない。信号の読み方は scripts/electrical/transient_margin_detail.py の load と同じ
"""
from __future__ import annotations

import argparse, json, subprocess, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(REPO / "scripts" / "acc_handover"), str(REPO / "scripts" / "electrical")]

TH = yaml.safe_load(open(REPO / "configs/report_weekly.yaml"))["theme"]
GREEN = "#4E8F3A"
import near_miss.story_video as SV
NAVY, BLUE, SKY, PALE, STEEL, RED, ORANGE, MUTED = ("#" + TH[k] for k in ("color_title", "color_blue", "color_sky", "color_pale", "color_steel",
                                                                          "color_emph_red", "color_emph_orange", "color_muted"))
THEME = {"navy": "#" + TH["color_title"], "muted": "#" + TH["color_muted"], "orange": "#" + TH["color_emph_orange"]}
plt.rcParams.update({"font.family": [TH["font_figure"], "Hiragino Sans", "sans-serif"], "font.size": 11,
                     "axes.edgecolor": STEEL, "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY})


def load_steer_sat(ec, extra=()):
    from electrical.transient_margin_detail import load as dload
    from near_miss.io.rlog import load_schema
    sc = yaml.safe_load(open(REPO / ec["slides_config"]))["steer_sat"]
    dcfg = yaml.safe_load(open(REPO / sc["detail_config"])); scfg = yaml.safe_load(open(REPO / dcfg["survey_config"]))
    _, grid, G = dload(sc["seg"], dcfg, scfg, load_schema())
    lo, hi = ec["window_s"]; m = (grid >= sc["t"] + lo) & (grid <= sc["t"] + hi)
    t = grid[m] - sc["t"]; dt = float(np.diff(grid[:2])[0])
    D = {k: np.asarray(G[k][m], float) for k in ("steer_cmd_tx", "steer_req_tx", "eps_torque", "drv_torque", "ay", "yaw", "speed_kmh", "lka_state", "cruise_active") + tuple(extra)}
    D["t"] = t; D["lim"] = float(sc["cmd_limit"]); D["sat_abs"] = float(scfg["saturation"]["steer_cmd_abs"])
    D["ratio"] = np.abs(D["steer_cmd_tx"]) / D["lim"] * 100
    D["sat"] = (np.abs(D["steer_cmd_tx"]) >= D["sat_abs"]) & (D["steer_req_tx"] == 1)
    # 推定の軌跡: 車速と |ヨーレート| の積分 (左カーブとして描く)
    v = np.nan_to_num(D["speed_kmh"]) / 3.6; r = np.deg2rad(np.abs(np.nan_to_num(D["yaw"])))
    psi = np.cumsum(r) * dt; D["x"] = np.cumsum(v * np.cos(psi + np.pi / 2)) * dt; D["y"] = np.cumsum(v * np.sin(psi + np.pi / 2)) * dt
    D["psi"] = psi + np.pi / 2
    D["seg"] = sc["seg"]; D["dt"] = dt
    return D


def at(D, k, tt):
    i = int(np.clip(np.searchsorted(D["t"], tt), 0, len(D["t"]) - 1)); return D[k][i], i


def sat_run(D):
    """t=0 を含む張り付きの続いた区間"""
    s = D["sat"]; i0 = int(np.argmin(np.abs(D["t"]))); a = b = i0
    while a > 0 and s[a - 1]:
        a -= 1
    while b < len(s) - 1 and s[b + 1]:
        b += 1
    return float(D["t"][a]), float(D["t"][b] + D["dt"])


def video_steer_sat(cfg, ec, out):
    D = load_steer_sat(ec); V = cfg["video"]; lo, hi = ec["window_s"]
    s0, s1 = sat_run(D)
    vals = dict(seg=D["seg"], sat_start_s=s0, sat_end_s=s1, sat_cont_s=round(s1 - s0, 2), speed_kmh_mean=float(np.nanmean(D["speed_kmh"][D["sat"]])),
                drv_absmax_sat=float(np.nanmax(np.abs(D["drv_torque"][D["sat"]]))), ay_absmax_sat=float(np.nanmax(np.abs(D["ay"][D["sat"]]))),
                heading_change_deg=float(np.degrees(D["psi"][-1] - D["psi"][0])), playback_speed=V["speed"])
    fig = plt.figure(figsize=V["size_in"], dpi=V["dpi"])
    fig.text(0.015, 0.955, "commaCarSegments の実測から作った場面 ― 操舵指令の上限への張り付き (Prius、約 90 km/h)", fontsize=15, weight="bold", color=NAVY)
    fig.text(0.015, 0.018, f"左: CAN の車速と |ヨーレート| から積分した推定の軌跡。道路は模式で、車線の位置・映像は無い。ヨーレートの符号は未確認のため左カーブで描く。"
             f"車は {ec['car_scale']:.0f} 倍に拡大。{V['speed']} 倍速", fontsize=9.2, color=MUTED)
    # 左上: 上から見た図
    am = fig.add_axes([0.015, 0.40, 0.40, 0.52]); am.set_aspect("equal"); am.set_xticks([]); am.set_yticks([])
    for sp in am.spines.values():
        sp.set_color("#D5DEEA")
    am.set_facecolor("#F3F6FA")
    nx, ny = -np.sin(D["psi"]), np.cos(D["psi"])   # 進む向きの左の法線
    hw = ec["road_half_w_m"]
    am.fill(np.r_[D["x"] + hw * np.sin(D["psi"]), (D["x"] - hw * np.sin(D["psi"]))[::-1]],
            np.r_[D["y"] - hw * np.cos(D["psi"]), (D["y"] + hw * np.cos(D["psi"]))[::-1]], color="#DDE3EA", zorder=0)
    for sgn in (-1, 1):
        am.plot(D["x"] + sgn * hw * np.sin(D["psi"]), D["y"] - sgn * hw * np.cos(D["psi"]), color="white", lw=2.5, zorder=1)
    am.plot(D["x"], D["y"], color=STEEL, lw=1, ls=(0, (6, 6)), zorder=1)
    trail, = am.plot([], [], color=BLUE, lw=3, zorder=2)
    car_l, car_w = 4.6 * ec["car_scale"], 1.8 * ec["car_scale"]
    car = FancyBboxPatch((-car_l / 2, -car_w / 2), car_l, car_w, boxstyle="round,pad=0,rounding_size=1.5", fc=BLUE, ec="white", lw=1.5, zorder=5)
    am.add_patch(car)
    arr_in = am.annotate("", xy=(0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.5), zorder=6)
    am.text(0.02, 0.97, "上から見た走行 (推定の軌跡・模式)", transform=am.transAxes, fontsize=11, weight="bold", color=NAVY, va="top")
    warn = am.text(0.02, 0.05, "", transform=am.transAxes, fontsize=12, weight="bold", color=RED, va="bottom")
    # 左下: メーター
    ag = fig.add_axes([0.015, 0.07, 0.40, 0.30]); ag.set_xlim(0, 1); ag.set_ylim(0, 1); ag.axis("off")
    ag.text(0.0, 0.95, "車載信号の値 (再生中の時刻)", fontsize=11, weight="bold", color=NAVY, va="top")
    bars = {}
    rows = [("cmd", "openpilot の操舵の指令 / 上限", 0.70), ("eps", "EPS のトルク (生の値)", 0.45), ("drv", "運転者のトルク (生の値)", 0.20)]
    for k, lab, y in rows:
        ag.text(0.0, y + 0.10, lab, fontsize=10, color=NAVY)
        ag.add_patch(Rectangle((0.0, y - 0.04), 0.62, 0.09, fc="#E9ECF1", ec=STEEL, lw=0.8))
        bars[k] = Rectangle((0.0, y - 0.04), 0.0, 0.09, fc=BLUE); ag.add_patch(bars[k])
        bars[k + "_t"] = ag.text(0.65, y, "", fontsize=11, color=NAVY, va="center", weight="bold")
    ag.plot([0.62, 0.62], [0.64, 0.77], color=RED, lw=2); ag.text(0.555, 0.80, "上限", fontsize=9, color=RED)
    eps_full = float(np.nanmax(np.abs(D["eps_torque"]))) * 1.1
    status = ag.text(0.0, -0.02, "", fontsize=10.5, color=NAVY, va="bottom")
    # 右: 時系列
    gs = fig.add_gridspec(3, 1, left=0.50, right=0.985, top=0.84, bottom=0.12, hspace=0.42)
    axs = [fig.add_subplot(gs[i]) for i in range(3)]
    for a in axs[1:]:
        a.sharex(axs[0])
    for a in axs[:-1]:
        a.tick_params(labelbottom=False)
    t = D["t"]
    a0, a1, a2 = axs
    a0.plot(t, D["ratio"], color=BLUE, lw=0.8, alpha=0.25); p0, = a0.plot([], [], color=BLUE, lw=2)
    a0.axhline(100, color=RED, ls="--", lw=1.2); a0.set_ylim(0, 110); a0.set_ylabel("指令 / 上限 [%]", fontsize=10)
    a0.set_title("openpilot の操舵の指令 (上限 ±1500 に対する割合)", fontsize=10.5, loc="left", color=NAVY)
    a1.plot(t, D["eps_torque"], color=BLUE, lw=0.8, alpha=0.25); a1.plot(t, D["drv_torque"], color=ORANGE, lw=0.8, alpha=0.25)
    p1e, = a1.plot([], [], color=BLUE, lw=1.8, label="EPS"); p1d, = a1.plot([], [], color=ORANGE, lw=1.8, label="運転者")
    a1.set_ylabel("生の値 (単位なし)", fontsize=10); a1.legend(fontsize=9, loc="lower left", ncol=2); a1.set_title("操舵トルク", fontsize=10.5, loc="left", color=NAVY)
    a2.plot(t, np.abs(D["ay"]), color=NAVY, lw=0.8, alpha=0.25)
    vr = np.nan_to_num(D["speed_kmh"]) / 3.6 * np.deg2rad(np.abs(D["yaw"]))
    a2.plot(t, vr, color=SKY, lw=0.8, alpha=0.25, ls="--")
    p2, = a2.plot([], [], color=NAVY, lw=1.6, label="|横加速度|"); p2b, = a2.plot([], [], color=SKY, lw=1.8, ls="--", label="|v·r| (補助)")
    a2.set_ylabel("m/s²", fontsize=10); a2.legend(fontsize=9, loc="upper left", ncol=2); a2.set_title("横加速度 (補助の指標)", fontsize=10.5, loc="left", color=NAVY)
    a2.set_xlabel("張り付きの始まりからの時間 [s]", fontsize=10); a2.set_xlim(lo, hi)
    shades = [a.axvspan(s0, s0, color=RED, alpha=0.13, lw=0) for a in axs]
    curs = [a.axvline(lo, color=NAVY, lw=1.5) for a in axs]
    for a in axs:
        a.grid(alpha=0.25); a.tick_params(labelsize=9)
    clock = fig.text(0.50, 0.895, "", fontsize=12.5, weight="bold", color=NAVY)

    def draw(tt):
        i = int(np.clip(np.searchsorted(t, tt), 0, len(t) - 1))
        # 上から見た図
        x, y, ps = D["x"][i], D["y"][i], D["psi"][i]
        h = ec["view_half_m"]; am.set_xlim(x - h, x + h); am.set_ylim(y - h * 0.75, y + h * 0.75)
        trail.set_data(D["x"][: i + 1], D["y"][: i + 1])
        car.set_transform(mt.Affine2D().rotate(ps).translate(x, y) + am.transData)
        sat = bool(D["sat"][i]); car.set_facecolor(RED if sat else BLUE)
        ay = abs(np.nan_to_num(D["ay"][i])); L = 6 + ay * 7
        arr_in.xy = (x + L * -np.sin(ps), y + L * np.cos(ps)); arr_in.set_position((x, y))
        warn.set_text("操舵指令が上限に張り付き ― 追加の余裕 0" if sat else "")
        # メーター
        rr = min(D["ratio"][i], 100) / 100; bars["cmd"].set_width(0.62 * rr); bars["cmd"].set_facecolor(RED if sat else BLUE)
        bars["cmd_t"].set_text(f"{D['ratio'][i]:.0f} %"); bars["cmd_t"].set_color(RED if sat else NAVY)
        e = abs(np.nan_to_num(D["eps_torque"][i])); bars["eps"].set_width(0.62 * min(e / eps_full, 1)); bars["eps_t"].set_text(f"{e:.0f}")
        d = abs(np.nan_to_num(D["drv_torque"][i])); bars["drv"].set_width(0.62 * min(d / eps_full, 1)); bars["drv"].set_facecolor(ORANGE); bars["drv_t"].set_text(f"{d:.0f}")
        lka = "作動" if D["lka_state"][i] == 5 else f"状態 {D['lka_state'][i]:.0f}"
        acc = "作動" if D["cruise_active"][i] > 0.5 else "解除"
        status.set_text(f"車速 {D['speed_kmh'][i]:.0f} km/h   |横加速度| {ay:.1f} m/s²   車線維持 {lka}   ACC {acc}")
        # 時系列
        w = t <= tt
        p0.set_data(t[w], D["ratio"][w]); p1e.set_data(t[w], D["eps_torque"][w]); p1d.set_data(t[w], D["drv_torque"][w])
        p2.set_data(t[w], np.abs(D["ay"][w])); p2b.set_data(t[w], vr[w])
        e1 = min(max(tt, s0), s1)
        for sh in shades:
            sh.set_x(s0); sh.set_width(e1 - s0)
        for c in curs:
            c.set_xdata([tt, tt])
        clock.set_text(f"t = {tt:+.2f} s" + (f"   張り付き {min(tt, s1) - s0:.1f} s 継続中" if s0 <= tt <= s1 else
                                             (f"   張り付きは続けて {s1 - s0:.1f} s で終了" if tt > s1 else "")))
        clock.set_color(RED if s0 <= tt <= s1 else NAVY)

    n = int((hi - lo) / V["speed"] * V["fps"]); n_hold = int(V["hold_end_s"] * V["fps"])
    W, H = (int(v * V["dpi"]) for v in V["size_in"])
    path = out / "steer_sat.mp4"
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(V["fps"]), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)], stdin=subprocess.PIPE)
    snaps = {}
    for f in range(n + n_hold):
        tt = lo + min(f, n) / V["fps"] * V["speed"]
        draw(tt); fig.canvas.draw()
        ff.stdin.write(fig.canvas.buffer_rgba().tobytes())
        for key, ts in (("before", -1.5), ("during", 2.5), ("after", 6.5)):
            if key not in snaps and tt >= ts:
                snaps[key] = np.asarray(fig.canvas.buffer_rgba()).copy()
    ff.stdin.close(); ff.wait()
    if ff.returncode:
        raise SystemExit("ffmpeg が失敗した")
    plt.close(fig)
    fs, ax = plt.subplots(3, 1, figsize=(12.8, 21.6), dpi=60)
    for a, (k, im) in zip(ax, snaps.items()):
        a.imshow(im); a.axis("off"); a.set_title(k, fontsize=14)
    fs.tight_layout(); fs.savefig(out / "steer_sat_frames.png"); plt.close(fs)
    vals.update(n_frames=n + n_hold, duration_s=round((n + n_hold) / V["fps"], 2))
    json.dump(vals, open(out / "steer_sat_values.json", "w"), ensure_ascii=False, indent=1)
    return vals


# ---------------------------------------------------------------- 共通 (5・6 枚目)
def encode(fig, draw, lo, hi, speed, V, path, snap_times):
    """lo〜hi [s] を speed 倍速で描き、ffmpeg で mp4 にする。snap_times の時刻のコマを返す"""
    n = int((hi - lo) / speed * V["fps"]); n_hold = int(V["hold_end_s"] * V["fps"])
    W, H = (int(v * V["dpi"]) for v in V["size_in"])
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(V["fps"]), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)], stdin=subprocess.PIPE)
    snaps = {}
    for f in range(n + n_hold):
        tt = lo + min(f, n) / V["fps"] * speed
        draw(tt); fig.canvas.draw(); ff.stdin.write(fig.canvas.buffer_rgba().tobytes())
        for ts in snap_times:
            if ts not in snaps and tt >= ts:
                snaps[ts] = np.asarray(fig.canvas.buffer_rgba()).copy()
    ff.stdin.close(); ff.wait()
    if ff.returncode:
        raise SystemExit("ffmpeg が失敗した")
    return snaps, n + n_hold


def save_snaps(snaps, path):
    fs, ax = plt.subplots(len(snaps), 1, figsize=(12.8, 7.2 * len(snaps)), dpi=60)
    for a, (k, im) in zip(np.atleast_1d(ax), snaps.items()):
        a.imshow(im); a.axis("off"); a.set_title(f"t = {k:+.2f} s", fontsize=14)
    fs.tight_layout(); fs.savefig(path); plt.close(fs)


def right_axes(fig, n, ratios=None, right=0.985):
    gs = fig.add_gridspec(n, 1, left=0.50, right=right, top=0.84, bottom=0.12, hspace=0.45, height_ratios=ratios)
    axs = [fig.add_subplot(gs[i]) for i in range(n)]
    for a in axs[1:]:
        a.sharex(axs[0])
    for a in axs[:-1]:
        a.tick_params(labelbottom=False)
    for a in axs:
        a.grid(alpha=0.25); a.tick_params(labelsize=9)
    return axs


class Prog:
    """全体を薄く描き、再生の時刻までを濃く描く線"""
    def __init__(self):
        self.items = []

    def line(self, ax, t, y, step=False, **kw):
        f = ax.step if step else ax.plot
        extra = {"where": "post"} if step else {}
        f(t, y, alpha=0.22, lw=0.9, color=kw.get("color"), ls=kw.get("ls", "-"), **extra)
        h, = f([], [], **extra, **kw); self.items.append((h, t, y)); return h

    def update(self, tt):
        for h, t, y in self.items:
            w = t <= tt; h.set_data(t[w], y[w])


def header(fig, title, foot):
    fig.text(0.015, 0.955, title, fontsize=15, weight="bold", color=NAVY)
    fig.text(0.015, 0.018, foot, fontsize=9.2, color=MUTED)


# ---------------------------------------------------------------- 5 枚目
def load_acc_limit(ec, extra=()):
    import pandas as pd
    import handover_metrics as HM
    sc = yaml.safe_load(open(REPO / ec["slides_config"]))["acc_limit"]
    mcfg = yaml.safe_load(open(REPO / sc["metrics_config"]))
    r = pd.read_csv(REPO / sc["candidate_csv"], index_col=0).loc[sc["row"]]
    sh = REPO / r.shard
    m = pd.read_csv(sh / "windows_meta.csv"); chunks = {int(f.stem.split("_")[1]): np.load(f) for f in sorted(sh.glob("windows_*.npz"))}
    m = m[m.chunk.isin(chunks)].reset_index(drop=True)
    A = {k: np.stack([chunks[c][k][i] for c, i in zip(m.chunk, m.idx)]) for k in chunks[next(iter(chunks))].files}
    k = int(m.index[(m.seg == r.seg) & np.isclose(m.t0, r.t0)][0])
    M = HM.row_metrics(A, k, r, mcfg, mcfg["d0_m"]); hz = mcfg["grid_hz"]
    t = (np.arange(A["speed_kmh"].shape[1]) - M["c0"]) / hz; lo, hi = ec["window_s"]; w = (t >= lo) & (t <= hi)
    D = dict(t=t[w], v=M["v"][w], vl=(M["v"] + M["vr"])[w], d=M["d"][w], b=M["b"][w], a_req=M["a_req"][w], a_act=M["a_act"][w], ttc=M["ttc"][w],
             cmd=HM.cmd_series(A, k, r)[w],
             brk=np.fmax(np.nan_to_num(A["brake_pressed_550"][k], nan=0), np.nan_to_num(A["brake_pressed_548"][k], nan=0))[w],
             gas=np.fmax(np.nan_to_num(A["gas_pedal_hyb"][k], nan=0), np.nan_to_num(A["gas_pedal_ice"][k], nan=0))[w],
             acc=(np.nan_to_num(A["cruise_active"][k], nan=0) > 0.5)[w].astype(float), op=(np.nan_to_num(A["op_engaged"][k], nan=0) > 0.5)[w].astype(float),
             jump=M["jump"][w])
    D["x"] = np.cumsum(D["v"]) / hz
    for e in extra:                      # 追加の生の信号 (変換しない)
        D[e] = np.asarray(A[e][k], float)[w]
    return D, r, -float(sc["cmd_floor_mps2"])


def video_acc_limit(cfg, ec, out):
    D, r, cap = load_acc_limit(ec); V = cfg["video"]; lo, hi = ec["window_s"]; t = D["t"]
    over = (D["a_req"] > cap) & (D["acc"] > 0.5) | ((D["a_req"] > cap) & (t < 0.05))
    tb = float(t[np.argmax(D["brk"] > 0.5)]); tcap = float(t[np.argmax(D["cmd"] <= -cap + 1e-6)])
    vals = dict(row=int(r.name), seg=r.seg, v0_kmh=float(r.v0_kmh), t_cmd_reaches_cap_s=tcap, t_brake_s=tb, a_req_max=float(np.nanmax(D["a_req"])),
                a_act_max=float(np.nanmax(D["a_act"][t >= 0])), ttc_min=float(np.nanmin(D["ttc"])), cmd_min=float(np.nanmin(D["cmd"])),
                lead_jump_in_window=bool(D["jump"].any()), playback_speed=ec["speed"])
    fig = plt.figure(figsize=V["size_in"], dpi=V["dpi"])
    header(fig, f"commaCarSegments の実測から作った場面 ― ACC の制動の限界と運転者の介入 (Prius、{r.v0_kmh:.0f} km/h)",
           f"左: CAN の車速・レーダーの先行車の距離から描いた模式 (縮尺は前後方向だけ。車は {ec['car_scale']:.0f} 倍)。先行車のブレーキ灯は相対速度から出した減速の目安。"
           f"縦の制御は openpilot。映像は無い。{ec['speed']} 倍速")
    am = fig.add_axes([0.015, 0.52, 0.42, 0.38]); am.set_xticks([]); am.set_yticks([]); am.set_facecolor("#F3F6FA")
    for sp in am.spines.values():
        sp.set_color("#D5DEEA")
    am.set_xlim(-ec["view_behind_m"], ec["view_ahead_m"]); am.set_ylim(-14, 14)
    am.add_patch(Rectangle((-1e3, -5), 2e3, 10, fc="#DDE3EA", zorder=0))
    for yy in (-5, 5):
        am.plot([-1e3, 1e3], [yy, yy], color="white", lw=3, zorder=1)
    dashes = [am.plot([], [], color="white", lw=2.5, zorder=1)[0] for _ in range(20)]
    L, Wc = 4.6 * ec["car_scale"], 1.8 * ec["car_scale"] * 1.6
    ego = FancyBboxPatch((-L, -Wc / 2), L, Wc, boxstyle="round,pad=0,rounding_size=1.2", fc=BLUE, ec="white", lw=1.5, zorder=5); am.add_patch(ego)
    lead = FancyBboxPatch((0, -Wc / 2), L, Wc, boxstyle="round,pad=0,rounding_size=1.2", fc=STEEL, ec="white", lw=1.5, zorder=5); am.add_patch(lead)
    ego_bl = Rectangle((-L - 1.2, -Wc / 2), 1.2, Wc, fc=RED, zorder=6, visible=False); am.add_patch(ego_bl)
    lead_bl = Rectangle((0, -Wc / 2), 1.2, Wc, fc=RED, zorder=6, visible=False); am.add_patch(lead_bl)
    gap_ar = am.annotate("", xy=(0, -8.5), xytext=(0, -8.5), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.2))
    gap_tx = am.text(0, -12.5, "", ha="center", fontsize=10.5, color=NAVY, weight="bold")
    am.text(0.01, 0.96, "上から見た場面 (模式)", transform=am.transAxes, fontsize=11, weight="bold", color=NAVY, va="top")
    lab_ego = am.text(-L / 2, 7, "自車", ha="center", fontsize=10, color=BLUE, weight="bold")
    lab_lead = am.text(0, 7, "先行車", ha="center", fontsize=10, color=NAVY, weight="bold")
    msg = fig.text(0.02, 0.475, "", fontsize=12.5, weight="bold", color=RED)
    # 左下: 減速の比べ
    ab = fig.add_axes([0.06, 0.11, 0.22, 0.32]); ab.set_xlim(-0.6, 2.6); ab.set_ylim(0, 9.5)
    ab.set_xticks([0, 1, 2]); ab.set_xticklabels(["必要な減速\na_req", "openpilot の\n減速の指令", "実際の減速"], fontsize=9)
    ab.set_ylabel("減速 [m/s²]", fontsize=10); ab.tick_params(labelsize=9); ab.grid(axis="y", alpha=0.25)
    ab.axhline(cap, color=RED, ls="--", lw=1.3); ab.text(2.55, cap + 0.15, f"指令の上限 {cap:.1f} (観測)", color=RED, fontsize=8.6, ha="right")
    bars = ab.bar([0, 1, 2], [0, 0, 0], color=[BLUE, RED, NAVY], width=0.6)
    bar_tx = [ab.text(i, 0, "", ha="center", va="bottom", fontsize=10, weight="bold", color=NAVY) for i in range(3)]
    st = fig.text(0.31, 0.40, "", fontsize=10.5, color=NAVY, va="top", linespacing=1.6)
    # 右: 時系列
    axs = right_axes(fig, 3, [1.0, 1.4, 0.6]); a0, a1, a2 = axs; P = Prog()
    for a in axs:
        a.fill_between(t, 0, 1, where=D["acc"] > 0.5, color=PALE, transform=a.get_xaxis_transform(), lw=0, zorder=0)
    P.line(a0, t, D["v"] * 3.6, color=NAVY, lw=2, label="自車"); P.line(a0, t, D["vl"] * 3.6, color=ORANGE, lw=1.8, label="先行車")
    a0.set_ylabel("km/h", fontsize=10); a0.legend(fontsize=9, loc="lower left", ncol=2); a0.set_title("速度 (水色 = ACC 作動中)", fontsize=10.5, loc="left", color=NAVY)
    a0.set_ylim(30, 160)
    P.line(a1, t, D["a_req"], color=BLUE, lw=2, label="必要な減速 a_req"); P.line(a1, t, -D["cmd"], color=RED, lw=1.8, ls="-.", label="openpilot の減速の指令")
    P.line(a1, t, D["a_act"], color=NAVY, lw=1.5, label="実際の減速")
    a1.axhline(cap, color=RED, ls="--", lw=1.1, label=f"指令の上限 {cap:.1f} (観測)"); fillh = [a1.fill_between(t, cap, D["a_req"], where=over, color=RED, alpha=0.04, lw=0)]
    a1.set_ylim(-1.5, 10); a1.set_ylabel("m/s²", fontsize=10); a1.legend(fontsize=8.6, loc="upper left", ncol=2); a1.set_title("減速", fontsize=10.5, loc="left", color=NAVY)
    P.line(a2, t, D["brk"], step=True, color=ORANGE, lw=2.2, label="ブレーキ"); P.line(a2, t, D["gas"], color=GREEN, lw=1.6, label="アクセル (0〜1)")
    a2.set_ylim(-0.1, 1.3); a2.set_yticks([]); a2.legend(fontsize=8.6, loc="upper left", ncol=2); a2.set_title("運転者のペダル", fontsize=10.5, loc="left", color=NAVY)
    a2.set_xlabel("ACC の解除からの時間 [s]", fontsize=10); a2.set_xlim(lo, hi)
    curs = [a.axvline(lo, color=NAVY, lw=1.5) for a in axs]
    evl = []
    clock = fig.text(0.50, 0.895, "", fontsize=12.5, weight="bold", color=NAVY)

    def draw(tt):
        i = int(np.clip(np.searchsorted(t, tt), 0, len(t) - 1))
        x0 = D["x"][i]; ph = -(x0 % 12)
        for j, h in enumerate(dashes):
            xx = ph - 24 + j * 12; h.set_data([xx, xx + 6], [0, 0])
        d = D["d"][i]; has = np.isfinite(d)
        lead.set_visible(has); lead_bl.set_visible(has and np.nan_to_num(D["b"][i]) >= ec["lead_brake_light_mps2"]); lab_lead.set_visible(has)
        gap_ar.set_visible(has); gap_tx.set_visible(has)
        if has:
            lead.set_x(d); lead_bl.set_x(d - 0.0); lab_lead.set_x(d + L / 2)
            gap_ar.xy = (d, -8.5); gap_ar.set_position((0, -8.5)); gap_tx.set_x(min(d / 2, ec["view_ahead_m"] - 20))
            ttc = D["ttc"][i]; gap_tx.set_text(f"車間 {d:.0f} m" + (f"   TTC {ttc:.1f} s" if np.isfinite(ttc) and ttc < 10 else ""))
        ego_bl.set_visible(D["brk"][i] > 0.5)
        ego.set_facecolor(BLUE if D["acc"][i] > 0.5 else NAVY)
        if D["brk"][i] > 0.5:
            msg.set_text("運転者がブレーキで引き継ぎ (ACC 解除)"); msg.set_color(ORANGE)
        elif over[i]:
            msg.set_text("必要な減速が openpilot の指令の上限を超えている"); msg.set_color(RED)
        elif tt >= tcap and D["cmd"][i] <= -cap + 1e-6:
            msg.set_text("減速の指令が上限 (−3.5 m/s²) に達した"); msg.set_color(RED)
        else:
            msg.set_text("")
        vv = [np.nan_to_num(D["a_req"][i]), -np.nan_to_num(D["cmd"][i]), np.nan_to_num(D["a_act"][i])]
        for b_, tx, v_ in zip(bars, bar_tx, vv):
            v_ = max(float(v_), 0.0) + 0.0; b_.set_height(v_); tx.set_position((tx.get_position()[0], v_ + 0.1)); tx.set_text(f"{v_:.1f}")
        st.set_text(f"自車 {D['v'][i] * 3.6:.0f} km/h\n先行車 " + (f"{D['vl'][i] * 3.6:.0f} km/h" if has else "―") +
                    f"\nACC {'作動' if D['acc'][i] > 0.5 else '解除'}\nブレーキ {'踏んでいる' if D['brk'][i] > 0.5 else 'なし'}")
        P.update(tt)
        if len(fillh) > 1:
            fillh.pop().remove()
        ww = over & (t <= tt)
        fillh.append(a1.fill_between(t, cap, D["a_req"], where=ww, color=RED, alpha=0.18, lw=0))
        for c in curs:
            c.set_xdata([tt, tt])
        clock.set_text(f"t = {tt:+.2f} s")

    snaps, nf = encode(fig, draw, lo, hi, ec["speed"], V, out / "acc_limit.mp4", [-3.0, -0.3, 1.8])
    plt.close(fig); save_snaps(snaps, out / "acc_limit_frames.png")
    vals.update(n_frames=nf, duration_s=round(nf / V["fps"], 2)); json.dump(vals, open(out / "acc_limit_values.json", "w"), ensure_ascii=False, indent=1)
    return vals


# ---------------------------------------------------------------- 5 枚目 (作り直し): 走行場面を主にした版
# 透視と車の絵は共通の部品 (src/near_miss/story_video.py) に移した (中身は同じ)
Persp = SV.Persp
car_polys = SV.car_polys


def video_acc_limit_v2(cfg, ec, out):
    from matplotlib.patches import Polygon, Circle
    D, r, cap = load_acc_limit(ec); V = cfg["video"]; lo, hi = ec["window_s"]; t = D["t"]; vw = ec["view"]; P = Persp(vw)
    ST = ec["stages"]; t_st = [s["t"] for s in ST]; SC = [BLUE, ORANGE, RED, NAVY]
    tcap = float(t[np.argmax(D["cmd"] <= -cap + 1e-6)]); tb = float(t[np.argmax(D["brk"] > 0.5)]); toff = float(t[np.argmax(D["acc"] < 0.5)])
    ok = ~D["jump"].astype(bool) & np.isfinite(D["d"])
    post = (t >= 0) & ok
    vals = dict(row=int(r.name), seg=r.seg, v0_kmh=float(r.v0_kmh), window_s=[lo, hi], stage_start_s=t_st, t_cmd_reaches_cap_s=tcap, t_acc_off_s=toff,
                t_brake_s=tb, a_req_max=float(np.nanmax(D["a_req"])), a_act_max_after_brake=float(np.nanmax(D["a_act"][t >= tb])),
                lead_decel_max=float(np.nanmax(D["b"])), ttc_min=float(np.nanmin(D["ttc"])), d_min_valid_after_release_m=float(np.nanmin(D["d"][post])),
                cmd_min=float(np.nanmin(D["cmd"])), lead_jump_in_window=bool(D["jump"].any()), speed_segments=ec["speed_segments"])
    i0 = lambda tt: int(np.clip(np.searchsorted(t, tt - 1e-9), 0, len(t) - 1))
    s1 = i0(t_st[0]); dv0 = (D["v"][s1] - D["vl"][s1]) * 3.6
    w3 = (t >= t_st[2]) & (t < t_st[3])
    SUB = [f"自車 {D['v'][s1] * 3.6:.0f} km/h、先行車 {D['vl'][s1] * 3.6:.0f} km/h (速度差 {dv0:.0f} km/h)。ACC は緩やかに減速しながら近づく",
           f"近くの先行車 (約 {D['d'][i0(t_st[1])]:.0f} m) を検出。ACC は減速の指令を強め、{tcap:+.2f} s に上限 {cap:.1f} m/s² に達する",
           f"先行車は {np.nanmin(D['b'][w3]):.1f}〜{np.nanmax(D['b'][w3]):.1f} m/s² で減速。必要な減速は {np.nanmin(D['a_req'][w3]):.1f}〜{np.nanmax(D['a_req'][w3]):.1f} m/s² で上限を超える",
           f"ACC は 0 s に解除、ブレーキの信号は {tb:+.2f} s から。実際の減速は最大 {vals['a_act_max_after_brake']:.1f} m/s² に"]

    fig = plt.figure(figsize=V["size_in"], dpi=V["dpi"])
    fig.text(0.012, 0.962, "実測データから描いた場面 ― ACC の制動の限界と運転者の介入 (commaCarSegments、Prius、縦の制御は openpilot)", fontsize=13, weight="bold", color=NAVY)
    fig.text(0.012, 0.014, "車間・速度・減速・時刻は CAN とレーダーの実測。道路・車の形は模式で、奥行きは遠くほど縮めて描く。先行車のブレーキ灯は相対速度から出した減速の目安、"
             "自車のブレーキ灯はブレーキの信号。映像は無い", fontsize=8.6, color=MUTED)
    # ---- 左: 走行場面 (画面の約 6 割)
    ax = fig.add_axes([0.0, 0.045, 0.625, 0.885]); W2 = 0.625 * V["size_in"][0] / (0.885 * V["size_in"][1]) / 2
    ax.set_xlim(-W2, W2); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(Rectangle((-W2, P.hor), 2 * W2, 1 - P.hor, fc="#DCE8F5", zorder=0))
    ax.add_patch(Rectangle((-W2, 0), 2 * W2, P.hor, fc="#B9C7A5", zorder=0))
    lw_ = vw["lane_w_m"]; edges = [-1.5 * lw_, -0.5 * lw_, 0.5 * lw_, 1.5 * lw_]; zz = np.r_[0.5, np.geomspace(1, vw["z_max_m"], 60)]
    xl, yl = P(edges[0] - 0.8, zz); xr, yr = P(edges[-1] + 0.8, zz)
    ax.add_patch(Polygon(np.c_[np.r_[xl, xr[::-1]], np.r_[yl, yr[::-1]]], fc="#8C939C", zorder=1))
    for e in (edges[0], edges[-1]):
        x_, y_ = P(e, zz); ax.plot(x_, y_, color="white", lw=2.2, zorder=2)
    gap_poly = Polygon(np.zeros((4, 2)), fc=RED, alpha=0.35, zorder=2.5, lw=0); ax.add_patch(gap_poly)
    dash_polys = [Polygon(np.zeros((4, 2)), fc="white", zorder=2, lw=0) for _ in range(2 * int(vw["z_max_m"] / vw["dash_period_m"] + 2))]
    for pp in dash_polys:
        ax.add_patch(pp)
    posts = [ax.plot([], [], color="#5A6270", lw=1.5, zorder=2)[0] for _ in range(2 * int(vw["z_max_m"] / vw["post_period_m"] + 2))]
    car_art = {"lead": [], "ego": []}
    for key in car_art:
        for _ in range(11):
            pg = Polygon(np.zeros((4, 2)), lw=0); ax.add_patch(pg); car_art[key].append(pg)
    glow = Circle((0, 0), 0.0, fc="#FF3030", alpha=0.0, zorder=19); ax.add_patch(glow)
    glow2 = Circle((0, 0), 0.0, fc="#FF3030", alpha=0.0, zorder=19); ax.add_patch(glow2)
    lead_tx = ax.text(0, 0, "", ha="center", va="bottom", fontsize=13, weight="bold", color=NAVY, zorder=30,
                      bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    lead_dec = ax.text(0, 0, "", ha="center", va="bottom", fontsize=13, weight="bold", color=RED, zorder=30)
    gap_tx = ax.text(0, 0, "", ha="left", va="center", fontsize=19, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=STEEL, lw=1, alpha=0.92))
    ego_tx = ax.text(-W2 + 0.03, 0.235, "", ha="left", va="center", fontsize=15, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    mode_tx = ax.text(-W2 + 0.03, 0.12, "", ha="left", va="center", fontsize=17, weight="bold", color="white", zorder=30,
                      bbox=dict(boxstyle="round,pad=0.35", fc=BLUE, ec="none"))
    tag_tx = ax.text(W2 - 0.02, 0.69, "", ha="right", va="bottom", fontsize=11, color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.25", fc="#FFF4E0", ec=ORANGE, lw=0.8))
    # 段階の表示 (上)
    chips = []
    for k in range(4):
        cx = -W2 + 0.11 + k * 0.205
        c = ax.text(cx, 0.955, f"{'①②③④'[k]} {['ACC 走行', '先行車の減速', '指令の上限', '運転者の介入'][k]}", fontsize=11, weight="bold", va="center", ha="center",
                    color=MUTED, zorder=30, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C9D3DF", lw=0.8))
        chips.append(c)
    big = ax.text(-W2 + 0.03, 0.875, "", fontsize=25, weight="bold", color=NAVY, va="center", zorder=30)
    sub = ax.text(-W2 + 0.035, 0.80, "", fontsize=11.5, color=NAVY, va="center", zorder=30)
    card = ax.text(0, 0.80, "", ha="center", va="center", fontsize=15, color=NAVY, linespacing=1.7, zorder=40, visible=False,
                   bbox=dict(boxstyle="round,pad=0.7", fc="white", ec=NAVY, lw=1.5, alpha=0.96))
    # ---- 右: 減速の比べ (ゲージ)
    fig.text(0.645, 0.885, "", fontsize=1)
    clock = fig.text(0.645, 0.895, "", fontsize=14, weight="bold", color=NAVY)
    slow = fig.text(0.985, 0.895, "", fontsize=13, weight="bold", color="white", ha="right",
                    bbox=dict(boxstyle="round,pad=0.25", fc=ORANGE, ec="none"))
    ag = fig.add_axes([0.645, 0.46, 0.34, 0.40]); ag.set_xlim(0, 10); ag.set_ylim(0, 3.6); ag.axis("off")
    ag.text(0, 3.45, "減速の比べ [m/s²]", fontsize=13, weight="bold", color=NAVY, va="center")
    rows = [("req", "必要な減速", 2.55), ("cmd", "ACC の減速指令", 1.55), ("act", "実際の減速", 0.55)]
    G = {}
    for k, lab, y in rows:
        ag.text(0, y + 0.47, lab, fontsize=12, color=NAVY, va="center", weight="bold")
        ag.add_patch(Rectangle((0, y - 0.22), 9.0, 0.44, fc="#E9ECF1", ec="none"))
        G[k] = Rectangle((0, y - 0.22), 0, 0.44, fc=BLUE); ag.add_patch(G[k])
        G[k + "o"] = Rectangle((cap * 1.0, y - 0.22), 0, 0.44, fc=RED, hatch="///", ec="white", lw=0); ag.add_patch(G[k + "o"])
        G[k + "t"] = ag.text(9.15, y, "", fontsize=15, weight="bold", color=NAVY, va="center")
    xc = cap * 1.0
    ag.plot([xc, xc], [0.2, 3.1], color=RED, ls="--", lw=2.2, zorder=5)
    ag.text(xc + 0.1, 3.2, f"ACC の指令の上限 {cap:.1f} (観測)", fontsize=10.5, color=RED, va="center", weight="bold")
    over_tx = fig.text(0.645, 0.425, "", fontsize=16, weight="bold", color="white", bbox=dict(boxstyle="round,pad=0.3", fc=RED, ec="none"))
    # 制動の主体
    am_ = fig.add_axes([0.645, 0.315, 0.34, 0.085]); am_.set_xlim(0, 1); am_.set_ylim(0, 1); am_.axis("off")
    am_.text(0, 0.88, "制動の主体", fontsize=11, color=NAVY, weight="bold", va="center")
    bx = [FancyBboxPatch((0.0, 0.0), 0.42, 0.62, boxstyle="round,pad=0,rounding_size=0.08", fc=BLUE, ec="none"),
          FancyBboxPatch((0.58, 0.0), 0.42, 0.62, boxstyle="round,pad=0,rounding_size=0.08", fc="#E9ECF1", ec="none")]
    for b_ in bx:
        am_.add_patch(b_)
    bxt = [am_.text(0.21, 0.31, "ACC (自動)", ha="center", va="center", fontsize=13, weight="bold", color="white"),
           am_.text(0.79, 0.31, "運転者 (手動)", ha="center", va="center", fontsize=13, weight="bold", color=MUTED)]
    am_.annotate("", xy=(0.575, 0.31), xytext=(0.425, 0.31), arrowprops=dict(arrowstyle="-|>", color=STEEL, lw=2))
    # 時系列 (1 枚に絞る)
    at_ = fig.add_axes([0.672, 0.085, 0.313, 0.19]); Pg = Prog()
    for k in range(4):
        e = t_st[k + 1] if k < 3 else hi
        at_.axvspan(t_st[k], e, color=SC[k], alpha=0.10, lw=0)
    Pg.line(at_, t, D["a_req"], color=BLUE, lw=2.2); Pg.line(at_, t, -D["cmd"], color=RED, lw=1.8, ls="-."); Pg.line(at_, t, D["a_act"], color=NAVY, lw=1.6)
    at_.axhline(cap, color=RED, ls="--", lw=1)
    for te, lab in ((tcap, "上限"), (tb, "ブレーキ")):
        at_.axvline(te, color=SC[2] if lab == "上限" else NAVY, lw=1, ls=":"); at_.text(te, 9.6, lab, fontsize=8.5, ha="center", va="bottom", color=NAVY)
    at_.set_xlim(lo, hi); at_.set_ylim(-1, 9.5); at_.tick_params(labelsize=8.5); at_.grid(alpha=0.25)
    at_.set_xlabel("ACC の解除からの時間 [s]", fontsize=9); at_.set_ylabel("m/s²", fontsize=9)
    at_.text(lo + 0.1, 8.3, "─ 必要  -・ ACC 指令  ─ 実際", fontsize=8.5, color=NAVY)
    cur = at_.axvline(lo, color=NAVY, lw=2)

    def stage_of(tt):
        return max(k for k in range(4) if tt >= t_st[k] - 1e-9)

    def draw(tt, end=False):
        i = i0(tt); k = stage_of(tt); col = SC[k]
        # 路面の流れ: 白線・路側の柱を自車の走行距離に合わせて動かす
        x0 = D["x"][i]; per = vw["dash_period_m"]; ph = -(x0 % per); n = 0
        for j in range(int(vw["z_max_m"] / per) + 2):
            za = P.z0 - 10 + ph + j * per; zb = za + vw["dash_len_m"]
            for e in (edges[1], edges[2]):
                if n < len(dash_polys):
                    if zb > 0.5:
                        za_ = max(za, 0.5); pts = [P(e - .08, za_), P(e + .08, za_), P(e + .08, zb), P(e - .08, zb)]
                        dash_polys[n].set_xy(np.array(pts)); dash_polys[n].set_visible(True)
                    else:
                        dash_polys[n].set_visible(False)
                    n += 1
        pp = vw["post_period_m"]; ph2 = -(x0 % pp); m_ = 0
        for j in range(int(vw["z_max_m"] / pp) + 2):
            z = P.z0 - 5 + ph2 + j * pp
            for e in (edges[0] - 1.6, edges[-1] + 1.6):
                if m_ < len(posts):
                    if z > 1:
                        (xa, ya), (xb, yb) = P(e, z, 0), P(e, z, 1.1); posts[m_].set_data([xa, xb], [ya, yb])
                    else:
                        posts[m_].set_data([], [])
                    m_ += 1
        # 車
        d = D["d"][i]; has = np.isfinite(d); zl = P.z0 + vw["car_len_m"] + (d if has else 0)
        lb = has and np.nan_to_num(D["b"][i]) >= ec["lead_brake_light_mps2"]
        eb = D["brk"][i] > 0.5
        for key, zr, body, brake, vis, base in (("lead", zl, "#8E9AAB", lb, has, 10), ("ego", P.z0, BLUE if D["acc"][i] > 0.5 else "#2F5597", eb, True, 20)):
            polys = car_polys(P, zr, 0.0, vw, body, brake)
            for pg, (xy, c, dz) in zip(car_art[key], polys):
                pg.set_xy(xy); pg.set_facecolor(c); pg.set_zorder(base + dz); pg.set_visible(vis)
                pg.set_alpha(0.55 if key == "lead" and D["jump"][i] else 1.0)
        for gl, on, zr in ((glow2, lb, zl),):
            if on and has:
                (xa, ya) = P(0, zr, .7); s_ = P.f * 1.1 / P.ze(zr); gl.center = (xa, ya); gl.set_radius(s_); gl.set_alpha(0.18)
            else:
                gl.set_alpha(0.0)
        # 車間の帯と文字
        gap_poly.set_visible(has); gap_tx.set_visible(has); lead_tx.set_visible(has); lead_dec.set_visible(has)
        if has:
            za, zb = P.z0 + vw["car_len_m"], zl
            gap_poly.set_xy(np.array([P(-1.2, za), P(1.2, za), P(1.2, zb), P(-1.2, zb)]))
            ttc = D["ttc"][i]; c1, c2 = ec["ttc_colors_s"]
            gap_poly.set_facecolor(RED if np.isfinite(ttc) and ttc < c2 else (ORANGE if np.isfinite(ttc) and ttc < c1 else SKY))
            zm = za + 0.5 * (zb - za); gx, gy = P(1.9, zm)
            gap_tx.set_position((gx + 0.02, gy)); gap_tx.set_text(f"車間 {d:.0f} m\n速度差 {(D['v'][i] - D['vl'][i]) * 3.6:.0f} km/h")
            lx, ly = P(0, zl + vw["car_len_m"] * 0.5, 1.6); lead_tx.set_position((lx, ly + 0.012))
            lead_tx.set_text(f"先行車 {D['vl'][i] * 3.6:.0f} km/h")
            lead_dec.set_position((lx, ly + 0.065))
            bb = D["b"][i]; lead_dec.set_text(f"減速 {bb:.1f} m/s²" if np.isfinite(bb) and bb >= ec["lead_brake_light_mps2"] else "")
        ego_tx.set_text(f"自車 {D['v'][i] * 3.6:.0f} km/h")
        if eb:
            mode_tx.set_text("手動ブレーキ"); mode_tx.get_bbox_patch().set_facecolor(ORANGE)
        elif D["acc"][i] > 0.5:
            mode_tx.set_text("ACC 作動中"); mode_tx.get_bbox_patch().set_facecolor(BLUE)
        else:
            mode_tx.set_text("ACC 解除"); mode_tx.get_bbox_patch().set_facecolor(STEEL)
        tags = []
        if D["jump"][i] and has:
            tags.append("先行車の検出が切り替わり中 (距離は保持・切替の値)")
        if D["gas"][i] >= ec["gas_tag_min"] and not eb:
            tags.append(f"アクセル操作あり ({D['gas'][i]:.2f})" + ("、この間 ACC の減速指令は 0" if D["cmd"][i] > -0.01 else ""))
        tag_tx.set_text("\n".join(tags)); tag_tx.set_visible(bool(tags))
        # 段階
        for j, c in enumerate(chips):
            on = j == k
            c.set_color("white" if on else (NAVY if j < k else MUTED)); c.get_bbox_patch().set_facecolor(SC[j] if on else "white")
            c.get_bbox_patch().set_edgecolor(SC[j] if on else "#C9D3DF")
        big.set_text(f"{'①②③④'[k]} {ST[k]['title']}"); big.set_color(col); sub.set_text(SUB[k])
        # ゲージ
        vv = dict(req=np.nan_to_num(D["a_req"][i]), cmd=-np.nan_to_num(D["cmd"][i]), act=np.nan_to_num(D["a_act"][i]))
        for key, v_ in vv.items():
            v_ = min(max(float(v_), 0.0), 9.0) + 0.0
            base_c = {"req": BLUE, "cmd": BLUE if D["acc"][i] > 0.5 else "#C9D3DF", "act": ORANGE if eb else NAVY}[key]
            if key == "cmd" and v_ >= cap - 1e-6:
                base_c = RED
            G[key].set_width(min(v_, cap) if key == "req" else v_); G[key].set_facecolor(base_c)
            ov = max(v_ - cap, 0) if key == "req" else 0
            G[key + "o"].set_width(ov)
            G[key + "t"].set_text("解除" if key == "cmd" and D["acc"][i] < 0.5 else f"{v_:.1f}"); G[key + "t"].set_color(RED if ov > 0 else NAVY)
        ov = vv["req"] - cap
        over_tx.set_text(f"必要な減速が上限を {ov:+.1f} m/s² 超過" if ov > 0 and tt < t_st[3] + 0.5 else ""); over_tx.set_visible(ov > 0 and tt < t_st[3] + 0.5)
        man = eb
        bx[0].set_facecolor("#E9ECF1" if man or D["acc"][i] < 0.5 else BLUE); bxt[0].set_color(MUTED if man or D["acc"][i] < 0.5 else "white")
        bx[1].set_facecolor(ORANGE if man else "#E9ECF1"); bxt[1].set_color("white" if man else MUTED)
        Pg.update(tt); cur.set_xdata([tt, tt])
        clock.set_text(f"t = {tt:+.2f} s  (0 = ACC の解除)")
        card.set_visible(end); big.set_visible(not end); sub.set_visible(not end)
        if end:
            card.set_text(f"必要な減速は最大 {vals['a_req_max']:.1f} m/s²  >  ACC の指令の上限 {cap:.1f} m/s²\n"
                          f"運転者のブレーキで、実際の減速は最大 {vals['a_act_max_after_brake']:.1f} m/s²\n"
                          f"車間は {hi:+.1f} s までに 約 {vals['d_min_valid_after_release_m']:.0f} m まで縮んだ (TTC の最小 {vals['ttc_min']:.1f} s)")

    # 再生の時刻の並び (区間ごとの速さ・止め)
    fps = V["fps"]; frames = [(lo, 1.0, False)] * int(ec["hold_start_s"] * fps)
    held = set()
    for a, b, sp in ec["speed_segments"]:
        n = int(round((b - a) / sp * fps))
        for f in range(n):
            tt = a + f / fps * sp
            for k in ec["hold_stages"]:
                if k not in held and tt >= t_st[k - 1]:
                    held.add(k); frames += [(t_st[k - 1], sp, False)] * int(ec["hold_at_stage_s"] * fps)
            frames.append((tt, sp, False))
    frames += [(hi, 1.0, True)] * int(ec["hold_end_s"] * fps)
    W, H = (int(v * V["dpi"]) for v in V["size_in"])
    path = out / "acc_limit_v2.mp4"
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)], stdin=subprocess.PIPE)
    snap_t = [-3.0, -1.0, -0.3, 0.6, 2.0]; snaps = {}
    for tt, sp, end in frames:
        draw(tt, end); slow.set_text(f"スロー ×{sp:g}" if sp < 1 and not end else ""); slow.set_visible(sp < 1 and not end)
        fig.canvas.draw(); ff.stdin.write(fig.canvas.buffer_rgba().tobytes())
        for ts in snap_t:
            if ts not in snaps and tt >= ts:
                snaps[ts] = np.asarray(fig.canvas.buffer_rgba()).copy()
    snaps["end"] = np.asarray(fig.canvas.buffer_rgba()).copy()
    ff.stdin.close(); ff.wait()
    if ff.returncode:
        raise SystemExit("ffmpeg が失敗した")
    plt.close(fig)
    for k_, im in snaps.items():
        name = "end" if k_ == "end" else f"{k_:+.1f}".replace("+", "p").replace("-", "m")
        plt.imsave(out / f"frame_{name}.png", im)
    vals.update(n_frames=len(frames), duration_s=round(len(frames) / fps, 2), stage_subtitles=SUB)
    json.dump(vals, open(out / "acc_limit_v2_values.json", "w"), ensure_ascii=False, indent=1)
    return vals


# ---------------------------------------------------------------- 5 枚目 (2 回目の作り直し): 減速の 3 本の線と、ACC の解除・ブレーキの開始
def pedal_icon(ax, pressed_frac, on):
    """ブレーキペダルの絵 (模式、横から見た形)。ax は縦横比 1 の 0〜1 の枠。pressed_frac 0〜1 で前に倒す。描いた部品を返す"""
    from matplotlib.patches import Polygon, Circle
    px, py, L = 0.30, 0.92, 0.62
    a = np.deg2rad(12 + 38 * pressed_frac)                     # 鉛直からの角度 (前 = 右へ倒れる)
    ex, ey = px + L * np.sin(a), py - L * np.cos(a)
    arm = ax.plot([px, ex], [py, ey], color=NAVY, lw=5, solid_capstyle="round")[0]
    ux, uy = np.cos(a), np.sin(a); hw, ht = 0.17, 0.05          # パッドの向き (腕に直交)
    pad = Polygon(np.array([[ex - ux * hw - np.sin(a) * 0, ey - uy * hw], [ex + ux * hw, ey + uy * hw],
                            [ex + ux * hw + np.sin(a) * ht, ey + uy * hw - np.cos(a) * ht], [ex - ux * hw + np.sin(a) * ht, ey - uy * hw - np.cos(a) * ht]]),
                  fc=ORANGE if on else STEEL, ec="none"); ax.add_patch(pad)
    piv = Circle((px, py), 0.045, fc=NAVY); ax.add_patch(piv)
    return [arm, pad, piv]


def video_acc_limit_v3(cfg, ec, out):
    from matplotlib.patches import Polygon, Circle
    D, r, cap = load_acc_limit(ec, extra=(ec["brake_pos_signal"],)); V = cfg["video"]; lo, hi = ec["window_s"]; t = D["t"]; vw = ec["view"]; P = Persp(vw)
    bpos = np.nan_to_num(D[ec["brake_pos_signal"]]); bmax = float(bpos.max())
    ST = ec["stages"]; t_st = [s["t"] for s in ST]; SC = [BLUE, ORANGE, RED, NAVY]
    tcap = float(t[np.argmax(D["cmd"] <= -cap + 1e-6)]); tb = float(t[np.argmax(D["brk"] > 0.5)]); toff = float(t[np.argmax(D["acc"] < 0.5)])
    tover = float(t[np.argmax(D["a_req"] > cap)])
    ok = ~D["jump"].astype(bool) & np.isfinite(D["d"])
    ia = int(np.nanargmax(np.where(t >= tb, D["a_act"], np.nan)))
    vals = dict(row=int(r.name), seg=r.seg, v0_kmh=float(r.v0_kmh), window_s=[lo, hi], stage_start_s=t_st, t_cmd_reaches_cap_s=tcap,
                t_req_exceeds_cap_s=tover, t_acc_off_s=toff, t_brake_s=tb, a_req_max=float(np.nanmax(D["a_req"])),
                a_act_max_after_brake=float(D["a_act"][ia]), t_a_act_max_s=float(t[ia]), lead_decel_max=float(np.nanmax(D["b"])), ttc_min=float(np.nanmin(D["ttc"])),
                d_min_valid_after_release_m=float(np.nanmin(D["d"][(t >= 0) & ok])), cmd_min=float(np.nanmin(D["cmd"])),
                brake_pos_max_raw=bmax, brake_pos_max_raw_before_brake=float(bpos[t < tb].max()),
                lead_jump_in_window=bool(D["jump"].any()), speed_segments=ec["speed_segments"])
    i0 = lambda tt: int(np.clip(np.searchsorted(t, tt - 1e-9), 0, len(t) - 1))
    s1, s2 = i0(t_st[0]), i0(t_st[1]); w3 = (t >= t_st[2]) & (t < t_st[3])
    SUB = [f"自車 {D['v'][s1] * 3.6:.0f} km/h で、前の遅い車 ({D['vl'][s1] * 3.6:.0f} km/h) に近づく。ACC が緩やかに減速",
           f"車間 {D['d'][s2]:.0f} m の先行車が減速。ACC は減速を強め、{tcap:+.1f} s に上限 {cap:.1f} m/s² に",
           f"必要な減速 {np.nanmin(D['a_req'][w3]):.1f}〜{np.nanmax(D['a_req'][w3]):.1f} m/s² に対し、ACC は {cap:.1f} m/s² まで",
           f"{toff:.2f} s に ACC が解除、{tb:+.2f} s に運転者がブレーキを踏み始める"]
    # 減速の線 (ACC の指令は作動中だけ)
    cmd_line = np.where(D["acc"] > 0.5, -D["cmd"], np.nan)

    fig = plt.figure(figsize=V["size_in"], dpi=V["dpi"])
    fig.text(0.012, 0.962, "実測データから描いた場面 ― ACC だけでは減速が足りず、運転者がブレーキで介入 (commaCarSegments、Prius、縦の制御は openpilot)",
             fontsize=12.5, weight="bold", color=NAVY)
    fig.text(0.012, 0.014, "車間・速度・減速・ペダル・時刻は CAN とレーダーの実測。道路・車の形は模式で、奥行きは遠くほど縮めて描く。先行車のブレーキ灯は相対速度から出した減速の目安。"
             "映像は無い", fontsize=8.6, color=MUTED)
    # ---- 左: 走行場面
    ax = fig.add_axes([0.0, 0.045, 0.60, 0.885]); W2 = 0.60 * V["size_in"][0] / (0.885 * V["size_in"][1]) / 2
    ax.set_xlim(-W2, W2); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(Rectangle((-W2, P.hor), 2 * W2, 1 - P.hor, fc="#DCE8F5", zorder=0))
    ax.add_patch(Rectangle((-W2, 0), 2 * W2, P.hor, fc="#B9C7A5", zorder=0))
    lw_ = vw["lane_w_m"]; edges = [-1.5 * lw_, -0.5 * lw_, 0.5 * lw_, 1.5 * lw_]; zz = np.r_[0.5, np.geomspace(1, vw["z_max_m"], 60)]
    xl, yl = P(edges[0] - 0.8, zz); xr, yr = P(edges[-1] + 0.8, zz)
    ax.add_patch(Polygon(np.c_[np.r_[xl, xr[::-1]], np.r_[yl, yr[::-1]]], fc="#8C939C", zorder=1))
    for e in (edges[0], edges[-1]):
        x_, y_ = P(e, zz); ax.plot(x_, y_, color="white", lw=2.2, zorder=2)
    gap_poly = Polygon(np.zeros((4, 2)), fc=RED, alpha=0.35, zorder=2.5, lw=0); ax.add_patch(gap_poly)
    dash_polys = [Polygon(np.zeros((4, 2)), fc="white", zorder=2, lw=0) for _ in range(2 * int(vw["z_max_m"] / vw["dash_period_m"] + 2))]
    for pp in dash_polys:
        ax.add_patch(pp)
    posts = [ax.plot([], [], color="#5A6270", lw=1.5, zorder=2)[0] for _ in range(2 * int(vw["z_max_m"] / vw["post_period_m"] + 2))]
    car_art = {"lead": [], "ego": []}
    for key in car_art:
        for _ in range(11):
            pg = Polygon(np.zeros((4, 2)), lw=0); ax.add_patch(pg); car_art[key].append(pg)
    glow2 = Circle((0, 0), 0.0, fc="#FF3030", alpha=0.0, zorder=19); ax.add_patch(glow2)
    lead_tx = ax.text(0, 0, "", ha="center", va="bottom", fontsize=13, weight="bold", color=NAVY, zorder=30,
                      bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    lead_dec = ax.text(0, 0, "", ha="center", va="bottom", fontsize=13, weight="bold", color=RED, zorder=30)
    gap_tx = ax.text(0, 0, "", ha="left", va="center", fontsize=19, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=STEEL, lw=1, alpha=0.92))
    ego_tx = ax.text(-W2 + 0.03, 0.235, "", ha="left", va="center", fontsize=15, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    mode_tx = ax.text(-W2 + 0.03, 0.12, "", ha="left", va="center", fontsize=17, weight="bold", color="white", zorder=30,
                      bbox=dict(boxstyle="round,pad=0.35", fc=BLUE, ec="none"))
    tag_tx = ax.text(W2 - 0.02, 0.03, "", ha="right", va="bottom", fontsize=11, color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.25", fc="#FFF4E0", ec=ORANGE, lw=0.8))
    pop = ax.text(0.0, 0.715, "", ha="center", va="center", fontsize=23, weight="bold", color="white", zorder=45,
                  bbox=dict(boxstyle="round,pad=0.45", fc=NAVY, ec="white", lw=2))
    chips = []
    for k in range(4):
        c = ax.text(-W2 + 0.12 + k * 0.215, 0.955, ST[k]["chip"], fontsize=11, weight="bold", va="center", ha="center", color=MUTED, zorder=30,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C9D3DF", lw=0.8))
        chips.append(c)
    big = ax.text(-W2 + 0.03, 0.875, "", fontsize=25, weight="bold", color=NAVY, va="center", zorder=30)
    sub = ax.text(-W2 + 0.035, 0.80, "", fontsize=12.5, color=NAVY, va="center", zorder=30)
    card = ax.text(0, 0.80, "", ha="center", va="center", fontsize=14.5, color=NAVY, linespacing=1.7, zorder=40, visible=False,
                   bbox=dict(boxstyle="round,pad=0.6", fc="white", ec=NAVY, lw=1.5, alpha=0.96))
    # ---- 右上: 減速の 3 本の線
    clock = fig.text(0.625, 0.895, "", fontsize=13.5, weight="bold", color=NAVY)
    slow = fig.text(0.988, 0.895, "", fontsize=12.5, weight="bold", color="white", ha="right", bbox=dict(boxstyle="round,pad=0.25", fc=ORANGE, ec="none"))
    ag = fig.add_axes([0.655, 0.34, 0.33, 0.50])
    ag.set_xlim(lo, hi); ag.set_ylim(-0.5, 10.5); ag.grid(alpha=0.25); ag.tick_params(labelsize=9)
    ag.set_ylabel("減速 [m/s²]", fontsize=10); ag.set_xlabel("ACC の解除からの時間 [s]", fontsize=9.5)
    ag.set_title("減速の比べ", fontsize=12.5, weight="bold", color=NAVY, loc="left")
    ag.axhline(cap, color="#555555", ls="--", lw=1.6, zorder=3)
    ag.text(lo + 0.08, cap + 0.2, f"ACC の減速の上限 {cap:.1f} (観測)", fontsize=9.5, color="#444444", va="bottom", zorder=6)
    l_req, = ag.plot([], [], color=RED, lw=2.6, zorder=5); l_cmd, = ag.plot([], [], color=BLUE, lw=2.4, zorder=5); l_act, = ag.plot([], [], color="black", lw=2.0, zorder=5)
    for y_, txt, c_ in ((9.9, "━ 必要な減速", RED), (9.0, "━ ACC の減速指令", BLUE), (8.1, "━ 実際の減速", "black")):
        ag.text(lo + 0.08, y_, txt, fontsize=10, color=c_, weight="bold", va="center", zorder=6,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
    over_fill = [None]
    over_lab = ag.text(tover - 0.08, 7.0, "必要な減速が\nACC の上限を超過 →", fontsize=10, color=RED, weight="bold", va="center", ha="right", visible=False, zorder=6)
    v_off = ag.axvline(toff, color=BLUE, lw=1.8, visible=False, zorder=4)
    v_brk = ag.axvline(tb, color=ORANGE, lw=1.8, visible=False, zorder=4)
    t_off = ag.text(toff - 0.06, 3.0, f"ACC 解除\n{toff:.2f} s", fontsize=9.5, color=BLUE, weight="bold", ha="right", va="top", visible=False, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    t_brk = ag.text(tb + 0.06, 1.0, f"ブレーキ開始\n{tb:+.2f} s", fontsize=9.5, color=ORANGE, weight="bold", ha="left", va="bottom", visible=False, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    act_lab = ag.text(t[ia] - 0.12, D["a_act"][ia], f"運転者のブレーキで\n最大 {D['a_act'][ia]:.1f}", fontsize=9.5, color="black", weight="bold",
                      ha="right", va="center", visible=False, zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    cur = ag.axvline(lo, color=NAVY, lw=1, ls=":", zorder=4)
    # ---- 右下: ACC とブレーキの 2 つのイベント、ペダル
    ap = fig.add_axes([0.625, 0.045, 0.365, 0.215]); ap.set_xlim(0, 1); ap.set_ylim(0, 1); ap.axis("off")
    lamp = {}
    for key, x_, lab in (("acc", 0.0, "ACC"), ("brk", 0.0, "ブレーキ")):
        pass
    box_acc = FancyBboxPatch((0.0, 0.56), 0.40, 0.36, boxstyle="round,pad=0,rounding_size=0.04", fc=BLUE, ec="none"); ap.add_patch(box_acc)
    tx_acc = ap.text(0.20, 0.74, "", ha="center", va="center", fontsize=12.5, weight="bold", color="white", linespacing=1.3)
    box_brk = FancyBboxPatch((0.0, 0.08), 0.40, 0.36, boxstyle="round,pad=0,rounding_size=0.04", fc="#E9ECF1", ec="none"); ap.add_patch(box_brk)
    tx_brk = ap.text(0.20, 0.26, "", ha="center", va="center", fontsize=12.5, weight="bold", color=MUTED, linespacing=1.3)
    ap.text(0.45, 0.97, "ペダル (模式)", fontsize=10.5, weight="bold", color=NAVY, va="top")
    ped = [None]
    apd = fig.add_axes([0.625 + 0.365 * 0.45, 0.045, 0.365 * 0.25, 0.215 * 0.82]); apd.set_xlim(0, 1); apd.set_ylim(0, 1); apd.set_aspect("equal", adjustable="datalim"); apd.axis("off")
    apd.plot([0.05, 1.0], [0.08, 0.08], color=STEEL, lw=2)
    ap.text(0.72, 0.97, "踏み込み (相対値)", fontsize=10, color=NAVY, va="top")
    ap.add_patch(Rectangle((0.76, 0.08), 0.09, 0.72, fc="#E9ECF1", ec=STEEL, lw=0.8))
    bar = Rectangle((0.76, 0.08), 0.09, 0.0, fc=ORANGE); ap.add_patch(bar)
    bar_tx = ap.text(0.87, 0.12, "", fontsize=12, weight="bold", color=ORANGE, va="bottom")

    def stage_of(tt):
        return max(k for k in range(4) if tt >= t_st[k] - 1e-9)

    def draw(tt, end=False):
        i = i0(tt); k = stage_of(tt); col = SC[k]
        x0 = D["x"][i]; per = vw["dash_period_m"]; ph = -(x0 % per); n = 0
        for j in range(int(vw["z_max_m"] / per) + 2):
            za = P.z0 - 10 + ph + j * per; zb = za + vw["dash_len_m"]
            for e in (edges[1], edges[2]):
                if n < len(dash_polys):
                    if zb > 0.5:
                        za_ = max(za, 0.5); dash_polys[n].set_xy(np.array([P(e - .08, za_), P(e + .08, za_), P(e + .08, zb), P(e - .08, zb)]))
                        dash_polys[n].set_visible(True)
                    else:
                        dash_polys[n].set_visible(False)
                    n += 1
        pp = vw["post_period_m"]; ph2 = -(x0 % pp); m_ = 0
        for j in range(int(vw["z_max_m"] / pp) + 2):
            z = P.z0 - 5 + ph2 + j * pp
            for e in (edges[0] - 1.6, edges[-1] + 1.6):
                if m_ < len(posts):
                    if z > 1:
                        (xa, ya), (xb, yb) = P(e, z, 0), P(e, z, 1.1); posts[m_].set_data([xa, xb], [ya, yb])
                    else:
                        posts[m_].set_data([], [])
                    m_ += 1
        d = D["d"][i]; has = np.isfinite(d); zl = P.z0 + vw["car_len_m"] + (d if has else 0)
        lb = has and np.nan_to_num(D["b"][i]) >= ec["lead_brake_light_mps2"]; eb = D["brk"][i] > 0.5
        for key, zr, body, brake, vis, base in (("lead", zl, "#8E9AAB", lb, has, 10), ("ego", P.z0, BLUE if D["acc"][i] > 0.5 else "#2F5597", eb, True, 20)):
            for pg, (xy, c, dz) in zip(car_art[key], car_polys(P, zr, 0.0, vw, body, brake)):
                pg.set_xy(xy); pg.set_facecolor(c); pg.set_zorder(base + dz); pg.set_visible(vis)
                pg.set_alpha(0.55 if key == "lead" and D["jump"][i] else 1.0)
        if lb:
            (xa, ya) = P(0, zl, .7); glow2.center = (xa, ya); glow2.set_radius(P.f * 1.1 / P.ze(zl)); glow2.set_alpha(0.18)
        else:
            glow2.set_alpha(0.0)
        gap_poly.set_visible(has); gap_tx.set_visible(has); lead_tx.set_visible(has); lead_dec.set_visible(has)
        if has:
            za, zb = P.z0 + vw["car_len_m"], zl
            gap_poly.set_xy(np.array([P(-1.2, za), P(1.2, za), P(1.2, zb), P(-1.2, zb)]))
            ttc = D["ttc"][i]; c1, c2 = ec["ttc_colors_s"]
            gap_poly.set_facecolor(RED if np.isfinite(ttc) and ttc < c2 else (ORANGE if np.isfinite(ttc) and ttc < c1 else SKY))
            gx, gy = P(1.9, za + 0.5 * (zb - za)); gap_tx.set_position((gx + 0.02, gy))
            gap_tx.set_text(f"車間 {d:.0f} m\n速度差 {(D['v'][i] - D['vl'][i]) * 3.6:.0f} km/h")
            lx, ly = P(0, zl + vw["car_len_m"] * 0.5, 1.6); lead_tx.set_position((lx, ly + 0.012)); lead_tx.set_text(f"先行車 {D['vl'][i] * 3.6:.0f} km/h")
            lead_dec.set_position((lx, ly + 0.065)); bb = D["b"][i]
            lead_dec.set_text(f"減速中 {bb:.1f} m/s²" if np.isfinite(bb) and bb >= ec["lead_brake_light_mps2"] else "")
        ego_tx.set_text(f"自車 {D['v'][i] * 3.6:.0f} km/h")
        if eb:
            mode_tx.set_text("運転者のブレーキ"); mode_tx.get_bbox_patch().set_facecolor(ORANGE)
        elif D["acc"][i] > 0.5:
            mode_tx.set_text("ACC 作動中"); mode_tx.get_bbox_patch().set_facecolor(BLUE)
        else:
            mode_tx.set_text("ACC 解除"); mode_tx.get_bbox_patch().set_facecolor(STEEL)
        tags = []
        if D["jump"][i] and has:
            tags.append("先行車の検出が切り替わり中 (距離は保持・切替の値)")
        if D["gas"][i] >= ec["gas_tag_min"] and not eb:
            tags.append(f"アクセル操作あり ({D['gas'][i]:.2f})" + ("、この間 ACC の減速指令は 0" if D["cmd"][i] > -0.01 else ""))
        tag_tx.set_text("\n".join(tags)); tag_tx.set_visible(bool(tags))
        # イベントの大きな表示 (ACC の解除とブレーキの開始は別に出す)
        pw = ec["popup_s"]
        if tb <= tt < tb + pw and not end:
            pop.set_text(f"運転者がブレーキを踏み始めた  ({tb:+.2f} s)"); pop.get_bbox_patch().set_facecolor(ORANGE); pop.set_visible(True)
        elif toff <= tt < tb and not end:
            pop.set_text(f"ACC が解除された  ({toff:.2f} s)"); pop.get_bbox_patch().set_facecolor(BLUE); pop.set_visible(True)
        elif tover <= tt < tover + pw and not end:
            pop.set_text("必要な減速 > ACC の上限"); pop.get_bbox_patch().set_facecolor(RED); pop.set_visible(True)
        else:
            pop.set_visible(False)
        for j, c in enumerate(chips):
            on = j == k
            c.set_color("white" if on else (NAVY if j < k else MUTED)); c.get_bbox_patch().set_facecolor(SC[j] if on else "white")
            c.get_bbox_patch().set_edgecolor(SC[j] if on else "#C9D3DF")
        big.set_text(f"{'①②③④'[k]} {ST[k]['title']}"); big.set_color(col); sub.set_text(SUB[k])
        big.set_visible(not end); sub.set_visible(not end); card.set_visible(end)
        # 減速の線 (再生の時刻まで)
        w = t <= tt + 1e-9
        l_req.set_data(t[w], D["a_req"][w]); l_cmd.set_data(t[w], cmd_line[w]); l_act.set_data(t[w], D["a_act"][w])
        if over_fill[0] is not None:
            over_fill[0].remove()
        ww = w & (D["a_req"] > cap)
        over_fill[0] = ag.fill_between(t, 0, 1, where=ww, color=RED, alpha=0.13, lw=0, transform=ag.get_xaxis_transform(), zorder=1)
        over_lab.set_visible(tt >= tover)
        v_off.set_visible(tt >= toff); t_off.set_visible(tt >= toff); v_brk.set_visible(tt >= tb); t_brk.set_visible(tt >= tb)
        act_lab.set_visible(tt >= t[ia]); cur.set_xdata([tt, tt])
        clock.set_text(f"t = {tt:+.2f} s  (0 = ACC の解除)")
        # ACC とブレーキの状態、ペダル
        if D["acc"][i] > 0.5:
            box_acc.set_facecolor(BLUE); tx_acc.set_color("white"); tx_acc.set_text("ACC\n作動中")
        else:
            box_acc.set_facecolor("#E9ECF1"); tx_acc.set_color(BLUE); tx_acc.set_text(f"ACC 解除\n{toff:.2f} s")
        if eb:
            box_brk.set_facecolor(ORANGE); tx_brk.set_color("white"); tx_brk.set_text(f"ブレーキ ON\n{tb:+.2f} s から")
        else:
            box_brk.set_facecolor("#E9ECF1"); tx_brk.set_color(MUTED); tx_brk.set_text("ブレーキ\nなし")
        frac = min(bpos[i] / bmax, 1.0) if eb else 0.0
        if ped[0]:
            for a_ in ped[0]:
                a_.remove()
        ped[0] = pedal_icon(apd, frac, eb)
        bar.set_height(0.72 * min(bpos[i] / bmax, 1.0)); bar.set_facecolor(ORANGE if eb else "#B8C2CF")
        bar_tx.set_text(f"{bpos[i] / bmax * 100:.0f} %" if eb else ""); bar_tx.set_y(min(0.10 + 0.72 * min(bpos[i] / bmax, 1.0), 0.72))
        if end:
            card.set_text(f"必要な減速は最大 {vals['a_req_max']:.1f} m/s²、ACC の減速の上限は {cap:.1f} m/s²\n"
                          f"ACC の解除 ({toff:.2f} s) の直後に運転者がブレーキ ({tb:+.2f} s)\n"
                          f"実際の減速は最大 {vals['a_act_max_after_brake']:.1f} m/s²。車間は {hi:+.1f} s までに約 {vals['d_min_valid_after_release_m']:.0f} m に")

    fps = V["fps"]; frames = [(lo, 1.0, False)] * int(ec["hold_start_s"] * fps)
    holds = sorted({t_st[2], toff, tb}); held = set()
    for a, b, sp in ec["speed_segments"]:
        n = int(round((b - a) / sp * fps))
        for f in range(n):
            tt = a + f / fps * sp
            for th in holds:
                if th not in held and tt >= th - 1e-9:
                    held.add(th); frames += [(th, sp, False)] * int(ec["hold_event_s"] * fps)
            frames.append((tt, sp, False))
    frames += [(hi, 1.0, True)] * int(ec["hold_end_s"] * fps)
    W, H = (int(v * V["dpi"]) for v in V["size_in"])
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out / "acc_limit_v3.mp4")], stdin=subprocess.PIPE)
    snap_t = [-3.0, -0.9, -0.4, 0.0, 0.05, 0.6, 2.2]; snaps = {}
    for tt, sp, end in frames:
        draw(tt, end); slow.set_text(f"スロー ×{sp:g}" if sp < 1 and not end else ""); slow.set_visible(sp < 1 and not end)
        fig.canvas.draw(); ff.stdin.write(fig.canvas.buffer_rgba().tobytes())
        for ts in snap_t:
            if ts not in snaps and tt >= ts - 1e-9:
                snaps[ts] = np.asarray(fig.canvas.buffer_rgba()).copy()
    snaps["end"] = np.asarray(fig.canvas.buffer_rgba()).copy()
    ff.stdin.close(); ff.wait()
    if ff.returncode:
        raise SystemExit("ffmpeg が失敗した")
    plt.close(fig)
    for k_, im in snaps.items():
        plt.imsave(out / ("frame_end.png" if k_ == "end" else f"frame_{k_:+.2f}.png".replace("+", "p").replace("-", "m")), im)
    vals.update(n_frames=len(frames), duration_s=round(len(frames) / fps, 2), stage_subtitles=SUB)
    json.dump(vals, open(out / "acc_limit_v3_values.json", "w"), ensure_ascii=False, indent=1)
    return vals


# ---------------------------------------------------------------- 5 枚目 (3 回目): 足とペダル、運転者が補った区間の強調
def foot_pedal(ax, frac, on, touching):
    """運転者の足とブレーキペダル (模式、横から見た 2D。右が車の前)。ax は縦横比 1 の枠 (x −0.1〜1.3、y 0〜1.05)。
    frac 0〜1 でペダルを前に倒し、足の裏の指の付け根がペダルに乗る位置に足を置く。touching でないときは足を後ろに離し、つま先を上げる。描いた部品を返す"""
    from matplotlib.patches import Polygon, Circle
    arts = []; floor = 0.06; Lb = 0.45
    px, py, L = 1.00, 0.88, 0.56
    a = np.deg2rad(-20 + 28 * frac)                                   # 鉛直からの角度 (負 = 運転者の側)
    ex, ey = px + L * np.sin(a), py - L * np.cos(a)                   # パッドの中心
    pc = ORANGE if on else STEEL
    arts.append(ax.plot([px, ex], [py, ey], color=pc, lw=6, solid_capstyle="round", zorder=3)[0])
    ux, uy = np.cos(a), np.sin(a); nx_, ny_ = -np.sin(a), np.cos(a)   # パッドの厚みの向きと、腕の向き
    hw, ht = 0.13, 0.045
    pad = Polygon(np.array([[ex - ux * ht + nx_ * hw, ey - uy * ht + ny_ * hw], [ex + ux * ht + nx_ * hw, ey + uy * ht + ny_ * hw],
                            [ex + ux * ht - nx_ * hw, ey + uy * ht - ny_ * hw], [ex - ux * ht - nx_ * hw, ey - uy * ht - ny_ * hw]]),
                  fc=pc, ec="white", lw=1, zorder=4)
    ax.add_patch(pad); arts.append(pad)
    arts.append(Circle((px, py), 0.035, fc=NAVY, zorder=5)); ax.add_patch(arts[-1])
    # 足: かかとを床に置き、指の付け根 (かかとから Lb) をパッドの手前の面に合わせる
    bx, by = ex - ux * (ht + 0.005), ey - uy * (ht + 0.005)
    phi = np.arcsin(np.clip((by - floor) / Lb, -1, 1)); hx = bx - Lb * np.cos(phi)
    if not touching:
        hx -= 0.16; phi += np.deg2rad(10)
    c, s = np.cos(phi), np.sin(phi)
    T = lambda u, v: (hx + u * c - v * s, floor + u * s + v * c)
    ankle = T(0.07, 0.22); kn = np.deg2rad(128); knee = (ankle[0] + 0.85 * np.cos(kn), ankle[1] + 0.85 * np.sin(kn))
    arts.append(ax.plot([ankle[0], knee[0]], [ankle[1], knee[1]], color="#5B6B82", lw=17, solid_capstyle="butt", zorder=5)[0])   # すね (ズボン)
    shoe = Polygon(np.array([T(*q) for q in ((-0.07, 0.03), (0.0, 0.0), (Lb + 0.07, 0.0), (Lb + 0.11, 0.04), (Lb + 0.06, 0.09),
                                             (Lb * 0.55, 0.13), (0.17, 0.23), (0.0, 0.26), (-0.08, 0.14))]),
                   fc="#2E333D", ec="white", lw=1, zorder=6)
    ax.add_patch(shoe); arts.append(shoe)
    return arts


def video_acc_limit_v4(cfg, ec, out):
    from matplotlib.patches import Polygon, Circle
    D, r, cap = load_acc_limit(ec, extra=(ec["brake_pos_signal"],)); V = cfg["video"]; lo, hi = ec["window_s"]; t = D["t"]; vw = ec["view"]; P = SV.Persp(vw)
    bpos = np.nan_to_num(D[ec["brake_pos_signal"]]); bmax = float(bpos.max())
    ST = ec["stages"]; t_st = [s["t"] for s in ST]; SC = [BLUE, ORANGE, RED, NAVY]
    tcap = float(t[np.argmax(D["cmd"] <= -cap + 1e-6)]); tb = float(t[np.argmax(D["brk"] > 0.5)]); toff = float(t[np.argmax(D["acc"] < 0.5)])
    tover = float(t[np.argmax(D["a_req"] > cap)])
    ok = ~D["jump"].astype(bool) & np.isfinite(D["d"])
    ia = int(np.nanargmax(np.where(t >= tb, D["a_act"], np.nan)))
    aft = t >= tb
    t_act_cap = float(t[np.argmax(aft & (D["a_act"] > cap))])                                    # 実減速度が ACC の上限を超えた
    t_act_req = float(t[np.argmax(aft & (D["a_act"] > D["a_req"]))])                             # 実減速度が必要減速度を上回った
    sup = aft & (D["a_act"] > D["a_req"])
    vals = dict(row=int(r.name), seg=r.seg, v0_kmh=float(r.v0_kmh), window_s=[lo, hi], stage_start_s=t_st, t_cmd_reaches_cap_s=tcap,
                t_req_exceeds_cap_s=tover, t_acc_off_s=toff, t_brake_s=tb, a_req_max=float(np.nanmax(D["a_req"])),
                a_act_max_after_brake=float(D["a_act"][ia]), t_a_act_max_s=float(t[ia]), lead_decel_max=float(np.nanmax(D["b"])), ttc_min=float(np.nanmin(D["ttc"])),
                d_min_valid_after_release_m=float(np.nanmin(D["d"][(t >= 0) & ok])), cmd_min=float(np.nanmin(D["cmd"])),
                t_act_exceeds_cap_s=t_act_cap, t_act_exceeds_req_s=t_act_req, brake_pos_max_raw=bmax, brake_pos_max_raw_before_brake=float(bpos[t < tb].max()),
                lead_jump_in_window=bool(D["jump"].any()), speed_segments=ec["speed_segments"])
    i0 = lambda tt: int(np.clip(np.searchsorted(t, tt - 1e-9), 0, len(t) - 1))
    s1, s2 = i0(t_st[0]), i0(t_st[1]); w3 = (t >= t_st[2]) & (t < t_st[3])
    SUB = [f"自車 {D['v'][s1] * 3.6:.0f} km/h で、前の遅い車 ({D['vl'][s1] * 3.6:.0f} km/h) に近づく。ACC が緩やかに減速",
           f"車間 {D['d'][s2]:.0f} m の先行車が減速。ACC は減速度の指令を強め、{tcap:+.1f} s に上限 {cap:.1f} m/s² に",
           f"必要減速度 {np.nanmin(D['a_req'][w3]):.1f}〜{np.nanmax(D['a_req'][w3]):.1f} m/s² に対し、ACC の指令は {cap:.1f} m/s² まで",
           f"観測: {toff:.2f} s に ACC 解除、{tb:+.2f} s にブレーキの信号 (解除の原因は記録からは特定できない)",
           f"運転者のブレーキで、実減速度が ACC の上限 {cap:.1f} m/s² を超える",
           f"運転者のブレーキで、実減速度が必要減速度も上回る ({t_act_req:+.2f} s〜)"]
    # 減速の線 (ACC の指令は作動中だけ)
    cmd_line = np.where(D["acc"] > 0.5, -D["cmd"], np.nan)

    fig = plt.figure(figsize=V["size_in"], dpi=V["dpi"])
    L = SV.StoryLayout(fig, V["size_in"], THEME, "実測データから描いた場面 ― ACC だけでは制動が足りず、運転者のブレーキが補った (commaCarSegments、Prius、縦の制御は openpilot)",
                       "車間・速度・減速度・ペダル・時刻は CAN とレーダーの実測。道路・車の形は模式で、奥行きは遠くほど縮めて描く。先行車のブレーキ灯は相対速度から出した減速度の目安。足とペダルの絵は模式。"
                       "映像は無い", [s_["chip"] for s_ in ST], SC, P.hor)
    ax, W2 = L.ax, L.W2
    lw_ = vw["lane_w_m"]; edges = [-1.5 * lw_, -0.5 * lw_, 0.5 * lw_, 1.5 * lw_]; zz = np.r_[0.5, np.geomspace(1, vw["z_max_m"], 60)]
    xl, yl = P(edges[0] - 0.8, zz); xr, yr = P(edges[-1] + 0.8, zz)
    ax.add_patch(Polygon(np.c_[np.r_[xl, xr[::-1]], np.r_[yl, yr[::-1]]], fc="#8C939C", zorder=1))
    for e in (edges[0], edges[-1]):
        x_, y_ = P(e, zz); ax.plot(x_, y_, color="white", lw=2.2, zorder=2)
    gap_poly = Polygon(np.zeros((4, 2)), fc=RED, alpha=0.35, zorder=2.5, lw=0); ax.add_patch(gap_poly)
    dash_polys = [Polygon(np.zeros((4, 2)), fc="white", zorder=2, lw=0) for _ in range(2 * int(vw["z_max_m"] / vw["dash_period_m"] + 2))]
    for pp in dash_polys:
        ax.add_patch(pp)
    posts = [ax.plot([], [], color="#5A6270", lw=1.5, zorder=2)[0] for _ in range(2 * int(vw["z_max_m"] / vw["post_period_m"] + 2))]
    car_art = {"lead": SV.CarArt(ax), "ego": SV.CarArt(ax)}
    glow2 = Circle((0, 0), 0.0, fc="#FF3030", alpha=0.0, zorder=19); ax.add_patch(glow2)
    lead_tx = ax.text(0, 0, "", ha="center", va="bottom", fontsize=13, weight="bold", color=NAVY, zorder=30,
                      bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    lead_dec = ax.text(0, 0, "", ha="center", va="bottom", fontsize=13, weight="bold", color=RED, zorder=30)
    gap_tx = ax.text(0, 0, "", ha="left", va="center", fontsize=19, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=STEEL, lw=1, alpha=0.92))
    ego_tx = ax.text(-W2 + 0.03, 0.235, "", ha="left", va="center", fontsize=15, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    mode_tx = ax.text(-W2 + 0.03, 0.12, "", ha="left", va="center", fontsize=17, weight="bold", color="white", zorder=30,
                      bbox=dict(boxstyle="round,pad=0.35", fc=BLUE, ec="none"))
    tag_tx = ax.text(W2 - 0.02, 0.03, "", ha="right", va="bottom", fontsize=11, color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.25", fc="#FFF4E0", ec=ORANGE, lw=0.8))
    # ---- 右上: 減速の 3 本の線
    ag = fig.add_axes([0.655, 0.34, 0.33, 0.50])
    ag.set_xlim(lo, hi); ag.set_ylim(-0.5, 10.5); ag.grid(alpha=0.25); ag.tick_params(labelsize=9)
    ag.set_ylabel("減速度 [m/s²]", fontsize=10); ag.set_xlabel("ACC の解除からの時間 [s]", fontsize=9.5)
    ag.set_title("減速度の比べ", fontsize=12.5, weight="bold", color=NAVY, loc="left")
    ag.axhline(cap, color="#555555", ls="--", lw=1.6, zorder=3)
    ag.text(lo + 0.08, cap + 0.2, f"ACC の減速度指令の上限 {cap:.1f} (観測)", fontsize=9.5, color="#444444", va="bottom", zorder=6)
    l_req, = ag.plot([], [], color=RED, lw=2.6, zorder=5); l_cmd, = ag.plot([], [], color=BLUE, lw=2.4, zorder=5); l_act, = ag.plot([], [], color="black", lw=2.0, zorder=5)
    for y_, txt, c_ in ((9.9, "━ 必要減速度", RED), (9.0, "━ ACC の減速度指令", BLUE), (8.1, "━ 実減速度", "black")):
        ag.text(lo + 0.08, y_, txt, fontsize=10, color=c_, weight="bold", va="center", zorder=6,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
    over_fill = [None]
    over_lab = ag.text(tover - 0.08, 7.0, "必要減速度が\nACC の上限を超過 →", fontsize=10, color=RED, weight="bold", va="center", ha="right", visible=False, zorder=6)
    v_off = ag.axvline(toff, color=BLUE, lw=1.8, visible=False, zorder=4)
    v_brk = ag.axvline(tb, color=ORANGE, lw=1.8, visible=False, zorder=4)
    t_off = ag.text(toff - 0.06, 3.0, f"ACC 解除\n{toff:.2f} s", fontsize=9.5, color=BLUE, weight="bold", ha="right", va="top", visible=False, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    t_brk = ag.text(tb + 0.06, 1.0, f"ブレーキ開始\n{tb:+.2f} s", fontsize=9.5, color=ORANGE, weight="bold", ha="left", va="bottom", visible=False, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    act_lab = ag.text(t[ia] - 0.12, D["a_act"][ia], f"運転者のブレーキで\n最大 {D['a_act'][ia]:.1f}", fontsize=9.5, color="black", weight="bold",
                      ha="right", va="center", visible=False, zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    cur = ag.axvline(lo, color=NAVY, lw=1, ls=":", zorder=4)
    sup_fill = [None]
    sup_lab = ag.text(hi - 0.05, 10.3, "運転者のブレーキで\n必要減速度を上回る", fontsize=10, color=ORANGE, weight="bold", ha="right", va="top",
                      visible=False, zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    m_cap, = ag.plot([t_act_cap], [cap], "o", ms=9, mfc="white", mec="black", mew=2, zorder=7, visible=False)
    m_req, = ag.plot([t_act_req], [D["a_act"][i0(t_act_req)]], "o", ms=9, mfc=ORANGE, mec="black", mew=2, zorder=7, visible=False)
    # ---- 右下: ACC とブレーキの 2 つのイベント、ペダル
    ap = fig.add_axes([0.625, 0.045, 0.365, 0.215]); ap.set_xlim(0, 1); ap.set_ylim(0, 1); ap.axis("off")
    box_acc = FancyBboxPatch((0.0, 0.56), 0.40, 0.36, boxstyle="round,pad=0,rounding_size=0.04", fc=BLUE, ec="none"); ap.add_patch(box_acc)
    tx_acc = ap.text(0.20, 0.74, "", ha="center", va="center", fontsize=12.5, weight="bold", color="white", linespacing=1.3)
    box_brk = FancyBboxPatch((0.0, 0.08), 0.40, 0.36, boxstyle="round,pad=0,rounding_size=0.04", fc="#E9ECF1", ec="none"); ap.add_patch(box_brk)
    tx_brk = ap.text(0.20, 0.26, "", ha="center", va="center", fontsize=12.5, weight="bold", color=MUTED, linespacing=1.3)
    ap.text(0.43, 0.97, "足とペダル (模式)", fontsize=10.5, weight="bold", color=NAVY, va="top")
    ped = [None]
    apd = fig.add_axes([0.625 + 0.365 * 0.42, 0.040, 0.365 * 0.33, 0.215 * 0.86]); apd.set_xlim(-0.1, 1.3); apd.set_ylim(0, 1.05); apd.set_aspect("equal", adjustable="box"); apd.axis("off")
    apd.plot([-0.1, 1.3], [0.06, 0.06], color=STEEL, lw=2)
    ap.text(0.80, 0.97, "ペダル変位の信号", fontsize=9.5, color=NAVY, va="top", weight="bold")
    ap.text(0.80, 0.84, "(生の値・単位不明)", fontsize=8.5, color=MUTED, va="top")
    ap.add_patch(Rectangle((0.81, 0.08), 0.07, 0.62, fc="#E9ECF1", ec=STEEL, lw=0.8))
    bar = Rectangle((0.81, 0.08), 0.07, 0.0, fc=ORANGE); ap.add_patch(bar)
    bar_tx = ap.text(0.90, 0.12, "", fontsize=12, weight="bold", color=ORANGE, va="bottom")

    def stage_of(tt):
        return max(k for k in range(4) if tt >= t_st[k] - 1e-9)

    def draw(tt, end=False):
        i = i0(tt); k = stage_of(tt); col = SC[k]
        x0 = D["x"][i]; per = vw["dash_period_m"]; ph = -(x0 % per); n = 0
        for j in range(int(vw["z_max_m"] / per) + 2):
            za = P.z0 - 10 + ph + j * per; zb = za + vw["dash_len_m"]
            for e in (edges[1], edges[2]):
                if n < len(dash_polys):
                    if zb > 0.5:
                        za_ = max(za, 0.5); dash_polys[n].set_xy(np.array([P(e - .08, za_), P(e + .08, za_), P(e + .08, zb), P(e - .08, zb)]))
                        dash_polys[n].set_visible(True)
                    else:
                        dash_polys[n].set_visible(False)
                    n += 1
        pp = vw["post_period_m"]; ph2 = -(x0 % pp); m_ = 0
        for j in range(int(vw["z_max_m"] / pp) + 2):
            z = P.z0 - 5 + ph2 + j * pp
            for e in (edges[0] - 1.6, edges[-1] + 1.6):
                if m_ < len(posts):
                    if z > 1:
                        (xa, ya), (xb, yb) = P(e, z, 0), P(e, z, 1.1); posts[m_].set_data([xa, xb], [ya, yb])
                    else:
                        posts[m_].set_data([], [])
                    m_ += 1
        d = D["d"][i]; has = np.isfinite(d); zl = P.z0 + vw["car_len_m"] + (d if has else 0)
        lb = has and np.nan_to_num(D["b"][i]) >= ec["lead_brake_light_mps2"]; eb = D["brk"][i] > 0.5
        for key, zr, body, brake, vis, base in (("lead", zl, "#8E9AAB", lb, has, 10), ("ego", P.z0, BLUE if D["acc"][i] > 0.5 else "#2F5597", eb, True, 20)):
            car_art[key].update(SV.car_polys(P, zr, 0.0, vw, body, brake), base, vis, 0.55 if key == "lead" and D["jump"][i] else 1.0)
        if lb:
            (xa, ya) = P(0, zl, .7); glow2.center = (xa, ya); glow2.set_radius(P.f * 1.1 / P.ze(zl)); glow2.set_alpha(0.18)
        else:
            glow2.set_alpha(0.0)
        gap_poly.set_visible(has); gap_tx.set_visible(has); lead_tx.set_visible(has); lead_dec.set_visible(has)
        if has:
            za, zb = P.z0 + vw["car_len_m"], zl
            gap_poly.set_xy(np.array([P(-1.2, za), P(1.2, za), P(1.2, zb), P(-1.2, zb)]))
            ttc = D["ttc"][i]; c1, c2 = ec["ttc_colors_s"]
            gap_poly.set_facecolor(RED if np.isfinite(ttc) and ttc < c2 else (ORANGE if np.isfinite(ttc) and ttc < c1 else SKY))
            gx, gy = P(1.9, za + 0.5 * (zb - za)); gap_tx.set_position((gx + 0.02, gy))
            gap_tx.set_text(f"車間 {d:.0f} m\n速度差 {(D['v'][i] - D['vl'][i]) * 3.6:.0f} km/h")
            lx, ly = P(0, zl + vw["car_len_m"] * 0.5, 1.6); lead_tx.set_position((lx, ly + 0.012)); lead_tx.set_text(f"先行車 {D['vl'][i] * 3.6:.0f} km/h")
            lead_dec.set_position((lx, ly + 0.065)); bb = D["b"][i]
            lead_dec.set_text(f"減速中 {bb:.1f} m/s²" if np.isfinite(bb) and bb >= ec["lead_brake_light_mps2"] else "")
        ego_tx.set_text(f"自車 {D['v'][i] * 3.6:.0f} km/h")
        if eb:
            mode_tx.set_text("運転者のブレーキ"); mode_tx.get_bbox_patch().set_facecolor(ORANGE)
        elif D["acc"][i] > 0.5:
            mode_tx.set_text("ACC 作動中"); mode_tx.get_bbox_patch().set_facecolor(BLUE)
        else:
            mode_tx.set_text("ACC 解除"); mode_tx.get_bbox_patch().set_facecolor(STEEL)
        tags = []
        if D["jump"][i] and has:
            tags.append("先行車の検出が切り替わり中 (距離は保持・切替の値)")
        if D["gas"][i] >= ec["gas_tag_min"] and not eb:
            tags.append(f"アクセル操作あり ({D['gas'][i]:.2f})" + ("、この間 ACC の減速指令は 0" if D["cmd"][i] > -0.01 else ""))
        tag_tx.set_text("\n".join(tags)); tag_tx.set_visible(bool(tags))
        # イベントの大きな表示 (ACC の解除とブレーキの開始は別に出す)
        pw = ec["popup_s"]
        if t_act_req <= tt < t_act_req + pw and not end:
            L.popup("実減速度が必要減速度を上回った", ORANGE)
        elif t_act_cap <= tt < t_act_cap + pw and not end:
            L.popup(f"実減速度が ACC の上限 {cap:.1f} を超えた", ORANGE)
        elif tb <= tt < tb + pw and not end:
            L.popup(f"運転者がブレーキを踏み始めた  ({tb:+.2f} s)", ORANGE)
        elif toff <= tt < tb and not end:
            L.popup(f"ACC が解除された  ({toff:.2f} s)", BLUE)
        elif tover <= tt < tover + pw and not end:
            L.popup("必要減速度 > ACC の上限", RED)
        else:
            L.popup()
        L.stage(k, f"{'①②③④'[k]} {ST[k]['title']}", SUB[5] if tt >= t_act_req else (SUB[4] if tt >= t_act_cap else SUB[k]), end)
        # 減速の線 (再生の時刻まで)
        w = t <= tt + 1e-9
        l_req.set_data(t[w], D["a_req"][w]); l_cmd.set_data(t[w], cmd_line[w]); l_act.set_data(t[w], D["a_act"][w])
        if over_fill[0] is not None:
            over_fill[0].remove()
        ww = w & (D["a_req"] > cap)
        over_fill[0] = ag.fill_between(t, 0, 1, where=ww, color=RED, alpha=0.13, lw=0, transform=ag.get_xaxis_transform(), zorder=1)
        over_lab.set_visible(tt >= tover)
        v_off.set_visible(tt >= toff); t_off.set_visible(tt >= toff); v_brk.set_visible(tt >= tb); t_brk.set_visible(tt >= tb)
        act_lab.set_visible(tt >= t[ia]); cur.set_xdata([tt, tt])
        if sup_fill[0] is not None:
            sup_fill[0].remove()
        sup_fill[0] = ag.fill_between(t, D["a_req"], D["a_act"], where=sup & w, color=ORANGE, alpha=0.45, lw=0, zorder=4.5, interpolate=True)
        sup_lab.set_visible(tt >= t_act_req); m_cap.set_visible(tt >= t_act_cap); m_req.set_visible(tt >= t_act_req)
        L.clock.set_text(f"t = {tt:+.2f} s  (0 = ACC の解除)")
        # ACC とブレーキの状態、ペダル
        if D["acc"][i] > 0.5:
            box_acc.set_facecolor(BLUE); tx_acc.set_color("white"); tx_acc.set_text("ACC\n作動中")
        else:
            box_acc.set_facecolor("#E9ECF1"); tx_acc.set_color(BLUE); tx_acc.set_text(f"ACC 解除\n{toff:.2f} s")
        if eb:
            box_brk.set_facecolor(ORANGE); tx_brk.set_color("white"); tx_brk.set_text(f"ブレーキ ON\n{tb:+.2f} s から")
        else:
            box_brk.set_facecolor("#E9ECF1"); tx_brk.set_color(MUTED); tx_brk.set_text("ブレーキ\nなし")
        frac = min(bpos[i] / bmax, 1.0) if eb else 0.0
        if ped[0]:
            for a_ in ped[0]:
                a_.remove()
        ped[0] = foot_pedal(apd, frac, eb, eb)
        bar.set_height(0.62 * min(bpos[i] / bmax, 1.0)); bar.set_facecolor(ORANGE if eb else "#B8C2CF")
        bar_tx.set_text(f"{bpos[i]:.0f}" if eb else ""); bar_tx.set_y(min(0.10 + 0.62 * min(bpos[i] / bmax, 1.0), 0.62))
        if end:
            L.end_card("ACC では不足していた制動を、運転者のブレーキが補った",
                       f"観測: 必要減速度は最大 {vals['a_req_max']:.1f} m/s²、ACC の減速度指令は上限 {cap:.1f} m/s² で頭打ち\n"
                       f"観測: ブレーキ後の実減速度は最大 {vals['a_act_max_after_brake']:.1f} m/s²、{t_act_req:+.2f} s に必要減速度を上回る\n"
                       f"未確定: ACC の解除 ({toff:.2f} s) とブレーキ ({tb:+.2f} s) の差は記録の 1 刻み。解除の原因は特定できない")

    frames = SV.frame_schedule(V["fps"], lo, hi, ec["speed_segments"], {t_st[2], toff, tb, t_act_cap, t_act_req}, ec["hold_event_s"],
                               ec["hold_start_s"], ec["hold_end_s"])
    snaps = SV.encode_frames(fig, frames, draw, L.speed, V, out / "acc_limit_v4.mp4", [-3.0, -0.4, 0.05, t_act_cap, t_act_req, 2.2])
    plt.close(fig)
    for k_, im in snaps.items():
        plt.imsave(out / SV.snap_name(k_), im)
    vals.update(n_frames=len(frames), duration_s=round(len(frames) / V["fps"], 2), stage_subtitles=SUB)
    json.dump(vals, open(out / "acc_limit_v4_values.json", "w"), ensure_ascii=False, indent=1)
    return vals


# ---------------------------------------------------------------- 4 枚目 (作り直し): 5 枚目と同じ画面の構成。操舵指令の飽和と、CAN と整合する想定リスク場面

def video_acc_limit_v5(cfg, ec, out):
    """acc_limit_v4 から: ポップアップと途中の静止をやめ、文字を減らした版 (4・6 枚目と同じ方針)。場面・数値は v4 と同じ"""
    from matplotlib.patches import Polygon, Circle
    D, r, cap = load_acc_limit(ec, extra=(ec["brake_pos_signal"],)); V = {**cfg["video"], **ec.get("encode", {})}; lo, hi = ec["window_s"]; t = D["t"]; vw = ec["view"]; P = SV.Persp(vw)
    bpos = np.nan_to_num(D[ec["brake_pos_signal"]]); bmax = float(bpos.max())
    ST = ec["stages"]; t_st = [s["t"] for s in ST]; SC = [BLUE, ORANGE, RED, NAVY]
    tcap = float(t[np.argmax(D["cmd"] <= -cap + 1e-6)]); tb = float(t[np.argmax(D["brk"] > 0.5)]); toff = float(t[np.argmax(D["acc"] < 0.5)])
    tover = float(t[np.argmax(D["a_req"] > cap)])
    ok = ~D["jump"].astype(bool) & np.isfinite(D["d"])
    ia = int(np.nanargmax(np.where(t >= tb, D["a_act"], np.nan)))
    aft = t >= tb
    t_act_cap = float(t[np.argmax(aft & (D["a_act"] > cap))])                                    # 実減速度が ACC の上限を超えた
    t_act_req = float(t[np.argmax(aft & (D["a_act"] > D["a_req"]))])                             # 実減速度が必要減速度を上回った
    sup = aft & (D["a_act"] > D["a_req"])
    vals = dict(row=int(r.name), seg=r.seg, v0_kmh=float(r.v0_kmh), window_s=[lo, hi], stage_start_s=t_st, t_cmd_reaches_cap_s=tcap,
                t_req_exceeds_cap_s=tover, t_acc_off_s=toff, t_brake_s=tb, a_req_max=float(np.nanmax(D["a_req"])),
                a_act_max_after_brake=float(D["a_act"][ia]), t_a_act_max_s=float(t[ia]), lead_decel_max=float(np.nanmax(D["b"])), ttc_min=float(np.nanmin(D["ttc"])),
                d_min_valid_after_release_m=float(np.nanmin(D["d"][(t >= 0) & ok])), cmd_min=float(np.nanmin(D["cmd"])),
                t_act_exceeds_cap_s=t_act_cap, t_act_exceeds_req_s=t_act_req, brake_pos_max_raw=bmax, brake_pos_max_raw_before_brake=float(bpos[t < tb].max()),
                lead_jump_in_window=bool(D["jump"].any()), speed_segments=ec["speed_segments"])
    i0 = lambda tt: int(np.clip(np.searchsorted(t, tt - 1e-9), 0, len(t) - 1))
    s1, s2 = i0(t_st[0]), i0(t_st[1]); w3 = (t >= t_st[2]) & (t < t_st[3])
    SUB = [f"前の遅い車 ({D['vl'][s1] * 3.6:.0f} km/h) に近づき、ACC が緩やかに減速",
           f"先行車が減速し、ACC の減速度の指令が上限 {cap:.1f} m/s² に届く",
           "",
           "",
           "実減速度が ACC の上限を超える",
           "実減速度が必要減速度も上回る"]
    # 減速の線 (ACC の指令は作動中だけ)
    cmd_line = np.where(D["acc"] > 0.5, -D["cmd"], np.nan)

    fig = plt.figure(figsize=V["size_in"], dpi=V["dpi"])
    L = SV.StoryLayout(fig, V["size_in"], THEME, "ACC だけでは制動が足りず、運転者のブレーキが補った場面 (commaCarSegments、Prius、縦の制御は openpilot)",
                       "数値・グラフは CAN とレーダーの実測。道路・車・足とペダルは模式。先行車のブレーキ灯は相対速度から出した目安", [s_["chip"] for s_ in ST], SC, P.hor)
    ax, W2 = L.ax, L.W2
    lw_ = vw["lane_w_m"]; edges = [-1.5 * lw_, -0.5 * lw_, 0.5 * lw_, 1.5 * lw_]; zz = np.r_[0.5, np.geomspace(1, vw["z_max_m"], 60)]
    xl, yl = P(edges[0] - 0.8, zz); xr, yr = P(edges[-1] + 0.8, zz)
    ax.add_patch(Polygon(np.c_[np.r_[xl, xr[::-1]], np.r_[yl, yr[::-1]]], fc="#8C939C", zorder=1))
    for e in (edges[0], edges[-1]):
        x_, y_ = P(e, zz); ax.plot(x_, y_, color="white", lw=2.2, zorder=2)
    gap_poly = Polygon(np.zeros((4, 2)), fc=RED, alpha=0.35, zorder=2.5, lw=0); ax.add_patch(gap_poly)
    dash_polys = [Polygon(np.zeros((4, 2)), fc="white", zorder=2, lw=0) for _ in range(2 * int(vw["z_max_m"] / vw["dash_period_m"] + 2))]
    for pp in dash_polys:
        ax.add_patch(pp)
    posts = [ax.plot([], [], color="#5A6270", lw=1.5, zorder=2)[0] for _ in range(2 * int(vw["z_max_m"] / vw["post_period_m"] + 2))]
    car_art = {"lead": SV.CarArt(ax), "ego": SV.CarArt(ax)}
    glow2 = Circle((0, 0), 0.0, fc="#FF3030", alpha=0.0, zorder=19); ax.add_patch(glow2)
    lead_tx = ax.text(0, 0, "", ha="center", va="bottom", fontsize=13, weight="bold", color=NAVY, zorder=30,
                      bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    lead_dec = ax.text(0, 0, "", ha="center", va="bottom", fontsize=13, weight="bold", color=RED, zorder=30)
    gap_tx = ax.text(0, 0, "", ha="left", va="center", fontsize=19, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=STEEL, lw=1, alpha=0.92))
    ego_tx = ax.text(-W2 + 0.03, 0.235, "", ha="left", va="center", fontsize=15, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    mode_tx = ax.text(-W2 + 0.03, 0.12, "", ha="left", va="center", fontsize=17, weight="bold", color="white", zorder=30,
                      bbox=dict(boxstyle="round,pad=0.35", fc=BLUE, ec="none"))
    tag_tx = ax.text(W2 - 0.02, 0.03, "", ha="right", va="bottom", fontsize=11, color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.25", fc="#FFF4E0", ec=ORANGE, lw=0.8))
    # ---- 右上: 減速の 3 本の線
    ag = fig.add_axes([0.655, 0.34, 0.33, 0.50])
    ag.set_xlim(lo, hi); ag.set_ylim(-0.5, 10.5); ag.grid(alpha=0.25); ag.tick_params(labelsize=9)
    ag.set_ylabel("減速度 [m/s²]", fontsize=10); ag.set_xlabel("ACC の解除からの時間 [s]", fontsize=9.5)
    ag.set_title("減速度の比べ", fontsize=12.5, weight="bold", color=NAVY, loc="left")
    ag.axhline(cap, color="#555555", ls="--", lw=1.6, zorder=3)
    ag.text(lo + 0.08, cap + 0.2, f"ACC の減速度指令の上限 {cap:.1f}", fontsize=9.5, color="#444444", va="bottom", zorder=6)
    l_req, = ag.plot([], [], color=RED, lw=2.6, zorder=5); l_cmd, = ag.plot([], [], color=BLUE, lw=2.4, zorder=5); l_act, = ag.plot([], [], color="black", lw=2.0, zorder=5)
    for y_, txt, c_ in ((9.9, "━ 必要減速度", RED), (9.0, "━ ACC の減速度指令", BLUE), (8.1, "━ 実減速度", "black")):
        ag.text(lo + 0.08, y_, txt, fontsize=10, color=c_, weight="bold", va="center", zorder=6,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
    over_fill = [None]
    over_lab = ag.text(tover - 0.08, 7.0, "必要減速度が\nACC の上限を超過 →", fontsize=10, color=RED, weight="bold", va="center", ha="right", visible=False, zorder=6)
    v_off = ag.axvline(toff, color=BLUE, lw=1.8, visible=False, zorder=4)
    v_brk = ag.axvline(tb, color=ORANGE, lw=1.8, visible=False, zorder=4)
    t_off = ag.text(toff - 0.06, 3.0, f"ACC 解除\n{toff:.2f} s", fontsize=9.5, color=BLUE, weight="bold", ha="right", va="top", visible=False, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    t_brk = ag.text(tb + 0.06, 1.0, f"ブレーキ開始\n{tb:+.2f} s", fontsize=9.5, color=ORANGE, weight="bold", ha="left", va="bottom", visible=False, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    act_lab = ag.text(t[ia] - 0.12, D["a_act"][ia], f"最大 {D['a_act'][ia]:.1f}", fontsize=9.5, color="black", weight="bold",
                      ha="right", va="center", visible=False, zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    cur = ag.axvline(lo, color=NAVY, lw=1, ls=":", zorder=4)
    sup_fill = [None]
    sup_lab = ag.text(hi - 0.05, 10.3, "運転者のブレーキで\n必要減速度を上回る", fontsize=10, color=ORANGE, weight="bold", ha="right", va="top",
                      visible=False, zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    m_cap, = ag.plot([t_act_cap], [cap], "o", ms=9, mfc="white", mec="black", mew=2, zorder=7, visible=False)
    m_req, = ag.plot([t_act_req], [D["a_act"][i0(t_act_req)]], "o", ms=9, mfc=ORANGE, mec="black", mew=2, zorder=7, visible=False)
    # ---- 右下: ACC とブレーキの 2 つのイベント、ペダル
    ap = fig.add_axes([0.625, 0.045, 0.365, 0.215]); ap.set_xlim(0, 1); ap.set_ylim(0, 1); ap.axis("off")
    box_acc = FancyBboxPatch((0.0, 0.56), 0.40, 0.36, boxstyle="round,pad=0,rounding_size=0.04", fc=BLUE, ec="none"); ap.add_patch(box_acc)
    tx_acc = ap.text(0.20, 0.74, "", ha="center", va="center", fontsize=12.5, weight="bold", color="white", linespacing=1.3)
    box_brk = FancyBboxPatch((0.0, 0.08), 0.40, 0.36, boxstyle="round,pad=0,rounding_size=0.04", fc="#E9ECF1", ec="none"); ap.add_patch(box_brk)
    tx_brk = ap.text(0.20, 0.26, "", ha="center", va="center", fontsize=12.5, weight="bold", color=MUTED, linespacing=1.3)
    ap.text(0.43, 0.97, "足とペダル (模式)", fontsize=10.5, weight="bold", color=NAVY, va="top")
    ped = [None]
    apd = fig.add_axes([0.625 + 0.365 * 0.42, 0.040, 0.365 * 0.33, 0.215 * 0.86]); apd.set_xlim(-0.1, 1.3); apd.set_ylim(0, 1.05); apd.set_aspect("equal", adjustable="box"); apd.axis("off")
    apd.plot([-0.1, 1.3], [0.06, 0.06], color=STEEL, lw=2)
    ap.text(0.80, 0.97, "ペダルの信号", fontsize=9.5, color=NAVY, va="top", weight="bold")
    ap.text(0.80, 0.84, "(生の値・単位不明)", fontsize=8.5, color=MUTED, va="top")
    ap.add_patch(Rectangle((0.81, 0.08), 0.07, 0.62, fc="#E9ECF1", ec=STEEL, lw=0.8))
    bar = Rectangle((0.81, 0.08), 0.07, 0.0, fc=ORANGE); ap.add_patch(bar)
    bar_tx = ap.text(0.90, 0.12, "", fontsize=12, weight="bold", color=ORANGE, va="bottom")

    def stage_of(tt):
        return max(k for k in range(4) if tt >= t_st[k] - 1e-9)

    def draw(tt, end=False):
        i = i0(tt); k = stage_of(tt); col = SC[k]
        x0 = D["x"][i]; per = vw["dash_period_m"]; ph = -(x0 % per); n = 0
        for j in range(int(vw["z_max_m"] / per) + 2):
            za = P.z0 - 10 + ph + j * per; zb = za + vw["dash_len_m"]
            for e in (edges[1], edges[2]):
                if n < len(dash_polys):
                    if zb > 0.5:
                        za_ = max(za, 0.5); dash_polys[n].set_xy(np.array([P(e - .08, za_), P(e + .08, za_), P(e + .08, zb), P(e - .08, zb)]))
                        dash_polys[n].set_visible(True)
                    else:
                        dash_polys[n].set_visible(False)
                    n += 1
        pp = vw["post_period_m"]; ph2 = -(x0 % pp); m_ = 0
        for j in range(int(vw["z_max_m"] / pp) + 2):
            z = P.z0 - 5 + ph2 + j * pp
            for e in (edges[0] - 1.6, edges[-1] + 1.6):
                if m_ < len(posts):
                    if z > 1:
                        (xa, ya), (xb, yb) = P(e, z, 0), P(e, z, 1.1); posts[m_].set_data([xa, xb], [ya, yb])
                    else:
                        posts[m_].set_data([], [])
                    m_ += 1
        d = D["d"][i]; has = np.isfinite(d); zl = P.z0 + vw["car_len_m"] + (d if has else 0)
        lb = has and np.nan_to_num(D["b"][i]) >= ec["lead_brake_light_mps2"]; eb = D["brk"][i] > 0.5
        for key, zr, body, brake, vis, base in (("lead", zl, "#8E9AAB", lb, has, 10), ("ego", P.z0, BLUE if D["acc"][i] > 0.5 else "#2F5597", eb, True, 20)):
            car_art[key].update(SV.car_polys(P, zr, 0.0, vw, body, brake), base, vis, 0.55 if key == "lead" and D["jump"][i] else 1.0)
        if lb:
            (xa, ya) = P(0, zl, .7); glow2.center = (xa, ya); glow2.set_radius(P.f * 1.1 / P.ze(zl)); glow2.set_alpha(0.18)
        else:
            glow2.set_alpha(0.0)
        gap_poly.set_visible(has); gap_tx.set_visible(has); lead_tx.set_visible(has); lead_dec.set_visible(has)
        if has:
            za, zb = P.z0 + vw["car_len_m"], zl
            gap_poly.set_xy(np.array([P(-1.2, za), P(1.2, za), P(1.2, zb), P(-1.2, zb)]))
            ttc = D["ttc"][i]; c1, c2 = ec["ttc_colors_s"]
            gap_poly.set_facecolor(RED if np.isfinite(ttc) and ttc < c2 else (ORANGE if np.isfinite(ttc) and ttc < c1 else SKY))
            gx, gy = P(1.9, za + 0.5 * (zb - za)); gap_tx.set_position((gx + 0.02, gy))
            gap_tx.set_text(f"車間 {d:.0f} m\n速度差 {(D['v'][i] - D['vl'][i]) * 3.6:.0f} km/h")
            lx, ly = P(0, zl + vw["car_len_m"] * 0.5, 1.6); lead_tx.set_position((lx, ly + 0.012)); lead_tx.set_text(f"先行車 {D['vl'][i] * 3.6:.0f} km/h")
            lead_dec.set_position((lx, ly + 0.065)); bb = D["b"][i]
            lead_dec.set_text(f"減速中 {bb:.1f} m/s²" if np.isfinite(bb) and bb >= ec["lead_brake_light_mps2"] else "")
        ego_tx.set_text(f"自車 {D['v'][i] * 3.6:.0f} km/h")
        if eb:
            mode_tx.set_text("運転者のブレーキ"); mode_tx.get_bbox_patch().set_facecolor(ORANGE)
        elif D["acc"][i] > 0.5:
            mode_tx.set_text("ACC 作動中"); mode_tx.get_bbox_patch().set_facecolor(BLUE)
        else:
            mode_tx.set_text("ACC 解除"); mode_tx.get_bbox_patch().set_facecolor(STEEL)
        tags = []
        if D["jump"][i] and has:
            tags.append("先行車の検出が切り替わり中")
        if D["gas"][i] >= ec["gas_tag_min"] and not eb:
            tags.append("アクセル操作あり")
        tag_tx.set_text("\n".join(tags)); tag_tx.set_visible(bool(tags))
        L.popup()                                               # ポップアップは出さない (段階の見出しとグラフで示す)
        L.stage(k, f"{'①②③④'[k]} {ST[k]['title']}", SUB[5] if tt >= t_act_req else (SUB[4] if tt >= t_act_cap else SUB[k]), end)
        # 減速の線 (再生の時刻まで)
        w = t <= tt + 1e-9
        l_req.set_data(t[w], D["a_req"][w]); l_cmd.set_data(t[w], cmd_line[w]); l_act.set_data(t[w], D["a_act"][w])
        if over_fill[0] is not None:
            over_fill[0].remove()
        ww = w & (D["a_req"] > cap)
        over_fill[0] = ag.fill_between(t, 0, 1, where=ww, color=RED, alpha=0.13, lw=0, transform=ag.get_xaxis_transform(), zorder=1)
        over_lab.set_visible(tt >= tover)
        v_off.set_visible(tt >= toff); t_off.set_visible(tt >= toff); v_brk.set_visible(tt >= tb); t_brk.set_visible(tt >= tb)
        act_lab.set_visible(tt >= t[ia]); cur.set_xdata([tt, tt])
        if sup_fill[0] is not None:
            sup_fill[0].remove()
        sup_fill[0] = ag.fill_between(t, D["a_req"], D["a_act"], where=sup & w, color=ORANGE, alpha=0.45, lw=0, zorder=4.5, interpolate=True)
        sup_lab.set_visible(False); m_cap.set_visible(tt >= t_act_cap); m_req.set_visible(tt >= t_act_req)
        L.clock.set_text(f"t = {tt:+.2f} s")
        # ACC とブレーキの状態、ペダル
        if D["acc"][i] > 0.5:
            box_acc.set_facecolor(BLUE); tx_acc.set_color("white"); tx_acc.set_text("ACC\n作動中")
        else:
            box_acc.set_facecolor("#E9ECF1"); tx_acc.set_color(BLUE); tx_acc.set_text("ACC\n解除")
        if eb:
            box_brk.set_facecolor(ORANGE); tx_brk.set_color("white"); tx_brk.set_text("ブレーキ\nON")
        else:
            box_brk.set_facecolor("#E9ECF1"); tx_brk.set_color(MUTED); tx_brk.set_text("ブレーキ\nなし")
        frac = min(bpos[i] / bmax, 1.0) if eb else 0.0
        if ped[0]:
            for a_ in ped[0]:
                a_.remove()
        ped[0] = foot_pedal(apd, frac, eb, eb)
        bar.set_height(0.62 * min(bpos[i] / bmax, 1.0)); bar.set_facecolor(ORANGE if eb else "#B8C2CF")
        bar_tx.set_text(f"{bpos[i]:.0f}" if eb else ""); bar_tx.set_y(min(0.10 + 0.62 * min(bpos[i] / bmax, 1.0), 0.62))
        if end:
            L.end_card("ACC では不足していた制動を、運転者のブレーキが補った" if ec.get("end_head", True) else "",
                       f"必要減速度は最大 {vals['a_req_max']:.1f} m/s²、ACC の減速度指令は上限 {cap:.1f} m/s² で頭打ち\n"
                       f"ブレーキ後の実減速度は最大 {vals['a_act_max_after_brake']:.1f} m/s² で、必要減速度を上回った\n"
                       f"ACC の解除の原因は記録から特定できない")
            if not ec.get("end_head", True):                      # 終わりも段階 ④ の見出しを残し、まとめの見出しは出さない (acc_limit_v6)
                L.card.set_visible(False); L.big.set_visible(True); L.sub.set_visible(False)

    frames = SV.frame_schedule(V["fps"], lo, hi, ec["speed_segments"], {}, 0.0, ec["hold_start_s"], ec["hold_end_s"])   # 途中では止めない
    snaps = SV.encode_frames(fig, frames, draw, L.speed, V, out / f"{ec.get('out_name', 'acc_limit_v5')}.mp4", [-3.0, -0.4, 0.05, t_act_cap, t_act_req, 2.2])
    plt.close(fig)
    for k_, im in snaps.items():
        plt.imsave(out / SV.snap_name(k_), im)
    vals.update(n_frames=len(frames), duration_s=round(len(frames) / V["fps"], 2), stage_subtitles=SUB)
    json.dump(vals, open(out / f"{ec.get('out_name', 'acc_limit_v5')}_values.json", "w"), ensure_ascii=False, indent=1)
    return vals


# ---------------------------------------------------------------- 4 枚目 (作り直し): 5 枚目と同じ画面の構成。操舵指令の飽和と、CAN と整合する想定リスク場面

def steer_risk_model(D, s0, s1, rk, x):
    """想定リスク場面の計算 (道路の形は仮定)。
    車: 観測の車速と |ヨーレート| の時系列のまま (左カーブとして描く。向きの左右は未確認)。
    道路: 飽和の始まりまでは車の軌道と同じ (車は車線の中央、初期の誤差 0 は楽観側の仮定)。飽和の間だけ曲率が (1 + x) 倍。
    戻り値: 弧長の格子 sg、観測の軌道 (xo, yo, po)、仮定の道路の中心 (xh, yh, ph)、車の弧長 sv (時刻ごと)、偏差 e (sg、外側 +)"""
    t, dt = D["t"], D["dt"]; v = np.nan_to_num(D["speed_kmh"]) / 3.6; r = np.deg2rad(np.abs(np.nan_to_num(D["yaw"])))
    n = max(1, int(round(rk["kappa_smooth_s"] / dt)))
    k = np.convolve(r / np.maximum(v, 1.0), np.ones(n) / n, mode="same")
    sv = np.r_[0.0, np.cumsum(v[:-1] * dt)]
    sg = np.arange(-80.0, sv[-1] + 450.0, 0.5)
    ko = np.interp(sg, sv, k)                                     # 窓の外は端の値のまま
    ss0, ss1 = np.interp([s0, s1], t, sv)
    kh = ko * (1 + x * ((sg >= ss0) & (sg < ss1)))
    xo, yo, po = SV.path_from_curvature(sg, ko); xh, yh, ph = SV.path_from_curvature(sg, kh)
    e = -((xo - xh) * -np.sin(ph) + (yo - yh) * np.cos(ph))      # 仮定の道路の中心から右 (= 左カーブの外側) を +
    return dict(sg=sg, xo=xo, yo=yo, po=po, xh=xh, yh=yh, ph=ph, sv=sv, e=e, ss0=ss0, ss1=ss1, k=k, v=v)


def steering_wheel(ax, ang_deg, color):
    """ステアリングの絵 (模式)。ang_deg だけ反時計回りに回す。描いた部品を返す"""
    from matplotlib.patches import Circle, Wedge
    arts = [Circle((0, 0), 1.0, fc="none", ec=color, lw=9), Circle((0, 0), 0.22, fc=color, ec="none")]
    for a in arts:
        ax.add_patch(a)
    for base in (180, 0, 270):
        a = np.deg2rad(base + ang_deg); arts.append(ax.plot([0.22 * np.cos(a), 0.95 * np.cos(a)], [0.22 * np.sin(a), 0.95 * np.sin(a)], color=color, lw=6)[0])
    m = Wedge((0, 0), 1.06, 90 + ang_deg - 7, 90 + ang_deg + 7, width=0.14, fc=ORANGE, ec="none"); ax.add_patch(m); arts.append(m)
    return arts


def video_steer_sat_v2(cfg, ec, out):
    from matplotlib.patches import Polygon
    D = load_steer_sat(ec, extra=tuple(ec["extra_signals"])); V = cfg["video"]; lo, hi = ec["window_s"]; t = D["t"]; vw = ec["view"]; P = SV.Persp(vw)
    rk = ec["risk"]; lim = D["lim"]; s0, s1 = sat_run(D); dur = s1 - s0
    cmd = np.abs(D["steer_cmd_tx"]); ay = np.abs(D["ay"]); ang = np.abs(D["angle_37"]); drv = np.abs(D["drv_torque"])
    pre = (t < s0) & (cmd < ec["stage2_cmd_abs"]); t2 = float(t[np.where(pre)[0][-1]] + D["dt"])
    t4 = s0 + ec["risk_start_after_sat_s"]
    margin = (rk["lane_w_m"] - rk["car_w_m"]) / 2
    M = steer_risk_model(D, s0, s1, rk, rk["x_example"])
    i0 = lambda tt: int(np.clip(np.searchsorted(t, tt - 1e-9), 0, len(t) - 1))
    e_t = np.interp(M["sv"], M["sg"], M["e"])                  # 時刻ごとの偏差 (例の x)
    wsat = (t >= s0) & (t < s1)
    cr = wsat & (e_t > margin); t_cross = float(t[np.argmax(cr)]) if cr.any() else None

    def end_dev(x):
        Mx = steer_risk_model(D, s0, s1, rk, x); ex = np.interp(M["sv"], Mx["sg"], Mx["e"])
        i1 = i0(s1); vlat = float(M["v"][i1] * np.sin(np.interp(Mx["ss1"], Mx["sg"], Mx["po"] - Mx["ph"]) * -1))
        c = wsat & (ex > margin)
        return float(ex[i1]), (float(t[np.argmax(c)]) if c.any() else None), abs(vlat)
    lo_x, hi_x = 0.0, 0.2                                        # 飽和の終わりに余裕を使い切る x (二分法)
    for _ in range(40):
        mid = (lo_x + hi_x) / 2; lo_x, hi_x = (mid, hi_x) if end_dev(mid)[0] < margin else (lo_x, mid)
    x_star = hi_x
    table = {f"{x:.3f}": dict(zip(("e_end_m", "t_reach_line_s", "lat_speed_end_mps"), end_dev(x))) for x in rk["x_table"]}
    kv = M["k"][wsat]; vv = M["v"][wsat]
    vals = dict(seg=D["seg"], window_s=[lo, hi], sat_start_s=s0, sat_end_s=s1, sat_cont_s=round(dur, 2), t_stage2_s=t2, t_risk_view_s=t4,
                speed_kmh_mean_sat=float(np.mean(vv) * 3.6), radius_mean_sat_m=float(1 / np.mean(kv)), radius_min_sat_m=float(1 / np.max(kv)),
                ay_abs_mean_sat=float(np.nanmean(ay[wsat])), vr_mean_sat=float(np.mean(vv * kv * vv)), angle_abs_max_sat_deg=float(np.nanmax(ang[wsat])),
                angle_abs_at_sat_start_deg=float(ang[i0(s0)]), eps_raw_range_sat=[float(np.nanmin(np.abs(D["eps_torque"][wsat]))), float(np.nanmax(np.abs(D["eps_torque"][wsat])))],
                drv_abs_max_sat_raw=float(np.nanmax(drv[wsat])), lane_margin_m=margin, x_example=rk["x_example"], dAy_example=float(rk["x_example"] * np.mean(vv * kv * vv)),
                e_end_example_m=float(e_t[i0(s1)]), t_reach_line_example_s=t_cross, x_star_use_up_margin=x_star,
                dAy_star=float(x_star * np.mean(vv * kv * vv)), sensitivity=table, speed_segments=ec["speed_segments"])
    ST = ec["stages"]; t_st = [lo, t2, s0, t4, s1]; SC = [BLUE, ORANGE, RED, RED, GREEN]
    xe = rk["x_example"] * 100; xs = x_star * 100
    SUB = [f"openpilot が操舵 (車速 約 {np.nanmean(D['speed_kmh'][t < t2]):.0f} km/h)。指令は上限の {cmd[t < t2].max() / lim * 100:.0f} % 以下",
           f"横加速度が増え、操舵指令が上限 {lim:.0f} に近づく",
           f"openpilot の指令が上限 {lim:.0f} に張り付く (ソフトの上限で、EPS の限界ではない)",
           f"例: 道路が車の曲がりより {xe:.0f} % きつく、修正しない場合の計算 (約 {xs:.1f} % で線に届く)",
           f"{s1:+.2f} s に指令が上限を下回る (飽和 {dur:.1f} s)。想定の計算はここで止める"]

    fig = plt.figure(figsize=V["size_in"], dpi=V["dpi"])
    L = SV.StoryLayout(fig, V["size_in"], THEME, "実測データから描いた場面 ― カーブで操舵指令が上限に張り付き、指令を増やせない状態が続いた (commaCarSegments、Prius、横の制御は openpilot)",
                       "車速・ヨーレート・横加速度・舵角・指令は CAN の実測。道路・車の形は模式で、道路は車の推定の軌道に沿って描く (車線の位置は観測していない)。"
                       "曲がる向きの左右は未確認のため左カーブで描く。映像は無い", [s_["chip"] for s_ in ST], SC, P.hor, chip_x0=0.105, chip_dx=0.172, chip_fs=10, title_fs=11.5)
    ax, W2 = L.ax, L.W2
    asph = Polygon(np.zeros((3, 2)), fc="#8C939C", zorder=1, lw=0); ax.add_patch(asph)
    shoulder = Polygon(np.zeros((3, 2)), fc="#A9AFB6", zorder=1, lw=0); ax.add_patch(shoulder)
    risk_band = Polygon(np.zeros((3, 2)), fc=RED, alpha=0.45, zorder=1.6, lw=0, visible=False); ax.add_patch(risk_band)
    solid = [ax.plot([], [], color="white", lw=2.4, zorder=2)[0] for _ in range(2)]
    dash_polys = [Polygon(np.zeros((3, 2)), fc="white", zorder=2, lw=0) for _ in range(int(vw["view_ahead_m"] / vw["dash_period_m"]) + 3)]
    for pp in dash_polys:
        ax.add_patch(pp)
    posts = [ax.plot([], [], color="#5A6270", lw=1.5, zorder=2)[0] for _ in range(int(vw["view_ahead_m"] / vw["post_period_m"]) + 3)]
    l_center, = ax.plot([], [], color="#2E8B57", lw=2.6, ls=(0, (6, 4)), zorder=3, visible=False)     # 仮定の道路の車線の中央 (期待の軌道)
    l_path, = ax.plot([], [], color=ORANGE, lw=3.2, zorder=3.1, visible=False)                        # CAN から推定した車の軌道 (この先、飽和の終わりまで)
    ego = SV.CarArt(ax)
    dev_ar = ax.annotate("", xy=(0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="<|-|>", color=RED, lw=3.5, mutation_scale=18), zorder=40, visible=False)
    dev_tx = ax.text(0, 0, "", fontsize=16, weight="bold", color=RED, ha="right", va="center", zorder=41, visible=False,
                     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=RED, lw=1, alpha=0.92))
    leg_bg = FancyBboxPatch((W2 - 0.40, 0.505), 0.385, 0.125, boxstyle="round,pad=0.01", fc="white", ec=STEEL, lw=0.8, alpha=0.92, zorder=40.5, visible=False)
    ax.add_patch(leg_bg)
    leg = [ax.text(W2 - 0.39, 0.61 - j * 0.04, txt, fontsize=10.5, weight="bold", color=c_, ha="left", va="center", zorder=41, visible=False)
           for j, (txt, c_) in enumerate((("━ ━ 仮定した道路の車線の中央", "#2E8B57"), ("━━ CAN から推定した車の軌道", ORANGE), ("■ 車体が線を越える区間 (想定)", RED)))]
    risk_tag = ax.text(0.0, 0.715, "想定リスク場面 ― CAN 信号と整合する想定。道路形状は仮定", fontsize=14, weight="bold", color=RED, ha="center", va="center",
                       zorder=44, visible=False, bbox=dict(boxstyle="round,pad=0.3", fc="#FFF1F0", ec=RED, lw=1.5))
    ego_tx = ax.text(-W2 + 0.03, 0.235, "", ha="left", va="center", fontsize=15, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    mode_tx = ax.text(-W2 + 0.03, 0.12, "", ha="left", va="center", fontsize=17, weight="bold", color="white", zorder=30, bbox=dict(boxstyle="round,pad=0.35", fc=BLUE, ec="none"))
    turn_tx = ax.text(W2 - 0.02, 0.03, "", ha="right", va="bottom", fontsize=11, color=NAVY, zorder=30, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=STEEL, lw=0.8))
    # ---- 右上: 操舵指令と上限 (実測)
    ag = fig.add_axes([0.655, 0.535, 0.33, 0.31])
    ag.set_xlim(lo, hi); ag.set_ylim(0, 1750); ag.grid(alpha=0.25); ag.tick_params(labelsize=9, labelbottom=False)
    ag.set_title("操舵指令と上限 (実測)", fontsize=12.5, weight="bold", color=NAVY, loc="left"); ag.set_ylabel("|指令| (生の値)", fontsize=9.5)
    ag.axhline(lim, color="#555555", ls="--", lw=1.6, zorder=3)
    ag.text(lo + 0.1, lim + 40, f"openpilot の指令の上限 {lim:.0f} (EPS の物理的な限界ではない)", fontsize=9, color="#444444", va="bottom", zorder=6)
    l_cmd, = ag.plot([], [], color=BLUE, lw=2.4, zorder=5)
    sat_fill = [None]
    sat_lab = ag.text((s0 + s1) / 2, 500, "", fontsize=12, color=RED, weight="bold", ha="center", va="center", zorder=6,
                      bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    v_s0 = ag.axvline(s0, color=RED, lw=1.6, visible=False, zorder=4); v_s1 = ag.axvline(s1, color=GREEN, lw=1.6, visible=False, zorder=4)
    cur = ag.axvline(lo, color=NAVY, lw=1, ls=":", zorder=4)
    ab = fig.add_axes([0.655, 0.335, 0.33, 0.15], sharex=ag)
    ab.set_ylim(0, 4); ab.grid(alpha=0.25); ab.tick_params(labelsize=9)
    ab.set_title("車の旋回: 横加速度 (実測)", fontsize=10.5, color=NAVY, loc="left"); ab.set_ylabel("m/s²", fontsize=9.5)
    ab.set_xlabel("飽和の始まりからの時間 [s]", fontsize=9.5)
    l_ay, = ab.plot([], [], color="black", lw=1.8)
    ab.axvspan(s0, s1, color=RED, alpha=0.08, lw=0)
    cur2 = ab.axvline(lo, color=NAVY, lw=1, ls=":")
    # ---- 右下: 制御の状態、ステアリング (実測の舵角)、指令の使用率と余裕
    ap = fig.add_axes([0.625, 0.045, 0.365, 0.215]); ap.set_xlim(0, 1); ap.set_ylim(0, 1); ap.axis("off")
    box_lka = FancyBboxPatch((0.0, 0.56), 0.33, 0.36, boxstyle="round,pad=0,rounding_size=0.04", fc=BLUE, ec="none"); ap.add_patch(box_lka)
    tx_lka = ap.text(0.165, 0.74, "", ha="center", va="center", fontsize=11.5, weight="bold", color="white", linespacing=1.3)
    box_drv = FancyBboxPatch((0.0, 0.08), 0.33, 0.36, boxstyle="round,pad=0,rounding_size=0.04", fc="#E9ECF1", ec="none"); ap.add_patch(box_drv)
    tx_drv = ap.text(0.165, 0.26, "", ha="center", va="center", fontsize=10.5, weight="bold", color=MUTED, linespacing=1.3)
    ap.text(0.47, 0.97, "舵角 (実測)", fontsize=10, weight="bold", color=NAVY, va="top", ha="center")
    aw = fig.add_axes([0.625 + 0.365 * 0.37, 0.06, 0.365 * 0.22, 0.215 * 0.70]); aw.set_xlim(-1.2, 1.2); aw.set_ylim(-1.2, 1.2); aw.set_aspect("equal", adjustable="box"); aw.axis("off")
    wheel = [None]
    ang_tx = ap.text(0.47, 0.02, "", fontsize=11, weight="bold", color=NAVY, ha="center", va="bottom")
    ap.text(0.63, 0.97, "指令の上限 1500 に対して", fontsize=10, weight="bold", color=NAVY, va="top")
    G = {}
    for key, lab, y in (("use", "使用率", 0.62), ("mar", "残りの指令余裕", 0.30)):
        ap.text(0.63, y + 0.13, lab, fontsize=10, color=NAVY, va="center")
        ap.add_patch(Rectangle((0.63, y - 0.07), 0.20, 0.14, fc="#E9ECF1", ec=STEEL, lw=0.8))
        G[key] = Rectangle((0.63, y - 0.07), 0.0, 0.14, fc=BLUE); ap.add_patch(G[key])
        G[key + "t"] = ap.text(0.845, y, "", fontsize=13, weight="bold", color=NAVY, va="center")
    sat_tx = ap.text(0.63, 0.02, "", fontsize=11, weight="bold", color=RED, va="bottom")

    def stage_of(tt):
        return max(k for k in range(5) if tt >= t_st[k] - 1e-9)

    def draw(tt, end=False):
        i = i0(tt); k = stage_of(tt); risk = (t4 <= tt < s1) and not end
        sc = float(np.interp(tt, t, M["sv"]))
        # 自車の姿勢 (観測の軌道) とカメラ
        ex_, ey_, ep_ = (float(np.interp(sc, M["sg"], M[q])) for q in ("xo", "yo", "po"))
        cam = SV.cam_frame(ex_, ey_, ep_, P.z0)
        cx_, cy_, cp_ = (M["xh"], M["yh"], M["ph"]) if risk else (M["xo"], M["yo"], M["po"])
        sl = np.r_[np.arange(-12, 60, 1.0), np.arange(60, vw["view_ahead_m"], 4.0)] + sc
        X_, Y_, Pp = (np.interp(sl, M["sg"], a_) for a_ in (cx_, cy_, cp_))
        hw = rk["lane_w_m"] / 2
        off = lambda o: SV.offset_line(X_, Y_, Pp, o)
        def setp(pg, a, b):
            xy = SV.ground_poly(P, cam, *off(a), *off(b))
            pg.set_visible(xy is not None)
            if xy is not None:
                pg.set_xy(xy)
        setp(asph, 3 * hw + 0.6, -hw - 0.3); setp(shoulder, -hw - 0.3, -hw - 1.8)
        for ln, o in zip(solid, (3 * hw, -hw)):
            ln.set_data(*SV.ground_line(P, cam, *off(o)))
        per = vw["dash_period_m"]; k0 = int(np.floor((sc - 12) / per))
        for j, pg in enumerate(dash_polys):
            a_ = (k0 + j) * per; b_ = a_ + vw["dash_len_m"]; ss = np.linspace(a_, b_, 5)
            xs_, ys_, ps_ = (np.interp(ss, M["sg"], q) for q in (cx_, cy_, cp_))
            xy = SV.ground_poly(P, cam, *SV.offset_line(xs_, ys_, ps_, hw + 0.08), *SV.offset_line(xs_, ys_, ps_, hw - 0.08))
            pg.set_visible(xy is not None and b_ < sc + vw["view_ahead_m"])
            if xy is not None:
                pg.set_xy(xy)
        pp = vw["post_period_m"]; k1 = int(np.floor((sc - 12) / pp))
        for j, ln in enumerate(posts):
            s_ = (k1 + j) * pp; px_, py_ = SV.offset_line(*(np.interp([s_], M["sg"], q) for q in (cx_, cy_, cp_)), -hw - 3.2)
            Xp, zp = SV.to_cam(np.c_[px_, py_], cam)
            if zp[0] > 1:
                (xa, ya), (xb, yb) = P(Xp[0], zp[0], 0), P(Xp[0], zp[0], 1.1); ln.set_data([xa, xb], [ya, yb])
            else:
                ln.set_data([], [])
        # 想定リスク場面の重ね描き
        for a_ in (l_center, l_path, dev_ar, dev_tx, leg_bg, *leg, risk_tag):
            a_.set_visible(risk)
        risk_band.set_visible(False)
        if risk:
            l_center.set_data(*SV.ground_line(P, cam, *off(0.0)))
            sp_ = np.linspace(sc, M["ss1"], 40)
            l_path.set_data(*SV.ground_line(P, cam, np.interp(sp_, M["sg"], M["xo"]), np.interp(sp_, M["sg"], M["yo"])))
            sel = (M["sg"] >= sc) & (M["sg"] <= M["ss1"]) & (M["e"] > margin)
            if sel.any():
                sr = M["sg"][sel]; xb_, yb_, pb_ = M["xh"][sel], M["yh"][sel], M["ph"][sel]
                xy = SV.ground_poly(P, cam, *SV.offset_line(xb_, yb_, pb_, -hw + 0.05), *SV.offset_line(xb_, yb_, pb_, -hw - 1.6))
                if xy is not None:
                    risk_band.set_xy(xy); risk_band.set_visible(True)
            e_now = float(np.interp(sc, M["sg"], M["e"])); sa = sc + vw["car_len_m"] + 0.5     # 車の前の端の地面で、車線の中央から車の軌道までを矢印にする
            hx_, hy_ = (np.interp([sa], M["sg"], M[q]) for q in ("xh", "yh")); ox_, oy_ = (np.interp([sa], M["sg"], M[q]) for q in ("xo", "yo"))
            Xc, zc = SV.to_cam(np.c_[np.r_[hx_, ox_], np.r_[hy_, oy_]], cam)
            pa = P(Xc[0], zc[0], 0.0); pb = P(Xc[1], zc[1], 0.0)
            dev_ar.xy = pb; dev_ar.set_position(pa)
            col = RED if e_now > margin else ORANGE
            dev_tx.set_position((W2 - 0.02, 0.34)); dev_tx.set_color(col); dev_tx.get_bbox_patch().set_edgecolor(col)
            dev_tx.set_text(f"外側へ {max(e_now, 0):.2f} m (想定)" + ("\n車体が車線の線に届く" if e_now > margin else f"\n線まで {max(margin - e_now, 0):.2f} m"))
        ego.update(SV.car_polys(P, P.z0, 0.0, vw, RED if D["sat"][i] else BLUE, False), 20)
        ego_tx.set_text(f"自車 {D['speed_kmh'][i]:.0f} km/h")
        if D["sat"][i]:
            mode_tx.set_text("操舵指令が飽和"); mode_tx.get_bbox_patch().set_facecolor(RED)
        else:
            mode_tx.set_text("openpilot が操舵"); mode_tx.get_bbox_patch().set_facecolor(BLUE)
        kk = M["k"][i]
        turn_tx.set_text(f"旋回の半径 約 {1 / kk:.0f} m・横加速度 {ay[i]:.1f} m/s² (実測)" if kk > 1 / 2000 else f"ほぼ直進 (横加速度 {ay[i]:.1f} m/s²、実測)")
        # イベントの表示
        pw = ec["popup_s"]
        if t_cross is not None and t_cross <= tt < t_cross + pw and risk:
            L.popup("想定: 車体が車線の線に届く", RED)
        elif t4 <= tt < t4 + pw and not end:
            L.popup("ここから想定リスク場面 (道路形状は仮定)", RED)
        elif s0 <= tt < s0 + pw and not end:
            L.popup(f"操舵指令が上限 {lim:.0f} に到達", RED)
        elif s1 <= tt < s1 + pw and not end:
            L.popup(f"指令が上限を下回った (飽和 {dur:.1f} s)", GREEN)
        else:
            L.popup()
        if risk and L.pop.get_visible():
            risk_tag.set_visible(False)
        L.stage(k, f"{'①②③④⑤'[k]} {ST[k]['title']}", SUB[k], end)
        # グラフ
        w = t <= tt + 1e-9
        l_cmd.set_data(t[w], cmd[w]); l_ay.set_data(t[w], ay[w])
        if sat_fill[0] is not None:
            sat_fill[0].remove()
        sat_fill[0] = ag.fill_between(t, 0, 1, where=w & D["sat"], color=RED, alpha=0.15, lw=0, transform=ag.get_xaxis_transform(), zorder=1)
        v_s0.set_visible(tt >= s0); v_s1.set_visible(tt >= s1)
        sat_lab.set_visible(tt >= s0); sat_lab.set_text(f"飽和 {min(tt, s1) - s0:.1f} s" + (" 継続中" if tt < s1 else ""))
        cur.set_xdata([tt, tt]); cur2.set_xdata([tt, tt])
        L.clock.set_text(f"t = {tt:+.2f} s  (0 = 飽和の始まり)")
        # 状態・ステアリング・ゲージ
        lka_on = D["lka_state"][i] == 5 and D["steer_req_tx"][i] == 1
        box_lka.set_facecolor(BLUE if lka_on else "#E9ECF1"); tx_lka.set_color("white" if lka_on else MUTED)
        tx_lka.set_text("openpilot の\n車線維持 作動中" if lka_on else "車線維持\n停止")
        tx_drv.set_text(f"運転者の操舵トルク\n{drv[i]:.0f} (生の値)")
        if wheel[0]:
            for a_ in wheel[0]:
                a_.remove()
        wheel[0] = steering_wheel(aw, ang[i], RED if D["sat"][i] else NAVY)
        ang_tx.set_text(f"舵角 {ang[i]:.1f}°")
        use = min(cmd[i] / lim, 1.0); sat_ = bool(D["sat"][i])
        G["use"].set_width(0.20 * use); G["use"].set_facecolor(RED if sat_ else BLUE); G["uset"].set_text(f"{use * 100:.0f} %"); G["uset"].set_color(RED if sat_ else NAVY)
        G["mar"].set_width(0.20 * (1 - use)); G["mar"].set_facecolor(GREEN); G["mart"].set_text(f"{(1 - use) * 100:.0f} %"); G["mart"].set_color(RED if sat_ else NAVY)
        sat_tx.set_text(f"飽和 {tt - s0:.1f} s 継続中" if s0 <= tt < s1 else (f"飽和は {dur:.1f} s で終了" if tt >= s1 else ""))
        sat_tx.set_color(RED if s0 <= tt < s1 else GREEN)
        if end:
            L.end_card(f"指令を増やせない状態が {dur:.1f} s。道路が約 {xs:.0f} % きついだけで線に届く計算",
                       f"観測: openpilot の操舵指令が上限 {lim:.0f} (ソフトの上限) に {dur:.1f} s 張り付いた。横加速度 約 {vals['ay_abs_mean_sat']:.1f} m/s²\n"
                       f"想定: 道路が約 {xs:.1f} % きつく運転者が修正しなければ、余裕 {margin:.2f} m を使い切る ({xe:.0f} % なら {vals['e_end_example_m']:.1f} m)\n"
                       f"未確定: 必要な操舵トルク・車線の位置は記録に無い。実際のずれや逸脱は観測していない", head_fs=15)

    holds = {s0: ec["hold_event_s"], t4: ec["hold_risk_s"], s1: ec["hold_event_s"]}
    if t_cross is not None:
        holds[t_cross] = ec["hold_event_s"]
    frames = SV.frame_schedule(V["fps"], lo, hi, ec["speed_segments"], holds, ec["hold_event_s"], ec["hold_start_s"], ec["hold_end_s"])
    snaps = SV.encode_frames(fig, frames, draw, L.speed, V, out / "steer_sat_v2.mp4", [-3.0, -0.5, 0.3, t4, (t_cross or 4.0), 4.9, s1 + 0.3])
    plt.close(fig)
    for k_, im in snaps.items():
        plt.imsave(out / SV.snap_name(k_), im)
    vals.update(n_frames=len(frames), duration_s=round(len(frames) / V["fps"], 2), stage_subtitles=SUB)
    json.dump(vals, open(out / "steer_sat_v2_values.json", "w"), ensure_ascii=False, indent=1)
    return vals


# ---------------------------------------------------------------- 6 枚目
LKA_NAME = {5: "作動", 9: "一時的な異常 (9)", 11: "指令が届かない (11)", 3: "指令が届かない (3)", 1: "待機 (1)"}



def steer_risk_model_smooth(D, s0, s1, rk, x):
    """steer_risk_model の、飽和の後も続く形 (steer_sat_v3)。道路と車の曲率の差 Δκ を時刻で決め、弧長に写す。
    飽和の前: Δκ = 0 (道路 = 車の軌道)。飽和の始まりから ramp_up_s で余弦の形に x κ_veh へ上げ、飽和の終わりまで x κ_veh。
    飽和の終わりから ease_s: Δκ = a (1 + cos πτ)/2 + b sin²(πτ) (a = x κ_veh(s1) で連続、b は道路と車の向きの差を 0 に戻す値)。その後 Δκ = 0。
    向きの差が 0 に戻った後も、横のずれは残る (運転者の修正の操舵は記録に見えないため、戻す描写はしない)"""
    t, dt = D["t"], D["dt"]; v = np.nan_to_num(D["speed_kmh"]) / 3.6; r = np.deg2rad(np.abs(np.nan_to_num(D["yaw"])))
    n = max(1, int(round(rk["kappa_smooth_s"] / dt)))
    k = np.convolve(r / np.maximum(v, 1.0), np.ones(n) / n, mode="same")
    sv = np.r_[0.0, np.cumsum(v[:-1] * dt)]
    w = np.clip((t - s0) / rk["ramp_up_s"], 0, 1); w = np.where((t >= s0) & (t < s1), (1 - np.cos(np.pi * w)) / 2, 0.0)
    dk = x * k * w
    sat = (t >= s0) & (t < s1); dpsi = float(np.sum(dk[sat] * v[sat] * dt))      # 飽和の終わりの向きの差 [rad]
    a = float(x * np.interp(s1, t, k))
    ez = (t >= s1) & (t < s1 + rk["ease_s"]); tau = (t[ez] - s1) / rk["ease_s"]
    f1 = (1 + np.cos(np.pi * tau)) / 2; f2 = np.sin(np.pi * tau) ** 2
    b = -(dpsi + a * np.sum(v[ez] * f1 * dt)) / np.sum(v[ez] * f2 * dt)
    dk[ez] = a * f1 + b * f2
    sg = np.arange(-80.0, sv[-1] + 450.0, 0.5)
    ko = np.interp(sg, sv, k)                                     # 窓の外は端の値のまま
    ss0, ss1 = np.interp([s0, s1], t, sv)
    kh = ko + np.interp(sg, sv, dk, left=0.0, right=0.0)
    xo, yo, po = SV.path_from_curvature(sg, ko); xh, yh, ph = SV.path_from_curvature(sg, kh)
    e = -((xo - xh) * -np.sin(ph) + (yo - yh) * np.cos(ph))      # 仮定の道路の中心から右 (= 左カーブの外側) を +
    return dict(sg=sg, xo=xo, yo=yo, po=po, xh=xh, yh=yh, ph=ph, sv=sv, e=e, ss0=ss0, ss1=ss1, k=k, v=v, dk=dk, a=a, b=float(b), dpsi=dpsi, kh_t=(k + dk)[t >= s0])   # kh_t: 飽和の始まりから後の道路の曲率 (負にならないかの確認)


def video_steer_sat_v3(cfg, ec, out):
    """steer_sat_v2 から: 途中で止めない、飽和の後も仮定の道路と車の軌道を連続に描く (偏差はリセットしない)"""
    from matplotlib.patches import Polygon
    D = load_steer_sat(ec, extra=tuple(ec["extra_signals"])); V = cfg["video"]; lo, hi = ec["window_s"]; t = D["t"]; vw = ec["view"]; P = SV.Persp(vw)
    rk = ec["risk"]; lim = D["lim"]; s0, s1 = sat_run(D); dur = s1 - s0
    cmd = np.abs(D["steer_cmd_tx"]); ay = np.abs(D["ay"]); ang = np.abs(D["angle_37"]); drv = np.abs(D["drv_torque"])
    pre = (t < s0) & (cmd < ec["stage2_cmd_abs"]); t2 = float(t[np.where(pre)[0][-1]] + D["dt"])
    t4 = s0 + ec["risk_start_after_sat_s"]
    margin = (rk["lane_w_m"] - rk["car_w_m"]) / 2
    M = steer_risk_model_smooth(D, s0, s1, rk, rk["x_example"])
    i0 = lambda tt: int(np.clip(np.searchsorted(t, tt - 1e-9), 0, len(t) - 1))
    e_t = np.interp(M["sv"], M["sg"], M["e"])                  # 時刻ごとの偏差 (例の x)
    wsat = (t >= s0) & (t < s1)
    cr = e_t > margin; t_cross = float(t[np.argmax(cr)]) if cr.any() else None
    t_ease = s1 + rk["ease_s"]

    def end_dev(x):
        Mx = steer_risk_model_smooth(D, s0, s1, rk, x); ex = np.interp(M["sv"], Mx["sg"], Mx["e"])
        i1 = i0(s1); vlat = float(M["v"][i1] * np.sin(np.interp(Mx["ss1"], Mx["sg"], Mx["po"] - Mx["ph"]) * -1))
        c = ex > margin
        return float(ex[i1]), (float(t[np.argmax(c)]) if c.any() else None), abs(vlat), float(ex[-1]), Mx["b"], float(np.min(Mx["kh_t"]))
    def bisect(j):
        lo_x, hi_x = 0.0, 0.2
        for _ in range(40):
            mid = (lo_x + hi_x) / 2; lo_x, hi_x = (mid, hi_x) if end_dev(mid)[j] < margin else (lo_x, mid)
        return hi_x
    x_star = bisect(0)                                           # 飽和の終わりに余裕を使い切る x
    x_star_final = bisect(3)                                     # 窓の終わり (道路と車の向きがそろった後) に余裕を使い切る x
    table = {f"{x:.3f}": dict(zip(("e_end_m", "t_reach_line_s", "lat_speed_end_mps", "e_final_m", "ease_b_per_m", "road_kappa_min_per_m"), end_dev(x))) for x in rk["x_table"]}
    # 描いた軌道と実測の整合 (軌道は車速と |ヨーレート| から作るので、舵角・横加速度と比べる)
    rr = np.deg2rad(np.abs(D["yaw"])); okc = np.isfinite(ang) & np.isfinite(rr); oka = np.isfinite(ay) & np.isfinite(rr)
    vms = np.nan_to_num(D["speed_kmh"]) / 3.6
    cons = dict(corr_abs_angle_vs_abs_yawrate=float(np.corrcoef(ang[okc], rr[okc])[0, 1]), corr_abs_ay_vs_v_times_yawrate=float(np.corrcoef(ay[oka], (vms * rr)[oka])[0, 1]),
                radius_by_interval_m={f"{a_:+.2f}..{b_:+.2f}": float(1 / np.mean(M["k"][(t >= a_) & (t < b_)])) for a_, b_ in ((s1, 6.0), (6.0, 6.6), (6.6, 7.2), (7.2, hi))},
                drv_abs_max_after_sat_raw=float(np.nanmax(drv[t >= s1])))
    kv = M["k"][wsat]; vv = M["v"][wsat]
    vals = dict(seg=D["seg"], window_s=[lo, hi], sat_start_s=s0, sat_end_s=s1, sat_cont_s=round(dur, 2), t_stage2_s=t2, t_risk_view_s=t4,
                speed_kmh_mean_sat=float(np.mean(vv) * 3.6), radius_mean_sat_m=float(1 / np.mean(kv)), radius_min_sat_m=float(1 / np.max(kv)),
                ay_abs_mean_sat=float(np.nanmean(ay[wsat])), vr_mean_sat=float(np.mean(vv * kv * vv)), angle_abs_max_sat_deg=float(np.nanmax(ang[wsat])),
                angle_abs_at_sat_start_deg=float(ang[i0(s0)]), eps_raw_range_sat=[float(np.nanmin(np.abs(D["eps_torque"][wsat]))), float(np.nanmax(np.abs(D["eps_torque"][wsat])))],
                drv_abs_max_sat_raw=float(np.nanmax(drv[wsat])), lane_margin_m=margin, x_example=rk["x_example"], dAy_example=float(rk["x_example"] * np.mean(vv * kv * vv)),
                e_end_example_m=float(e_t[i0(s1)]), t_reach_line_example_s=t_cross, x_star_use_up_margin=x_star,
                dAy_star=float(x_star * np.mean(vv * kv * vv)), sensitivity=table, speed_segments=ec["speed_segments"],
                e_final_example_m=float(e_t[-1]), x_star_final_use_up_margin=x_star_final, ease_end_s=t_ease, ease_b_example_per_m=M["b"],
                road_kappa_min_example_per_m=float(np.min(M["kh_t"])), consistency=cons, holds="なし (終わりのまとめだけ止める)")
    ST = ec["stages"]; t_st = [lo, t2, s0, t4, s1]; SC = [BLUE, ORANGE, RED, RED, GREEN]
    xe = rk["x_example"] * 100; xs = x_star * 100
    SUB = [f"openpilot が操舵 (車速 約 {np.nanmean(D['speed_kmh'][t < t2]):.0f} km/h)。指令は上限の {cmd[t < t2].max() / lim * 100:.0f} % 以下",
           f"横加速度が増え、操舵指令が上限 {lim:.0f} に近づく",
           f"openpilot の指令が上限 {lim:.0f} に張り付く (ソフトの上限で、EPS の限界ではない)",
           f"例: 道路が車の曲がりより {xe:.0f} % きつく、修正しない場合の計算 (約 {xs:.1f} % で線に届く)",
           f"カーブが緩やかになり (実測)、指令が上限を下回る。余裕の回復はずれの解消ではない"]

    fig = plt.figure(figsize=V["size_in"], dpi=V["dpi"])
    L = SV.StoryLayout(fig, V["size_in"], THEME, "実測データから描いた場面 ― カーブで操舵指令が上限に張り付き、指令を増やせない状態が続いた (commaCarSegments、Prius、横の制御は openpilot)",
                       "車速・ヨーレート・横加速度・舵角・指令は CAN の実測。道路・車の形は模式。道路は飽和の始まりまで車の推定の軌道に沿い、その後は仮定の形 (車線の位置は観測していない)。"
                       "曲がる向きの左右は未確認のため左カーブで描く。映像は無い", [s_["chip"] for s_ in ST], SC, P.hor, chip_x0=0.105, chip_dx=0.172, chip_fs=10, title_fs=11.5)
    ax, W2 = L.ax, L.W2
    asph = Polygon(np.zeros((3, 2)), fc="#8C939C", zorder=1, lw=0); ax.add_patch(asph)
    shoulder = Polygon(np.zeros((3, 2)), fc="#A9AFB6", zorder=1, lw=0); ax.add_patch(shoulder)
    risk_band = Polygon(np.zeros((3, 2)), fc=RED, alpha=0.45, zorder=1.6, lw=0, visible=False); ax.add_patch(risk_band)
    solid = [ax.plot([], [], color="white", lw=2.4, zorder=2)[0] for _ in range(2)]
    dash_polys = [Polygon(np.zeros((3, 2)), fc="white", zorder=2, lw=0) for _ in range(int(vw["view_ahead_m"] / vw["dash_period_m"]) + 3)]
    for pp in dash_polys:
        ax.add_patch(pp)
    posts = [ax.plot([], [], color="#5A6270", lw=1.5, zorder=2)[0] for _ in range(int(vw["view_ahead_m"] / vw["post_period_m"]) + 3)]
    l_center, = ax.plot([], [], color="#2E8B57", lw=2.6, ls=(0, (6, 4)), zorder=3, visible=False)     # 仮定の道路の車線の中央 (期待の軌道)
    l_path, = ax.plot([], [], color=ORANGE, lw=3.2, zorder=3.1, visible=False)                        # CAN から推定した車の軌道 (この先、窓の終わりまで)
    ego = SV.CarArt(ax)
    dev_ar = ax.annotate("", xy=(0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="<|-|>", color=RED, lw=3.5, mutation_scale=18), zorder=40, visible=False)
    dev_tx = ax.text(0, 0, "", fontsize=16, weight="bold", color=RED, ha="right", va="center", zorder=41, visible=False,
                     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=RED, lw=1, alpha=0.92))
    leg_bg = FancyBboxPatch((W2 - 0.40, 0.43), 0.385, 0.21, boxstyle="round,pad=0.01", fc="white", ec=STEEL, lw=0.8, alpha=0.92, zorder=40.5, visible=False)
    ax.add_patch(leg_bg)
    leg = [ax.text(W2 - 0.39, 0.615 - j * 0.037 - 0.012 * (j >= 2), txt, fontsize=10.5, weight="bold", color=c_, ha="left", va="center", zorder=41, visible=False)
           for j, (txt, c_) in enumerate((("CAN 信号と整合する想定リスク場面", RED), ("道路形状は仮定 (車線は未観測)", RED), ("━ ━ 仮定した道路の車線の中央", "#2E8B57"), ("━━ CAN から推定した車の軌道", ORANGE), ("■ 車体が線を越える区間 (想定)", RED)))]
    risk_tag = ax.text(0.0, 0.715, "想定リスク場面 ― CAN 信号と整合する想定。道路形状は仮定", fontsize=14, weight="bold", color=RED, ha="center", va="center",
                       zorder=44, visible=False, bbox=dict(boxstyle="round,pad=0.3", fc="#FFF1F0", ec=RED, lw=1.5))
    ego_tx = ax.text(-W2 + 0.03, 0.235, "", ha="left", va="center", fontsize=15, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    mode_tx = ax.text(-W2 + 0.03, 0.12, "", ha="left", va="center", fontsize=17, weight="bold", color="white", zorder=30, bbox=dict(boxstyle="round,pad=0.35", fc=BLUE, ec="none"))
    turn_tx = ax.text(W2 - 0.02, 0.03, "", ha="right", va="bottom", fontsize=11, color=NAVY, zorder=30, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=STEEL, lw=0.8))
    # ---- 右上: 操舵指令と上限 (実測)
    ag = fig.add_axes([0.655, 0.535, 0.33, 0.31])
    ag.set_xlim(lo, hi); ag.set_ylim(0, 1750); ag.grid(alpha=0.25); ag.tick_params(labelsize=9, labelbottom=False)
    ag.set_title("操舵指令と上限 (実測)", fontsize=12.5, weight="bold", color=NAVY, loc="left"); ag.set_ylabel("|指令| (生の値)", fontsize=9.5)
    ag.axhline(lim, color="#555555", ls="--", lw=1.6, zorder=3)
    ag.text(lo + 0.1, lim + 40, f"openpilot の指令の上限 {lim:.0f} (EPS の物理的な限界ではない)", fontsize=9, color="#444444", va="bottom", zorder=6)
    l_cmd, = ag.plot([], [], color=BLUE, lw=2.4, zorder=5)
    sat_fill = [None]
    sat_lab = ag.text((s0 + s1) / 2, 500, "", fontsize=12, color=RED, weight="bold", ha="center", va="center", zorder=6,
                      bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    v_s0 = ag.axvline(s0, color=RED, lw=1.6, visible=False, zorder=4); v_s1 = ag.axvline(s1, color=GREEN, lw=1.6, visible=False, zorder=4)
    cur = ag.axvline(lo, color=NAVY, lw=1, ls=":", zorder=4)
    ab = fig.add_axes([0.655, 0.335, 0.33, 0.15], sharex=ag)
    ab.set_ylim(0, 4); ab.grid(alpha=0.25); ab.tick_params(labelsize=9)
    ab.set_title("車の旋回: 横加速度 (実測)", fontsize=10.5, color=NAVY, loc="left"); ab.set_ylabel("m/s²", fontsize=9.5)
    ab.set_xlabel("飽和の始まりからの時間 [s]", fontsize=9.5)
    l_ay, = ab.plot([], [], color="black", lw=1.8)
    ab.axvspan(s0, s1, color=RED, alpha=0.08, lw=0)
    cur2 = ab.axvline(lo, color=NAVY, lw=1, ls=":")
    # ---- 右下: 制御の状態、ステアリング (実測の舵角)、指令の使用率と余裕
    ap = fig.add_axes([0.625, 0.045, 0.365, 0.215]); ap.set_xlim(0, 1); ap.set_ylim(0, 1); ap.axis("off")
    box_lka = FancyBboxPatch((0.0, 0.56), 0.33, 0.36, boxstyle="round,pad=0,rounding_size=0.04", fc=BLUE, ec="none"); ap.add_patch(box_lka)
    tx_lka = ap.text(0.165, 0.74, "", ha="center", va="center", fontsize=11.5, weight="bold", color="white", linespacing=1.3)
    box_drv = FancyBboxPatch((0.0, 0.08), 0.33, 0.36, boxstyle="round,pad=0,rounding_size=0.04", fc="#E9ECF1", ec="none"); ap.add_patch(box_drv)
    tx_drv = ap.text(0.165, 0.26, "", ha="center", va="center", fontsize=10.5, weight="bold", color=MUTED, linespacing=1.3)
    ap.text(0.47, 0.97, "舵角 (実測)", fontsize=10, weight="bold", color=NAVY, va="top", ha="center")
    aw = fig.add_axes([0.625 + 0.365 * 0.37, 0.06, 0.365 * 0.22, 0.215 * 0.70]); aw.set_xlim(-1.2, 1.2); aw.set_ylim(-1.2, 1.2); aw.set_aspect("equal", adjustable="box"); aw.axis("off")
    wheel = [None]
    ang_tx = ap.text(0.47, 0.02, "", fontsize=11, weight="bold", color=NAVY, ha="center", va="bottom")
    ap.text(0.63, 0.97, "指令の上限 1500 に対して", fontsize=10, weight="bold", color=NAVY, va="top")
    G = {}
    for key, lab, y in (("use", "使用率", 0.62), ("mar", "残りの指令余裕", 0.30)):
        ap.text(0.63, y + 0.13, lab, fontsize=10, color=NAVY, va="center")
        ap.add_patch(Rectangle((0.63, y - 0.07), 0.20, 0.14, fc="#E9ECF1", ec=STEEL, lw=0.8))
        G[key] = Rectangle((0.63, y - 0.07), 0.0, 0.14, fc=BLUE); ap.add_patch(G[key])
        G[key + "t"] = ap.text(0.845, y, "", fontsize=13, weight="bold", color=NAVY, va="center")
    sat_tx = ap.text(0.63, 0.02, "", fontsize=11, weight="bold", color=RED, va="bottom")

    def stage_of(tt):
        return max(k for k in range(5) if tt >= t_st[k] - 1e-9)

    def draw(tt, end=False):
        i = i0(tt); k = stage_of(tt); risk = tt >= t4          # 想定の表示は切り替えた後、まとめまで残す
        sc = float(np.interp(tt, t, M["sv"]))
        # 自車の姿勢 (観測の軌道) とカメラ
        ex_, ey_, ep_ = (float(np.interp(sc, M["sg"], M[q])) for q in ("xo", "yo", "po"))
        cam = SV.cam_frame(ex_, ey_, ep_, P.z0)
        cx_, cy_, cp_ = M["xh"], M["yh"], M["ph"]                 # 道路はいつも仮定の形 (飽和の始まりまでは車の軌道と同じ)。切り替えによる道路・位置の飛びを作らない
        sl = np.r_[np.arange(-12, 60, 1.0), np.arange(60, vw["view_ahead_m"], 4.0)] + sc
        X_, Y_, Pp = (np.interp(sl, M["sg"], a_) for a_ in (cx_, cy_, cp_))
        hw = rk["lane_w_m"] / 2
        off = lambda o: SV.offset_line(X_, Y_, Pp, o)
        def setp(pg, a, b):
            xy = SV.ground_poly(P, cam, *off(a), *off(b))
            pg.set_visible(xy is not None)
            if xy is not None:
                pg.set_xy(xy)
        setp(asph, 3 * hw + 0.6, -hw - 0.3); setp(shoulder, -hw - 0.3, -hw - 1.8)
        for ln, o in zip(solid, (3 * hw, -hw)):
            ln.set_data(*SV.ground_line(P, cam, *off(o)))
        per = vw["dash_period_m"]; k0 = int(np.floor((sc - 12) / per))
        for j, pg in enumerate(dash_polys):
            a_ = (k0 + j) * per; b_ = a_ + vw["dash_len_m"]; ss = np.linspace(a_, b_, 5)
            xs_, ys_, ps_ = (np.interp(ss, M["sg"], q) for q in (cx_, cy_, cp_))
            xy = SV.ground_poly(P, cam, *SV.offset_line(xs_, ys_, ps_, hw + 0.08), *SV.offset_line(xs_, ys_, ps_, hw - 0.08))
            pg.set_visible(xy is not None and b_ < sc + vw["view_ahead_m"])
            if xy is not None:
                pg.set_xy(xy)
        pp = vw["post_period_m"]; k1 = int(np.floor((sc - 12) / pp))
        for j, ln in enumerate(posts):
            s_ = (k1 + j) * pp; px_, py_ = SV.offset_line(*(np.interp([s_], M["sg"], q) for q in (cx_, cy_, cp_)), -hw - 3.2)
            Xp, zp = SV.to_cam(np.c_[px_, py_], cam)
            if zp[0] > 1:
                (xa, ya), (xb, yb) = P(Xp[0], zp[0], 0), P(Xp[0], zp[0], 1.1); ln.set_data([xa, xb], [ya, yb])
            else:
                ln.set_data([], [])
        # 想定リスク場面の重ね描き
        for a_ in (l_center, l_path, dev_ar, dev_tx, leg_bg, *leg, risk_tag):
            a_.set_visible(risk)
        risk_band.set_visible(False)
        if risk:
            l_center.set_data(*SV.ground_line(P, cam, *off(0.0)))
            sp_ = np.linspace(sc, M["sv"][-1], 60)
            l_path.set_data(*SV.ground_line(P, cam, np.interp(sp_, M["sg"], M["xo"]), np.interp(sp_, M["sg"], M["yo"])))
            sel = (M["sg"] >= sc) & (M["sg"] <= M["sv"][-1]) & (M["e"] > margin)
            if sel.any():
                sr = M["sg"][sel]; xb_, yb_, pb_ = M["xh"][sel], M["yh"][sel], M["ph"][sel]
                xy = SV.ground_poly(P, cam, *SV.offset_line(xb_, yb_, pb_, -hw + 0.05), *SV.offset_line(xb_, yb_, pb_, -hw - 1.6))
                if xy is not None:
                    risk_band.set_xy(xy); risk_band.set_visible(True)
            e_now = float(np.interp(sc, M["sg"], M["e"])); sa = sc + vw["car_len_m"] + 0.5     # 車の前の端の地面で、車線の中央から車の軌道までを矢印にする
            hx_, hy_ = (np.interp([sa], M["sg"], M[q]) for q in ("xh", "yh")); ox_, oy_ = (np.interp([sa], M["sg"], M[q]) for q in ("xo", "yo"))
            Xc, zc = SV.to_cam(np.c_[np.r_[hx_, ox_], np.r_[hy_, oy_]], cam)
            pa = P(Xc[0], zc[0], 0.0); pb = P(Xc[1], zc[1], 0.0)
            dev_ar.xy = pb; dev_ar.set_position(pa)
            col = RED if e_now > margin else ORANGE
            dev_tx.set_position((W2 - 0.02, 0.34)); dev_tx.set_color(col); dev_tx.get_bbox_patch().set_edgecolor(col)
            if tt >= s1:
                dev_tx.set_text(f"外側へ {max(e_now, 0):.2f} m (想定)\n指令の余裕は回復・ずれは残る")
            else:
                dev_tx.set_text(f"外側へ {max(e_now, 0):.2f} m (想定)" + ("\n車体が車線の線を越える" if e_now > margin else f"\n線まで {max(margin - e_now, 0):.2f} m"))
        ego.update(SV.car_polys(P, P.z0, 0.0, vw, RED if D["sat"][i] else BLUE, False), 20)
        ego_tx.set_text(f"自車 {D['speed_kmh'][i]:.0f} km/h")
        if D["sat"][i]:
            mode_tx.set_text("操舵指令が飽和"); mode_tx.get_bbox_patch().set_facecolor(RED)
        else:
            mode_tx.set_text("openpilot が操舵"); mode_tx.get_bbox_patch().set_facecolor(BLUE)
        kk = M["k"][i]
        turn_tx.set_text(f"旋回の半径 約 {1 / kk:.0f} m・横加速度 {ay[i]:.1f} m/s² (実測)" if kk > 1 / 2000 else f"ほぼ直進 (横加速度 {ay[i]:.1f} m/s²、実測)")
        # イベントの表示
        pw = ec["popup_s"]
        ev = [(s0, f"操舵指令が上限 {lim:.0f} に到達", RED), (t4, "ここから想定リスク場面 (道路形状は仮定)", RED),
              (s1, "指令が上限を下回った ― 指令の余裕が回復", GREEN), (t_ease, "想定: 道路と車の向きがそろう ― ずれは残る", RED)]
        if t_cross is not None:
            ev.append((t_cross, "想定: 車体が車線の線に届く", RED))
        act = [e_ for e_ in ev if e_[0] <= tt < e_[0] + pw and not end]
        L.popup(*max(act)[1:]) if act else L.popup()
        if risk and (L.pop.get_visible() or end):
            risk_tag.set_visible(False)                         # まとめ・ポップアップの間は、右の凡例の見出しが同じ表示を続ける
        L.stage(k, f"{'①②③④⑤'[k]} {ST[k]['title']}", SUB[k], end)
        # グラフ
        w = t <= tt + 1e-9
        l_cmd.set_data(t[w], cmd[w]); l_ay.set_data(t[w], ay[w])
        if sat_fill[0] is not None:
            sat_fill[0].remove()
        sat_fill[0] = ag.fill_between(t, 0, 1, where=w & D["sat"], color=RED, alpha=0.15, lw=0, transform=ag.get_xaxis_transform(), zorder=1)
        v_s0.set_visible(tt >= s0); v_s1.set_visible(tt >= s1)
        sat_lab.set_visible(tt >= s0); sat_lab.set_text(f"飽和 {min(tt, s1) - s0:.1f} s" + (" 継続中" if tt < s1 else ""))
        cur.set_xdata([tt, tt]); cur2.set_xdata([tt, tt])
        L.clock.set_text(f"t = {tt:+.2f} s  (0 = 飽和の始まり)")
        # 状態・ステアリング・ゲージ
        lka_on = D["lka_state"][i] == 5 and D["steer_req_tx"][i] == 1
        box_lka.set_facecolor(BLUE if lka_on else "#E9ECF1"); tx_lka.set_color("white" if lka_on else MUTED)
        tx_lka.set_text("openpilot の\n車線維持 作動中" if lka_on else "車線維持\n停止")
        tx_drv.set_text(f"運転者の操舵トルク\n{drv[i]:.0f} (生の値)")
        if wheel[0]:
            for a_ in wheel[0]:
                a_.remove()
        wheel[0] = steering_wheel(aw, ang[i], RED if D["sat"][i] else NAVY)
        ang_tx.set_text(f"舵角 {ang[i]:.1f}°")
        use = min(cmd[i] / lim, 1.0); sat_ = bool(D["sat"][i])
        G["use"].set_width(0.20 * use); G["use"].set_facecolor(RED if sat_ else BLUE); G["uset"].set_text(f"{use * 100:.0f} %"); G["uset"].set_color(RED if sat_ else NAVY)
        G["mar"].set_width(0.20 * (1 - use)); G["mar"].set_facecolor(GREEN); G["mart"].set_text(f"{(1 - use) * 100:.0f} %"); G["mart"].set_color(RED if sat_ else NAVY)
        sat_tx.set_text(f"飽和 {tt - s0:.1f} s 継続中" if s0 <= tt < s1 else (f"飽和は {dur:.1f} s で終了" if tt >= s1 else ""))
        sat_tx.set_color(RED if s0 <= tt < s1 else GREEN)
        if end:
            L.end_card(f"指令を増やせない状態が {dur:.1f} s。道路が約 {xs:.1f} % きついだけで線に届く計算",
                       f"観測: openpilot の操舵指令が上限 {lim:.0f} (ソフトの上限) に {dur:.1f} s 張り付いた。横加速度 約 {vals['ay_abs_mean_sat']:.1f} m/s²\n"
                       f"想定: 道路が約 {xs:.1f} % きつく修正が無ければ、飽和の終わりに余裕 {margin:.2f} m を使い切る ({xe:.0f} % なら {vals['e_end_example_m']:.1f} m)\n"
                       f"想定: 指令の余裕が回復しても、ずれは戻らない ({xe:.0f} % なら {vals['e_final_example_m']:.1f} m 残る。修正の操舵は記録に見えない)\n"
                       f"未確定: 必要な操舵トルク・車線の位置は記録に無い。実際のずれや逸脱は観測していない", head_fs=15)

    frames = SV.frame_schedule(V["fps"], lo, hi, ec["speed_segments"], {}, 0.0, ec["hold_start_s"], ec["hold_end_s"])   # 途中では止めない
    snaps = SV.encode_frames(fig, frames, draw, L.speed, V, out / "steer_sat_v3.mp4", [-3.0, 0.3, t4 + 0.3, (t_cross or 4.0) + 0.3, 4.9, s1 + 0.3, 6.5, t_ease + 0.3])
    plt.close(fig)
    for k_, im in snaps.items():
        plt.imsave(out / SV.snap_name(k_), im)
    vals.update(n_frames=len(frames), duration_s=round(len(frames) / V["fps"], 2), stage_subtitles=SUB)
    json.dump(vals, open(out / "steer_sat_v3_values.json", "w"), ensure_ascii=False, indent=1)
    return vals


# ---------------------------------------------------------------- 6 枚目


def video_steer_sat_v4(cfg, ec, out):
    """steer_sat_v3 から文字を減らした版。計算・画面の構成は v3 と同じ。ポップアップ・大きい札は出さない。
    設定した場面であることは ④ の説明文 1 か所と、画面下の注記で伝える"""
    from matplotlib.patches import Polygon
    D = load_steer_sat(ec, extra=tuple(ec["extra_signals"])); V = {**cfg["video"], **ec.get("encode", {})}; lo, hi = ec["window_s"]; t = D["t"]; vw = ec["view"]; P = SV.Persp(vw)
    rk = ec["risk"]; lim = D["lim"]; s0, s1 = sat_run(D); dur = s1 - s0
    cmd = np.abs(D["steer_cmd_tx"]); ay = np.abs(D["ay"]); ang = np.abs(D["angle_37"]); drv = np.abs(D["drv_torque"])
    pre = (t < s0) & (cmd < ec["stage2_cmd_abs"]); t2 = float(t[np.where(pre)[0][-1]] + D["dt"])
    t4 = s0 + ec["risk_start_after_sat_s"]
    margin = (rk["lane_w_m"] - rk["car_w_m"]) / 2
    M = steer_risk_model_smooth(D, s0, s1, rk, rk["x_example"])
    i0 = lambda tt: int(np.clip(np.searchsorted(t, tt - 1e-9), 0, len(t) - 1))
    e_t = np.interp(M["sv"], M["sg"], M["e"])                  # 時刻ごとの偏差 (例の x)
    wsat = (t >= s0) & (t < s1)
    cr = e_t > margin; t_cross = float(t[np.argmax(cr)]) if cr.any() else None
    t_ease = s1 + rk["ease_s"]

    def end_dev(x):
        Mx = steer_risk_model_smooth(D, s0, s1, rk, x); ex = np.interp(M["sv"], Mx["sg"], Mx["e"])
        i1 = i0(s1); vlat = float(M["v"][i1] * np.sin(np.interp(Mx["ss1"], Mx["sg"], Mx["po"] - Mx["ph"]) * -1))
        c = ex > margin
        return float(ex[i1]), (float(t[np.argmax(c)]) if c.any() else None), abs(vlat), float(ex[-1]), Mx["b"], float(np.min(Mx["kh_t"]))
    def bisect(j):
        lo_x, hi_x = 0.0, 0.2
        for _ in range(40):
            mid = (lo_x + hi_x) / 2; lo_x, hi_x = (mid, hi_x) if end_dev(mid)[j] < margin else (lo_x, mid)
        return hi_x
    x_star = bisect(0)                                           # 飽和の終わりに余裕を使い切る x
    x_star_final = bisect(3)                                     # 窓の終わり (道路と車の向きがそろった後) に余裕を使い切る x
    table = {f"{x:.3f}": dict(zip(("e_end_m", "t_reach_line_s", "lat_speed_end_mps", "e_final_m", "ease_b_per_m", "road_kappa_min_per_m"), end_dev(x))) for x in rk["x_table"]}
    # 描いた軌道と実測の整合 (軌道は車速と |ヨーレート| から作るので、舵角・横加速度と比べる)
    rr = np.deg2rad(np.abs(D["yaw"])); okc = np.isfinite(ang) & np.isfinite(rr); oka = np.isfinite(ay) & np.isfinite(rr)
    vms = np.nan_to_num(D["speed_kmh"]) / 3.6
    cons = dict(corr_abs_angle_vs_abs_yawrate=float(np.corrcoef(ang[okc], rr[okc])[0, 1]), corr_abs_ay_vs_v_times_yawrate=float(np.corrcoef(ay[oka], (vms * rr)[oka])[0, 1]),
                radius_by_interval_m={f"{a_:+.2f}..{b_:+.2f}": float(1 / np.mean(M["k"][(t >= a_) & (t < b_)])) for a_, b_ in ((s1, 6.0), (6.0, 6.6), (6.6, 7.2), (7.2, hi))},
                drv_abs_max_after_sat_raw=float(np.nanmax(drv[t >= s1])))
    kv = M["k"][wsat]; vv = M["v"][wsat]
    vals = dict(seg=D["seg"], window_s=[lo, hi], sat_start_s=s0, sat_end_s=s1, sat_cont_s=round(dur, 2), t_stage2_s=t2, t_risk_view_s=t4,
                speed_kmh_mean_sat=float(np.mean(vv) * 3.6), radius_mean_sat_m=float(1 / np.mean(kv)), radius_min_sat_m=float(1 / np.max(kv)),
                ay_abs_mean_sat=float(np.nanmean(ay[wsat])), vr_mean_sat=float(np.mean(vv * kv * vv)), angle_abs_max_sat_deg=float(np.nanmax(ang[wsat])),
                angle_abs_at_sat_start_deg=float(ang[i0(s0)]), eps_raw_range_sat=[float(np.nanmin(np.abs(D["eps_torque"][wsat]))), float(np.nanmax(np.abs(D["eps_torque"][wsat])))],
                drv_abs_max_sat_raw=float(np.nanmax(drv[wsat])), lane_margin_m=margin, x_example=rk["x_example"], dAy_example=float(rk["x_example"] * np.mean(vv * kv * vv)),
                e_end_example_m=float(e_t[i0(s1)]), t_reach_line_example_s=t_cross, x_star_use_up_margin=x_star,
                dAy_star=float(x_star * np.mean(vv * kv * vv)), sensitivity=table, speed_segments=ec["speed_segments"],
                e_final_example_m=float(e_t[-1]), x_star_final_use_up_margin=x_star_final, ease_end_s=t_ease, ease_b_example_per_m=M["b"],
                road_kappa_min_example_per_m=float(np.min(M["kh_t"])), consistency=cons, holds="なし (終わりのまとめだけ止める)")
    ST = ec["stages"]; t_st = [lo, t2, s0, t4, s1]; SC = [BLUE, ORANGE, RED, RED, GREEN]
    xe = rk["x_example"] * 100; xs = x_star * 100
    SUB = [f"openpilot が操舵。指令は上限の {cmd[t < t2].max() / lim * 100:.0f} % 以下",
           f"横加速度が増え、指令が上限に近づく",
           "",                                                     # 見出しと同じことなので書かない
           f"道路が車の曲がりより {xe:.0f} % きつく、運転者が修正しない場合",
           f"カーブが緩やかになり、指令が上限を下回る"]

    fig = plt.figure(figsize=V["size_in"], dpi=V["dpi"])
    L = SV.StoryLayout(fig, V["size_in"], THEME, "カーブで操舵指令が上限に張り付いた場面 (commaCarSegments、Prius、横の制御は openpilot)",
                       "数値・グラフは CAN の実測。道路・車は模式で、④ からの道路の形は設定 (車線の位置は記録に無い)。左右は未確認のため左カーブで描く", [s_["chip"] for s_ in ST], SC, P.hor, chip_x0=0.105, chip_dx=0.172, chip_fs=10, title_fs=11.5)
    ax, W2 = L.ax, L.W2
    asph = Polygon(np.zeros((3, 2)), fc="#8C939C", zorder=1, lw=0); ax.add_patch(asph)
    shoulder = Polygon(np.zeros((3, 2)), fc="#A9AFB6", zorder=1, lw=0); ax.add_patch(shoulder)
    risk_band = Polygon(np.zeros((3, 2)), fc=RED, alpha=0.45, zorder=1.6, lw=0, visible=False); ax.add_patch(risk_band)
    solid = [ax.plot([], [], color="white", lw=2.4, zorder=2)[0] for _ in range(2)]
    dash_polys = [Polygon(np.zeros((3, 2)), fc="white", zorder=2, lw=0) for _ in range(int(vw["view_ahead_m"] / vw["dash_period_m"]) + 3)]
    for pp in dash_polys:
        ax.add_patch(pp)
    posts = [ax.plot([], [], color="#5A6270", lw=1.5, zorder=2)[0] for _ in range(int(vw["view_ahead_m"] / vw["post_period_m"]) + 3)]
    l_center, = ax.plot([], [], color="#2E8B57", lw=2.6, ls=(0, (6, 4)), zorder=3, visible=False)     # 仮定の道路の車線の中央 (期待の軌道)
    l_path, = ax.plot([], [], color=ORANGE, lw=3.2, zorder=3.1, visible=False)                        # CAN から推定した車の軌道 (この先、窓の終わりまで)
    ego = SV.CarArt(ax)
    dev_ar = ax.annotate("", xy=(0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="<|-|>", color=RED, lw=3.5, mutation_scale=18), zorder=40, visible=False)
    dev_tx = ax.text(0, 0, "", fontsize=16, weight="bold", color=RED, ha="right", va="center", zorder=41, visible=False,
                     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=RED, lw=1, alpha=0.92))
    leg_bg = FancyBboxPatch((W2 - 0.285, 0.505), 0.27, 0.125, boxstyle="round,pad=0.01", fc="white", ec=STEEL, lw=0.8, alpha=0.92, zorder=40.5, visible=False)
    ax.add_patch(leg_bg)
    leg = [ax.text(W2 - 0.275, 0.61 - j * 0.04, txt, fontsize=10.5, weight="bold", color=c_, ha="left", va="center", zorder=41, visible=False)
           for j, (txt, c_) in enumerate((("━ ━ 車線の中央", "#2E8B57"), ("━━ 車の軌道", ORANGE), ("■ 車体が線を越える区間", RED)))]
    ego_tx = ax.text(-W2 + 0.03, 0.235, "", ha="left", va="center", fontsize=15, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    mode_tx = ax.text(-W2 + 0.03, 0.12, "", ha="left", va="center", fontsize=17, weight="bold", color="white", zorder=30, bbox=dict(boxstyle="round,pad=0.35", fc=BLUE, ec="none"))
    turn_tx = ax.text(W2 - 0.02, 0.03, "", ha="right", va="bottom", fontsize=11, color=NAVY, zorder=30, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=STEEL, lw=0.8))
    # ---- 右上: 操舵指令と上限 (実測)
    ag = fig.add_axes([0.655, 0.535, 0.33, 0.31])
    ag.set_xlim(lo, hi); ag.set_ylim(0, 1750); ag.grid(alpha=0.25); ag.tick_params(labelsize=9, labelbottom=False)
    ag.set_title("操舵指令と上限 (実測)", fontsize=12.5, weight="bold", color=NAVY, loc="left"); ag.set_ylabel("|指令| (生の値)", fontsize=9.5)
    ag.axhline(lim, color="#555555", ls="--", lw=1.6, zorder=3)
    ag.text(lo + 0.1, lim + 40, f"openpilot の指令の上限 {lim:.0f} (EPS の物理的な限界ではない)", fontsize=9, color="#444444", va="bottom", zorder=6)
    l_cmd, = ag.plot([], [], color=BLUE, lw=2.4, zorder=5)
    sat_fill = [None]
    sat_lab = ag.text((s0 + s1) / 2, 500, "", fontsize=12, color=RED, weight="bold", ha="center", va="center", zorder=6,
                      bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    v_s0 = ag.axvline(s0, color=RED, lw=1.6, visible=False, zorder=4); v_s1 = ag.axvline(s1, color=GREEN, lw=1.6, visible=False, zorder=4)
    cur = ag.axvline(lo, color=NAVY, lw=1, ls=":", zorder=4)
    ab = fig.add_axes([0.655, 0.335, 0.33, 0.15], sharex=ag)
    ab.set_ylim(0, 4); ab.grid(alpha=0.25); ab.tick_params(labelsize=9)
    ab.set_title("車の旋回: 横加速度 (実測)", fontsize=10.5, color=NAVY, loc="left"); ab.set_ylabel("m/s²", fontsize=9.5)
    ab.set_xlabel("飽和の始まりからの時間 [s]", fontsize=9.5)
    l_ay, = ab.plot([], [], color="black", lw=1.8)
    ab.axvspan(s0, s1, color=RED, alpha=0.08, lw=0)
    cur2 = ab.axvline(lo, color=NAVY, lw=1, ls=":")
    # ---- 右下: 制御の状態、ステアリング (実測の舵角)、指令の使用率と余裕
    ap = fig.add_axes([0.625, 0.045, 0.365, 0.215]); ap.set_xlim(0, 1); ap.set_ylim(0, 1); ap.axis("off")
    box_lka = FancyBboxPatch((0.0, 0.56), 0.33, 0.36, boxstyle="round,pad=0,rounding_size=0.04", fc=BLUE, ec="none"); ap.add_patch(box_lka)
    tx_lka = ap.text(0.165, 0.74, "", ha="center", va="center", fontsize=11.5, weight="bold", color="white", linespacing=1.3)
    box_drv = FancyBboxPatch((0.0, 0.08), 0.33, 0.36, boxstyle="round,pad=0,rounding_size=0.04", fc="#E9ECF1", ec="none"); ap.add_patch(box_drv)
    tx_drv = ap.text(0.165, 0.26, "", ha="center", va="center", fontsize=10.5, weight="bold", color=MUTED, linespacing=1.3)
    ap.text(0.47, 0.97, "舵角 (実測)", fontsize=10, weight="bold", color=NAVY, va="top", ha="center")
    aw = fig.add_axes([0.625 + 0.365 * 0.37, 0.06, 0.365 * 0.22, 0.215 * 0.70]); aw.set_xlim(-1.2, 1.2); aw.set_ylim(-1.2, 1.2); aw.set_aspect("equal", adjustable="box"); aw.axis("off")
    wheel = [None]
    ang_tx = ap.text(0.47, 0.02, "", fontsize=11, weight="bold", color=NAVY, ha="center", va="bottom")
    ap.text(0.63, 0.97, "指令の上限 1500 に対して", fontsize=10, weight="bold", color=NAVY, va="top")
    G = {}
    for key, lab, y in (("use", "使用率", 0.62), ("mar", "残りの指令余裕", 0.30)):
        ap.text(0.63, y + 0.13, lab, fontsize=10, color=NAVY, va="center")
        ap.add_patch(Rectangle((0.63, y - 0.07), 0.20, 0.14, fc="#E9ECF1", ec=STEEL, lw=0.8))
        G[key] = Rectangle((0.63, y - 0.07), 0.0, 0.14, fc=BLUE); ap.add_patch(G[key])
        G[key + "t"] = ap.text(0.845, y, "", fontsize=13, weight="bold", color=NAVY, va="center")
    sat_tx = ap.text(0.63, 0.02, "", fontsize=11, weight="bold", color=RED, va="bottom")

    def stage_of(tt):
        return max(k for k in range(5) if tt >= t_st[k] - 1e-9)

    def draw(tt, end=False):
        i = i0(tt); k = stage_of(tt); risk = tt >= t4          # 想定の表示は切り替えた後、まとめまで残す
        sc = float(np.interp(tt, t, M["sv"]))
        # 自車の姿勢 (観測の軌道) とカメラ
        ex_, ey_, ep_ = (float(np.interp(sc, M["sg"], M[q])) for q in ("xo", "yo", "po"))
        cam = SV.cam_frame(ex_, ey_, ep_, P.z0)
        cx_, cy_, cp_ = M["xh"], M["yh"], M["ph"]                 # 道路はいつも仮定の形 (飽和の始まりまでは車の軌道と同じ)。切り替えによる道路・位置の飛びを作らない
        sl = np.r_[np.arange(-12, 60, 1.0), np.arange(60, vw["view_ahead_m"], 4.0)] + sc
        X_, Y_, Pp = (np.interp(sl, M["sg"], a_) for a_ in (cx_, cy_, cp_))
        hw = rk["lane_w_m"] / 2
        off = lambda o: SV.offset_line(X_, Y_, Pp, o)
        def setp(pg, a, b):
            xy = SV.ground_poly(P, cam, *off(a), *off(b))
            pg.set_visible(xy is not None)
            if xy is not None:
                pg.set_xy(xy)
        setp(asph, 3 * hw + 0.6, -hw - 0.3); setp(shoulder, -hw - 0.3, -hw - 1.8)
        for ln, o in zip(solid, (3 * hw, -hw)):
            ln.set_data(*SV.ground_line(P, cam, *off(o)))
        per = vw["dash_period_m"]; k0 = int(np.floor((sc - 12) / per))
        for j, pg in enumerate(dash_polys):
            a_ = (k0 + j) * per; b_ = a_ + vw["dash_len_m"]; ss = np.linspace(a_, b_, 5)
            xs_, ys_, ps_ = (np.interp(ss, M["sg"], q) for q in (cx_, cy_, cp_))
            xy = SV.ground_poly(P, cam, *SV.offset_line(xs_, ys_, ps_, hw + 0.08), *SV.offset_line(xs_, ys_, ps_, hw - 0.08))
            pg.set_visible(xy is not None and b_ < sc + vw["view_ahead_m"])
            if xy is not None:
                pg.set_xy(xy)
        pp = vw["post_period_m"]; k1 = int(np.floor((sc - 12) / pp))
        for j, ln in enumerate(posts):
            s_ = (k1 + j) * pp; px_, py_ = SV.offset_line(*(np.interp([s_], M["sg"], q) for q in (cx_, cy_, cp_)), -hw - 3.2)
            Xp, zp = SV.to_cam(np.c_[px_, py_], cam)
            if zp[0] > 1:
                (xa, ya), (xb, yb) = P(Xp[0], zp[0], 0), P(Xp[0], zp[0], 1.1); ln.set_data([xa, xb], [ya, yb])
            else:
                ln.set_data([], [])
        # 想定リスク場面の重ね描き
        for a_ in (l_center, l_path, dev_ar, dev_tx, leg_bg, *leg):
            a_.set_visible(risk)
        risk_band.set_visible(False)
        if risk:
            l_center.set_data(*SV.ground_line(P, cam, *off(0.0)))
            sp_ = np.linspace(sc, M["sv"][-1], 60)
            l_path.set_data(*SV.ground_line(P, cam, np.interp(sp_, M["sg"], M["xo"]), np.interp(sp_, M["sg"], M["yo"])))
            sel = (M["sg"] >= sc) & (M["sg"] <= M["sv"][-1]) & (M["e"] > margin)
            if sel.any():
                sr = M["sg"][sel]; xb_, yb_, pb_ = M["xh"][sel], M["yh"][sel], M["ph"][sel]
                xy = SV.ground_poly(P, cam, *SV.offset_line(xb_, yb_, pb_, -hw + 0.05), *SV.offset_line(xb_, yb_, pb_, -hw - 1.6))
                if xy is not None:
                    risk_band.set_xy(xy); risk_band.set_visible(True)
            e_now = float(np.interp(sc, M["sg"], M["e"])); sa = sc + vw["car_len_m"] + 0.5     # 車の前の端の地面で、車線の中央から車の軌道までを矢印にする
            hx_, hy_ = (np.interp([sa], M["sg"], M[q]) for q in ("xh", "yh")); ox_, oy_ = (np.interp([sa], M["sg"], M[q]) for q in ("xo", "yo"))
            Xc, zc = SV.to_cam(np.c_[np.r_[hx_, ox_], np.r_[hy_, oy_]], cam)
            pa = P(Xc[0], zc[0], 0.0); pb = P(Xc[1], zc[1], 0.0)
            dev_ar.xy = pb; dev_ar.set_position(pa)
            col = RED if e_now > margin else ORANGE
            dev_tx.set_position((W2 - 0.02, 0.34)); dev_tx.set_color(col); dev_tx.get_bbox_patch().set_edgecolor(col)
            if tt >= s1:
                dev_tx.set_text(f"外側へ {max(e_now, 0):.2f} m")
            else:
                dev_tx.set_text(f"外側へ {max(e_now, 0):.2f} m")
        ego.update(SV.car_polys(P, P.z0, 0.0, vw, RED if D["sat"][i] else BLUE, False), 20)
        ego_tx.set_text(f"自車 {D['speed_kmh'][i]:.0f} km/h")
        if D["sat"][i]:
            mode_tx.set_text("操舵指令が飽和"); mode_tx.get_bbox_patch().set_facecolor(RED)
        else:
            mode_tx.set_text("openpilot が操舵"); mode_tx.get_bbox_patch().set_facecolor(BLUE)
        kk = M["k"][i]
        turn_tx.set_text(f"旋回の半径 約 {1 / kk:.0f} m" if kk > 1 / 2000 else "ほぼ直進")
        L.popup()                                               # ポップアップは出さない (段階の見出しとグラフの縦線で示す)
        L.stage(k, f"{'①②③④⑤'[k]} {ST[k]['title']}", SUB[k], end)
        # グラフ
        w = t <= tt + 1e-9
        l_cmd.set_data(t[w], cmd[w]); l_ay.set_data(t[w], ay[w])
        if sat_fill[0] is not None:
            sat_fill[0].remove()
        sat_fill[0] = ag.fill_between(t, 0, 1, where=w & D["sat"], color=RED, alpha=0.15, lw=0, transform=ag.get_xaxis_transform(), zorder=1)
        v_s0.set_visible(tt >= s0); v_s1.set_visible(tt >= s1)
        sat_lab.set_visible(tt >= s0); sat_lab.set_text(f"飽和 {min(tt, s1) - s0:.1f} s" + (" 継続中" if tt < s1 else ""))
        cur.set_xdata([tt, tt]); cur2.set_xdata([tt, tt])
        L.clock.set_text(f"t = {tt:+.2f} s  (0 = 飽和の始まり)")
        # 状態・ステアリング・ゲージ
        lka_on = D["lka_state"][i] == 5 and D["steer_req_tx"][i] == 1
        box_lka.set_facecolor(BLUE if lka_on else "#E9ECF1"); tx_lka.set_color("white" if lka_on else MUTED)
        tx_lka.set_text("openpilot の\n車線維持 作動中" if lka_on else "車線維持\n停止")
        tx_drv.set_text(f"運転者の操舵トルク\n{drv[i]:.0f} (生の値)")
        if wheel[0]:
            for a_ in wheel[0]:
                a_.remove()
        wheel[0] = steering_wheel(aw, ang[i], RED if D["sat"][i] else NAVY)
        ang_tx.set_text(f"舵角 {ang[i]:.1f}°")
        use = min(cmd[i] / lim, 1.0); sat_ = bool(D["sat"][i])
        G["use"].set_width(0.20 * use); G["use"].set_facecolor(RED if sat_ else BLUE); G["uset"].set_text(f"{use * 100:.0f} %"); G["uset"].set_color(RED if sat_ else NAVY)
        G["mar"].set_width(0.20 * (1 - use)); G["mar"].set_facecolor(GREEN); G["mart"].set_text(f"{(1 - use) * 100:.0f} %"); G["mart"].set_color(RED if sat_ else NAVY)
        sat_tx.set_text("")                                       # 飽和の時間はグラフに出すので、ここでは重ねない
        sat_tx.set_color(RED if s0 <= tt < s1 else GREEN)
        if end:
            L.end_card(f"指令を増やせない状態が {dur:.1f} s 続いた",
                       f"操舵指令が上限 {lim:.0f} に {dur:.1f} s 張り付いた (横加速度 約 {vals['ay_abs_mean_sat']:.1f} m/s²)\n"
                       f"道路が {xs:.1f} % きついだけで、修正が無ければ線に届く。余裕が戻っても、ずれは戻らない\n"
                       f"車線の位置・必要な操舵トルクは記録に無い", head_fs=17)

    frames = SV.frame_schedule(V["fps"], lo, hi, ec["speed_segments"], {}, 0.0, ec["hold_start_s"], ec["hold_end_s"])   # 途中では止めない
    snaps = SV.encode_frames(fig, frames, draw, L.speed, V, out / "steer_sat_v4.mp4", [-3.0, 0.3, t4 + 0.3, (t_cross or 4.0) + 0.3, 4.9, s1 + 0.3, 6.5, t_ease + 0.3])
    plt.close(fig)
    for k_, im in snaps.items():
        plt.imsave(out / SV.snap_name(k_), im)
    vals.update(n_frames=len(frames), duration_s=round(len(frames) / V["fps"], 2), stage_subtitles=SUB)
    json.dump(vals, open(out / "steer_sat_v4_values.json", "w"), ensure_ascii=False, indent=1)
    return vals


# ---------------------------------------------------------------- 6 枚目

def video_device_stop(cfg, ec, out):
    import pandas as pd
    import device_stop_event as DS
    sc = yaml.safe_load(open(REPO / ec["slides_config"]))["device_stop"]
    ecfg = yaml.safe_load(open(REPO / sc["event_config"])); E = pd.read_csv(REPO / sc["events_csv"]); ev = dict(zip(E.event, E.t_rel_s))
    rx, sig = DS.load(ecfg, ecfg["seg"]); t0 = ecfg["t_ref"]; lo, hi = ec["window_s"]; V = cfg["video"]
    Pn = pd.read_csv(REPO / sc["panda_csv"]); cs = sc["camera_canstate"]
    Pn["err_rate"] = Pn[f"{cs}_totalErr"].diff() / Pn.t_rel.diff()
    first_err = float(Pn.t_rel[Pn[f"{cs}_totalErr"].diff() > 0].iloc[0]); prev_ok = float(Pn.t_rel[Pn.t_rel < first_err].iloc[-1])
    xt, rt = DS.frame_rate(rx.can.t[rx.can.src >= 128], t0, lo, hi, sc["rate_bin_s"])
    t_last = ev["openpilot の最後の送信 (すべてのアドレス)"]; t_gap = ev["記録 (受信・送信のすべて) の途切れの始まり"]
    t_lka = ev["EPS の LKA_STATE が 9 (temporary_fault2)"]; t_acc = ev["ACC の作動 (CRUISE_ACTIVE) が 0"]
    t_drv = [v for kk, v in ev.items() if kk.startswith("運転者のトルク")][0]
    EVS = [((prev_ok + first_err) / 2, "① カメラ側 CAN のエラー開始", RED), (t_last, "② 装置の送信がすべて止まる", RED),
           (t_lka, "③ EPS が異常を示し操舵支援が外れる", NAVY), (t_acc, "④ ACC が外れる", GREEN), (t_drv, "⑤ 運転者が操舵を始める", ORANGE)]

    def S(k):
        tt, vv = sig[k]; w = (tt > t0 + lo - 0.5) & (tt < t0 + hi + 0.5); return tt[w] - t0, vv[w].astype(float)
    tl, lv = S("lka_state"); tc, cv = S("cruise_active"); td, dv = S("torque_drv"); tsp, sv = S("speed_kmh")
    vals = dict(seg=ecfg["seg"], err_first_between=[prev_ok, first_err], events={n: round(x, 3) for x, n, _ in EVS}, note_event1="①の時刻は 10 Hz の記録の間の中点 (表示は範囲)", log_gap=[t_gap, 0.0], playback_speed=ec["speed"])
    fig = plt.figure(figsize=V["size_in"], dpi=V["dpi"])
    header(fig, "commaCarSegments の実測から作った場面 ― 後付け装置の通信途絶による支援の喪失 (参考事例、RAV4 約 116 km/h)",
           f"左: 実測の時刻に合わせた構成の模式。エラーは装置 (panda) の 10 Hz の計数から。−0.37〜0 s は記録が途切れ、値は前の値のまま。"
           f"エラーが停止の原因かは確定していない。{ec['speed']} 倍速")
    al = fig.add_axes([0.015, 0.08, 0.44, 0.82]); al.set_xlim(0, 1); al.set_ylim(0, 1); al.axis("off")
    al.text(0.0, 0.985, "構成と状態 (模式)", fontsize=11, weight="bold", color=NAVY, va="top")
    def bx(x, y, w, h, txt, fc, ec_):
        al.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.02", fc=fc, ec=ec_, lw=1.6))
        al.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=10.5, color=NAVY)
    bx(0.00, 0.76, 0.24, 0.15, "前方カメラ\n(純正 ADAS)", PALE, BLUE); bx(0.37, 0.76, 0.26, 0.15, "後付けの装置\n(openpilot)", "#FFF1E3", ORANGE)
    bx(0.76, 0.76, 0.24, 0.15, "車の CAN\n(EPS・ACC)", PALE, BLUE)
    l1, = al.plot([0.24, 0.37], [0.835, 0.835], color=STEEL, lw=5, solid_capstyle="butt")
    l2, = al.plot([0.63, 0.76], [0.835, 0.835], color=BLUE, lw=5, solid_capstyle="butt")
    x1 = al.text(0.305, 0.835, "", ha="center", va="center", fontsize=20, color=RED, weight="bold")
    lt1 = al.text(0.305, 0.72, "", ha="center", fontsize=9.5, color=RED); lt2 = al.text(0.695, 0.72, "", ha="center", fontsize=9.5, color=BLUE)
    # 支援の表示
    lamps = {}
    for j, (k, lab) in enumerate((("lka", "操舵支援"), ("acc", "ACC"))):
        y = 0.56 - j * 0.09
        lamps[k] = plt.Circle((0.04, y), 0.022, color="#4E8F3A"); al.add_patch(lamps[k])
        al.text(0.08, y, lab, va="center", fontsize=11, color=NAVY, weight="bold"); lamps[k + "_t"] = al.text(0.25, y, "", va="center", fontsize=11, color=NAVY)
    vals_tx = al.text(0.0, 0.34, "", fontsize=10.5, color=NAVY, va="top", linespacing=1.6)
    gap_tx = al.text(0.0, 0.62, "", fontsize=10.5, color=MUTED, weight="bold")
    log_tx = [al.text(0.50, 0.60 - j * 0.075, "", fontsize=10, va="top", color=c, weight="bold") for j, (_, _, c) in enumerate(EVS)]
    al.text(0.52, 0.665, "出来事 (時刻は EPS が異常を示した時刻から)", fontsize=10, color=NAVY, weight="bold")
    # 右
    axs = right_axes(fig, 3, [1.1, 0.9, 1.0], right=0.93); a0, a1, a2 = axs; P = Prog()
    pt = Pn.t_rel.to_numpy(); pe = (Pn.err_rate / 1000).to_numpy()
    P.line(a0, pt, pe, step=True, color=RED, lw=2, label="カメラ側 CAN のエラー [千回/s]"); P.line(a0, xt, rt / 1000, step=True, color=BLUE, lw=1.8, label="装置の送信 [千フレーム/s]")
    a0.set_ylim(-0.2, 5.4); a0.set_ylabel("千 / s", fontsize=10); a0.legend(fontsize=8.6, loc="center left"); a0.set_title("通信", fontsize=10.5, loc="left", color=NAVY)
    P.line(a1, tl, (lv == 5).astype(float) + 0.04, step=True, color=NAVY, lw=2, label="操舵支援 (LKA_STATE が作動)")
    P.line(a1, tc, cv - 0.04, step=True, color=GREEN, lw=2, ls="--", label="ACC")
    a1.set_ylim(-0.3, 1.4); a1.set_yticks([0, 1]); a1.set_yticklabels(["解除", "作動"]); a1.legend(fontsize=8.6, loc="center left")
    a1.set_title("支援の状態 (車の CAN)", fontsize=10.5, loc="left", color=NAVY)
    P.line(a2, td, dv, color=ORANGE, lw=1.8, label="運転者のトルク (生の値)"); a2.set_ylabel("生の値", fontsize=10, color=ORANGE)
    a2b = a2.twinx(); a2b.plot(tsp, sv, color=NAVY, alpha=0.22, lw=0.9); hs, = a2b.plot([], [], color=NAVY, lw=1.5, label="車速"); P.items.append((hs, tsp, sv))
    a2b.set_ylabel("車速 [km/h]", fontsize=9.5, color=NAVY); a2b.tick_params(labelsize=9)
    a2.set_title("運転者のトルク (橙、生の値) と車速 (紺、右の軸)", fontsize=10.5, loc="left", color=NAVY)
    a2.set_xlabel("EPS が異常を示した時刻 (LKA_STATE 5→9) からの時間 [s]", fontsize=10); a2.set_xlim(lo, hi)
    for a in axs:
        a.axvspan(t_gap, 0, color=STEEL, alpha=0.15, lw=0)
    evlines = [[a.axvline(x, color=c, ls=":", lw=1.4, visible=False) for a in axs] for x, _, c in EVS]
    evtags = [a0.text(x, 1.02, n[0], color=c, fontsize=11, weight="bold", ha="center", transform=a0.get_xaxis_transform(), visible=False) for x, n, c in EVS]
    curs = [a.axvline(lo, color=NAVY, lw=1.5) for a in axs]
    clock = fig.text(0.50, 0.905, "", fontsize=12.5, weight="bold", color=NAVY)

    def val_at(tt_, xx, yy):
        j = np.searchsorted(xx, tt_, side="right") - 1
        return yy[j] if j >= 0 else np.nan

    def draw(tt):
        er = val_at(tt, pt, pe); tx = val_at(tt, xt, rt); lk = val_at(tt, tl, lv); ac = val_at(tt, tc, cv); dr = val_at(tt, td, dv); sp = val_at(tt, tsp, sv)
        err = np.nan_to_num(er) > 0
        l1.set_color(RED if err else STEEL); x1.set_text("×" if err else ""); lt1.set_text(f"エラー {er * 1000:,.0f} 回/s" if err else "")
        l2.set_color(BLUE if tx > 0 else "#D0D5DC"); l2.set_linestyle("-" if tx > 0 else ":"); lt2.set_text(f"送信 {tx:,.0f} フレーム/s" if tx > 0 else "送信 0"); lt2.set_color(BLUE if tx > 0 else RED)
        ok_l = lk == 5; lamps["lka"].set_color("#4E8F3A" if ok_l else "#B8C2CF"); lamps["lka_t"].set_text(LKA_NAME.get(int(lk), f"状態 {lk:.0f}") if np.isfinite(lk) else "")
        lamps["lka_t"].set_color(NAVY if ok_l else RED)
        ok_a = ac > 0.5; lamps["acc"].set_color("#4E8F3A" if ok_a else "#B8C2CF"); lamps["acc_t"].set_text("作動" if ok_a else "解除"); lamps["acc_t"].set_color(NAVY if ok_a else RED)
        gap_tx.set_text("記録が途切れている区間 (値は前の値のまま)" if t_gap <= tt < 0 else "")
        vals_tx.set_text(f"車速 {sp:.1f} km/h\n運転者のトルク {dr:+.0f} (生の値)")
        for j, (x, n, c) in enumerate(EVS):
            on = tt >= x
            tlab = f"{prev_ok:+.2f}〜{first_err:+.2f} s" if j == 0 else f"{x:+.2f} s"
            log_tx[j].set_text(f"{n}  ({tlab})" if on else ""); evtags[j].set_visible(on)
            for h in evlines[j]:
                h.set_visible(on)
        P.update(tt)
        for c in curs:
            c.set_xdata([tt, tt])
        clock.set_text(f"t = {tt:+.2f} s")

    snaps, nf = encode(fig, draw, lo, hi, ec["speed"], V, out / "device_stop.mp4", [-1.0, -0.2, 1.0, 3.0])
    plt.close(fig); save_snaps(snaps, out / "device_stop_frames.png")
    vals.update(n_frames=nf, duration_s=round(nf / V["fps"], 2)); json.dump(vals, open(out / "device_stop_values.json", "w"), ensure_ascii=False, indent=1)
    return vals


def video_device_stop_v2(cfg, ec, out):
    """6 枚目の作り直し (4・5 枚目と同じ構成)。左に直線の道路の走行場面 (模式。区間の旋回の半径は 1.5 km 超) と構成図、右に実測のグラフ。
    ポップアップは出さず、出来事は段階の見出しとグラフの縦線で示す。場面・時刻は device_stop (r35) と同じ (新しい解析なし)"""
    from matplotlib.patches import Polygon
    import pandas as pd
    import device_stop_event as DS
    sc = yaml.safe_load(open(REPO / ec["slides_config"]))["device_stop"]
    ecfg = yaml.safe_load(open(REPO / sc["event_config"])); E = pd.read_csv(REPO / sc["events_csv"]); ev = dict(zip(E.event, E.t_rel_s))
    rx, sig = DS.load(ecfg, ecfg["seg"]); t0 = ecfg["t_ref"]; lo, hi = ec["window_s"]
    V = {**cfg["video"], **ec.get("encode", {})}; vw = ec["view"]; P = SV.Persp(vw)
    Pn = pd.read_csv(REPO / sc["panda_csv"]); cs = sc["camera_canstate"]
    Pn["err_rate"] = Pn[f"{cs}_totalErr"].diff() / Pn.t_rel.diff()
    first_err = float(Pn.t_rel[Pn[f"{cs}_totalErr"].diff() > 0].iloc[0]); prev_ok = float(Pn.t_rel[Pn.t_rel < first_err].iloc[-1])
    xt, rt = DS.frame_rate(rx.can.t[rx.can.src >= 128], t0, lo, hi, sc["rate_bin_s"])
    t_last = ev["openpilot の最後の送信 (すべてのアドレス)"]; t_gap = ev["記録 (受信・送信のすべて) の途切れの始まり"]
    t_lka = ev["EPS の LKA_STATE が 9 (temporary_fault2)"]; t_acc = ev["ACC の作動 (CRUISE_ACTIVE) が 0"]
    t_drv = [v for kk, v in ev.items() if kk.startswith("運転者のトルク")][0]
    t_err = (prev_ok + first_err) / 2

    def S(k):
        tt, vv = sig[k]; w = (tt > t0 + lo - 0.5) & (tt < t0 + hi + 0.5); return tt[w] - t0, vv[w].astype(float)
    tl, lv = S("lka_state"); tc, cv = S("cruise_active"); td, dv = S("torque_drv"); tsp, spv = S("speed_kmh")
    pt = Pn.t_rel.to_numpy(); pe = Pn.err_rate.to_numpy()

    def val_at(tt_, xx, yy):
        j = np.searchsorted(xx, tt_, side="right") - 1
        return yy[j] if j >= 0 else np.nan
    ST = ec["stages"]; t_st = [lo, t_err, t_last, t_lka, t_drv]; SC = [BLUE, ORANGE, RED, RED, NAVY]
    sp0 = float(np.nanmean(spv[tsp < t_lka]))
    SUB = ["", "", f"直後の {-t_gap:.2f} s は記録が途切れる (グラフの灰色)", "", ""]
    vals = dict(seg=ecfg["seg"], window_s=[lo, hi], err_first_between=[prev_ok, first_err], t_stage=dict(zip([s_["chip"] for s_ in ST], t_st)),
                t_tx_stop_s=t_last, t_lka_s=t_lka, t_acc_s=t_acc, t_driver_s=t_drv, log_gap=[t_gap, 0.0], speed_kmh_mean_before=sp0,
                tx_stop_to_acc_off_s=t_acc - t_last, speed_segments=ec["speed_segments"], stage_subtitles=SUB)

    fig = plt.figure(figsize=V["size_in"], dpi=V["dpi"])
    L = SV.StoryLayout(fig, V["size_in"], THEME, "後付け装置の通信が途絶え、操舵支援と ACC が外れた場面 (参考事例、commaCarSegments、RAV4)",
                       "グラフは車の CAN と装置 (panda) の記録。道路・車・構成図は模式。エラーが送信停止の原因かは確定していない",
                       [s_["chip"] for s_ in ST], SC, P.hor, chip_x0=0.10, chip_dx=0.18, chip_fs=10, title_fs=11.5)
    ax, W2 = L.ax, L.W2
    # ---- 道路 (直線)
    hw = vw["lane_w_m"] / 2; ego_X = 0.0
    def gp(a, b, z0_, z1_):
        zz = np.linspace(max(z0_, 0.6), z1_, 30)
        pa = np.column_stack(P(np.full_like(zz, a), zz)); pb = np.column_stack(P(np.full_like(zz, b), zz)); return np.r_[pa, pb[::-1]]
    ax.add_patch(Polygon(gp(-hw - 0.3, 3 * hw + 0.6, 0.6, vw["view_ahead_m"]), fc="#8C939C", zorder=1, lw=0))
    ax.add_patch(Polygon(gp(-hw - 1.8, -hw - 0.3, 0.6, vw["view_ahead_m"]), fc="#A9AFB6", zorder=1, lw=0))
    for o in (3 * hw, -hw):
        zz = np.linspace(0.6, vw["view_ahead_m"], 60); ax.plot(*P(np.full_like(zz, o), zz), color="white", lw=2.4, zorder=2)
    dash_polys = [Polygon(np.zeros((3, 2)), fc="white", zorder=2, lw=0) for _ in range(int(vw["view_ahead_m"] / vw["dash_period_m"]) + 2)]
    for pp in dash_polys:
        ax.add_patch(pp)
    posts = [ax.plot([], [], color="#5A6270", lw=1.5, zorder=2)[0] for _ in range(int(vw["view_ahead_m"] / vw["post_period_m"]) + 2)]
    ego = SV.CarArt(ax)
    s_of_t = lambda tt_: float(np.interp(tt_, tsp, np.r_[0.0, np.cumsum(np.diff(tsp) * spv[:-1] / 3.6)]))
    # ---- 構成図 (模式)
    bx0 = W2 - 0.50; by = 0.555
    ax.add_patch(FancyBboxPatch((bx0 - 0.015, by - 0.075), 0.50, 0.135, boxstyle="round,pad=0.01", fc="white", ec=STEEL, lw=0.8, alpha=0.93, zorder=40))
    for x_, lab, c_ in ((bx0, "前方\nカメラ", BLUE), (bx0 + 0.175, "後付け\n装置", ORANGE), (bx0 + 0.35, "車の\nEPS・ACC", BLUE)):
        ax.add_patch(FancyBboxPatch((x_, by - 0.035), 0.125, 0.075, boxstyle="round,pad=0,rounding_size=0.01", fc="#FFF1E3" if c_ == ORANGE else PALE, ec=c_, lw=1.5, zorder=41))
        ax.text(x_ + 0.0625, by + 0.002, lab, ha="center", va="center", fontsize=9.5, color=NAVY, weight="bold", zorder=42, linespacing=1.1)
    ln1, = ax.plot([bx0 + 0.125, bx0 + 0.175], [by, by], color=STEEL, lw=5, solid_capstyle="butt", zorder=41)
    ln2, = ax.plot([bx0 + 0.30, bx0 + 0.35], [by, by], color=BLUE, lw=5, solid_capstyle="butt", zorder=41)
    x1 = ax.text(bx0 + 0.15, by, "", ha="center", va="center", fontsize=22, color=RED, weight="bold", zorder=43)
    lt1 = ax.text(bx0 + 0.15, by - 0.06, "", ha="center", va="center", fontsize=9.5, color=RED, weight="bold", zorder=43)
    lt2 = ax.text(bx0 + 0.325, by - 0.06, "", ha="center", va="center", fontsize=9.5, color=BLUE, weight="bold", zorder=43)
    # ---- 左下: 車速と支援の状態
    ego_tx = ax.text(-W2 + 0.03, 0.31, "", ha="left", va="center", fontsize=15, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    pill = {k: ax.text(-W2 + 0.03, 0.20 - j * 0.09, "", ha="left", va="center", fontsize=16, weight="bold", color="white", zorder=30,
                       bbox=dict(boxstyle="round,pad=0.35", fc=BLUE, ec="none")) for j, k in enumerate(("lka", "acc"))}
    # ---- 右: 実測のグラフ
    def rax(rect, title):
        a = fig.add_axes(rect); a.set_xlim(lo, hi); a.grid(alpha=0.25); a.tick_params(labelsize=9)
        a.set_title(title, fontsize=11, weight="bold", color=NAVY, loc="left"); a.axvspan(t_gap, 0, color=STEEL, alpha=0.18, lw=0); return a
    a0 = rax([0.655, 0.60, 0.33, 0.24], "通信 (装置の記録)"); a0.set_ylim(-0.2, 5.6); a0.set_ylabel("千 / s", fontsize=9.5); a0.tick_params(labelbottom=False)
    l_err, = a0.plot([], [], color=RED, lw=2, drawstyle="steps-post", label="カメラ側 CAN のエラー")
    l_tx, = a0.plot([], [], color=BLUE, lw=1.8, drawstyle="steps-post", label="装置の送信")
    a0.legend(fontsize=9, loc="center left")
    a1 = rax([0.655, 0.355, 0.33, 0.16], "支援の状態 (車の CAN)"); a1.set_ylim(-0.3, 1.4); a1.set_yticks([0, 1]); a1.set_yticklabels(["解除", "作動"]); a1.tick_params(labelbottom=False)
    l_lka, = a1.plot([], [], color=NAVY, lw=2.2, drawstyle="steps-post", label="操舵支援")
    l_acc, = a1.plot([], [], color=GREEN, lw=2.2, ls="--", drawstyle="steps-post", label="ACC")
    a1.legend(fontsize=9, loc="center left")
    a2 = rax([0.655, 0.085, 0.33, 0.19], "運転者の操舵トルク (生の値)"); a2.set_ylim(-110, 230)
    a2.set_xlabel("EPS が異常を示した時刻からの時間 [s]", fontsize=9.5)
    l_drv, = a2.plot([], [], color=ORANGE, lw=1.8)
    axs = (a0, a1, a2)
    EVX = list(zip(t_st[1:], "②③④⑤", SC[1:])) + [(t_acc, "", GREEN)]
    evl = [[a.axvline(x, color=c, ls=":", lw=1.4, visible=False) for a in axs] for x, _, c in EVX]
    evt = [a0.text(x + (0.06 if n == "③" else -0.06 if n == "②" else 0.06), 0.93, n, color=c, fontsize=11, weight="bold", ha="right" if n == "②" else "left", va="center",
                   transform=a0.get_xaxis_transform(), visible=False, zorder=6) for x, n, c in EVX]
    curs = [a.axvline(lo, color=NAVY, lw=1, ls=":") for a in axs]

    def stage_of(tt):
        return max(k for k in range(5) if tt >= t_st[k] - 1e-9)

    def draw(tt, end=False):
        k = stage_of(tt); s_ = s_of_t(tt)
        # 道路の破線・ポール (車の進んだ距離で流す)
        per = vw["dash_period_m"]; off_ = s_ % per
        for j, pg in enumerate(dash_polys):
            z_a = j * per - off_ - P.z0 + P.z0; z_b = z_a + vw["dash_len_m"]
            if z_b <= 0.6:
                pg.set_visible(False); continue
            zz = np.linspace(max(z_a, 0.6), z_b, 5)
            pg.set_xy(np.r_[np.column_stack(P(np.full_like(zz, hw + 0.08), zz)), np.column_stack(P(np.full_like(zz, hw - 0.08), zz))[::-1]]); pg.set_visible(True)
        pp = vw["post_period_m"]; offp = s_ % pp
        for j, ln in enumerate(posts):
            z_ = j * pp - offp + 2.0
            if z_ > 1:
                (xa, ya), (xb, yb) = P(-hw - 3.2, z_, 0), P(-hw - 3.2, z_, 1.1); ln.set_data([xa, xb], [ya, yb])
            else:
                ln.set_data([], [])
        ego.update(SV.car_polys(P, P.z0, ego_X, vw, BLUE, False), 20)
        # 構成図
        er = val_at(tt, pt, pe); tx = val_at(tt, xt, rt); err = np.nan_to_num(er) > 0; txo = np.nan_to_num(tx) > 0
        ln1.set_color(RED if err else STEEL); x1.set_text("×" if err else ""); lt1.set_text("エラー" if err else "")
        ln2.set_color(BLUE if txo else "#C9D0D8"); ln2.set_linestyle("-" if txo else ":"); lt2.set_text("" if txo else "送信 0"); lt2.set_color(RED)
        # 状態
        ego_tx.set_text(f"自車 {val_at(tt, tsp, spv):.0f} km/h")
        lk = val_at(tt, tl, lv) == 5; ac = val_at(tt, tc, cv) > 0.5
        for key, on, name in (("lka", lk, "操舵支援"), ("acc", ac, "ACC")):
            pill[key].set_text(f"{name} {'作動' if on else '解除'}"); pill[key].get_bbox_patch().set_facecolor(BLUE if on else "#9AA5B4")
        L.popup()
        L.stage(k, f"{'①②③④⑤'[k]} {ST[k]['title']}", SUB[k], end)
        # グラフ
        w = pt <= tt; l_err.set_data(pt[w], pe[w] / 1000)
        w = xt <= tt; l_tx.set_data(xt[w], rt[w] / 1000)
        w = tl <= tt; l_lka.set_data(tl[w], (lv[w] == 5).astype(float) + 0.04)
        w = tc <= tt; l_acc.set_data(tc[w], cv[w] - 0.04)
        w = td <= tt; l_drv.set_data(td[w], dv[w])
        for j, (x, _, _) in enumerate(EVX):
            on = tt >= x - 1e-9; evt[j].set_visible(on)
            for h in evl[j]:
                h.set_visible(on)
        for c in curs:
            c.set_xdata([tt, tt])
        L.clock.set_text(f"t = {tt:+.2f} s")
        if end:
            L.end_card(f"送信停止から約 {t_acc - t_last:.0f} s で、操舵支援と ACC が外れた",
                       f"CAN エラー → 送信停止 → 操舵支援・ACC の解除 → 運転者が操舵 ({t_drv - t_lka:.1f} s 後)\n"
                       f"車速 約 {sp0:.0f} km/h。運転者への警報の有無は記録に無い", head_fs=17)

    frames = SV.frame_schedule(V["fps"], lo, hi, ec["speed_segments"], {}, 0.0, ec["hold_start_s"], ec["hold_end_s"])
    snaps = SV.encode_frames(fig, frames, draw, L.speed, V, out / "device_stop_v2.mp4", [-1.5, t_err + 0.05, t_last + 0.1, 0.3, t_acc + 0.1, t_drv + 0.3])
    plt.close(fig)
    for k_, im in snaps.items():
        plt.imsave(out / SV.snap_name(k_), im)
    vals.update(n_frames=len(frames), duration_s=round(len(frames) / V["fps"], 2))
    json.dump(vals, open(out / "device_stop_v2_values.json", "w"), ensure_ascii=False, indent=1)
    return vals


# ---------------------------------------------------------------- S041: ADAS と運転者の加減速入力の対立 (acc_limit_v6 と同じ画面の構成)
def fill_lead_gap(D, G, m, r, ec, hz):
    """先行車の欠けを、欠けの前後と同じレーダーのトラック (同じ枠の番号) の値で埋める。前後の端で距離が jump_m 以内につながり、
    欠けの中の 1 刻みの変化も jump_m 以内のときだけ。埋めた点の印 D["filled"] と、確かめた値の一覧を返す"""
    from electrical import additional_extract as AX
    from electrical.additional_lead_lat import tracks
    from electrical.additional_screen import runs
    from near_miss.io.rlog import load_schema
    fc = ec["lead_fill"]; scfg = yaml.safe_load(open(REPO / ec["survey_config"]))
    lead_cfg = yaml.safe_load(open(REPO / scfg["lead_config"]))["lead"]; root = REPO / yaml.safe_load(open(REPO / scfg["survey_config"]))["sample"]["toyota_root"]
    s = AX.read(root / r.seg / "rlog.zst", load_schema()); t0 = float(min(s.t[0], s.P[0, 0] if len(s.P) else s.t[0]))
    T = tracks(s, lead_cfg["radar"][r.key], lead_cfg["track_fields"]); T = T[T.valid > 0]; T["t"] = T.t - t0 - r.t
    t = D["t"]; lid = np.asarray(G["lead_id"], float)[m]; D["filled"] = np.zeros(t.size, bool); log = []
    for a, b in runs(~np.isfinite(D["lead_d"])):
        if a == 0 or b >= t.size or not np.isfinite(D["lead_d"][b]):
            continue
        ka, kb = lid[a - 1], lid[b]; rec = dict(gap_s=[float(t[a]), float(t[b - 1])], slot_before=ka, slot_after=kb, used=False)
        if ka == kb:
            S_ = T[T.trk == int(ka)].sort_values("t"); tt_ = S_.t.to_numpy()
            j = np.clip(np.searchsorted(tt_, t[a - 1:b + 1]), 1, len(tt_) - 1); j = np.where(np.abs(tt_[j - 1] - t[a - 1:b + 1]) < np.abs(tt_[j] - t[a - 1:b + 1]), j - 1, j)
            near = np.abs(tt_[j] - t[a - 1:b + 1]) <= fc["max_dt_s"]
            dd, vv, la = S_.d.to_numpy()[j], S_.vrel.to_numpy()[j], S_.lat.to_numpy()[j]
            e0, e1 = abs(dd[0] - D["lead_d"][a - 1]), abs(dd[-1] - D["lead_d"][b]); stp = float(np.max(np.abs(np.diff(dd))))
            rec.update(edge_diff_m=[float(e0), float(e1)], max_step_m=stp, all_samples=bool(near.all()), lat_range_m=[float(la.min()), float(la.max())])
            if near.all() and e0 <= ec["jump_m"] and e1 <= ec["jump_m"] and stp <= ec["jump_m"]:
                D["lead_d"][a:b] = dd[1:-1]; D["lead_v"][a:b] = vv[1:-1]; D["thw"][a:b] = dd[1:-1] / D["spd"][a:b]; D["filled"][a:b] = True; rec["used"] = True
        log.append(rec)
    return log


def load_input_conflict(ec):
    """P3 の時系列 (additional_p3_final.Ctx.grid) から、場面の時刻を 0 とした窓の配列を返す。先行車の距離が跳んだ後 (別の物体) と欠けは NaN"""
    from additional_p3_final import Ctx
    scfg = yaml.safe_load(open(REPO / ec["survey_config"])); C = Ctx(scfg, None)
    r = next(C.sc[C.sc.scene_id == ec["scene_id"]].itertuples(index=False)); S, G = C.grid(r)
    lo, hi = ec["window_s"]; m = (G["g"] >= r.t + lo - 1e-6) & (G["g"] <= r.t + hi + 1e-6)
    D = {k: np.asarray(G[k], float)[m] for k in ("spd", "lead_d", "lead_v", "thw", "acc_cmd", "ax", "gas", "brake", "ca", "blinker", "a_req_L")}
    D["t"] = G["g"][m] - r.t; t = D["t"]
    D["fill_log"] = fill_lead_gap(D, G, m, r, ec, C.hz) if ec.get("lead_fill") else []
    D.setdefault("filled", np.zeros(t.size, bool))
    jmp = np.where(np.abs(np.diff(D["lead_d"])) > ec["jump_m"])[0]
    t_sw = float(t[jmp[0] + 1]) if len(jmp) else np.inf                         # 先行車の検出が別の物体に切り替わった時刻
    own = t < t_sw
    D["d"] = np.where(own, D["lead_d"], np.nan); D["thw_o"] = np.where(own, D["thw"], np.nan)
    D["v"] = D["spd"]; D["vl"] = np.where(own, D["spd"] + D["lead_v"], np.nan)
    D["x"] = np.cumsum(D["v"]) / C.hz
    return D, r, t_sw


def onsets(t, mask, until):
    st = np.flatnonzero(mask & ~np.r_[False, mask[:-1]]); return [float(t[i]) for i in st if t[i] <= until]


def video_input_conflict_v1(cfg, ec, out):
    """S041: ACC の減速の要求と、運転者のアクセル操作の繰り返し。左に模式の走行場面、右に実測の 4 枚のグラフとアクセルのペダル (模式) とゲージ"""
    from matplotlib.patches import Polygon, Circle
    from electrical.additional_screen import runs
    D, r, t_sw = load_input_conflict(ec); V = {**cfg["video"], **ec.get("encode", {})}; lo, hi = ec["window_s"]; t = D["t"]; vw = ec["view"]; P = SV.Persp(vw)
    ST = ec["stages"]; t_st = [s["t"] for s in ST]; SC = [BLUE, ORANGE, RED, NAVY]
    cmd = np.nan_to_num(D["acc_cmd"]); gas = np.nan_to_num(D["gas"]); act = np.nan_to_num(D["ca"]) > 0.5
    dec_on = (cmd <= ec["acc_decel_on"]) & act; gas_onm = gas >= ec["gas_on"]
    t_dec = onsets(t, dec_on, ec["count_until_s"]); t_gas = onsets(t, gas_onm, ec["count_until_s"])
    nwin = int(round(ec["conflict_win_s"] * (len(t) - 1) / (t[-1] - t[0])))
    recent_dec = np.array([dec_on[max(0, i - nwin):i + 1].any() for i in range(len(t))])
    conflict = recent_dec & gas_onm                                              # 減速の要求の直後のアクセル (強調の表示だけ)
    cf_runs = onsets(t, conflict, hi)
    i0 = lambda tt: int(np.clip(np.round((tt - t[0]) * (len(t) - 1) / (t[-1] - t[0])), 0, len(t) - 1))   # 再生の時刻に最も近い格子の点
    thw = D["thw_o"]; imin = int(np.nanargmin(thw)); ok = np.isfinite(D["d"])
    near = lambda tt: int(np.argmin(np.abs(t - tt)))          # r52 の s041_table.csv の行 (0.25 s ごと) と同じ格子の点
    i5 = near(-5.0); i4 = near(4.0)
    blink = np.nan_to_num(D["blinker"]) > 0.5; t_bl = float(t[np.argmax(blink)]) if blink.any() else np.nan
    lc0, lc1 = ec["lane_change_s"]; lw_ = vw["lane_w_m"]
    lat = lambda tt: lw_ * (0.5 - 0.5 * np.cos(np.pi * np.clip((tt - lc0) / (lc1 - lc0), 0, 1)))   # 模式の車線変更 (道路を右へずらす = 自車が左へ)
    k_tw = [i for i in range(len(t)) if 0 < i and ok[i - 1] and not ok[i] and t[i] < t_sw]
    vals = dict(scene_id=ec["scene_id"], seg=r.seg, t_scene_s=float(r.t), window_s=[lo, hi], stage_start_s=t_st,
                v0_kmh=float(D["v"][0] * 3.6), lead_kmh_range=[float(np.nanmin(D["vl"]) * 3.6), float(np.nanmax(D["vl"]) * 3.6)],
                acc_decel_onsets_s=t_dec, n_acc_decel_onsets=len(t_dec), gas_onsets_s=t_gas, n_gas_onsets=len(t_gas),
                conflict_onsets_s=cf_runs, acc_cmd_min=float(cmd.min()), ax_min=float(np.nanmin(D["ax"])), ax_max=float(np.nanmax(D["ax"])),
                gas_max=float(gas.max()), brake_any=bool((np.nan_to_num(D["brake"]) > 0.5).any()), a_req_max=float(np.nanmax(D["a_req_L"][t < t_sw])),
                thw_at_m5_s=float(thw[i5]), t_thw_m5=float(t[i5]), d_at_m5_m=float(D["d"][i5]), thw_at_4_s=float(thw[i4]), d_at_4_m=float(D["d"][i4]),
                thw_min_s=float(thw[imin]), t_thw_min_s=float(t[imin]), d_at_thw_min_m=float(D["d"][imin]), v_at_thw_min_kmh=float(D["v"][imin] * 3.6),
                t_lead_switch_s=t_sw, d_after_switch_m=float(D["lead_d"][i0(t_sw)]), t_blinker_on_s=t_bl,
                lead_missing_s=[[float(t[a]), float(t[b - 1])] for a, b in runs(~ok & (t < t_sw))],
                lane_change_schematic_s=[lc0, lc1], speed_segments=ec["speed_segments"], lead_fill=D["fill_log"],
                lead_filled_s=[[float(t[a_]), float(t[b_ - 1])] for a_, b_ in runs(D["filled"])], view=vw)
    ST[3] = {**ST[3], "title": ST[3]["title"].format(d=vals["d_at_thw_min_m"], thw=vals["thw_min_s"])}
    SUB = ["",
           "減速の要求 → アクセルで指令が 0 に → 離すと再び減速",
           f"車間時間 {vals['thw_at_4_s']:.2f} s からさらに縮まる",
           f"自車 {vals['v_at_thw_min_kmh']:.0f} km/h。直後に先行車の検出が別の物体に切り替わる"]

    fig = plt.figure(figsize=V["size_in"], dpi=V["dpi"])
    L = SV.StoryLayout(fig, V["size_in"], THEME, "ADASと運転者の加減速入力の対立 ─ ACCの減速を運転者のアクセル操作が繰り返し打ち消し、車間時間が0.37秒まで低下",
                       ec.get("foot", "CAN・レーダーの実測から再構成した CG (commaCarSegments、RAV4)。道路・車・足とペダル・車線変更 (向き・時刻) は模式"),
                       [s_["chip"] for s_ in ST], SC, P.hor, chip_dx=ec["chip_dx"])
    ax, W2 = L.ax, L.W2
    zz = np.r_[0.5, np.geomspace(1, vw["z_max_m"], 60)]
    road = Polygon(np.zeros((4, 2)), fc="#8C939C", zorder=1); ax.add_patch(road)
    edge_l = [ax.plot([], [], color="white", lw=2.2, zorder=2)[0] for _ in range(2)]
    gap_poly = Polygon(np.zeros((4, 2)), fc=SKY, alpha=0.35, zorder=2.5, lw=0); ax.add_patch(gap_poly)
    dash_polys = [Polygon(np.zeros((4, 2)), fc="white", zorder=2, lw=0) for _ in range(2 * int(vw["z_max_m"] / vw["dash_period_m"] + 2))]
    for pp in dash_polys:
        ax.add_patch(pp)
    posts = [ax.plot([], [], color="#5A6270", lw=1.5, zorder=2)[0] for _ in range(2 * int(vw["z_max_m"] / vw["post_period_m"] + 2))]
    car_art = {"lead": SV.CarArt(ax), "ego": SV.CarArt(ax)}
    blink_c = Circle((0, 0), 0.0, fc="#FFB000", alpha=0.0, zorder=29); ax.add_patch(blink_c)
    lead_tx = ax.text(0, 0, "", ha="center", va="bottom", fontsize=13, weight="bold", color=NAVY, zorder=30,
                      bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    gap_tx = ax.text(0, 0, "", ha="left", va="center", fontsize=15, weight="bold", color=NAVY, zorder=30, linespacing=1.25,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=STEEL, lw=1, alpha=0.92))
    ego_tx = ax.text(-W2 + 0.03, 0.235, "", ha="left", va="center", fontsize=15, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    mode_tx = ax.text(-W2 + 0.03, 0.12, "ACC 作動中", ha="left", va="center", fontsize=17, weight="bold", color="white", zorder=30,
                      bbox=dict(boxstyle="round,pad=0.35", fc=BLUE, ec="none"))
    tag_tx = ax.text(W2 - 0.02, 0.03, "", ha="right", va="bottom", fontsize=11, color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.25", fc="#FFF4E0", ec=ORANGE, lw=0.8))
    # ---- 右: 4 枚のグラフ (共通の時間軸、再生の時刻のカーソル)
    gs = fig.add_gridspec(4, 1, left=0.672, right=0.985, top=0.865, bottom=0.315, hspace=0.18)
    A = [fig.add_subplot(gs[k]) for k in range(4)]
    for k, a in enumerate(A):
        a.set_xlim(lo, hi); a.grid(alpha=0.25); a.tick_params(labelsize=8.5)
        if k < 3:
            a.tick_params(labelbottom=False)
    A[3].set_xlabel("抽出の時刻からの時間 [s]", fontsize=9, labelpad=1)
    pr = Prog(); lab = lambda a, y, s, c: a.text(lo + 0.15, y, s, fontsize=9.2, color=c, weight="bold", va="center", zorder=8,
                                                 bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.8))
    A[0].set_ylim(85, 140); A[0].set_ylabel("km/h", fontsize=8.5, labelpad=1)
    pr.line(A[0], t, D["v"] * 3.6, color=NAVY, lw=2.0); pr.line(A[0], t, D["vl"] * 3.6, color="#7D8A9C", lw=2.0)
    lab(A[0], 131, "━ 自車", NAVY); lab(A[0], 92, "━ 先行車", "#7D8A9C")
    A[1].set_ylim(-2.7, 1.7); A[1].set_ylabel("m/s²", fontsize=8.5, labelpad=1); A[1].axhline(0, color="#777777", lw=0.8)
    pr.line(A[1], t, np.where(act, cmd, np.nan), color=BLUE, lw=2.0); pr.line(A[1], t, D["ax"], color="black", lw=1.6)
    lab(A[1], 1.25, "━ ACC の加速度指令", BLUE); A[1].text(-4.7, 1.25, "━ 実加速度", fontsize=9.2, color="black", va="center", weight="bold", zorder=8)
    A[1].text(hi - 0.15, -2.25, "■ アクセル操作の区間", fontsize=9.0, color=ORANGE, ha="right", va="center", weight="bold", zorder=8)
    A[2].set_ylim(-0.05, 1.0); A[2].set_ylabel("0〜1", fontsize=8.5, labelpad=1)
    pr.line(A[2], t, gas, color=ORANGE, lw=2.0)
    pr.line(A[2], t, np.nan_to_num(D["brake"]) * 0.8, color=RED, lw=1.4, step=True)
    lab(A[2], 0.84, "━ アクセル (相対操作量)", ORANGE)
    A[2].text(hi - 0.15, 0.12, "ブレーキ: 操作なし" if not vals["brake_any"] else "━ ブレーキ", fontsize=8.6, color=RED, ha="right", va="center", zorder=8)
    A[3].set_ylim(0, 3.3); A[3].set_ylabel("車間時間 s", fontsize=8.5, labelpad=1)
    a3 = A[3].twinx(); a3.set_ylim(0, 132); a3.tick_params(labelsize=8.5); a3.set_ylabel("車間 m", fontsize=8.5, labelpad=1, color=STEEL)
    pr.line(a3, t, D["d"], color=STEEL, lw=1.3, ls="--"); pr.line(A[3], t, thw, color=NAVY, lw=2.2)
    c1, c2 = ec["thw_colors_s"]
    A[3].axhspan(0, c2, color=RED, alpha=0.08, lw=0, zorder=0); A[3].axhspan(c2, c1, color=ORANGE, alpha=0.07, lw=0, zorder=0)
    lab(A[3], 3.0, "━ 車間時間  ┅ 車間 (右軸)", NAVY)
    thw_marks = []
    for i_, dx_, dy_, ha_ in ((i5, 0.2 if ec.get("thw_m5_dy") else -0.3, ec.get("thw_m5_dy", 0.0), "left" if ec.get("thw_m5_dy") else "right"), (i4, -0.2, 0.25, "right"), (imin, 0.0, 0.55, "center")):   # 数値の札の位置 (線と重ならない向き)
        mk, = A[3].plot([t[i_]], [thw[i_]], "o", ms=6, mfc="white", mec=RED if thw[i_] < c2 else NAVY, mew=2, zorder=9, visible=False)
        tx = A[3].text(t[i_] + dx_, thw[i_] + dy_, f"{thw[i_]:.2f} s", fontsize=9.5, weight="bold",
                       color=RED if thw[i_] < c2 else NAVY, ha=ha_, va="center", visible=False, zorder=9)
        thw_marks.append((t[i_], mk, tx))
    sw_lines = [a.axvline(t_sw, color=STEEL, lw=1.2, ls="-.", visible=False, zorder=4) for a in A]
    sw_tx = A[0].text(t_sw - 0.1, 137, "先行車の検出が\n別の物体に", fontsize=8.2, color=STEEL, ha="right", va="top", visible=False, zorder=8)
    bl_lines = [a.axvline(t_bl, color="#C98A00", lw=1.2, visible=False, zorder=4) for a in A]
    bl_tx = A[2].text(t_bl - 0.1, 0.84, "ウインカー", fontsize=8.6, color="#C98A00", ha="right", va="center", weight="bold", visible=False, zorder=8)
    dec_marks = [A[1].plot([x_], [-2.5], "^", ms=6, color=BLUE, visible=False, zorder=9)[0] for x_ in t_dec]
    gas_marks = [A[2].plot([x_], [0.95], "v", ms=6, color=ORANGE, visible=False, zorder=9)[0] for x_ in t_gas]
    curs = [a.axvline(lo, color=NAVY, lw=1, ls=":", zorder=6) for a in A]
    fills = [None]
    # ---- 右下: ACC とアクセルの状態 (回数)、足とアクセルペダル (模式)、相対操作量のゲージ
    ap = fig.add_axes([0.625, 0.03, 0.365, 0.215]); ap.set_xlim(0, 1); ap.set_ylim(0, 1); ap.axis("off")
    frame = FancyBboxPatch((-0.015, 0.03), 0.43, 0.94, boxstyle="round,pad=0,rounding_size=0.04", fc="none", ec=RED, lw=2.5, visible=False); ap.add_patch(frame)
    box_acc = FancyBboxPatch((0.0, 0.53), 0.40, 0.40, boxstyle="round,pad=0,rounding_size=0.04", fc=BLUE, ec="none"); ap.add_patch(box_acc)
    tx_acc = ap.text(0.20, 0.73, "", ha="center", va="center", fontsize=10.5, weight="bold", color="white", linespacing=1.3)
    box_gas = FancyBboxPatch((0.0, 0.07), 0.40, 0.40, boxstyle="round,pad=0,rounding_size=0.04", fc="#E9ECF1", ec="none"); ap.add_patch(box_gas)
    tx_gas = ap.text(0.20, 0.27, "", ha="center", va="center", fontsize=10.5, weight="bold", color=MUTED, linespacing=1.3)
    cf_tx = ap.text(0.20, 0.50, "入力の対立", ha="center", va="center", fontsize=10.5, weight="bold", color="white", zorder=10, visible=False,
                    bbox=dict(boxstyle="round,pad=0.18", fc=RED, ec="none"))
    ap.text(0.43, 0.97, "足とアクセル (模式)", fontsize=10.0, weight="bold", color=NAVY, va="top")
    ped = [None]
    apd = fig.add_axes([0.625 + 0.365 * 0.42, 0.025, 0.365 * 0.33, 0.215 * 0.86]); apd.set_xlim(-0.1, 1.3); apd.set_ylim(0, 1.05); apd.set_aspect("equal", adjustable="box"); apd.axis("off")
    apd.plot([-0.1, 1.3], [0.06, 0.06], color=STEEL, lw=2)
    ap.text(0.80, 0.97, "アクセル", fontsize=9.5, color=NAVY, va="top", weight="bold")
    ap.text(0.80, 0.84, "相対操作量 0〜1", fontsize=8.5, color=MUTED, va="top")
    ap.add_patch(Rectangle((0.81, 0.08), 0.07, 0.62, fc="#E9ECF1", ec=STEEL, lw=0.8))
    bar = Rectangle((0.81, 0.08), 0.07, 0.0, fc=ORANGE); ap.add_patch(bar)
    bar_tx = ap.text(0.90, 0.12, "", fontsize=12, weight="bold", color=ORANGE, va="bottom")

    def stage_of(tt):
        return max(k for k in range(len(ST)) if tt >= t_st[k] - 1e-9)

    def draw(tt, end=False):
        i = i0(tt); k = stage_of(tt); off = lat(tt)
        edges = [-1.5 * lw_ + off, -0.5 * lw_ + off, 0.5 * lw_ + off, 1.5 * lw_ + off]
        xl, yl = P(edges[0] - 0.8, zz); xr, yr = P(edges[-1] + 0.8, zz); road.set_xy(np.c_[np.r_[xl, xr[::-1]], np.r_[yl, yr[::-1]]])
        for h_, e in zip(edge_l, (edges[0], edges[-1])):
            h_.set_data(*P(e, zz))
        x0 = D["x"][i]; per = vw["dash_period_m"]; ph = -(x0 % per); n = 0
        for j in range(int(vw["z_max_m"] / per) + 2):
            za = P.z0 - 10 + ph + j * per; zb = za + vw["dash_len_m"]
            for e in (edges[1], edges[2]):
                if n < len(dash_polys):
                    if zb > 0.5:
                        za_ = max(za, 0.5); dash_polys[n].set_xy(np.array([P(e - .08, za_), P(e + .08, za_), P(e + .08, zb), P(e - .08, zb)])); dash_polys[n].set_visible(True)
                    else:
                        dash_polys[n].set_visible(False)
                    n += 1
        pp = vw["post_period_m"]; ph2 = -(x0 % pp); m_ = 0
        for j in range(int(vw["z_max_m"] / pp) + 2):
            z = P.z0 - 5 + ph2 + j * pp
            for e in (edges[0] - 1.6, edges[-1] + 1.6):
                if m_ < len(posts):
                    if z > 1:
                        (xa, ya), (xb, yb) = P(e, z, 0), P(e, z, 1.1); posts[m_].set_data([xa, xb], [ya, yb])
                    else:
                        posts[m_].set_data([], [])
                    m_ += 1
        # 先行車: 同じ物体の距離があるときだけ実測の位置。切り替わりの後は、元の先行車を最後の相対速度で動かした模式 (薄く、数値なし)
        d = D["d"][i]; after = t[i] >= t_sw; has = np.isfinite(d) and not after
        if after:
            ia = i0(t_sw) - 1; d = D["d"][ia] + D["lead_v"][ia] * (tt - t[ia])
        zl = P.z0 + vw["car_len_m"] + (d if np.isfinite(d) else 0)
        vis_l = has or after
        car_art["lead"].update(SV.car_polys(P, zl, off, vw, "#8E9AAB", False), 10, vis_l, 0.4 if after else 1.0)
        car_art["ego"].update(SV.car_polys(P, P.z0, 0.0, vw, BLUE, False), 20, True, 1.0)
        on_bl = blink[i] and (tt * ec["blink_hz"]) % 1.0 < 0.5
        bx, by = P(-vw["car_w_m"] / 2 + 0.25, P.z0 - 0.05, 0.71); blink_c.center = (bx, by); blink_c.set_radius(P.f * 0.16 / P.ze(P.z0)); blink_c.set_alpha(0.95 if on_bl else 0.0)
        th_ = thw[i]; show_gap = has and not after
        gap_poly.set_visible(show_gap); gap_tx.set_visible(show_gap); lead_tx.set_visible(show_gap)
        if show_gap:
            za, zb = P.z0 + vw["car_len_m"], zl
            gap_poly.set_xy(np.array([P(off - 1.2, za), P(off + 1.2, za), P(off + 1.2, zb), P(off - 1.2, zb)]))
            col = RED if th_ < c2 else (ORANGE if th_ < c1 else SKY); gap_poly.set_facecolor(col); gap_poly.set_alpha(0.35 if th_ >= c2 else 0.5)
            f0, f1 = ec["gap_font"]; gap_tx.set_fontsize(float(np.interp(th_, [0.4, 2.0], [f1, f0])))
            gap_tx.set_color(RED if th_ < c2 else NAVY); gap_tx.get_bbox_patch().set_edgecolor(col); gap_tx.get_bbox_patch().set_linewidth(1 if th_ >= c1 else 2.5)
            gx, gy = P(off + 1.9, za + 0.5 * (zb - za)); gap_tx.set_position((gx + 0.02, gy))
            gap_tx.set_text(f"車間 {d:.0f} m\n車間時間 {th_:.2f} s")
            lx, ly = P(off, zl + vw["car_len_m"] * 0.5, 1.6); lead_tx.set_position((lx, ly + 0.012)); lead_tx.set_text(f"先行車 {D['vl'][i] * 3.6:.0f} km/h")
        ego_tx.set_text(f"自車 {D['v'][i] * 3.6:.0f} km/h")
        tags = []
        if not has and not after:
            tags.append("先行車の検出なし")
        if D["filled"][i] and not after:
            tags.append(ec["lead_fill"]["tag"])
        if after:
            tags.append("先行車の検出が別の物体に切り替わり")
        tag_tx.set_text("\n".join(tags)); tag_tx.set_visible(bool(tags))
        L.popup()
        L.stage(k, f"{'①②③④'[k]} {ST[k]['title']}", SUB[k], end)
        L.clock.set_text(f"t = {tt:+.2f} s")
        # グラフ
        pr.update(tt)
        for c_ in curs:
            c_.set_xdata([tt, tt])
        if fills[0] is not None:
            for f_ in fills[0]:
                f_.remove()
        w = (t <= tt + 1e-9) & gas_onm
        fills[0] = [a.fill_between(t, 0, 1, where=w, color=ORANGE, alpha=0.16, lw=0, transform=a.get_xaxis_transform(), zorder=0.5) for a in A[1:3]]
        for x_, mk in zip(t_dec, dec_marks):
            mk.set_visible(tt >= x_)
        for x_, mk in zip(t_gas, gas_marks):
            mk.set_visible(tt >= x_)
        for x_, mk, tx in thw_marks:
            mk.set_visible(tt >= x_); tx.set_visible(tt >= x_)
        for h_ in sw_lines:
            h_.set_visible(t[i] >= t_sw)
        sw_tx.set_visible(t[i] >= t_sw)
        for h_ in bl_lines:
            h_.set_visible(tt >= t_bl)
        bl_tx.set_visible(tt >= t_bl)
        # 状態の箱
        nd = sum(x_ <= tt + 1e-9 for x_ in t_dec); ng = sum(x_ <= tt + 1e-9 for x_ in t_gas)
        if dec_on[i]:
            box_acc.set_facecolor(BLUE); tx_acc.set_color("white"); tx_acc.set_text(f"ACC減速要求  {cmd[i]:.1f} m/s²\n立ち上がり {nd} / {len(t_dec)} 回")
        elif gas_onm[i] and act[i]:
            box_acc.set_facecolor(PALE); tx_acc.set_color(BLUE); tx_acc.set_text(f"ACC 指令 0 (上書き)\n立ち上がり {nd} / {len(t_dec)} 回")
        else:
            box_acc.set_facecolor("#E9ECF1"); tx_acc.set_color(BLUE); tx_acc.set_text(f"ACC 作動中\n立ち上がり {nd} / {len(t_dec)} 回")
        if gas_onm[i]:
            box_gas.set_facecolor(ORANGE); tx_gas.set_color("white"); tx_gas.set_text(f"運転者アクセル操作\n踏み始め {ng} / {len(t_gas)} 回")
        else:
            box_gas.set_facecolor("#E9ECF1"); tx_gas.set_color(MUTED); tx_gas.set_text(f"アクセル操作なし\n踏み始め {ng} / {len(t_gas)} 回")
        cf = bool(conflict[i]); frame.set_visible(cf); cf_tx.set_visible(cf)
        if ped[0]:
            for a_ in ped[0]:
                a_.remove()
        gmax = max(vals["gas_max"], 1e-6)
        ped[0] = foot_pedal(apd, min(gas[i] / gmax, 1.0), gas_onm[i], True)
        bar.set_height(0.62 * min(gas[i], 1.0)); bar.set_facecolor(ORANGE if gas_onm[i] else "#B8C2CF")
        bar_tx.set_text(f"{gas[i]:.2f}" if gas_onm[i] else ""); bar_tx.set_y(min(0.10 + 0.62 * gas[i], 0.62))
        if end:
            L.end_card("運転者と ADAS の入力の競合による余裕の低下の候補",
                       f"ACC の減速の要求 {len(t_dec)} 回を、アクセル {len(t_gas)} 回で打ち消し、車間時間 {vals['thw_at_m5_s']:.2f} → {vals['thw_at_4_s']:.2f} s\n"
                       f"加速とウインカーの後、{vals['v_at_thw_min_kmh']:.0f} km/h・{vals['d_at_thw_min_m']:.0f} m・{vals['thw_min_s']:.2f} s で最接近\n"
                       f"必要減速度は最大 {vals['a_req_max']:.1f} m/s² で、ACC の制動能力の限界ではない", head_fs=19)

    frames = SV.frame_schedule(V["fps"], lo, hi, ec["speed_segments"], {}, 0.0, ec["hold_start_s"], ec["hold_end_s"])
    snaps = SV.encode_frames(fig, frames, draw, L.speed, V, out / f"{ec['out_name']}.mp4", [-9.0, -6.6, -5.5, 0.4, 4.6, 6.25, 7.2])
    plt.close(fig)
    for k_, im in snaps.items():
        plt.imsave(out / SV.snap_name(k_), im)
    vals.update(n_frames=len(frames), duration_s=round(len(frames) / V["fps"], 2), stage_titles=[s_["title"] for s_ in ST], stage_subtitles=SUB)
    json.dump(vals, open(out / f"{ec['out_name']}_values.json", "w"), ensure_ascii=False, indent=1)
    return vals


# ---------------------------------------------------------------- S069: ADAS と運転者の操舵入力の対立 (S041 の動画と同じ画面の構成)
def load_steer_conflict(ec):
    """P1 の Seg (additional_p3_final.Ctx) の元の周期の信号を、場面の時刻を 0 とした ec["grid_hz"] の格子に保持する"""
    from additional_p3_final import Ctx
    from electrical.additional_screen import hold
    scfg = yaml.safe_load(open(REPO / ec["survey_config"])); C = Ctx(scfg, None)
    r = next(C.sc[C.sc.scene_id == ec["scene_id"]].itertuples(index=False)); S, G = C.grid(r)
    lo, hi = ec["window_s"]; t = np.arange(lo, hi + 1e-9, 1.0 / ec["grid_hz"]); g = t + r.t
    h = lambda n, age=0.25: hold(*S.sig(n), g, age)
    D = dict(t=t, v=h("speed_kmh") / 3.6, cmd=h("steer_cmd_tx"), req=h("steer_req_tx"), lka=h("lka_state", 0.3), drv=h("drv_torque"),
             eps=h("eps_torque"), ang=h("angle_37"), rate=h("rate_37"), yaw=h("yaw"), ay=h("ay"), gas=h("gas_hyb"), bl_raw=h("blinker", 1.2))
    if not np.isfinite(D["gas"]).any():
        D["gas"] = h("gas_ice")
    return D, r, scfg


def rot_arrow(ax, r, sign, color, lw, a0=62, a1=118):
    """ステアリングのまわりの回転の矢印 (向きだけ。長さは一定)。sign > 0 は反時計回り (左)"""
    th = np.deg2rad(np.linspace(a0, a1, 30) if sign > 0 else np.linspace(a1, a0, 30))
    x, y = r * np.cos(th), r * np.sin(th)
    ln, = ax.plot(x[:-3], y[:-3], color=color, lw=lw, solid_capstyle="round", zorder=8)
    hd = ax.annotate("", xy=(x[-1], y[-1]), xytext=(x[-4], y[-4]), arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=10 + 2.2 * lw), zorder=8)
    return [ln, hd]


def video_steer_conflict_v1(cfg, ec, out):
    """S069: 運転者の操舵と、逆向きの ADAS の操舵指令。左に車速とヨーレートから再構成した軌跡の走行場面 (車線は描かない)、
    右に実測の 4 枚のグラフ、右下に状態の箱とステアリング (実測の舵角で回し、指令・トルクの向きを矢印で示す)"""
    from matplotlib.patches import Polygon
    from electrical.additional_screen import runs
    D, r, scfg = load_steer_conflict(ec); V = {**cfg["video"], **ec.get("encode", {})}; lo, hi = ec["window_s"]; t = D["t"]; vw = ec["view"]; P = SV.Persp(vw)
    hz = ec["grid_hz"]; dt = 1.0 / hz; cc = scfg["p2"]["conflict"]
    ST = ec["stages"]; t_st = [s["t"] for s in ST]; SC = [BLUE, ORANGE, RED, GREEN]
    cmd, drv, req = (np.nan_to_num(D[k]) for k in ("cmd", "drv", "req"))
    epsN = np.nan_to_num(D["eps"]) * scfg["p2"]["eps_scale"].get(ec["eps_scale_key"], scfg["p2"]["eps_scale"]["default"]) / 100.0
    conf = (req > 0.5) & (np.abs(cmd) >= cc["steer_cmd_min"]) & (np.abs(drv) >= cc["drv_min"]) & (np.sign(cmd) != np.sign(drv))   # P2 の「同時の対立」
    cr = [(float(t[a]), float(t[b - 1])) for a, b in runs(conf)]
    # 軌跡: 車速とヨーレートの積分 (左 +)。路面の向きは窓の軌跡に当てた直線 (道路の形は記録に無い)
    yr = np.deg2rad(np.nan_to_num(D["yaw"])); psi = np.cumsum(yr) * dt; v = np.nan_to_num(D["v"])
    xw = np.cumsum(v * np.cos(psi)) * dt; yw = np.cumsum(v * np.sin(psi)) * dt
    sl, b0 = np.polyfit(xw, yw, 1); pr_ = np.arctan(sl)
    fr = np.array([np.cos(pr_), np.sin(pr_)]); lf = np.array([-np.sin(pr_), np.cos(pr_)])
    s_road = (np.c_[xw, yw - b0] @ fr); lat = (np.c_[xw, yw - b0] @ lf); dpsi = psi - pr_
    al = dt / (ec["cam_lat_tau_s"] + dt); lat_c = np.zeros_like(lat); lat_c[0] = lat[0]
    for k in range(1, len(lat)):
        lat_c[k] = lat_c[k - 1] + al * (lat[k] - lat_c[k - 1])
    road_pt = lambda s_, o: (b0 * lf * 0 + np.c_[s_ * fr[0] - o * fr[1], s_ * fr[1] + o * fr[0]] + np.array([0.0, b0]))   # 路面の座標 (前 s、左 o) → 世界
    i0 = lambda tt: int(np.clip(np.round((tt - lo) * hz), 0, len(t) - 1))
    near = lambda tt: int(np.argmin(np.abs(t - tt)))
    rate = np.nan_to_num(D["rate"]); yaw = np.nan_to_num(D["yaw"]); ang = np.nan_to_num(D["ang"]); ay = np.nan_to_num(D["ay"])
    w_ev = (t >= t_st[1]) & (t < t_st[3])
    ir_max, iy_max, iy_min = int(np.argmax(np.abs(rate))), int(np.argmax(yaw)), int(np.argmin(yaw))
    bl = D["bl_raw"]; bl_none = bool(np.isfinite(bl).any() and np.all(bl[np.isfinite(bl)] == 3))   # TURN_SIGNALS: 3 = なし (DBC の値の表)
    vc = [float(np.mean(v[(t >= a) & (t <= b)]) * 3.6) for a, b in cr]
    okc = (np.abs(t) <= 4)
    vals = dict(scene_id=ec["scene_id"], seg=r.seg, t_scene_s=float(r.t), window_s=[lo, hi], stage_start_s=t_st, grid_hz=hz,
                conflict_def=dict(steer_cmd_min=cc["steer_cmd_min"], drv_min=cc["drv_min"], req="on", sign="opposite"),
                conflicts_s=cr, n_conflicts=len(cr), conflict_total_s=float(conf.sum() * dt), v_kmh_in_conflicts=vc,
                v_kmh_start=float(v[0] * 3.6), v_kmh_end=float(v[-1] * 3.6),
                rate_absmax_deg_s=float(rate[ir_max]), t_rate_absmax_s=float(t[ir_max]), rate_min_deg_s=float(rate.min()), t_rate_min_s=float(t[np.argmin(rate)]),
                yaw_max_deg_s=float(yaw[iy_max]), t_yaw_max_s=float(t[iy_max]), yaw_min_deg_s=float(yaw[iy_min]), t_yaw_min_s=float(t[iy_min]),
                angle_max_deg=float(ang.max()), angle_min_deg=float(ang.min()), ay_max=float(ay.max()), ay_min=float(ay.min()),
                cmd_range_raw=[float(cmd.min()), float(cmd.max())], drv_range_raw=[float(drv.min()), float(drv.max())], eps_scaled_range=[float(epsN.min()), float(epsN.max())],
                blinker_none_whole_window=bl_none, blinker_samples=int(np.isfinite(bl).sum()),
                consistency=dict(corr_angle_yaw=float(np.corrcoef(ang[okc], yaw[okc])[0, 1]), corr_ay_v_yaw=float(np.corrcoef(ay[okc], (v * np.deg2rad(yaw))[okc])[0, 1]),
                                 slope_ay_on_v_yaw=float(np.polyfit((v * np.deg2rad(yaw))[okc], ay[okc], 1)[0])),
                path=dict(road_heading_deg=float(np.rad2deg(pr_)), lat_range_m=[float(lat.min()), float(lat.max())],
                          lat_at_s={f"{x_:+.1f}": float(lat[near(x_)]) for x_ in (lo, -2.5, -1.0, 0.0, 1.0, 2.6, hi)},
                          dpsi_range_deg=[float(np.rad2deg(dpsi.min())), float(np.rad2deg(dpsi.max()))], max_step_m=float(np.max(np.hypot(np.diff(xw), np.diff(yw))))),
                speed_segments=ec["speed_segments"])
    SUB = ["",
           f"ウインカーなし。舵角速度 最大 {vals['rate_absmax_deg_s']:.0f} deg/s、約 {vc[0]:.0f} km/h",
           f"ヨーレート {vals['yaw_max_deg_s']:+.1f} → {vals['yaw_min_deg_s']:+.1f} deg/s と正負に変化",
           ""]

    fig = plt.figure(figsize=V["size_in"], dpi=V["dpi"])
    L = SV.StoryLayout(fig, V["size_in"], THEME, ec["title"], ec["foot"], [s_["chip"] for s_ in ST], SC, P.hor, chip_dx=0.26, title_fs=ec.get("title_fs", 12.5))
    ax, W2 = L.ax, L.W2
    asph = Polygon(np.zeros((3, 2)), fc="#8C939C", zorder=1, lw=0); ax.add_patch(asph)
    edges = [ax.plot([], [], color="white", lw=2.4, zorder=2)[0] for _ in range(2)]
    rng = np.random.default_rng(0); n_p = int(vw["view_ahead_m"] / ec["patch_period_m"]) + 6
    poff = rng.uniform(-ec["road_half_m"] + 0.8, ec["road_half_m"] - 0.8, (n_p * 3,))
    patches = [Polygon(np.zeros((3, 2)), fc="#848B95", zorder=1.5, lw=0) for _ in range(n_p * 3)]
    for pp in patches:
        ax.add_patch(pp)
    posts = [ax.plot([], [], color="#5A6270", lw=1.5, zorder=2)[0] for _ in range(2 * (int(vw["view_ahead_m"] / vw["post_period_m"]) + 3))]
    trail, = ax.plot([], [], color=NAVY, lw=2.6, alpha=0.75, zorder=3, solid_capstyle="round")
    ahead, = ax.plot([], [], color=NAVY, lw=2.0, alpha=0.45, ls=(0, (5, 4)), zorder=3)
    ego = SV.CarArt(ax)
    ego_tx = ax.text(-W2 + 0.03, 0.235, "", ha="left", va="center", fontsize=15, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    mode_tx = ax.text(-W2 + 0.03, 0.12, "", ha="left", va="center", fontsize=17, weight="bold", color="white", zorder=30, bbox=dict(boxstyle="round,pad=0.35", fc=BLUE, ec="none"))
    tag_tx = ax.text(W2 - 0.02, 0.03, "ウインカー操作なし" if bl_none else "", ha="right", va="bottom", fontsize=12, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=STEEL, lw=0.8))
    trail_tx = ax.text(0, 0, "軌跡 (車速とヨーレートから)", fontsize=10.5, color=NAVY, weight="bold", ha="right", va="center", zorder=30, visible=False)
    # ---- 右: 4 枚のグラフ
    gs = fig.add_gridspec(4, 1, left=0.668, right=0.952, top=0.865, bottom=0.315, hspace=0.18)
    A = [fig.add_subplot(gs[k]) for k in range(4)]
    for k, a in enumerate(A):
        a.set_xlim(lo, hi); a.grid(alpha=0.25); a.tick_params(labelsize=8.5)
        if k < 3:
            a.tick_params(labelbottom=False)
    A[3].set_xlabel("抽出の時刻からの時間 [s]", fontsize=9, labelpad=1)
    tw = [None] + [a.twinx() for a in A[1:]]
    for a in tw[1:]:
        a.tick_params(labelsize=8.5)
    pr = Prog()
    lab = lambda a, x, y, s, c: a.text(x, y, s, fontsize=9.0, color=c, weight="bold", va="center", zorder=8, transform=a.transAxes,
                                       bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.8))
    A[0].set_ylim(40, 75); A[0].set_ylabel("km/h", fontsize=8.5, labelpad=1); pr.line(A[0], t, v * 3.6, color=NAVY, lw=2.0); lab(A[0], 0.02, 0.85, "━ 車速", NAVY)
    A[1].set_ylim(-1500, 1500); A[1].set_ylabel("生の値", fontsize=8.5, labelpad=1); A[1].axhline(0, color="#777777", lw=0.8)
    tw[1].set_ylim(-4000, 4000)
    pr.line(tw[1], t, epsN, color="#9AA3AE", lw=1.3); pr.line(A[1], t, cmd * (req > 0.5), color=BLUE, lw=2.0); pr.line(A[1], t, drv, color=ORANGE, lw=2.0)
    A[1].set_zorder(tw[1].get_zorder() + 1); A[1].patch.set_visible(False)
    lab(A[1], 0.02, 0.9, "━ ADAS 指令", BLUE); lab(A[1], 0.26, 0.9, "━ 運転者トルク", ORANGE); lab(A[1], 0.56, 0.9, "━ EPS (右軸)", "#7D8A9C")
    lab(A[1], 0.02, 0.10, "単位未確認", MUTED)
    A[2].set_ylim(-50, 50); A[2].set_ylabel("舵角 deg", fontsize=8.5, labelpad=1); A[2].axhline(0, color="#777777", lw=0.8)
    tw[2].set_ylim(-150, 150); tw[2].set_ylabel("deg/s", fontsize=8.5, labelpad=1)
    pr.line(tw[2], t, rate, color="#8E6BB8", lw=1.4); pr.line(A[2], t, ang, color=NAVY, lw=2.0)
    A[2].set_zorder(tw[2].get_zorder() + 1); A[2].patch.set_visible(False)
    lab(A[2], 0.50, 0.9, "━ 舵角", NAVY); lab(A[2], 0.66, 0.9, "━ 舵角速度 (右)", "#8E6BB8")
    A[3].set_ylim(-13, 13); A[3].set_ylabel("deg/s", fontsize=8.5, labelpad=1); A[3].axhline(0, color="#777777", lw=0.8)
    tw[3].set_ylim(-4.5, 4.5); tw[3].set_ylabel("m/s²", fontsize=8.5, labelpad=1)
    pr.line(tw[3], t, ay, color="#9AA3AE", lw=1.3); pr.line(A[3], t, yaw, color="black", lw=1.9)
    A[3].set_zorder(tw[3].get_zorder() + 1); A[3].patch.set_visible(False)
    lab(A[3], 0.48, 0.9, "━ ヨーレート", "black"); lab(A[3], 0.72, 0.9, "━ 横加速度 (右)", "#7D8A9C")
    peaks = []
    for a, x_, y_, txt, ha_ in ((tw[2], t[ir_max], rate[ir_max], f"{rate[ir_max]:.0f} deg/s", "right"),
                                (A[3], t[iy_max], yaw[iy_max], f"{yaw[iy_max]:+.1f} deg/s", "right"), (A[3], t[iy_min], yaw[iy_min], f"{yaw[iy_min]:+.1f} deg/s", "left")):
        mk, = a.plot([x_], [y_], "o", ms=6, mfc="white", mec=RED, mew=2, zorder=9, visible=False)
        tx = a.text(x_ + (0.15 if ha_ == "left" else -0.2), y_ * (0.93 if ha_ == "left" else 0.62), txt, fontsize=9.5, weight="bold", color=RED, ha=ha_, va="center", visible=False, zorder=9)
        peaks.append((x_, mk, tx))
    cf_lab = [A[0].text((a_ + b_) / 2, 44, "対立", fontsize=8.5, color=RED, weight="bold", ha="center", va="center", visible=False, zorder=9) for a_, b_ in cr]
    curs = [a.axvline(lo, color=NAVY, lw=1, ls=":", zorder=6) for a in A]
    fills = [None]
    # ---- 右下: 状態の箱、ステアリング (実測の舵角)、矢印 (向きだけ)
    ap = fig.add_axes([0.625, 0.03, 0.365, 0.215]); ap.set_xlim(0, 1); ap.set_ylim(0, 1); ap.axis("off")
    frame = FancyBboxPatch((-0.015, 0.03), 0.39, 0.94, boxstyle="round,pad=0,rounding_size=0.04", fc="none", ec=RED, lw=2.5, visible=False); ap.add_patch(frame)
    box_a = FancyBboxPatch((0.0, 0.53), 0.36, 0.40, boxstyle="round,pad=0,rounding_size=0.04", fc=BLUE, ec="none"); ap.add_patch(box_a)
    tx_a = ap.text(0.18, 0.73, "", ha="center", va="center", fontsize=11, weight="bold", color="white", linespacing=1.3)
    box_d = FancyBboxPatch((0.0, 0.07), 0.36, 0.40, boxstyle="round,pad=0,rounding_size=0.04", fc="#E9ECF1", ec="none"); ap.add_patch(box_d)
    tx_d = ap.text(0.18, 0.27, "", ha="center", va="center", fontsize=11, weight="bold", color=MUTED, linespacing=1.3)
    cf_tx = ap.text(0.57, 0.985, "操舵入力が対立", ha="center", va="top", fontsize=11, weight="bold", color="white", zorder=10, visible=False,
                    bbox=dict(boxstyle="round,pad=0.2", fc=RED, ec="none"))
    st_tx = ap.text(0.57, 0.985, "ステアリング (模式)", ha="center", va="top", fontsize=9.5, weight="bold", color=NAVY)
    aw = fig.add_axes([0.625 + 0.365 * 0.385, 0.028, 0.365 * 0.38, 0.215 * 0.86]); aw.set_xlim(-1.9, 1.9); aw.set_ylim(-1.15, 2.05); aw.set_aspect("equal", adjustable="box"); aw.axis("off")
    wh = [None]; arr = [None]
    ang_tx = ap.text(0.78, 0.80, "", fontsize=11, weight="bold", color=NAVY, va="center")
    rate_tx = ap.text(0.78, 0.55, "", fontsize=11, weight="bold", color="#8E6BB8", va="center")
    ap.text(0.78, 0.30, "━ ADAS の向き", fontsize=9, weight="bold", color=BLUE, va="center")
    ap.text(0.78, 0.14, "━ 運転者の向き", fontsize=9, weight="bold", color=ORANGE, va="center")

    def stage_of(tt):
        return max(k for k in range(len(ST)) if tt >= t_st[k] - 1e-9)

    def draw(tt, end=False):
        i = i0(tt); k = stage_of(tt)
        se = s_road[i]; cam_c = road_pt(np.array([se]), np.array([lat_c[i]]))[0]
        cam = SV.cam_frame(cam_c[0], cam_c[1], pr_, P.z0)
        ss = np.r_[np.arange(-10, 60, 1.0), np.arange(60, vw["view_ahead_m"], 5.0)] + se
        hw = ec["road_half_m"]
        L_, R_ = road_pt(ss, hw + 0 * ss), road_pt(ss, -hw + 0 * ss)
        xy = SV.ground_poly(P, cam, L_[:, 0], L_[:, 1], R_[:, 0], R_[:, 1]); asph.set_xy(xy) if xy is not None else None
        for ln, E in zip(edges, (L_, R_)):
            ln.set_data(*SV.ground_line(P, cam, E[:, 0], E[:, 1]))
        per = ec["patch_period_m"]; k0 = int(np.floor((se - 10) / per))
        for j, pg in enumerate(patches):
            row = k0 + j // 3; s0_ = row * per; o_ = poff[(row * 3 + j % 3) % len(poff)]
            q = road_pt(np.array([s0_, s0_, s0_ + 1.6, s0_ + 1.6]), np.array([o_ - 0.35, o_ + 0.35, o_ + 0.35, o_ - 0.35]))
            Xq, zq = SV.to_cam(q, cam)
            if (zq > 0.8).all() and s0_ < se + vw["view_ahead_m"]:
                pg.set_xy(np.column_stack(P(Xq, zq))); pg.set_visible(True)
            else:
                pg.set_visible(False)
        pp = vw["post_period_m"]; k1 = int(np.floor((se - 10) / pp)); m_ = 0
        for j in range(len(posts) // 2):
            s_ = (k1 + j) * pp
            for o in (hw + 1.8, -hw - 1.8):
                Xp, zp = SV.to_cam(road_pt(np.array([s_]), np.array([o])), cam)
                if zp[0] > 1:
                    (xa, ya), (xb, yb) = P(Xp[0], zp[0], 0), P(Xp[0], zp[0], 1.1); posts[m_].set_data([xa, xb], [ya, yb])
                else:
                    posts[m_].set_data([], [])
                m_ += 1
        j0 = max(0, i - int(ec["trail_s"] * hz))
        trail.set_data(*SV.ground_line(P, cam, xw[j0:i + 1], yw[j0:i + 1], zmin=0.3))
        ahead.set_data(*SV.ground_line(P, cam, xw[i:], yw[i:], zmin=0.3))   # この先の実測の軌跡 (窓の終わりまで)
        Xe, ze = SV.to_cam(np.array([[xw[i], yw[i]]]), cam)
        ego.update(SV.car_polys_yaw(P, ze[0], Xe[0], dpsi[i], vw, BLUE, False), 20)
        jt = min(i + int(2.2 * hz), len(t) - 1); tr_ok = jt > i + int(1.0 * hz)
        trail_tx.set_visible(tr_ok)
        if tr_ok:
            Xt, zt = SV.to_cam(np.array([[xw[jt], yw[jt]]]), cam); px_, py_ = P(Xt[0] - 0.8, max(zt[0], 1.0)); trail_tx.set_position((px_, py_))
        ego_tx.set_text(f"自車 {v[i] * 3.6:.0f} km/h")
        lka_on = req[i] > 0.5 and np.nan_to_num(D["lka"][i]) == 5
        mode_tx.set_text("LKA 作動中" if lka_on else "LKA 停止"); mode_tx.get_bbox_patch().set_facecolor(BLUE if lka_on else STEEL)
        L.popup()
        L.stage(k, f"{'①②③④'[k]} {ST[k]['title']}", SUB[k], end)
        L.clock.set_text(f"t = {tt:+.2f} s")
        pr.update(tt)
        for c_ in curs:
            c_.set_xdata([tt, tt])
        if fills[0] is not None:
            for f_ in fills[0]:
                f_.remove()
        w = (t <= tt + 1e-9) & conf
        fills[0] = [a.fill_between(t, 0, 1, where=w, color=RED, alpha=0.14, lw=0, transform=a.get_xaxis_transform(), zorder=0.5) for a in tw[1:] + [A[0]]]
        for (a_, b_), lb in zip(cr, cf_lab):
            lb.set_visible(tt >= a_)
        for x_, mk, tx in peaks:
            mk.set_visible(tt >= x_); tx.set_visible(tt >= x_)
        # 状態の箱・ステアリング・矢印
        sa = np.sign(cmd[i]) if (req[i] > 0.5 and abs(cmd[i]) >= ec["dir_min_cmd"]) else 0
        sd = np.sign(drv[i]) if abs(drv[i]) >= ec["dir_min_drv"] else 0
        dname = {1: "左へ", -1: "右へ"}
        if sa:
            box_a.set_facecolor(BLUE); tx_a.set_color("white"); tx_a.set_text(f"ADAS 操舵指令\n{dname[sa]}")
        else:
            box_a.set_facecolor("#E9ECF1"); tx_a.set_color(BLUE); tx_a.set_text("ADAS 操舵指令\n小さい")
        if sd:
            box_d.set_facecolor(ORANGE); tx_d.set_color("white"); tx_d.set_text(f"運転者トルク\n{dname[sd]}")
        else:
            box_d.set_facecolor("#E9ECF1"); tx_d.set_color(MUTED); tx_d.set_text("運転者トルク\n小さい")
        cf = bool(conf[i]); frame.set_visible(cf); cf_tx.set_visible(cf); st_tx.set_visible(not cf)
        for grp in (wh, arr):
            if grp[0]:
                for a_ in grp[0]:
                    a_.remove()
        wh[0] = steering_wheel(aw, ang[i], RED if cf else NAVY)
        arr[0] = []
        lw_ = 6.0 if cf else 4.0
        if sa:
            arr[0] += rot_arrow(aw, 1.32, sa, BLUE, lw_, 50, 130)
        if sd:
            arr[0] += rot_arrow(aw, 1.72, sd, ORANGE, lw_, 50, 130)
        ang_tx.set_text(f"舵角 {ang[i]:+.1f}°"); rate_tx.set_text(f"{rate[i]:+.0f} deg/s")
        if end:
            L.end_card("想定リスク: 操舵負担の増加・操舵応答の低下・過剰な修正操舵",
                       f"実測: 約 {np.mean(vc):.0f} km/h・ウインカーなしで、ADAS と運転者の逆向きの入力が {len(cr)} 回 (計 {vals['conflict_total_s']:.1f} s)\n"
                       f"舵角速度 最大 {vals['rate_absmax_deg_s']:.0f} deg/s、ヨーレート {vals['yaw_max_deg_s']:+.1f} 〜 {vals['yaw_min_deg_s']:+.1f} deg/s\n"
                       "上のリスクの発生は記録から確定できない (切り返しは通常の車線変更でも起きる)", head_fs=16)

    frames = SV.frame_schedule(V["fps"], lo, hi, ec["speed_segments"], {}, 0.0, ec["hold_start_s"], ec["hold_end_s"])
    snaps = SV.encode_frames(fig, frames, draw, L.speed, V, out / f"{ec['out_name']}.mp4", [-5.0, -2.1, -1.0, 0.3, 2.0, 4.0])
    plt.close(fig)
    for k_, im in snaps.items():
        plt.imsave(out / SV.snap_name(k_), im)
    vals.update(n_frames=len(frames), duration_s=round(len(frames) / V["fps"], 2), stage_titles=[s_["title"] for s_ in ST], stage_subtitles=SUB)
    json.dump(vals, open(out / f"{ec['out_name']}_values.json", "w"), ensure_ascii=False, indent=1)
    return vals


def radar_objects(ec, r, D, xw, yw, psi, scfg):
    """レーダーの全トラックを、自車の姿勢 (車速とヨーレートの積分) で世界の座標に移し、位置のつながりで物体にまとめる。
    枠の番号は別の物体に使い回されるので使わない。動く物体 (対地の速さ ≥ min_ground_speed_mps) だけ。返す: 物体の一覧 (t・X・Y・vg・枠)"""
    from electrical import additional_extract as AX
    from electrical.additional_lead_lat import tracks
    from near_miss.io.rlog import load_schema
    rc = ec["radar"]; Lc = ec["view"]["car_len_m"]
    lead_cfg = yaml.safe_load(open(REPO / scfg["lead_config"]))["lead"]; root = REPO / yaml.safe_load(open(REPO / scfg["survey_config"]))["sample"]["toyota_root"]
    s = AX.read(root / r.seg / "rlog.zst", load_schema()); t0 = float(min(s.t[0], s.P[0, 0] if len(s.P) else s.t[0]))
    T = tracks(s, lead_cfg["radar"][r.key], lead_cfg["track_fields"]); T = T[T.valid > 0].copy(); T["t"] = T.t - t0 - r.t - rc["time_lag_s"]   # トラックの横位置の遅れ (設定の注記)
    t = D["t"]; hz = ec["grid_hz"]; T = T[(T.t >= t[0]) & (T.t <= t[-1])].copy()
    j = np.clip(np.round((T.t.to_numpy() - t[0]) * hz).astype(int), 0, len(t) - 1)
    latL = rc["lat_sign"] * T.lat.to_numpy(); d = T.d.to_numpy(); c, s_ = np.cos(psi[j]), np.sin(psi[j])
    T["X"] = xw[j] + (Lc + d) * c - latL * s_; T["Y"] = yw[j] + (Lc + d) * s_ + latL * c       # 自車の前の端 (後ろの端 + 車長) から
    T["vg"] = T.vrel.to_numpy() + np.nan_to_num(D["v"])[j]; T["latL"] = latL
    T = T[(T.vg >= rc["min_ground_speed_mps"]) & (T.d <= rc["max_dist_m"])].sort_values("t")
    objs = []
    for x in T.itertuples():
        best, bd = None, None
        for k, o in enumerate(objs):
            dtk = x.t - o["t"][-1]
            if dtk > rc["max_gap_s"] or dtk < -rc["bin_s"]:
                continue
            dx = x.X - (o["X"][-1] + o["vg"][-1] * dtk); dy = x.Y - o["Y"][-1]          # 前 (世界の X、窓の始めの自車の向き) へ対地の速さで進むと予測
            if abs(dx) <= rc["gate_long_m"] and abs(dy) <= rc["gate_lat_m"]:
                sc_ = abs(dx) / rc["gate_long_m"] + abs(dy) / rc["gate_lat_m"]
                if bd is None or sc_ < bd:
                    best, bd = k, sc_
        if best is None:
            objs.append(dict(t=[x.t], X=[x.X], Y=[x.Y], vg=[x.vg], d=[x.d], latL=[x.latL], slots={int(x.trk)}))
        else:
            o = objs[best]
            for k_, v_ in (("t", x.t), ("X", x.X), ("Y", x.Y), ("vg", x.vg), ("d", x.d), ("latL", x.latL)):
                o[k_].append(v_)
            o["slots"].add(int(x.trk))
    objs = [{k: (np.array(v) if k != "slots" else sorted(v)) for k, v in o.items()} for o in objs]
    return [o for o in objs if o["t"][-1] - o["t"][0] >= rc["min_dur_s"]]


def fit_road(objs, ec):
    """他の車の位置に、直線の n 車線の道路 (右の車線の中心 Y = a + bX、車線の幅 w) を当てる。向きの初期値は、窓の点が最も多い物体の直線。
    車線は物体ごとに (残差の中央値で) 割り当て、残差が max_resid_m を超える点 (道路の外の物体) は外す。
    窓は設定の windows_s (自車が大きく動く間は使わない)、距離は max_dist_m まで (遠い点は自車の向きのずれで横に大きく動く)"""
    rf = ec["road_fit"]; w = rf["lane_w0_m"]; G_ = []
    for o in objs:
        m = (o["d"] <= rf["max_dist_m"]) & np.any([(o["t"] >= w0) & (o["t"] <= w1) for w0, w1 in rf["windows_s"]], axis=0)
        if m.sum() >= 5:
            G_.append((o["X"][m], o["Y"][m]))
    X0, Y0 = max(G_, key=lambda g: len(g[0])); b, a = np.polyfit(X0, Y0, 1)
    for _ in range(rf["iters"]):
        rows, rhs, lns = [], [], []
        for X, Y in G_:
            e = Y - a - b * X; ln = np.round(np.median(e) / w); ok = np.abs(e - ln * w) <= rf["max_resid_m"]
            rows.append(np.c_[np.ones(ok.sum()), X[ok], np.full(ok.sum(), ln)]); rhs.append(Y[ok]); lns.append(ln)
        a, b, w = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
    lmin = min(lns); a += lmin * w                                                                     # 一番右の車線を 0 にする
    res = np.concatenate([Y - a - b * X - (np.round(np.median(Y - a - b * X) / w)) * w for X, Y in G_]); ok = np.abs(res) <= rf["max_resid_m"]
    return float(a), float(b), float(w), dict(n_objects=len(G_), n_points=int(len(res)), n_used=int(ok.sum()), resid_std_m=float(np.std(res[ok])),
                                              heading_deg=float(np.rad2deg(np.arctan(b))), lanes_used=sorted({int(x - lmin) for x in lns}))


class RoadRef:
    """想定の道路の中心線 (右の車線の中心)。前半の直線 (a1 + b1 X) と後半の直線 (a2 + b2 X) を、両方に接する 1 つの円弧 (小さい角の
    放物線の近似。曲がりの向きは 1 つ) でつなぐ。接点は 2 本の交点 Xi から ±T (T = Xi − X0)。
    道路の座標: 前 s (中心線の弧長)、左 lat。向きは小さい (数度) ので、法線の足は 1 次の近似"""
    def __init__(self, a1, b1, a2, b2, X0, xr):
        self.Xg = np.arange(xr[0], xr[1], 0.25); db = b2 - b1
        Xi = (a1 - a2) / db if abs(db) > 1e-9 else X0; T = max(Xi - X0, 1.0); self.Xi, self.T = float(Xi), float(T)
        L1 = a1 + b1 * self.Xg; q = np.clip(self.Xg - (Xi - T), 0, 2 * T)
        self.Yg = L1 + db * q ** 2 / (4 * T) + db * np.maximum(self.Xg - (Xi + T), 0)
        self.hg = np.arctan(np.gradient(self.Yg, self.Xg))
        self.sg = np.r_[0, np.cumsum(np.hypot(np.diff(self.Xg), np.diff(self.Yg)))]
        k = np.gradient(self.hg, self.sg); self.kappa_max = float(np.max(np.abs(k)))

    def to_road(self, X, Y):
        X, Y = np.asarray(X, float), np.asarray(Y, float); yc, h = np.interp(X, self.Xg, self.Yg), np.interp(X, self.Xg, self.hg)
        e = Y - yc; return np.interp(X + e * np.sin(h) * np.cos(h), self.Xg, self.sg), e * np.cos(h)

    def heading(self, s_):
        return np.interp(s_, self.sg, self.hg)

    def pt(self, s_, o):
        s_ = np.asarray(s_, float); o = np.asarray(o, float) + 0 * s_; X = np.interp(s_, self.sg, self.Xg); yc, h = np.interp(X, self.Xg, self.Yg), np.interp(X, self.Xg, self.hg)
        return np.c_[X - o * np.sin(h), yc + o * np.cos(h)]


def fit_road_blend(objs, ec, xw, t):
    """前半 (操舵の前) の他の車に直線の n 車線を当て (fit_road)、後半の他の車には同じ車線の幅で別の直線を当てて、1 つの円弧でつなぐ"""
    rf = ec["road_fit"]; a1, b1, w, st = fit_road(objs, dict(ec, road_fit=dict(rf, windows_s=rf["windows_s"])))
    rows, rhs = [], []
    for o in objs:
        m = (o["d"] <= rf["post_max_dist_m"]) & np.any([(o["t"] >= w0) & (o["t"] <= w1) for w0, w1 in rf["post_windows_s"]], axis=0)
        if m.sum() >= 5:
            X, Y = o["X"][m], o["Y"][m]; ln = np.round(np.median(Y - a1 - b1 * X) / w); rows.append(np.c_[np.ones(m.sum()), X]); rhs.append(Y - ln * w)
    a2, b2 = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0] if rows else (a1, b1)
    X0 = float(np.interp(rf["arc_from_s"], t, xw))
    R = RoadRef(a1, b1, a2, b2, X0, (xw.min() - 300, xw.max() + 500))
    st.update(lane_width_m=float(w), pre_heading_deg=float(np.rad2deg(np.arctan(b1))), post_heading_deg=float(np.rad2deg(np.arctan(b2))),
              arc_X_m=[R.Xi - R.T, R.Xi + R.T], arc_radius_m=float(1 / R.kappa_max) if R.kappa_max > 0 else None)
    return R, float(w), st


def object_tracks(objs, t, to_road, ec):
    """物体ごとに、道路の座標 (前 s・左 lat) を動画の格子に並べる。観測の間 (欠け ≤ max_gap_s) は線形につなぎ、smooth_s で平滑。
    最初の観測から fade_in_s で現れ、最後の観測の後は直前の速さで fade_out_s だけ進めながら消す (視野を出た車を急に消さない)"""
    rc = ec["radar"]; hz = ec["grid_hz"]; out = []
    for k, o in enumerate(objs):
        s_o, l_o = to_road(o["X"], o["Y"]); tt, ix = np.unique(o["t"], return_inverse=True)
        sm = np.bincount(ix, s_o) / np.bincount(ix); lm = np.bincount(ix, l_o) / np.bincount(ix); vm = np.bincount(ix, o["vg"]) / np.bincount(ix)
        dm = np.bincount(ix, o["d"]) / np.bincount(ix)                                                   # レーダーの前後の距離 (自車の前の端から)
        m = (t >= tt[0]) & (t <= tt[-1]); S = np.full(t.size, np.nan); Lt = np.full(t.size, np.nan)
        gap_ok = np.ones(t.size, bool); jn = np.clip(np.searchsorted(tt, t), 1, len(tt) - 1); gap_ok = (tt[jn] - tt[jn - 1]) <= rc["max_gap_s"]
        m &= gap_ok
        S[m] = np.interp(t[m], tt, sm); Lt[m] = np.interp(t[m], tt, lm)
        n = max(1, int(round(rc["smooth_s"] * hz)))
        if m.sum() > n:
            ker = np.ones(n) / n; idx = np.flatnonzero(m)
            for arr in (S, Lt):
                v_ = arr[idx]; pad = np.r_[np.full(n // 2, v_[0]), v_, np.full(n - 1 - n // 2, v_[-1])]; arr[idx] = np.convolve(pad, ker, "valid")
        ex = rc["extrap"]; ext = np.zeros(t.size, bool); ifst, il = np.flatnonzero(m)[0], np.flatnonzero(m)[-1]
        w0_ = tt <= tt[0] + 0.5; w_ = (tt >= tt[-1] - 0.5)
        vs0 = np.polyfit(tt[w0_], sm[w0_], 1)[0] if w0_.sum() >= 3 else float(vm[0])
        vs = np.polyfit(tt[w_], sm[w_], 1)[0] if w_.sum() >= 3 else float(vm[-1]); vl = np.polyfit(tt[w_], lm[w_], 1)[0] if w_.sum() >= 3 else 0.0
        back = o["d"][0] <= ex["near_m"]; fwd = o["d"][-1] <= ex["near_m"]   # 近い距離で現れた・消えた = レーダーの視野の横から出入りした
        alpha = np.zeros(t.size)
        if back:   # 見える前: 最初の 0.5 s の前への速さで時間をさかのぼって延ばす (推定。薄く描く)。横は最初の 0.5 s の平均
            alpha[m] = np.clip(ex["alpha"] + (1 - ex["alpha"]) * (t[m] - tt[0]) / rc["fade_in_s"], 0, 1)
            bk = (t < t[ifst]) & (t >= t[ifst] - ex["back_s"]); S[bk] = S[ifst] + vs0 * (t[bk] - t[ifst]); Lt[bk] = float(np.mean(lm[w0_]))
            alpha[bk] = ex["alpha"] * np.clip((t[bk] - (t[ifst] - ex["back_s"])) / ex["edge_fade_s"], 0, 1); ext |= bk
        else:
            alpha[m] = np.clip((t[m] - tt[0]) / rc["fade_in_s"], 0, 1)
        if fwd:    # 見えなくなった後: 最後の 0.5 s の前への速さで延ばす (推定。薄く描く)。横は動かさない
            fo = (t > t[il]) & (t <= t[il] + ex["fwd_s"]); S[fo] = S[il] + vs * (t[fo] - t[il]); Lt[fo] = Lt[il]
            alpha[fo] = ex["alpha"] * np.clip((t[il] + ex["fwd_s"] - t[fo]) / ex["edge_fade_s"], 0, 1); ext |= fo
            nr = (t > t[il] - rc["fade_in_s"]) & m; alpha[nr] = np.minimum(alpha[nr], 1 - (1 - ex["alpha"]) * (t[nr] - (t[il] - rc["fade_in_s"])) / rc["fade_in_s"])
        else:      # 遠くで見えなくなった: 直前の速さで進めながら消す。横は動かさない (視野の端の反射点の動きを延ばさない)
            fo = (t > t[il]) & (t <= t[il] + rc["fade_out_s"])
            S[fo] = S[il] + vs * (t[fo] - t[il]); Lt[fo] = Lt[il]; alpha[fo] = 1 - (t[fo] - t[il]) / rc["fade_out_s"]
        hd = np.zeros(t.size); okh = np.isfinite(S)
        if okh.sum() > 3:
            hd[okh] = np.clip(np.arctan2(np.gradient(Lt[okh]), np.maximum(np.gradient(S[okh]), 1e-3)), -np.deg2rad(rc["max_heading_deg"]), np.deg2rad(rc["max_heading_deg"]))
        hd[ext] = 0.0
        out.append(dict(id=k, s=S, lat=Lt, alpha=alpha, head=hd, vg=np.interp(t, tt, vm), t_first=float(tt[0]), t_last=float(tt[-1]), slots=o["slots"],
                        n=int(len(tt)), lat_obs=lm, t_obs=tt, s_obs=sm, d_obs=dm, obs=m, ext=ext, d_first=float(o["d"][0]), d_last=float(o["d"][-1]),
                        extrap=dict(back_s=float(ex["back_s"]) if back else 0.0, back_v_mps=float(vs0) if back else None,
                                    fwd_s=float(ex["fwd_s"]) if fwd else 0.0, fwd_v_mps=float(vs) if fwd else None)))
    return out


def video_steer_conflict_v2(cfg, ec, out):
    """S069 の作り直し: 自車の位置・向きは車速とヨーレートの積分、他の車はレーダーの位置 (位置のつながりで物体にまとめる)。
    道路は他の車の動きに当てた直線の 2 車線 (想定)。後ろ上からのカメラは道路に固定 (自車の横の動きと向きが車線に対して見える)。
    走行場面に運転者・ADAS の向きの矢印と対立の札、下に俯瞰 (縦横同じ縮尺)。④ から俯瞰に想定のリスクの軌跡 (模式) を重ねる"""
    from matplotlib.patches import Polygon
    from electrical.additional_screen import runs
    D, r, scfg = load_steer_conflict(ec); V = {**cfg["video"], **ec.get("encode", {})}; lo, hi = ec["window_s"]; t = D["t"]; vw = ec["view"]; P = SV.Persp(vw)
    hz = ec["grid_hz"]; dt = 1.0 / hz; cc = scfg["p2"]["conflict"]; Lc, Wc = vw["car_len_m"], vw["car_w_m"]
    ST = ec["stages"]; t_st = [s["t"] for s in ST]; SC = [BLUE, ORANGE, RED, GREEN]
    cmd, drv, req = (np.nan_to_num(D[k]) for k in ("cmd", "drv", "req"))
    epsN = np.nan_to_num(D["eps"]) * scfg["p2"]["eps_scale"].get(ec["eps_scale_key"], scfg["p2"]["eps_scale"]["default"]) / 100.0
    conf = (req > 0.5) & (np.abs(cmd) >= cc["steer_cmd_min"]) & (np.abs(drv) >= cc["drv_min"]) & (np.sign(cmd) != np.sign(drv))   # P2 の「同時の対立」
    cr = [(float(t[a]), float(t[b - 1])) for a, b in runs(conf)]
    # ---- 自車の姿勢 (後ろの端): 車速とヨーレートの積分 (左 +)
    yr = np.deg2rad(np.nan_to_num(D["yaw"])); psi = np.cumsum(yr) * dt; v = np.nan_to_num(D["v"])
    xw = np.cumsum(v * np.cos(psi)) * dt; yw = np.cumsum(v * np.sin(psi)) * dt
    # ---- 他の車 (レーダー) と、道路 (想定: 他の車に当てた直線の 2 車線)
    objs = radar_objects(ec, r, D, xw, yw, psi, scfg)
    RD, lw_, rfit = fit_road_blend(objs, ec, xw, t); nl = ec["road_fit"]["n_lanes"]
    to_road, road_pt = RD.to_road, RD.pt                                                              # 道路の座標 (前 s、左 o) ⇔ 世界
    s_e, lat_e = to_road(xw, yw); dpsi = psi - RD.heading(s_e)
    edge_r, edge_l = -lw_ / 2, (nl - 0.5) * lw_; sh = ec["road"]["shoulder_m"]
    OB = object_tracks(objs, t, to_road, ec)
    OB = [o for o in OB if edge_r - sh <= np.nanmedian(o["lat_obs"]) <= edge_l + sh]                  # 道路の外の物体は描かない
    pre = (t <= t_st[1])
    def lead_score(o):
        m_ = pre & np.isfinite(o["s"]) & (o["alpha"] > 0.99); return int(np.sum(m_ & (np.abs(o["lat"] - lat_e) < lw_ / 2) & (o["s"] > s_e)))
    lead = max(OB, key=lead_score) if OB else None
    i0 = lambda tt: int(np.clip(np.round((tt - lo) * hz), 0, len(t) - 1))
    near = lambda tt: int(np.argmin(np.abs(t - tt)))
    rate = np.nan_to_num(D["rate"]); yaw = np.nan_to_num(D["yaw"]); ang = np.nan_to_num(D["ang"]); ay = np.nan_to_num(D["ay"])
    ir_max, iy_max, iy_min = int(np.argmax(np.abs(rate))), int(np.argmax(yaw)), int(np.argmin(yaw))
    bl = D["bl_raw"]; bl_none = bool(np.isfinite(bl).any() and np.all(bl[np.isfinite(bl)] == 3))   # TURN_SIGNALS: 3 = なし (DBC の値の表)
    vc = [float(np.mean(v[(t >= a) & (t <= b)]) * 3.6) for a, b in cr]
    # ---- 想定のリスクの軌跡 (模式。俯瞰だけに描く)
    rk = ec["risk"]; tau = rk["delay_s"]
    lat_d = np.interp(t - tau, t, lat_e)                                                             # 操舵の応答が tau だけ遅れた場合
    ta = cr[-1][1] if rk["overshoot_from"] == "last_conflict_end" else float(rk["overshoot_from"]); To = rk["overshoot_T_s"]
    ph = np.clip((t - ta) / To, 0, 1); bump = rk["overshoot_m"] * 64 * ph ** 3 * (1 - ph) ** 3; lat_o = lat_e - bump   # 対立の解消後に右へ行き過ぎた場合 (始めと終わりの横加速度 0)
    ay_extra = float(np.max(np.abs(np.gradient(np.gradient(bump, t), t))))
    def gap_to(o, latp):
        m_ = np.isfinite(o["s"]) & (o["alpha"] > 0.99) & (o["s"] >= s_e) & (o["s"] <= s_e + Lc + rk["pass_window_m"])
        return float(np.min(np.abs(latp[m_] - o["lat"][m_]) - Wc)) if m_.any() else None, (float(t[m_][np.argmin(np.abs(latp[m_] - o["lat"][m_]))]) if m_.any() else None)
    g_meas, t_gm = gap_to(lead, lat_e) if lead else (None, None); g_del, t_gd = gap_to(lead, lat_d) if lead else (None, None)
    wo = t >= ta; mr_meas = float(np.min(lat_e[wo] - Wc / 2 - edge_r)); mr_os = float(np.min(lat_o[wo] - Wc / 2 - edge_r)); t_os = float(t[wo][np.argmin(lat_o[wo])])
    MR = ec.get("main_risk")                                                                          # v3 から: 走行場面に車間と想定の軌跡 (模式)
    d_lead = np.full(t.size, np.nan); show_gap = np.zeros(t.size, bool); gh_d = gh_o = np.zeros(t.size, bool); mrv = None
    if MR and lead is not None:
        okg = lead["obs"] & ~lead["ext"] & (lead["alpha"] > 0.99)                                     # レーダーが捉えている間だけ (延ばした推定・現れる途中は除く)
        d_lead = np.where(okg, np.interp(t, lead["t_obs"], lead["d_obs"]), np.nan)
        show_gap = np.isfinite(d_lead) & (np.abs(lead["lat"] - lat_e) < MR["gap_max_dlat_m"])
        thw = d_lead / np.maximum(v, 0.1)
        gh_d = (t >= cr[0][0]) & (t <= MR["delay_until_s"]); gh_o = t >= ta
        def ghost_clear(latp, m_):                                                                    # 想定の自車 (模式) と前の車の車体の間隔
            ok_ = m_ & np.isfinite(lead["s"]) & (lead["alpha"] > 0.05); ds_ = lead["s"] - s_e; dl_ = np.abs(latp - lead["lat"])
            lo_ov = ok_ & (np.abs(ds_) < Lc); la_ov = ok_ & (dl_ < Wc)
            return dict(lat_gap_min_when_alongside_m=float(np.min(dl_[lo_ov]) - Wc) if lo_ov.any() else None,
                        long_gap_min_when_in_line_m=float(np.min(np.abs(ds_[la_ov])) - Lc) if la_ov.any() else None,
                        t_long_gap_min_s=float(t[la_ov][np.argmin(np.abs(ds_[la_ov]))]) if la_ov.any() else None,
                        body_overlap=bool((lo_ov & la_ov).any()))
        gs_ = np.flatnonzero(show_gap)
        mrv = dict(gap_def="レーダーの前後の距離 (自車の前の端から)。前の車を捉えている間、横のずれ < gap_max_dlat_m の間だけ表示",
                   gap_at_conflict_start=[dict(t_s=a_, gap_m=float(d_lead[near(a_)]) if np.isfinite(d_lead[near(a_)]) else None,
                                               thw_s=float(thw[near(a_)]) if np.isfinite(thw[near(a_)]) else None, shown=bool(show_gap[near(a_)])) for a_, _ in cr],
                   gap_shown_range_s=[float(t[gs_[0]]), float(t[gs_[-1]])] if gs_.size else None,
                   gap_min_shown_m=float(np.min(d_lead[show_gap])) if gs_.size else None, thw_min_shown_s=float(np.min(thw[show_gap])) if gs_.size else None,
                   ghost_delay_window_s=[float(cr[0][0]), float(MR["delay_until_s"])], ghost_overshoot_from_s=float(ta),
                   ghost_delay_vs_lead=ghost_clear(lat_d, gh_d), measured_vs_lead=ghost_clear(lat_e, gh_d),
                   ghost_delay_lat_diff_max_m=float(np.max(np.abs(lat_d - lat_e)[gh_d])), ghost_overshoot_lat_diff_max_m=float(np.max(np.abs(lat_o - lat_e)[gh_o])))
    # 延ばした (推定の) 部分と自車の間隔: 前後に重なる間の横の間隔の最小、横に重なる間の前後の間隔の最小 (車体の間)
    def ext_clearance(o):
        m_ = o["ext"] & np.isfinite(o["s"]) & (o["alpha"] > 0.05)
        if not m_.any():
            return None
        ds_ = o["s"][m_] - s_e[m_]; dl_ = np.abs(o["lat"][m_] - lat_e[m_])
        lo_ov = np.abs(ds_) < Lc; la_ov = dl_ < Wc
        return dict(lat_gap_min_m=float(np.min(dl_[lo_ov]) - Wc) if lo_ov.any() else None,
                    long_gap_min_m=float(np.min(np.abs(ds_[la_ov])) - Lc) if la_ov.any() else None,
                    t_range_s=[float(t[m_][0]), float(t[m_][-1])])
    # 道路の当てはめの確かめ: 自車が大きく動く間 (当てはめに使わない窓) の、他の車の車線の中心からのずれ
    chk = {}
    for o in OB:
        ln_ = np.round(np.median(o["lat_obs"]) / lw_) * lw_
        for w0, w1 in ec["road_fit"]["check_s"]:
            m_ = (o["t_obs"] >= w0) & (o["t_obs"] <= w1)
            if m_.sum() >= 3:
                chk[f"obj{o['id']}_{w0:+.1f}_{w1:+.1f}"] = float(np.mean(o["lat_obs"][m_] - ln_))
    okc = (np.abs(t) <= 4)
    vals = dict(scene_id=ec["scene_id"], seg=r.seg, t_scene_s=float(r.t), window_s=[lo, hi], stage_start_s=t_st, grid_hz=hz,
                conflict_def=dict(steer_cmd_min=cc["steer_cmd_min"], drv_min=cc["drv_min"], req="on", sign="opposite"),
                conflicts_s=cr, n_conflicts=len(cr), conflict_total_s=float(conf.sum() * dt), v_kmh_in_conflicts=vc,
                v_kmh_start=float(v[0] * 3.6), v_kmh_end=float(v[-1] * 3.6),
                rate_absmax_deg_s=float(rate[ir_max]), t_rate_absmax_s=float(t[ir_max]), rate_min_deg_s=float(rate.min()), t_rate_min_s=float(t[np.argmin(rate)]),
                yaw_max_deg_s=float(yaw[iy_max]), t_yaw_max_s=float(t[iy_max]), yaw_min_deg_s=float(yaw[iy_min]), t_yaw_min_s=float(t[iy_min]),
                angle_max_deg=float(ang.max()), angle_min_deg=float(ang.min()), ay_max=float(ay.max()), ay_min=float(ay.min()),
                cmd_range_raw=[float(cmd.min()), float(cmd.max())], drv_range_raw=[float(drv.min()), float(drv.max())], eps_scaled_range=[float(epsN.min()), float(epsN.max())],
                blinker_none_whole_window=bl_none, blinker_samples=int(np.isfinite(bl).sum()),
                consistency=dict(corr_angle_yaw=float(np.corrcoef(ang[okc], yaw[okc])[0, 1]), corr_ay_v_yaw=float(np.corrcoef(ay[okc], (v * np.deg2rad(yaw))[okc])[0, 1]),
                                 slope_ay_on_v_yaw=float(np.polyfit((v * np.deg2rad(yaw))[okc], ay[okc], 1)[0])),
                road_fit=dict(**rfit, n_lanes=nl, windows_s=ec["road_fit"]["windows_s"], post_windows_s=ec["road_fit"]["post_windows_s"], check_lat_offset_m=chk),
                ego_path=dict(lat_range_m=[float(lat_e.min()), float(lat_e.max())], t_lat_max_s=float(t[np.argmax(lat_e)]),
                              lat_at_s={f"{x_:+.1f}": float(lat_e[near(x_)]) for x_ in (lo, -2.5, -1.0, 0.0, 1.0, 2.6, hi)},
                              dpsi_range_deg=[float(np.rad2deg(dpsi.min())), float(np.rad2deg(dpsi.max()))], max_step_m=float(np.max(np.hypot(np.diff(xw), np.diff(yw))))),
                radar_objects=[dict(id=o["id"], slots=o["slots"], t_first_s=o["t_first"], t_last_s=o["t_last"], n_times=o["n"],
                                    lat_obs_range_m=[float(o["lat_obs"].min()), float(o["lat_obs"].max())], v_kmh_first=float(o["vg"][near(o["t_first"])] * 3.6),
                                    v_kmh_last=float(o["vg"][near(o["t_last"])] * 3.6), d_first_m=o["d_first"], d_last_m=o["d_last"], extrap=o["extrap"], extrap_clearance=ext_clearance(o),
                                    lead=bool(lead is not None and o["id"] == lead["id"])) for o in OB],
                risk_schematic=dict(delay_s=tau, overshoot_from_s=ta, overshoot_m=rk["overshoot_m"], overshoot_T_s=To, overshoot_extra_ay_peak_mps2=ay_extra,
                                    lead_body_gap_min_m=dict(measured=g_meas, t_measured=t_gm, delayed=g_del, t_delayed=t_gd),
                                    right_edge_margin_min_m=dict(measured=mr_meas, overshoot=mr_os, t_overshoot_min=t_os)),
                speed_segments=ec["speed_segments"])
    if mrv:
        vals["main_risk"] = mrv
    vA = (lambda tt: float(lead["vg"][near(tt)] * 3.6)) if lead else None
    g0 = (mrv["gap_at_conflict_start"][0] if mrv else {}) or {}
    KW = dict(vA0=vA(lo) if lead else 0, vA1=vA(t_st[1]) if lead else 0, rate=vals["rate_absmax_deg_s"], v=vc[0],
              ymax=vals["yaw_max_deg_s"], ymin=vals["yaw_min_deg_s"], gap=g0.get("gap_m") or 0, thw=g0.get("thw_s") or 0, tau=tau)
    SUB = [x.format(**KW) for x in ec["subs"]]

    fig = plt.figure(figsize=V["size_in"], dpi=V["dpi"])
    L = SV.StoryLayout(fig, V["size_in"], THEME, ec["title"], ec["foot"], [s_["chip"] for s_ in ST], SC, P.hor, chip_dx=0.26, title_fs=ec.get("title_fs", 12.5))
    ax, W2 = L.ax, L.W2
    shoulder = Polygon(np.zeros((3, 2)), fc="#A3A9B0", zorder=1, lw=0); ax.add_patch(shoulder)
    asph = Polygon(np.zeros((3, 2)), fc="#8C939C", zorder=1.2, lw=0); ax.add_patch(asph)
    edges = [ax.plot([], [], color="white", lw=2.6, zorder=2)[0] for _ in range(2)]
    dp, dl = ec["road"]["dash_period_m"], ec["road"]["dash_len_m"]; n_d = int(vw["view_ahead_m"] / dp) + 4
    dashes = [ax.plot([], [], color="white", lw=2.2, zorder=2, solid_capstyle="butt")[0] for _ in range(n_d * (nl - 1))]
    posts = [ax.plot([], [], color="#5A6270", lw=1.5, zorder=2)[0] for _ in range(2 * (int(vw["view_ahead_m"] / vw["post_period_m"]) + 3))]
    trail, = ax.plot([], [], color=NAVY, lw=2.6, alpha=0.7, zorder=3, solid_capstyle="round")
    trail_cf, = ax.plot([], [], color=RED, lw=3.4, alpha=0.85, zorder=3.1, solid_capstyle="round")
    ego = SV.CarArt(ax); oarts = [SV.CarArt(ax) for _ in OB]
    est_tx = [ax.text(0, 0, ec["radar"]["extrap"]["label"], ha="center", va="bottom", fontsize=9, weight="bold", color=MUTED, zorder=28, visible=False,
                      bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.7)) for _ in OB]
    lead_tx = ax.text(0, 0, "", ha="left", va="center", fontsize=10.5, weight="bold", color="#3E4A5C", zorder=29, visible=False,
                      bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ego_tx = ax.text(-W2 + 0.03, 0.60, "", ha="left", va="center", fontsize=15, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    mode_tx = ax.text(-W2 + 0.03, 0.515, "", ha="left", va="center", fontsize=14, weight="bold", color="white", zorder=30, bbox=dict(boxstyle="round,pad=0.3", fc=BLUE, ec="none"))
    tag_tx = ax.text(W2 - 0.02, 0.60, "ウインカー操作なし" if bl_none else "", ha="right", va="center", fontsize=12, weight="bold", color=NAVY, zorder=30,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=STEEL, lw=0.8))
    cf_badge = ax.text(0, 0, "操舵入力の対立", ha="left", va="center", fontsize=14, weight="bold", color="white", zorder=33, visible=False,
                       bbox=dict(boxstyle="round,pad=0.3", fc=RED, ec="white", lw=1.5))
    scene_arr = [None]
    if MR:   # 車間の札、想定の軌跡 (模式) の線・枠・札、舵角速度とヨーレートの札
        gap_tx = ax.text(0, 0, "", ha="left", va="bottom", fontsize=10.5, weight="bold", color=NAVY, zorder=29, visible=False,
                         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=NAVY, lw=1.0, alpha=0.9))
        GH = []
        for lat_r, m_r, col, lab_r in ((lat_d, gh_d, RED, MR["label_delay"]), (lat_o, gh_o, ORANGE, MR["label_overshoot"])):
            gl, = ax.plot([], [], color=col, lw=3.0, ls=(0, (3, 2)), alpha=MR["ghost_alpha"], zorder=3.3)
            gb, = ax.plot([], [], color=col, lw=2.0, ls=(0, (3, 2)), alpha=MR["ghost_alpha"], zorder=26)
            gt = ax.text(0, 0, lab_r, ha="left", va="top", fontsize=11, weight="bold", color=col, zorder=31, visible=False,
                         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, lw=1.0, alpha=0.9))
            GH.append((lat_r, m_r, road_pt(s_e, lat_r), gl, gb, gt))
        co_tx = [ax.text(0, 0, "", ha="right", va="center", fontsize=12, weight="bold", color="white", zorder=31, visible=False,
                         bbox=dict(boxstyle="round,pad=0.25", fc=c_, ec="white", lw=1.2)) for c_ in ("#8E6BB8", "#2B3445")]
    # ---- 左下: 俯瞰 (縦横同じ縮尺)
    ir = ec["inset"]; ai = fig.add_axes(ir["rect"])
    wpx, hpx = ir["rect"][2] * V["size_in"][0], ir["rect"][3] * V["size_in"][1]
    yc = (edge_r + edge_l) / 2; span_f = ir["follow_span_m"]
    def set_win(x0_, sp_):
        ai.set_xlim(x0_, x0_ + sp_); yh = sp_ * hpx / wpx / 2; ai.set_ylim(yc - yh, yc + yh)                # 縦横同じ縮尺
    s_all = np.array([s_e.min() - 200, s_e.max() + 200])
    rect_pts = lambda sc_, lc_, h_: (np.array([[0, -Wc / 2], [Lc, -Wc / 2], [Lc, Wc / 2], [0, Wc / 2]]) @ np.array([[np.cos(h_), np.sin(h_)], [-np.sin(h_), np.cos(h_)]])) + [sc_, lc_]

    def road_base(axx):
        axx.set_facecolor("#B9C7A5"); axx.set_xticks([]); axx.set_yticks([])
        for sp_ in axx.spines.values():
            sp_.set_color("#C9D3DF")
        axx.fill_between(s_all, edge_r - sh, edge_l + sh, color="#A3A9B0", lw=0, zorder=1); axx.fill_between(s_all, edge_r, edge_l, color="#8C939C", lw=0, zorder=1.2)
        for e_ in (edge_r, edge_l):
            axx.plot(s_all, [e_, e_], color="white", lw=1.4, zorder=2)
        for k in range(1, nl):
            ss_ = np.arange(np.floor(s_all[0] / dp) * dp, s_all[1], dp)
            axx.plot(np.c_[ss_, ss_ + dl, np.full_like(ss_, np.nan)].ravel(), np.full(ss_.size * 3, edge_r + k * lw_), color="white", lw=1.2, zorder=2)

    road_base(ai)
    itrail, = ai.plot([], [], color=NAVY, lw=1.8, zorder=4); itrail_cf, = ai.plot([], [], color=RED, lw=2.6, zorder=4.1)
    igh = [ai.plot([], [], color=c_, lw=1.8, ls=(0, (3, 2)), zorder=4.5)[0] for c_ in (RED, ORANGE)] if MR else []
    iego = Polygon(rect_pts(0, 0, 0), fc=BLUE, ec="white", lw=0.8, zorder=6); ai.add_patch(iego)
    iobj = [Polygon(rect_pts(0, 0, 0), fc="#7D8A9C", ec="white", lw=0.6, zorder=5) for _ in OB]
    for pg in iobj:
        ai.add_patch(pg)
    ai.text(0.008, 0.06, ir["label"], transform=ai.transAxes, fontsize=9, weight="bold", color=NAVY, va="bottom", zorder=10,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    # ---- ④ から: 想定のリスクの軌跡 (模式) の 2 枚の拡大の俯瞰 (縦横同じ縮尺)。実測の軌跡は実線、想定は点線
    rk_axes = []
    gap_ = ir["risk_gap"]; wr = (ir["rect"][2] - gap_) / 2
    jd = near(t_gd) if (lead is not None and t_gd is not None) else near(0.0); jo = near(t_os)
    md = t >= t_st[1]
    for n_, (lat_r, mask_r, jj, col, lab_r, xc_) in enumerate(((lat_d, md, jd, RED, ec["risk"]["label_delay"], s_e[jd] + Lc / 2 + ir["risk_dx_m"][0]),
                                                                (lat_o, wo, jo, ORANGE, ec["risk"]["label_overshoot"], s_e[jo] + Lc / 2 + ir["risk_dx_m"][1]))):
        ar = fig.add_axes([ir["rect"][0] + n_ * (wr + gap_), ir["rect"][1], wr, ir["rect"][3]]); road_base(ar)
        sp_ = ir["risk_span_m"]; yh = sp_ * hpx / (wr * V["size_in"][0]) / 2; ar.set_xlim(xc_ - sp_ / 2, xc_ + sp_ / 2); ar.set_ylim(yc - yh, yc + yh)
        ar.plot(s_e, lat_e, color=NAVY, lw=2.2, zorder=4); ar.plot(np.where(conf, s_e, np.nan), lat_e, color=RED, lw=3.2, zorder=4.1, alpha=0.6)
        ar.plot(s_e[mask_r], lat_r[mask_r], color=col, lw=2.2, ls=(0, (4, 2.5)), zorder=4.5)
        if n_ == 0 and lead is not None:
            ar.add_patch(Polygon(rect_pts(lead["s"][jj], lead["lat"][jj], lead["head"][jj]), fc="#5B6B82", ec="white", lw=0.8, zorder=5))
            ar.text(lead["s"][jj] + Lc / 2, lead["lat"][jj] - Wc / 2 - 0.4, "前の車", fontsize=8.5, weight="bold", color="#3E4A5C", ha="center", va="top", zorder=8)
        ar.add_patch(Polygon(rect_pts(s_e[jj], lat_e[jj], dpsi[jj]), fc=BLUE, ec="white", lw=0.8, zorder=6))
        ar.add_patch(Polygon(rect_pts(s_e[jj], lat_r[jj], dpsi[jj]), fc="none", ec=col, lw=1.8, ls=(0, (3, 2)), zorder=6.5))
        ar.text(0.02, 0.96, lab_r, transform=ar.transAxes, fontsize=9.5, weight="bold", color=col, ha="left", va="top", zorder=10,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=col, lw=0.8))
        if n_ == 1:
            ar.text(0.98, 0.04, ir["label_risk"], transform=ar.transAxes, fontsize=8, weight="bold", color=NAVY, ha="right", va="bottom", zorder=10,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
        ar.set_visible(False); rk_axes.append(ar)
    # ---- 右: 4 枚のグラフ (v1 と同じ)
    gs = fig.add_gridspec(4, 1, left=0.668, right=0.952, top=0.865, bottom=0.315, hspace=0.18)
    A = [fig.add_subplot(gs[k]) for k in range(4)]
    for k, a in enumerate(A):
        a.set_xlim(lo, hi); a.grid(alpha=0.25); a.tick_params(labelsize=8.5)
        if k < 3:
            a.tick_params(labelbottom=False)
    A[3].set_xlabel("抽出の時刻からの時間 [s]", fontsize=9, labelpad=1)
    tw = [None] + [a.twinx() for a in A[1:]]
    for a in tw[1:]:
        a.tick_params(labelsize=8.5)
    pr = Prog()
    lab = lambda a, x, y, s, c: a.text(x, y, s, fontsize=9.0, color=c, weight="bold", va="center", zorder=8, transform=a.transAxes,
                                       bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.8))
    A[0].set_ylim(40, 75); A[0].set_ylabel("km/h", fontsize=8.5, labelpad=1); pr.line(A[0], t, v * 3.6, color=NAVY, lw=2.0); lab(A[0], 0.02, 0.85, "━ 車速", NAVY)
    A[1].set_ylim(-1500, 1500); A[1].set_ylabel("生の値", fontsize=8.5, labelpad=1); A[1].axhline(0, color="#777777", lw=0.8)
    tw[1].set_ylim(-4000, 4000)
    pr.line(tw[1], t, epsN, color="#9AA3AE", lw=1.3); pr.line(A[1], t, cmd * (req > 0.5), color=BLUE, lw=2.0); pr.line(A[1], t, drv, color=ORANGE, lw=2.0)
    A[1].set_zorder(tw[1].get_zorder() + 1); A[1].patch.set_visible(False)
    lab(A[1], 0.02, 0.9, "━ ADAS 指令", BLUE); lab(A[1], 0.26, 0.9, "━ 運転者トルク", ORANGE); lab(A[1], 0.56, 0.9, "━ EPS (右軸)", "#7D8A9C")
    lab(A[1], 0.02, 0.10, "単位未確認", MUTED)
    A[2].set_ylim(-50, 50); A[2].set_ylabel("舵角 deg", fontsize=8.5, labelpad=1); A[2].axhline(0, color="#777777", lw=0.8)
    tw[2].set_ylim(-150, 150); tw[2].set_ylabel("deg/s", fontsize=8.5, labelpad=1)
    pr.line(tw[2], t, rate, color="#8E6BB8", lw=1.4); pr.line(A[2], t, ang, color=NAVY, lw=2.0)
    A[2].set_zorder(tw[2].get_zorder() + 1); A[2].patch.set_visible(False)
    lab(A[2], 0.50, 0.9, "━ 舵角", NAVY); lab(A[2], 0.66, 0.9, "━ 舵角速度 (右)", "#8E6BB8")
    A[3].set_ylim(-13, 13); A[3].set_ylabel("deg/s", fontsize=8.5, labelpad=1); A[3].axhline(0, color="#777777", lw=0.8)
    tw[3].set_ylim(-4.5, 4.5); tw[3].set_ylabel("m/s²", fontsize=8.5, labelpad=1)
    pr.line(tw[3], t, ay, color="#9AA3AE", lw=1.3); pr.line(A[3], t, yaw, color="black", lw=1.9)
    A[3].set_zorder(tw[3].get_zorder() + 1); A[3].patch.set_visible(False)
    lab(A[3], 0.48, 0.9, "━ ヨーレート", "black"); lab(A[3], 0.72, 0.9, "━ 横加速度 (右)", "#7D8A9C")
    peaks = []
    for a, x_, y_, txt, ha_ in ((tw[2], t[ir_max], rate[ir_max], f"{rate[ir_max]:.0f} deg/s", "right"),
                                (A[3], t[iy_max], yaw[iy_max], f"{yaw[iy_max]:+.1f} deg/s", "right"), (A[3], t[iy_min], yaw[iy_min], f"{yaw[iy_min]:+.1f} deg/s", "left")):
        mk, = a.plot([x_], [y_], "o", ms=6, mfc="white", mec=RED, mew=2, zorder=9, visible=False)
        tx = a.text(x_ + (0.15 if ha_ == "left" else -0.2), y_ * (0.93 if ha_ == "left" else 0.62), txt, fontsize=9.5, weight="bold", color=RED, ha=ha_, va="center", visible=False, zorder=9)
        peaks.append((x_, mk, tx))
    cf_lab = [A[0].text((a_ + b_) / 2, 44, "対立", fontsize=8.5, color=RED, weight="bold", ha="center", va="center", visible=False, zorder=9) for a_, b_ in cr]
    curs = [a.axvline(lo, color=NAVY, lw=1, ls=":", zorder=6) for a in A]
    fills = [None]
    # ---- 右下: 状態の箱、ステアリング (v1 と同じ)
    ap = fig.add_axes([0.625, 0.03, 0.365, 0.215]); ap.set_xlim(0, 1); ap.set_ylim(0, 1); ap.axis("off")
    frame = FancyBboxPatch((-0.015, 0.03), 0.39, 0.94, boxstyle="round,pad=0,rounding_size=0.04", fc="none", ec=RED, lw=2.5, visible=False); ap.add_patch(frame)
    box_a = FancyBboxPatch((0.0, 0.53), 0.36, 0.40, boxstyle="round,pad=0,rounding_size=0.04", fc=BLUE, ec="none"); ap.add_patch(box_a)
    tx_a = ap.text(0.18, 0.73, "", ha="center", va="center", fontsize=11, weight="bold", color="white", linespacing=1.3)
    box_d = FancyBboxPatch((0.0, 0.07), 0.36, 0.40, boxstyle="round,pad=0,rounding_size=0.04", fc="#E9ECF1", ec="none"); ap.add_patch(box_d)
    tx_d = ap.text(0.18, 0.27, "", ha="center", va="center", fontsize=11, weight="bold", color=MUTED, linespacing=1.3)
    cf_tx = ap.text(0.57, 0.985, "操舵入力が対立", ha="center", va="top", fontsize=11, weight="bold", color="white", zorder=10, visible=False,
                    bbox=dict(boxstyle="round,pad=0.2", fc=RED, ec="none"))
    st_tx = ap.text(0.57, 0.985, "ステアリング (模式)", ha="center", va="top", fontsize=9.5, weight="bold", color=NAVY)
    aw = fig.add_axes([0.625 + 0.365 * 0.385, 0.028, 0.365 * 0.38, 0.215 * 0.86]); aw.set_xlim(-1.9, 1.9); aw.set_ylim(-1.15, 2.05); aw.set_aspect("equal", adjustable="box"); aw.axis("off")
    wh = [None]; arr = [None]
    ang_tx = ap.text(0.78, 0.80, "", fontsize=11, weight="bold", color=NAVY, va="center")
    rate_tx = ap.text(0.78, 0.55, "", fontsize=11, weight="bold", color="#8E6BB8", va="center")
    ap.text(0.78, 0.30, "━ ADAS の向き", fontsize=9, weight="bold", color=BLUE, va="center")
    ap.text(0.78, 0.14, "━ 運転者の向き", fontsize=9, weight="bold", color=ORANGE, va="center")
    sa_ = ec["scene_arrows"]

    def stage_of(tt):
        return max(k for k in range(len(ST)) if tt >= t_st[k] - 1e-9)

    def draw(tt, end=False):
        i = i0(tt); k = stage_of(tt); se = s_e[i]
        cam_c = road_pt(np.array([se]), np.array([ec["camera_lat_m"]]))[0]
        cam = SV.cam_frame(cam_c[0], cam_c[1], float(RD.heading(se)), P.z0)
        ss = np.r_[np.arange(-12, 60, 1.0), np.arange(60, vw["view_ahead_m"], 5.0)] + se
        z_ = 0 * ss
        for pg_, (o1, o2) in ((shoulder, (edge_r - sh, edge_l + sh)), (asph, (edge_r, edge_l))):
            A_, B_ = road_pt(ss, o2 + z_), road_pt(ss, o1 + z_); xy = SV.ground_poly(P, cam, A_[:, 0], A_[:, 1], B_[:, 0], B_[:, 1])
            if xy is not None:
                pg_.set_xy(xy)
        for ln, o in zip(edges, (edge_r, edge_l)):
            E = road_pt(ss, o + z_); ln.set_data(*SV.ground_line(P, cam, E[:, 0], E[:, 1]))
        kd = int(np.floor((se - 12) / dp)); m_ = 0
        for lane in range(1, nl):
            for j in range(n_d):
                s0_ = (kd + j) * dp; E = road_pt(np.array([s0_, s0_ + dl]), np.full(2, edge_r + lane * lw_))
                dashes[m_].set_data(*SV.ground_line(P, cam, E[:, 0], E[:, 1], zmin=0.8)); m_ += 1
        pp = vw["post_period_m"]; k1 = int(np.floor((se - 12) / pp)); m_ = 0
        for j in range(len(posts) // 2):
            s_ = (k1 + j) * pp
            for o in (edge_l + sh + 1.5, edge_r - sh - 1.5):
                Xp, zp = SV.to_cam(road_pt(np.array([s_]), np.array([o])), cam)
                if zp[0] > 1:
                    (xa, ya), (xb, yb) = P(Xp[0], zp[0], 0), P(Xp[0], zp[0], 1.1); posts[m_].set_data([xa, xb], [ya, yb])
                else:
                    posts[m_].set_data([], [])
                m_ += 1
        j0 = max(0, i - int(ec["trail_s"] * hz))
        trail.set_data(*SV.ground_line(P, cam, xw[j0:i + 1], yw[j0:i + 1], zmin=0.3))
        cxy = np.where(conf[j0:i + 1], 1.0, np.nan)
        trail_cf.set_data(*SV.ground_line(P, cam, xw[j0:i + 1] * cxy, yw[j0:i + 1] * cxy, zmin=0.3)) if np.isfinite(cxy).sum() > 1 else trail_cf.set_data([], [])
        Xe, ze = SV.to_cam(np.array([[xw[i], yw[i]]]), cam)
        ego.update(SV.car_polys_yaw(P, ze[0], Xe[0], dpsi[i], vw, BLUE, False), 20)
        lead_tx.set_visible(False)
        for o, art, ipg, etx in zip(OB, oarts, iobj, est_tx):
            al = o["alpha"][i]; etx.set_visible(False)
            if not np.isfinite(o["s"][i]) or al <= 0.02:
                art.update(SV.car_polys(P, 5.0, 0.0, vw, "#7D8A9C", False), 10, visible=False); ipg.set_visible(False); continue
            q = road_pt(np.array([o["s"][i]]), np.array([o["lat"][i]])); Xo, zo = SV.to_cam(q, cam)
            col = "#5B6B82" if (lead is not None and o["id"] == lead["id"]) else "#8A96A8"
            vis = zo[0] > 1.0
            art.update(SV.car_polys_yaw(P, zo[0], Xo[0], o["head"][i], vw, col, False) if vis else SV.car_polys(P, 5.0, 0.0, vw, col, False),
                       20 - 0.02 * (zo[0] - ze[0]) - 2, visible=bool(vis), alpha=float(al))
            ipg.set_xy(rect_pts(o["s"][i], o["lat"][i], o["head"][i])); ipg.set_facecolor(col); ipg.set_alpha(float(al)); ipg.set_visible(True)
            if o["ext"][i] and vis and al > 0.2:
                etx.set_position(P(Xo[0], zo[0] + Lc / 2, 1.7)); etx.set_alpha(min(1.0, al / ec["radar"]["extrap"]["alpha"])); etx.set_visible(True)
            if lead is not None and o["id"] == lead["id"] and vis and al > 0.5 and not o["ext"][i]:
                px_, py_ = P(Xo[0] + Wc / 2 + 0.3, zo[0] + Lc / 2, 0.9); lead_tx.set_position((px_, py_)); lead_tx.set_text(f"前の車 {o['vg'][i] * 3.6:.0f} km/h"); lead_tx.set_visible(True)
                if MR:
                    gap_tx.set_visible(bool(show_gap[i]))
                    if show_gap[i]:
                        gap_tx.set_position((px_, py_ + MR["gap_dy"]))                                       # 前の車の札の上 (下は自車の矢印)
                        gap_tx.set_text(f"車間 {d_lead[i]:.0f} m・{d_lead[i] / max(v[i], 0.1):.1f} 秒")
                        c_ = RED if conf[i] else NAVY; gap_tx.set_color(c_); gap_tx.get_bbox_patch().set_edgecolor(c_); gap_tx.get_bbox_patch().set_linewidth(2.0 if conf[i] else 1.0)
        if MR and not lead_tx.get_visible():
            gap_tx.set_visible(False)
        ego_tx.set_text(f"自車 {v[i] * 3.6:.0f} km/h")
        lka_on = req[i] > 0.5 and np.nan_to_num(D["lka"][i]) == 5
        mode_tx.set_text("LKA 作動中" if lka_on else "LKA 停止"); mode_tx.get_bbox_patch().set_facecolor(BLUE if lka_on else STEEL)
        # 走行場面の矢印 (向きだけ。長さは一定) と対立の札
        sa = np.sign(cmd[i]) if (req[i] > 0.5 and abs(cmd[i]) >= ec["dir_min_cmd"]) else 0
        sd = np.sign(drv[i]) if abs(drv[i]) >= ec["dir_min_drv"] else 0
        cf = bool(conf[i])
        if scene_arr[0]:
            for a_ in scene_arr[0]:
                a_.remove()
        scene_arr[0] = []
        xc, yc_ = P(Xe[0], ze[0] + Lc / 2, 1.6); hl = sa_["len"] / 2
        for row, (sg, col, nm) in enumerate(((sd, ORANGE, "運転者"), (sa, BLUE, "ADAS"))):
            if not sg:
                continue
            yy = yc_ + sa_["dy0"] + row * sa_["dy"]; x_tip, x_tail = xc - sg * hl, xc + sg * hl         # 左 (+) は画面の左
            lwa = sa_["lw_on"] if cf else sa_["lw_off"]; alp = 1.0 if cf else sa_["alpha_off"]
            scene_arr[0].append(ax.annotate("", xy=(x_tip, yy), xytext=(x_tail, yy), zorder=32,
                                            arrowprops=dict(arrowstyle="-|>", color=col, lw=lwa, alpha=alp, mutation_scale=12 + 2.5 * lwa, shrinkA=0, shrinkB=0)))
            scene_arr[0].append(ax.text(x_tail + sg * 0.012, yy, nm, ha="left" if sg > 0 else "right", va="center", fontsize=11 if cf else 10, weight="bold",
                                        color=col, alpha=alp, zorder=32, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8 * alp)))
        cf_badge.set_visible(cf)
        if cf:
            cf_badge.set_position(P(Xe[0] + Wc / 2 + 0.4, ze[0] + Lc / 2, 0.7))
        if MR:   # 想定の軌跡 (模式): 窓の始めから今までの線と、今の位置の枠 (実測の自車は動かさない)
            fd = MR["ghost_fade_s"]
            for n_, (lat_r, m_r, GW, gl, gb, gt) in enumerate(GH):
                w_ = np.flatnonzero(m_r); on = bool(m_r[i])
                if not on:
                    gl.set_data([], []); gb.set_data([], []); gt.set_visible(False); continue
                a0_ = float(np.clip((tt - t[w_[0]]) / fd, 0, 1) * (np.clip((t[w_[-1]] - tt) / fd, 0, 1) if n_ == 0 else 1.0))
                gl.set_data(*SV.ground_line(P, cam, GW[w_[0]:i + 1, 0], GW[w_[0]:i + 1, 1], zmin=0.3)); gl.set_alpha(MR["ghost_alpha"] * a0_)
                c4 = rect_pts(s_e[i], lat_r[i], dpsi[i]); Xg, zg = SV.to_cam(road_pt(c4[:, 0], c4[:, 1]), cam)
                lo4 = [P(Xg[q_], zg[q_], 0) for q_ in range(4)]; up4 = [P(Xg[q_], zg[q_], MR["ghost_h_m"]) for q_ in range(4)]
                xs_, ys_ = [], []
                for ring in (lo4, up4):
                    for q_ in range(5):
                        xs_.append(ring[q_ % 4][0]); ys_.append(ring[q_ % 4][1])
                    xs_.append(np.nan); ys_.append(np.nan)
                for q_ in range(4):
                    xs_ += [lo4[q_][0], up4[q_][0], np.nan]; ys_ += [lo4[q_][1], up4[q_][1], np.nan]
                gb.set_data(xs_, ys_); gb.set_alpha(MR["ghost_alpha"] * a0_)
                gx_, gy_ = P(float(np.max(Xg)) + MR["label_dx_m"], float(np.min(zg)), 0.0); gt.set_position((gx_, gy_ - MR["label_dy"])); gt.set_alpha(a0_)
                gt.get_bbox_patch().set_alpha(0.9 * a0_); gt.set_visible(a0_ > 0.05)
            # 舵角速度の最大・ヨーレートの正負の変化の札 (自車の左。該当の時刻から hold_s の間)
            hs = MR["callout_hold_s"]; cx_, cy_ = P(Xe[0] - Wc / 2 - 0.4, ze[0] + Lc / 2, 0.7)
            tr_, ty1, ty2 = vals["t_rate_absmax_s"], vals["t_yaw_max_s"], vals["t_yaw_min_s"]
            items = []
            if tr_ <= tt <= tr_ + hs:
                items.append((0, MR["callout_rate"].format(rate=abs(vals["rate_absmax_deg_s"]))))
            if ty1 <= tt <= ty2 + hs:
                items.append((1, (MR["callout_yaw2"] if tt >= ty2 else MR["callout_yaw1"]).format(ymax=vals["yaw_max_deg_s"], ymin=vals["yaw_min_deg_s"])))
            for c_ in co_tx:
                c_.set_visible(False)
            for row, (k_, txt) in enumerate(items):
                co_tx[k_].set_text(txt); co_tx[k_].set_position((cx_, cy_ + row * MR["callout_dy"])); co_tx[k_].set_visible(True)
        # 俯瞰
        set_win(se - ir["ego_frac"] * span_f, span_f)                                                   # 自車を追う窓
        itrail.set_data(s_e[:i + 1], lat_e[:i + 1]); itrail_cf.set_data(np.where(conf[:i + 1], s_e[:i + 1], np.nan), lat_e[:i + 1])
        iego.set_xy(rect_pts(se, lat_e[i], dpsi[i]))
        for (lat_r, m_r, *_), il_ in zip(GH if MR else [], igh):
            w_ = np.flatnonzero(m_r)
            il_.set_data(s_e[w_[0]:i + 1], lat_r[w_[0]:i + 1]) if m_r[i] else il_.set_data([], [])
        show_risk = tt >= t_st[3] - 1e-9 or end
        ai.set_visible(not show_risk)
        for a_ in rk_axes:
            a_.set_visible(show_risk)
        L.popup()
        L.stage(k, f"{'①②③④'[k]} {ST[k]['title']}", SUB[k], end)
        L.clock.set_text(f"t = {tt:+.2f} s")
        pr.update(tt)
        for c_ in curs:
            c_.set_xdata([tt, tt])
        if fills[0] is not None:
            for f_ in fills[0]:
                f_.remove()
        w = (t <= tt + 1e-9) & conf
        fills[0] = [a.fill_between(t, 0, 1, where=w, color=RED, alpha=0.14, lw=0, transform=a.get_xaxis_transform(), zorder=0.5) for a in tw[1:] + [A[0]]]
        for (a_, b_), lb in zip(cr, cf_lab):
            lb.set_visible(tt >= a_)
        for x_, mk, tx in peaks:
            mk.set_visible(tt >= x_); tx.set_visible(tt >= x_)
        dname = {1: "左へ", -1: "右へ"}
        if sa:
            box_a.set_facecolor(BLUE); tx_a.set_color("white"); tx_a.set_text(f"ADAS 操舵指令\n{dname[sa]}")
        else:
            box_a.set_facecolor("#E9ECF1"); tx_a.set_color(BLUE); tx_a.set_text("ADAS 操舵指令\n小さい")
        if sd:
            box_d.set_facecolor(ORANGE); tx_d.set_color("white"); tx_d.set_text(f"運転者トルク\n{dname[sd]}")
        else:
            box_d.set_facecolor("#E9ECF1"); tx_d.set_color(MUTED); tx_d.set_text("運転者トルク\n小さい")
        frame.set_visible(cf); cf_tx.set_visible(cf); st_tx.set_visible(not cf)
        for grp in (wh, arr):
            if grp[0]:
                for a_ in grp[0]:
                    a_.remove()
        wh[0] = steering_wheel(aw, ang[i], RED if cf else NAVY)
        arr[0] = []
        lw2 = 6.0 if cf else 4.0
        if sa:
            arr[0] += rot_arrow(aw, 1.32, sa, BLUE, lw2, 50, 130)
        if sd:
            arr[0] += rot_arrow(aw, 1.72, sd, ORANGE, lw2, 50, 130)
        ang_tx.set_text(f"舵角 {ang[i]:+.1f}°"); rate_tx.set_text(f"{rate[i]:+.0f} deg/s")
        if end:
            L.end_card(ec["end"]["head"], "\n".join(x.format(v=np.mean(vc), n=len(cr), tot=vals["conflict_total_s"], gap=KW["gap"], thw=KW["thw"]) for x in ec["end"]["lines"]), head_fs=ec["end"].get("head_fs"))

    frames = SV.frame_schedule(V["fps"], lo, hi, ec["speed_segments"], {}, 0.0, ec["hold_start_s"], ec["hold_end_s"])
    snaps = SV.encode_frames(fig, frames, draw, L.speed, V, out / f"{ec['out_name']}.mp4", ec["snaps"])
    plt.close(fig)
    for k_, im in snaps.items():
        plt.imsave(out / SV.snap_name(k_), im)
    vals.update(n_frames=len(frames), duration_s=round(len(frames) / V["fps"], 2), stage_titles=[s_["title"] for s_ in ST], stage_subtitles=SUB)
    json.dump(vals, open(out / f"{ec['out_name']}_values.json", "w"), ensure_ascii=False, indent=1)
    return vals


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--event", required=True, choices=["steer_sat", "steer_sat_v2", "steer_sat_v3", "steer_sat_v4", "acc_limit", "acc_limit_v2", "acc_limit_v3", "acc_limit_v4", "acc_limit_v5", "acc_limit_v6", "device_stop", "device_stop_v2", "input_conflict_v1", "input_conflict_v2", "steer_conflict_v1", "steer_conflict_v2", "steer_conflict_v3"])
    ap.add_argument("--out", required=True); a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    vals = {"steer_sat": video_steer_sat, "steer_sat_v2": video_steer_sat_v2, "steer_sat_v3": video_steer_sat_v3, "steer_sat_v4": video_steer_sat_v4, "acc_limit": video_acc_limit, "acc_limit_v2": video_acc_limit_v2, "acc_limit_v3": video_acc_limit_v3, "acc_limit_v4": video_acc_limit_v4, "acc_limit_v5": video_acc_limit_v5, "acc_limit_v6": video_acc_limit_v5, "device_stop": video_device_stop, "device_stop_v2": video_device_stop_v2, "input_conflict_v1": video_input_conflict_v1, "input_conflict_v2": video_input_conflict_v1, "steer_conflict_v1": video_steer_conflict_v1, "steer_conflict_v2": video_steer_conflict_v2, "steer_conflict_v3": video_steer_conflict_v2}[a.event](cfg, cfg[a.event], out)
    print(json.dumps(vals, ensure_ascii=False))


if __name__ == "__main__":
    main()
