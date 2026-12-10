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


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--event", required=True, choices=["steer_sat", "steer_sat_v2", "steer_sat_v3", "steer_sat_v4", "acc_limit", "acc_limit_v2", "acc_limit_v3", "acc_limit_v4", "acc_limit_v5", "acc_limit_v6", "device_stop", "device_stop_v2"])
    ap.add_argument("--out", required=True); a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    vals = {"steer_sat": video_steer_sat, "steer_sat_v2": video_steer_sat_v2, "steer_sat_v3": video_steer_sat_v3, "steer_sat_v4": video_steer_sat_v4, "acc_limit": video_acc_limit, "acc_limit_v2": video_acc_limit_v2, "acc_limit_v3": video_acc_limit_v3, "acc_limit_v4": video_acc_limit_v4, "acc_limit_v5": video_acc_limit_v5, "acc_limit_v6": video_acc_limit_v5, "device_stop": video_device_stop, "device_stop_v2": video_device_stop_v2}[a.event](cfg, cfg[a.event], out)
    print(json.dumps(vals, ensure_ascii=False))


if __name__ == "__main__":
    main()
