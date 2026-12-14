"""報告用の場面の動画の共通部品。

画面の構成 (5 枚目の ACC の動画で決めた形。4 枚目の操舵の動画も同じ):
  上: 題と脚注。左の約 6 割: 斜め後方から見下ろす簡易な透視の走行場面と、段階の印・大きな見出し・イベントの表示。
  右: 時系列と状態の表示 (動画ごとに作る)。再生の速さは区間ごとに変え、重要な時刻で止める。

ここにはデータの読み込み・解析は置かない (動画ごとのスクリプトで行う)。
"""
from __future__ import annotations

import subprocess

import numpy as np
from matplotlib.patches import Polygon, Rectangle


# ---------------------------------------------------------------- 透視と車の絵
class Persp:
    """斜め後方から見下ろす簡易な透視。X: 横 [m] (右 +)、z: カメラからの前方の距離 [m]、h: 高さ [m]。
    奥行きは z0 より先を z_eff = z0 (z / z0)^p で圧縮する (p = 1 で通常の透視)"""
    def __init__(self, vw):
        self.h, self.cx, self.z0, self.hor, self.p = vw["cam_height_m"], vw["cam_x_m"], vw["ego_rear_z_m"], vw["horizon"], vw["depth_power"]
        self.f = (vw["horizon"] - vw["ego_rear_y"]) * self.z0 / self.h

    def ze(self, z):
        z = np.asarray(z, float); return np.where(z > self.z0, self.z0 * (np.maximum(z, 1e-6) / self.z0) ** self.p, z)

    def __call__(self, X, z, h=0.0):
        e = self.ze(z); return self.f * (np.asarray(X, float) - self.cx) / e, self.hor - self.f * (self.h - np.asarray(h, float)) / e


def car_polys(P, zr, X0, vw, body, brake):
    """後ろの端が z = zr の車を、後ろ上から見た多角形の一覧 [(xy, 色, zorder の加算)] にする (遠い面から)"""
    w, L = vw["car_w_m"] / 2, vw["car_len_m"]; zf = zr + L
    q = lambda pts: np.array([P(X0 + x, z, h) for x, z, h in pts]).reshape(-1, 2)
    dark = "#2B3445"; glass = "#3C4B63"; out = []
    out.append((q([(-w - .25, zr - .3, 0), (w + .35, zr - .3, 0), (w + .35, zf + .3, 0), (-w - .25, zf + .3, 0)]), "#9AA3AE", 0))       # 影
    sx = w if P.cx > X0 else -w                                                                                                       # 見える側面
    out.append((q([(sx, zr, .25), (sx, zf, .25), (sx, zf, .95), (sx, zr, .95)]), body, 1))                                             # 下の側面
    out.append((q([(sx * .80, zr + 1.0, .95), (sx * .80, zr + 3.4, .95), (sx * .72, zr + 3.0, 1.45), (sx * .72, zr + 1.4, 1.45)]), glass, 2))  # 横の窓
    out.append((q([(-w, zr, .95), (w, zr, .95), (w, zf, .95), (-w, zf, .95)]), body, 2))                                               # 下の上面 (ボンネット・トランク)
    out.append((q([(-w * .80, zr + 1.0, .95), (w * .80, zr + 1.0, .95), (w * .72, zr + 1.4, 1.45), (-w * .72, zr + 1.4, 1.45)]), glass, 3))  # 後ろの窓
    out.append((q([(-w * .72, zr + 1.4, 1.45), (w * .72, zr + 1.4, 1.45), (w * .72, zr + 3.0, 1.45), (-w * .72, zr + 3.0, 1.45)]), body, 3))  # 屋根
    out.append((q([(-w, zr, .25), (w, zr, .25), (w, zr, .95), (-w, zr, .95)]), body, 4))                                               # 後ろの面
    for s in (-1, 1):
        out.append((q([(s * (w - .1), zr - .01, 0), (s * (w - .45), zr - .01, 0), (s * (w - .45), zr - .01, .35), (s * (w - .1), zr - .01, .35)]), dark, 5))  # タイヤ
        lc = "#FF2A2A" if brake else "#7A1F1F"
        out.append((q([(s * (w - .05), zr - .02, .62), (s * (w - .45), zr - .02, .62), (s * (w - .45), zr - .02, .80), (s * (w - .05), zr - .02, .80)]), lc, 6))  # 尾灯
    return out


class CarArt:
    """car_polys の多角形を毎コマ置き換える入れ物"""
    def __init__(self, ax, n=11):
        self.pg = []
        for _ in range(n):
            p = Polygon(np.zeros((4, 2)), lw=0); ax.add_patch(p); self.pg.append(p)

    def update(self, polys, base, visible=True, alpha=1.0):
        for p, (xy, c, dz) in zip(self.pg, polys):
            p.set_xy(xy); p.set_facecolor(c); p.set_zorder(base + dz); p.set_visible(visible); p.set_alpha(alpha)


# ---------------------------------------------------------------- 曲がった道路 (世界の座標 → カメラの座標)
def cam_frame(px, py, psi, back_m):
    """自車の後ろの端 (px, py)・向き psi [rad] から、back_m 後ろのカメラの位置と前・右の単位ベクトル"""
    f = np.array([np.cos(psi), np.sin(psi)]); rgt = np.array([np.sin(psi), -np.cos(psi)])
    return np.array([px, py]) - back_m * f, f, rgt


def to_cam(xy, cam):
    """世界の点 (N, 2) → カメラの (X 右, z 前)"""
    c, f, rgt = cam; d = np.asarray(xy, float) - c
    return d @ rgt, d @ f


def offset_line(cx, cy, cpsi, off):
    """中心線から左に off [m] ずらした線 (左が +)"""
    return cx - off * np.sin(cpsi), cy + off * np.cos(cpsi)


def ground_poly(P, cam, ax_, ay_, bx_, by_, zmin=0.6):
    """2 本の線 (a, b) の間の地面の帯を透視の多角形にする。カメラの前 (z > zmin) の部分だけ。無ければ None"""
    Xa, za = to_cam(np.c_[ax_, ay_], cam); Xb, zb = to_cam(np.c_[bx_, by_], cam)
    m = (za > zmin) & (zb > zmin)
    if m.sum() < 2:
        return None
    pa = np.column_stack(P(Xa[m], za[m])); pb = np.column_stack(P(Xb[m], zb[m]))
    return np.r_[pa, pb[::-1]]


def ground_line(P, cam, x_, y_, zmin=0.6):
    X, z = to_cam(np.c_[x_, y_], cam); m = z > zmin
    if m.sum() < 2:
        return np.zeros((0,)), np.zeros((0,))
    return P(X[m], z[m])


def path_from_curvature(s, kappa, x0=0.0, y0=0.0, psi0=0.0):
    """弧長 s と曲率 kappa (左 +) から中心線 (x, y, psi) を積分する"""
    ds = np.diff(s, prepend=s[0]); psi = psi0 + np.cumsum(kappa * ds)
    return x0 + np.cumsum(np.cos(psi) * ds), y0 + np.cumsum(np.sin(psi) * ds), psi


# ---------------------------------------------------------------- 画面の構成
class StoryLayout:
    """題・脚注・左の走行場面の枠・段階の印・見出し・イベントの表示・時計・スローの印・終わりのまとめ"""
    def __init__(self, fig, size_in, theme, title, foot, chips, chip_colors, horizon, chip_x0=0.12, chip_dx=0.215,
                 chip_fs=11, scene_w=0.60, title_fs=12.5):
        self.T = theme; self.fig = fig; self.chip_colors = chip_colors
        fig.text(0.012, 0.962, title, fontsize=title_fs, weight="bold", color=theme["navy"])
        fig.text(0.012, 0.014, foot, fontsize=8.6, color=theme["muted"])
        self.ax = ax = fig.add_axes([0.0, 0.045, scene_w, 0.885]); self.W2 = W2 = scene_w * size_in[0] / (0.885 * size_in[1]) / 2
        ax.set_xlim(-W2, W2); ax.set_ylim(0, 1); ax.axis("off")
        ax.add_patch(Rectangle((-W2, horizon), 2 * W2, 1 - horizon, fc="#DCE8F5", zorder=0))
        ax.add_patch(Rectangle((-W2, 0), 2 * W2, horizon, fc="#B9C7A5", zorder=0))
        self.pop = ax.text(0.0, 0.715, "", ha="center", va="center", fontsize=23, weight="bold", color="white", zorder=45,
                           bbox=dict(boxstyle="round,pad=0.45", fc=theme["navy"], ec="white", lw=2))
        self.chips = []
        for k, lab in enumerate(chips):
            c = ax.text(-W2 + chip_x0 + k * chip_dx, 0.955, lab, fontsize=chip_fs, weight="bold", va="center", ha="center", color=theme["muted"],
                        zorder=30, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C9D3DF", lw=0.8))
            self.chips.append(c)
        self.big = ax.text(-W2 + 0.03, 0.875, "", fontsize=25, weight="bold", color=theme["navy"], va="center", zorder=30)
        self.sub = ax.text(-W2 + 0.035, 0.80, "", fontsize=12.5, color=theme["navy"], va="center", zorder=30)
        self.card2 = ax.text(-W2 + 0.04, 0.745, "", ha="left", va="center", fontsize=11.2, color=theme["navy"], linespacing=1.6, zorder=40, visible=False)
        self.card = ax.text(-W2 + 0.03, 0.865, "", ha="left", va="center", fontsize=21, weight="bold", color=theme["orange"], zorder=40, visible=False,
                            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=theme["orange"], lw=1.5, alpha=0.96))
        self.clock = fig.text(0.625, 0.895, "", fontsize=13.5, weight="bold", color=theme["navy"])
        self.slow = fig.text(0.988, 0.895, "", fontsize=12.5, weight="bold", color="white", ha="right",
                             bbox=dict(boxstyle="round,pad=0.25", fc=theme["orange"], ec="none"))

    def stage(self, k, big, sub, end=False):
        for j, c in enumerate(self.chips):
            on = j == k
            c.set_color("white" if on else (self.T["navy"] if j < k else self.T["muted"]))
            c.get_bbox_patch().set_facecolor(self.chip_colors[j] if on else "white")
            c.get_bbox_patch().set_edgecolor(self.chip_colors[j] if on else "#C9D3DF")
        self.big.set_text(big); self.big.set_color(self.chip_colors[k]); self.sub.set_text(sub)
        self.big.set_visible(not end); self.sub.set_visible(not end); self.card.set_visible(end); self.card2.set_visible(end)

    def popup(self, text=None, color=None):
        if text:
            self.pop.set_text(text); self.pop.get_bbox_patch().set_facecolor(color); self.pop.set_visible(True)
        else:
            self.pop.set_visible(False)

    def end_card(self, head, lines, head_fs=None):
        self.card.set_text(head); self.card2.set_text(lines)
        if head_fs:
            self.card.set_fontsize(head_fs)

    def speed(self, sp, end):
        self.slow.set_text(f"スロー ×{sp:g}" if sp < 1 and not end else ""); self.slow.set_visible(sp < 1 and not end)


# ---------------------------------------------------------------- 再生の時刻の並びと符号化
def frame_schedule(fps, lo, hi, segments, holds, hold_s, hold_start_s, hold_end_s):
    """[(データの時刻, 再生の倍率, 終わりのまとめか)] の並び。segments は [[始め, 終わり, 倍率]]、holds の時刻で hold_s 止める"""
    frames = [(lo, 1.0, False)] * int(hold_start_s * fps); held = set()
    hd = dict(holds) if isinstance(holds, dict) else {th: hold_s for th in holds}   # 時刻ごとに止める長さを変えるときは dict
    for a, b, sp in segments:
        n = int(round((b - a) / sp * fps))
        for f in range(n):
            tt = a + f / fps * sp
            for th in sorted(hd):
                if th not in held and tt >= th - 1e-9:
                    held.add(th); frames += [(th, sp, False)] * int(hd[th] * fps)
            frames.append((tt, sp, False))
    frames += [(hi, 1.0, True)] * int(hold_end_s * fps)
    return frames


def encode_frames(fig, frames, draw, after, V, path, snap_times):
    """frames を draw(tt, end) → after(sp, end) で描き、ffmpeg で mp4 にする。snap_times の時刻のコマと終わりのコマを返す"""
    W, H = (int(v * V["dpi"]) for v in V["size_in"]); fps = V["fps"]
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(V.get("crf", 20)), "-preset", V.get("preset", "medium"),
                           *(["-tune", V["tune"]] if V.get("tune") else []), "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    snaps = {}
    for tt, sp, end in frames:
        draw(tt, end); after(sp, end)
        fig.canvas.draw(); ff.stdin.write(fig.canvas.buffer_rgba().tobytes())
        for ts in snap_times:
            if ts not in snaps and tt >= ts - 1e-9:
                snaps[ts] = np.asarray(fig.canvas.buffer_rgba()).copy()
    snaps["end"] = np.asarray(fig.canvas.buffer_rgba()).copy()
    ff.stdin.close(); ff.wait()
    if ff.returncode:
        raise SystemExit("ffmpeg が失敗した")
    return snaps


def snap_name(k):
    return "frame_end.png" if k == "end" else f"frame_{k:+.2f}.png".replace("+", "p").replace("-", "m")


class _Yawed:
    """Persp を包み、車の中心 (Xc, zc) のまわりに地面の上で dpsi [rad] (左 +) 回した点を投影する"""
    def __init__(self, P, Xc, zc, dpsi):
        self.P, self.Xc, self.zc, self.c, self.s = P, Xc, zc, np.cos(dpsi), np.sin(dpsi); self.cx = P.cx

    def __call__(self, X, z, h=0.0):
        dx, dz = np.asarray(X, float) - self.Xc, np.asarray(z, float) - self.zc
        return self.P(self.Xc + dx * self.c - dz * self.s, self.zc + dx * self.s + dz * self.c, h)


def car_polys_yaw(P, zr, X0, dpsi, vw, body, brake):
    """car_polys と同じ車を、カメラの前の向きから dpsi [rad] (左 +) 回して描く"""
    return car_polys(_Yawed(P, X0, zr + vw["car_len_m"] / 2, dpsi), zr, X0, vw, body, brake)
