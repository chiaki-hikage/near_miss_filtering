#!/usr/bin/env python3
"""ハイドロプレーニングの疑いの場面を、説明のカード + (映像 または 車のイラスト) + グラフの一体の動画にする。

  uv run --extra viz --with "zod==0.8.0" --with "dataclass-wizard==0.39.1" python scripts/hydroplaning/hydro_suspect_videos.py \\
      --config configs/hydroplaning/hydro_suspect_videos.yaml --out out/hydroplaning/<run>

- 冒頭: hydro_explainer.py の説明のカード (A spin-down・B spin-up・C 操舵の応答の低下)。この場面がどれに当たるかを下に出す
- VW (映像なし): 輪速の信号から描いた車の上からの図。各輪の色 = 4 輪平均に対するずれ (赤 = 速い、青 = 遅い)、
  車輪の縞の動き = 回転 (ずれを誇張)。ワイパー・ASR・ESC・ABS・ブレーキの表示。下にグラフ
- ZOD: 前方の映像 + 右上に操舵の応答の図 (舵から期待するヨーと実際のヨーの矢印)。下にグラフ
色・誇張は表示だけで、判定には使わない。原因は確定していないと必ず表示する。
"""
import argparse, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vw_rain_features as VF  # noqa: E402
import hydro_explainer as HX  # noqa: E402
plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "DejaVu Sans"]
NAVY, BLUE, RED, ORANGE, SKY, GRAY = "#1F2A44", "#2F6FB0", "#C0392B", "#E08A2E", "#9CC9EE", "#7F8C8D"
WH = ["VL", "VR", "HL", "HR"]


def header(lines, W, F):
    h = 12 + sum(26 if s == 17 else 21 for _, _, s in lines)
    im = Image.new("RGB", (W, h), NAVY); d = ImageDraw.Draw(im); y = 8
    for L, col, s in lines:
        d.text((12, y), L, fill=col, font=F(s)); y += 26 if s == 17 else 21
    return im


def explainer_card(png, size, reading, F):
    W, H = size; card = Image.new("RGB", (W, H), "white"); ex = Image.open(png).convert("RGB")
    sc = min(W / ex.width, (H - 70) / ex.height); ex = ex.resize((int(ex.width * sc), int(ex.height * sc)))
    card.paste(ex, ((W - ex.width) // 2, 0)); d = ImageDraw.Draw(card)
    d.rectangle([0, H - 64, W, H], fill=NAVY); d.text((16, H - 52), "この場面: " + reading, fill="#FFD166", font=F(17))
    return card


def ts_figure(W, h, panels, t, lo, hi_, span):
    fig, axs = plt.subplots(len(panels), 1, figsize=(W / 100, h / 100), dpi=100, sharex=True)
    for ax_, series in zip(axs, panels):
        for y, lab, col, ls in series["lines"]:
            ax_.plot(t, y, lw=1.1, color=col, ls=ls, label=lab)
        for yh in series.get("hlines", []): ax_.axhline(yh, color="#999", lw=0.6, ls=":")
        ax_.set_ylabel(series["ylabel"], fontsize=7.5); ax_.legend(fontsize=7, ncol=5, loc="upper left", frameon=False); ax_.tick_params(labelsize=7)
        ax_.axvspan(*span, color=ORANGE, alpha=0.15); ax_.set_xlim(lo, hi_)
    axs[-1].set_xlabel("時刻 [s] (橙: 注目の区間)", fontsize=8)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.97, bottom=0.14, hspace=0.12)
    tmp = Path(tempfile.mkdtemp()) / "ts.png"; fig.savefig(tmp); plt.close(fig)
    return Image.open(tmp).convert("RGB"), (lambda tt: 0.08 * W + (tt - lo) / (hi_ - lo) * 0.91 * W)


def wheel_color(dv, cfg):
    a = min(1.0, max(0.0, (abs(dv) - cfg["wheel_show_pct"]) / (cfg["wheel_color_full_pct"] - cfg["wheel_show_pct"])))
    base = np.array([60, 60, 60]); tgt = np.array([192, 57, 43]) if dv > 0 else np.array([47, 111, 176])
    return tuple(int(c) for c in base + (tgt - base) * a)


def vw_illustration(W, H, k, wg, phase, x, v, F, cfg, fwd):
    """上から見た車 (前が上)。各輪の色と縞の動き、右に状態の文"""
    im = Image.new("RGB", (W, H), "#EEF3F8"); d = ImageDraw.Draw(im)
    if x["WIPER_FRONT"][k] > 0.5:   # 路面の水 (ワイパー作動 = 間接の観測)
        for yy in range(10, H, 26): d.line([(40, yy), (560, yy + 8)], fill=SKY, width=3)
    cx, cy, bw, bh = 300, H // 2, 120, 250
    d.rounded_rectangle([cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2], radius=28, fill=NAVY)
    d.polygon([(cx - 45, cy - 80), (cx + 45, cy - 80), (cx + 38, cy - 40), (cx - 38, cy - 40)], fill="#5D7FA8")   # 前の窓
    d.text((cx - 12, cy - bh // 2 - 30), "前", fill=NAVY, font=F(18))
    pos = {"VL": (cx - bw // 2 - 22, cy - 78), "VR": (cx + bw // 2 + 22, cy - 78), "HL": (cx - bw // 2 - 22, cy + 78), "HR": (cx + bw // 2 + 22, cy + 78)}
    for j, w in enumerate(WH):
        px, py = pos[w]; dv = wg[j, k]; col = wheel_color(dv, cfg) if np.isfinite(dv) else (120, 120, 120)
        d.rectangle([px - 16, py - 36, px + 16, py + 36], fill=col)
        for s_ in range(6):   # 縞 (回転を表す。ずれを誇張して動かす)
            yy = py - 36 + ((s_ * 12 + phase[j]) % 72); d.line([(px - 16, yy), (px + 16, yy)], fill="#DDDDDD", width=2)
        tx = px - 120 if w.endswith("L") else px + 24
        d.text((tx, py - 12), f"{dv:+.2f}%" if np.isfinite(dv) else "--", fill=col if abs(np.nan_to_num(dv)) >= cfg["wheel_show_pct"] else NAVY, font=F(20))
    lab_f, lab_r = ("前輪 = 駆動輪", "後輪 = 自由転動") if fwd else ("4 輪駆動か不明", "")
    d.text((cx + bw // 2 + 150, cy - 90), lab_f, fill=NAVY, font=F(14)); d.text((cx + bw // 2 + 150, cy + 66), lab_r, fill=NAVY, font=F(14))
    # 右の状態の文
    X0 = 640; fr = (wg[0, k] + wg[1, k]) / 2 - (wg[2, k] + wg[3, k]) / 2
    d.text((X0, 18), f"{v[k]:5.1f} km/h   縦加速度 {x['AX'][k]:+.2f} m/s²", fill=NAVY, font=F(24))
    if np.isfinite(fr) and fr >= cfg["wheel_show_pct"] * 2:
        msg, col = ("前輪が後輪より速く回っている → B. spin-up の形" + (" (駆動輪の空転)" if fwd else "")), RED
    elif np.isfinite(fr) and fr <= -cfg["wheel_show_pct"] * 2:
        msg, col = "前輪が後輪より遅く回っている (後輪の空転か前輪の落ち込み)", BLUE
    else:
        msg, col = "4 輪がほぼそろって回っている", GRAY
    d.text((X0, 62), msg, fill=col, font=F(20)); d.text((X0, 92), f"前後の差 {fr:+.2f}% (4 輪平均に対する。どちらの軸が動いたかは分けられない)", fill=NAVY, font=F(13))
    flags = [("ワイパー", x["WIPER_FRONT"][k] > 0.5, SKY), ("ブレーキ", x["DRIVER_BRAKE"][k] > 0.5, RED), ("ASR (空転の制御)", x["ASR_REQ"][k] > 0.5, ORANGE),
             ("ESC", x["ESP_ACTIVE"][k] > 0.5, RED), ("ABS", x["ABS_ACTIVE"][k] > 0.5, RED)]
    xx = X0
    for name, on, col in flags:
        wbox = 28 + 16 * len(name)
        d.rounded_rectangle([xx, 130, xx + wbox, 166], radius=8, fill=col if on else "#D5DBE3"); d.text((xx + 10, 136), name, fill="white" if on else "#8A94A6", font=F(17))
        xx += wbox + 10
    d.text((X0, 186), f"トルク {x['ENG_TORQUE'][k]:4.0f} Nm   アクセル {np.nan_to_num(x['ACCEL_PEDAL'][k]):3.0f}%   ヨー {x['YAW'][k]:+.1f} deg/s", fill=NAVY, font=F(18))
    d.text((X0, H - 46), "映像なし (commaCarSegments は CAN だけ)。この図は輪速の信号から描いた模式", fill=GRAY, font=F(13))
    d.text((X0, H - 26), "色: 4 輪平均より速い = 赤・遅い = 青 (0.5% 未満は灰)。縞の動きはずれを誇張", fill=GRAY, font=F(13))
    return im


def make_vw(sc, cfg, out, F, ex_png, sig, scfg, hz):
    K = pd.read_csv(cfg["vw_rank"]); e = K[(K.segment == sc["segment"]) & ((K.t_peak - sc["t_peak"]).abs() < 0.2)].iloc[0]
    d = VF.load(sc["segment"], sig, scfg, hz); x = d["x"]; tt = d["tt"]; v = d["v"]
    geo = np.vstack([s * (e.k1_geo * d["rv"] + e.k2_geo * d["ay"]) * 100 for s in (1, -1, 1, -1)]); wg = d["wdev"] - geo
    lo, hi_ = max(0, e.t_start - 8), min(tt[-1], e.t_start + e.duration_s + 8); m = (tt >= lo) & (tt <= hi_); span = (e.t_start, e.t_start + e.duration_s)
    W = cfg["width"]
    hdr = header([(f"VW {e.platform}  {sc['segment']}  雨 (ワイパー作動)  外気温 {e.temp:.1f} ℃", "white", 17),
                  (sc["title"], "#BFE3FF", 15),
                  ("読み方: " + sc["reading"], "#FFD166", 15),
                  ("代替説明: " + str(e.alternatives)[:95] + ("…" if len(str(e.alternatives)) > 95 else ""), "#F5B7B1", 13),
                  ("ハイドロプレーニングの疑い (推定)。原因は確定していない。水の観測はワイパーだけ", "#FFD166", 13)], W, F)
    cols = ["#1F2A44", "#2F6FB0", "#E08A2E", "#C0392B"]
    ts, xp = ts_figure(W, 330, [
        dict(lines=[(wg[j][m], lab, c, "-") for j, (lab, c) in enumerate(zip(["前左", "前右", "後左", "後右"], cols))] + [(d["fr_dev"][m], "前後の比", GRAY, "--")],
             ylabel="輪速のずれ [%]", hlines=[1, -1]),
        dict(lines=[(v[m], "車速 [km/h]", NAVY, "-")], ylabel="車速"),
        dict(lines=[(x["ENG_TORQUE"][m], "トルク [Nm]", BLUE, "-"), (x["ACCEL_PEDAL"][m], "アクセル [%]", ORANGE, "-"), (x["ASR_REQ"][m] * 100, "ASR (作動 = 100)", RED, "-")],
             ylabel="駆動")], tt[m], lo, hi_, span)
    ill_h = 330; frames = []; tmp = Path(tempfile.mkdtemp()); phase = np.zeros(4)
    size = (W, hdr.height + ill_h + ts.height)
    card = explainer_card(ex_png, size, sc["reading"], F)
    n_card = int(cfg["explainer_s"] * 10)
    for i in range(n_card): frames.append(card)
    ks = np.searchsorted(tt, np.arange(lo, hi_, 0.1))
    for k in ks:
        phase = (phase + 6 + cfg["spin_gain"] * np.nan_to_num(wg[:, k]) / 100 * 6) % 72
        cv = Image.new("RGB", size, "white"); cv.paste(hdr, (0, 0)); cv.paste(vw_illustration(W, ill_h, k, wg, phase, x, v, F, cfg, e.quattro == 0), (0, hdr.height))
        dr = ImageDraw.Draw(cv)
        if span[0] <= tt[k] <= span[1]:
            dr.rectangle([W - 200, hdr.height + 8, W - 10, hdr.height + 42], fill=RED); dr.text((W - 190, hdr.height + 12), "注目の区間", fill="white", font=F(20))
        cv.paste(ts, (0, hdr.height + ill_h)); X = xp(tt[k]); dr.line([X, hdr.height + ill_h, X, size[1]], fill=RED, width=2)
        frames.append(cv)
    return write(frames, out / f"vw_{sc['segment'].replace('/', '_')}_{sc['t_peak']:.0f}.mp4", tmp)


def write(frames, mp4, tmp):
    fd = tmp / "f"; fd.mkdir(exist_ok=True)
    for i, f in enumerate(frames): f.save(fd / f"{i:05d}.jpg", quality=88)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "10", "-i", str(fd / "%05d.jpg"), "-pix_fmt", "yuv420p",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-crf", "20", str(mp4)], check=True)
    frames[len(frames) // 2].save(mp4.with_suffix(".png")); print("->", mp4); return mp4


def make_zod(sc, cfg, out, F, ex_png):
    import zod_rain_review as Z
    rv = yaml.safe_load(open("configs/hydroplaning/zod_rain_review.yaml")); root = Path(rv["seq_root"])
    inv = pd.read_csv(rv["inventory"], dtype={"id": str}).set_index("id")
    hi = inv[(inv.oxts_speed_kmh_p50 >= rv["high_speed_kmh"]) & inv.excited.astype(bool) & (inv.yaw_fit_R2 > 0.9)]
    coef = hi.groupby("car")[["model_a", "model_b"]].median(); sid = sc["id"]; s = inv.loc[sid]
    import json
    info = json.loads((root / sid / "info.json").read_text())["camera_frames"]["front_blur"]
    imgdir = next(Path(r) / sid / "camera_front_blur" for r in rv["img_roots"] if (Path(r) / sid / "camera_front_blur").exists())
    ft = np.array([pd.Timestamp(f["time"]).timestamp() for f in info]); fp = [imgdir / Path(f["filepath"]).name for f in info]
    t, steer, torque, v, r, beta = Z.seq_arrays(root, sid, rv)
    _, res = Z.metrics(t, steer, torque, v, r, beta, coef.loc[s.car, "model_a"], coef.loc[s.car, "model_b"], s.model_c_deg, rv)
    yaw = np.degrees(r); yaw_exp = yaw - res; tc = t - ft[0]; lo, hi_ = -2, 22; m = (tc >= lo) & (tc <= hi_)
    W = cfg["width"]
    hdr = header([(f"ZOD {sid}  {s.country}  {str(s.cam_start_utc)[:16]}Z  濡れた路面 (わだちの水)  前方の映像 + OXTS", "white", 17),
                  (sc["title"], "#BFE3FF", 15), ("読み方: " + sc["reading"], "#FFD166", 15),
                  ("輪速なし: spin-down・spin-up は見えない。見えるのは操舵の応答 (C)。左の白い斜線は導流帯の標示 (水ではない)", "#F5B7B1", 13),
                  ("ハイドロプレーニングの発生は確認されていない。濡れた高速路での修正操舵 (種類 C、曝露の場面)", "#FFD166", 13)], W, F)
    ts, xp = ts_figure(W, 330, [
        dict(lines=[(v[m] * 3.6, "車速 [km/h]", NAVY, "-")], ylabel="車速"),
        dict(lines=[(steer[m], "舵角 [deg]", BLUE, "-")], ylabel="舵角"),
        dict(lines=[(yaw_exp[m], "舵から期待するヨー", GRAY, "--"), (yaw[m], "実際のヨー", RED, "-")], ylabel="ヨー [deg/s]"),
        dict(lines=[(beta[m], "横滑り角 [deg]", ORANGE, "-")], ylabel="横滑り角")], tc[m], lo, hi_, tuple(sc["focus_s"]))
    cam_h = 420; size = (W, hdr.height + cam_h + ts.height); frames = []; tmp = Path(tempfile.mkdtemp())
    card = explainer_card(ex_png, size, sc["reading"], F)
    for i in range(int(cfg["explainer_s"] * 10)): frames.append(card)
    for p, tt_ in zip(fp, ft - ft[0]):
        im = Image.open(p).convert("RGB"); sc_ = W / im.width; im = im.resize((W, int(im.height * sc_)))
        top = int(im.height * 0.28); im = im.crop((0, top, W, top + cam_h))
        cv = Image.new("RGB", size, "white"); cv.paste(hdr, (0, 0)); cv.paste(im, (0, hdr.height)); dr = ImageDraw.Draw(cv)
        k = int(np.argmin(np.abs(tc - tt_)))
        # 右上の操舵の応答の図
        bx, by, bw, bh = W - 330, hdr.height + 10, 320, 200
        dr.rounded_rectangle([bx, by, bx + bw, by + bh], radius=12, fill=(255, 255, 255)); cx, cy = bx + 110, by + 150
        dr.rectangle([cx - 14, cy - 30, cx + 14, cy + 30], fill=NAVY)
        for val, col, lab, yoff in [(yaw_exp[k], GRAY, "舵から期待", 0), (yaw[k], RED, "実際", 1)]:
            ang = np.radians(90 + np.clip(val, -4, 4) * 15); L = 95
            dr.line([cx, cy - 30, cx + L * np.cos(ang), cy - 30 - L * np.sin(ang)], fill=col, width=5)
            dr.text((bx + 200, by + 20 + 34 * yoff), f"{lab}\n{val:+.2f} deg/s", fill=col, font=F(14))
        dr.text((bx + 200, by + 100), f"横滑り角\n{beta[k]:+.2f} deg", fill=ORANGE, font=F(14))
        dr.text((bx + 10, by + 6), "向きの変わり (ヨー)", fill=NAVY, font=F(13))
        dr.text((bx + 10, by + bh - 22), "矢印の傾きは誇張", fill=GRAY, font=F(11))
        dr.text((14, hdr.height + 10), f"t = {tt_:4.1f} s   {v[k] * 3.6:5.1f} km/h", fill="white", font=F(22))
        if sc["focus_s"][0] <= tt_ <= sc["focus_s"][1]:
            dr.rectangle([14, hdr.height + 44, 200, hdr.height + 78], fill=RED); dr.text((24, hdr.height + 48), "注目の区間", fill="white", font=F(20))
        cv.paste(ts, (0, hdr.height + cam_h)); X = xp(tt_); dr.line([X, hdr.height + cam_h, X, size[1]], fill=RED, width=2)
        frames.append(cv)
    return write(frames, out / f"zod_{sid}.mp4", tmp)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if list(out.glob("*.mp4")): raise SystemExit(f"{out} に動画が既にある")
    cfg = yaml.safe_load(open(a.config)); F = lambda s: ImageFont.truetype(cfg["font"], s)
    ex_png = out / "explainer.png"; HX.draw(ex_png)
    scfg = yaml.safe_load(open("configs/hydroplaning/vw_screen.yaml")); sig = yaml.safe_load(open(scfg["signals_config"]))["signals"]; hz = scfg["grid_hz"]
    for sc in cfg.get("vw", []): make_vw(sc, cfg, out, F, ex_png, sig, scfg, hz)
    for sc in cfg.get("zod", []): make_zod(sc, cfg, out, F, ex_png)


if __name__ == "__main__":
    main()
