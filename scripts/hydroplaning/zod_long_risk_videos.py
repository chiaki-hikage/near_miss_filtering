#!/usr/bin/env python3
"""ZOD の水の多い路面での縦方向 (加速・減速) のリスクの場面を、映像と信号を一体にした動画にする。

  uv run --extra viz --with "zod==0.8.0" --with "dataclass-wizard==0.39.1" --with h5py python scripts/hydroplaning/zod_long_risk_videos.py \\
      --config configs/hydroplaning/zod_long_risk_videos.yaml --out out/hydroplaning/<run>

構成は hydro_overlay_videos.py と同じ (左上 = 前方の映像、右上 = 図・速度計・ペダル・状況、下 = 時系列 5 段)。
- 映像: 自車のタイヤの通り道 (直進を仮定した目安) を、水の多い路面の区間で青く塗る。加速・減速の区間は通り道を橙に
- 右上: 摩擦円 (いま使っている前後・横の加速度 / g と、仮定の μ の円)、いまの車速から止まるのに要る距離 (仮定の μ)
- 要求 μ = √(ax² + ay²) / g は観測された加速度から。実際の μ・水膜の厚さは分からない (仮定の μ は比べるための目盛り)
"""
import argparse, io, json, shutil, subprocess, sys, textwrap
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hydro_overlay_videos as H  # noqa: E402  (速度計・状況の欄・ペダル・区間・色)
import zod_long_risk as L  # noqa: E402
import zod_rain_review as Z  # noqa: E402
plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "DejaVu Sans"]
COL = {"ORANGE": H.ORANGE, "RED": H.RED, "TEAL": H.TEAL, "SKY": H.SKY, "BLUE": H.BLUE}
MU_COL = ["#16a34a", H.ORANGE, H.RED]


def tyre_paths(W, Hh, tp):
    """自車のタイヤの通り道の多角形 (画素)"""
    vx, vy = tp["vanish"]; (lx, ly), (rx, ry), yb = tp["lane_left_at"], tp["lane_right_at"], tp["y_bottom"]
    def lane_x(px, py, y): return vx + (px - vx) * (y - vy) / (py - vy)
    polys = []
    for f in tp["tracks"]:
        pts_l, pts_r = [], []
        for y in np.linspace(vy + 0.03, yb, 12):
            xl, xr = lane_x(lx, ly, y), lane_x(rx, ry, y); w = xr - xl
            pts_l.append(((xl + (f - tp["half_width"]) * w) * W, y * Hh)); pts_r.append(((xl + (f + tp["half_width"]) * w) * W, y * Hh))
        polys.append(pts_l + pts_r[::-1])
    return polys


def risk_lamps(ax, rc, water_on, water_name, water_level, v, g):
    """リスクの要因のランプ (表示用の目安。閾値は設定の risk)。点いた要因の点数の和で段階を出す"""
    lv = lambda x, a, b: 2 if x >= b else (1 if x >= a else 0)
    rows = [("路面の水", water_name if water_on else "なし", water_level if water_on else 0),
            ("速度", f"{v:.0f} km/h", lv(v, *rc["speed_kmh"])),
            ("加速・減速・旋回の強さ", f"{g:.2f} G", lv(g, *rc["g"]))]
    cols = ["#D1D5DB", H.ORANGE, H.RED]
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    for k, (name, val, L_) in enumerate(rows):
        y = 0.86 - k * 0.19
        ax.plot([0.07], [y], "o", ms=17, mfc=cols[L_], mec="#9AA5B4")
        ax.text(0.16, y + 0.035, name, fontsize=7.5, color=H.NAVY, va="center", fontweight="bold")
        ax.text(0.16, y - 0.045, val, fontsize=7, color=cols[L_] if L_ else H.MUTED, va="center")
    score = sum(r_[2] for r_ in rows); lvl = 2 if score >= rc["high_score"] else (1 if score >= rc["mid_score"] else 0)
    name, c = [("低", "#9CA3AF"), ("中", H.ORANGE), ("高", H.RED)][lvl]
    ax.add_patch(plt.Rectangle((0.0, 0.0), 1.0, 0.22, fc=c, ec="none"))
    ax.text(0.5, 0.11, f"リスクの段階: {name}", fontsize=11, color="white", ha="center", va="center", fontweight="bold")


def stop_bars(ax, v_kmh, mus, names, xmax):
    """xmax: 横軸の上限 (場面の中で固定し、棒だけが動くようにする)。names: 仮定の μ の呼び名"""
    v = v_kmh / 3.6; d = [v * v / (2 * mu * 9.81) for mu in mus]
    ax.barh(range(len(mus)), d, color=MU_COL[: len(mus)], height=0.6)
    for k, (nm, dd) in enumerate(zip(names, d)): ax.text(dd + 8, k, f"{dd:.0f} m  {nm}", fontsize=7, color=H.NAVY, va="center")
    ax.set_xlim(0, xmax); ax.set_yticks([]); ax.invert_yaxis(); ax.tick_params(labelsize=6)
    for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)


def make(sc, cfg, out):
    lc = yaml.safe_load(open(cfg["long_config"])); rv = yaml.safe_load(open(lc["review_config"])); root = Path(rv["seq_root"]); sid = sc["id"]
    d = L.seq_long(root, sid, rv, lc); t = d["t"]
    inv = pd.read_csv(rv["inventory"], dtype={"id": str}).set_index("id")
    hiq = inv[(inv.oxts_speed_kmh_p50 >= rv["high_speed_kmh"]) & inv.excited.astype(bool) & (inv.yaw_fit_R2 > 0.9)]
    coef = hiq.groupby("car")[["model_a", "model_b"]].median(); s = inv.loc[sid]
    t0, steer, torque, v_ms, r, beta = Z.seq_arrays(root, sid, rv)
    _, res = Z.metrics(t0, steer, torque, v_ms, r, beta, coef.loc[s.car, "model_a"], coef.loc[s.car, "model_b"], s.model_c_deg, rv)
    yaw = d["r"]; yaw_exp = yaw - res
    info = json.loads((root / sid / "info.json").read_text())["camera_frames"]["front_blur"]
    imgdir = next(Path(r_) / sid / "camera_front_blur" for r_ in rv["img_roots"] if (Path(r_) / sid / "camera_front_blur").exists())
    ft = np.array([pd.Timestamp(f_["time"]).timestamp() for f_ in info]); ft -= ft[0]; fp = [imgdir / Path(f_["filepath"]).name for f_ in info]
    lo, hi = sc["window"]; sel = (ft >= lo) & (ft <= hi); frames_t = ft[sel]; cam = [p for p, ok in zip(fp, sel) if ok]
    mus = cfg["mu_assumed"]; thr = cfg["accel_show_ms2"]; m = (t >= lo) & (t <= hi)
    wname = sc["water"].get("name", "水の多い路面")
    items = [(wname, *sc["water"]["t"], sc["water"]["desc"], "SKY")]
    for e in sc["manual"]: items.append((e["name"], *e["t"], e["desc"], e["color"]))
    for a0, a1 in H.segments((d["ax"] <= -thr) & m, t, 0.3, 0.5)[:2]:
        mm = (t >= a0) & (t <= a1); items.append(("減速", a0, a1, f"{d['v'][mm][0]:.0f} → {d['v'][mm][-1]:.0f} km/h・最大 {-np.min(d['ax'][mm]):.1f} m/s²", "TEAL"))
    for a0, a1 in H.segments((d["ax"] >= thr) & m, t, 0.3, 0.5)[:1]:
        mm = (t >= a0) & (t <= a1); items.append(("加速", a0, a1, f"{d['v'][mm][0]:.0f} → {d['v'][mm][-1]:.0f} km/h・最大 {np.max(d['ax'][mm]):.1f} m/s²", "TEAL"))
    for a0, a1 in H.segments((d["ped"] >= cfg["pedal_show_pct"]) & m, t, 0.3, 0.3)[:1]:
        mm = (t >= a0) & (t <= a1); items.append(("アクセルを踏み込む (運転者)", a0, a1, f"最大 {np.max(d['ped'][mm]):.0f}%", "BLUE"))
    for a0, a1 in H.segments((d["brk"] > 0.5) & m, t, 0.3, 0.2)[:1]:
        items.append(("ブレーキを踏む (運転者)", a0, a1, f"{a1 - a0:.1f} s", "RED"))
    items.sort(key=lambda x: (x[0] != wname, x[1])); items = [(f"{'①②③④'[n]} {x[0]}", x[1], x[2], x[3], COL[x[4]]) for n, x in enumerate(items[:4])]
    long_ev = [(a0, a1) for name, a0, a1, _, _ in items if ("減速" in name or "加速" in name or "踏" in name)]
    mu_peak = float(np.nanmax(d["mu"][m]))
    no_pedal = bool(np.nanmax(d["ped"][m]) <= 0 and np.nanmax(d["brk"][m]) <= 0)
    dst = np.abs(steer - np.interp(t - 1.0, t, steer)); odd_steer = bool(np.nanmax(np.where(m & (d["v"] >= lc["high_speed_kmh"]), dst, 0)) >= lc["events"]["steer_change_deg"])
    controls = "pedals" if not no_pedal else ("steering" if odd_steer else "none")
    rc = cfg["risk"]
    vtop = float(np.nanmax(d["v"][m])) / 3.6; stop_xmax = float(np.ceil(vtop * vtop / (2 * min(mus) * 9.81) * 1.45 / 100) * 100)

    figT, axT = plt.subplots(5, 1, figsize=(16.64, 4.2), dpi=100, sharex=True); xx = t[m]
    axT[0].plot(xx, d["v"][m], color="#111827", label="速度 [km/h]"); b = axT[0].twinx(); b.plot(xx, d["ax"][m], color=H.ORANGE, lw=1, label="前後の加速度 [m/s²]")
    b.axhline(0, color=H.ORANGE, lw=0.5, ls=":"); b.legend(fontsize=6, loc="upper right"); b.tick_params(labelsize=6)
    axT[1].plot(xx, d["mu"][m], color=H.RED, label="加速・減速・旋回の強さ [G]")
    for mu, c, nm in list(zip(mus, MU_COL, cfg["mu_names"]))[1:]: axT[1].axhline(mu, color=c, ls="--", lw=0.8, label=f"{nm}路面で出せる上限の目安 {mu} G (仮定)")
    axT[1].set_ylim(0, max(0.55, mu_peak * 1.2))
    axT[2].plot(xx, d["ped"][m], color="#16a34a", label="アクセル開度 [%] (運転者)"); axT[2].plot(xx, d["brk"][m] * 100, color="#7c3aed", label="ブレーキペダル (踏む = 100)")
    axT[2].set_ylim(-5, 105)
    axT[3].plot(xx, steer[m], color=H.BLUE, label="舵角 [deg]")
    axT[4].plot(xx, yaw_exp[m], color=H.MUTED, ls="--", label="舵から期待するヨー [deg/s]"); axT[4].plot(xx, yaw[m], color=H.RED, label="実際のヨー [deg/s]")
    for a_ in axT:
        a_.legend(fontsize=6, loc="upper left", ncol=5); a_.grid(alpha=0.3); a_.tick_params(labelsize=6)
        for name, a0, a1, _, col in items:
            if col != H.SKY: a_.axvspan(a0, a1, color=col, alpha=0.12, lw=0)
    axT[-1].set_xlabel("カメラの開始からの秒", fontsize=7); axT[0].set_xlim(lo, hi); figT.tight_layout(pad=0.4)
    curT = [a_.axvline(lo, color="#f59e0b", lw=2) for a_ in axT]

    def at(tk): return int(np.clip(np.searchsorted(t, tk), 0, len(t) - 1))

    def panel(tk):
        i = at(tk); figP = plt.figure(figsize=(6.4, 5.44), dpi=100)
        figP.text(0.02, 0.975, sc["label"], fontsize=8.5, color=H.NAVY, va="top", fontweight="bold")
        figP.text(0.98, 0.975, f"{tk:.1f} s", fontsize=11, color=H.RED, va="top", ha="right", fontweight="bold")
        figP.text(0.02, 0.935, sc["behavior"], fontsize=7.5, color=H.TEAL, va="top", fontweight="bold")
        a1 = figP.add_axes([0.02, 0.50, 0.42, 0.36]); risk_lamps(a1, rc, sc["water"]["t"][0] <= tk <= sc["water"]["t"][1], wname, sc["water"].get("level", 2), d["v"][i], d["mu"][i])
        figP.text(0.02, 0.872, "リスクの要因 (いま)", fontsize=7.5, color=H.NAVY, fontweight="bold")
        a2 = figP.add_axes([0.50, 0.60, 0.47, 0.22]); stop_bars(a2, d["v"][i], mus, cfg["mu_names"], stop_xmax)
        a2.set_title(f"いま {d['v'][i]:.0f} km/h で急ブレーキしたら止まるまでの距離", fontsize=7.5, color=H.NAVY)
        figP.text(0.50, 0.525, "路面の滑りやすさ別 (μ 0.5・0.3・0.1 を仮定、空走は含まない)。\n水で滑りやすくなるほど、同じ速度でも止まるまでが長い", fontsize=6.2, color=H.MUTED)
        a4 = figP.add_axes([0.01, 0.17, 0.38, 0.30]); H.speedometer(a4, d["v"][i], d["ax"][i], cfg["speed_max_kmh"], thr)
        if controls == "pedals":
            a6 = figP.add_axes([0.41, 0.22, 0.07, 0.22]); H.pedal(a6, float(np.nan_to_num(d["brk"][i])), "ブレーキ", "#7c3aed")
            a7 = figP.add_axes([0.50, 0.22, 0.07, 0.22]); H.pedal(a7, float(np.nan_to_num(d["ped"][i])) / 100, "アクセル", "#16a34a")
            figP.text(0.40, 0.465, "ペダル (運転者)", fontsize=6, color=H.NAVY)
            a8 = figP.add_axes([0.60, 0.14, 0.39, 0.36])
        elif controls == "steering":
            a6 = figP.add_axes([0.40, 0.20, 0.18, 0.26]); H.steering_wheel(a6, steer[i]); a8 = figP.add_axes([0.60, 0.14, 0.39, 0.36])
        else:
            a8 = figP.add_axes([0.42, 0.14, 0.57, 0.36])
        H.status_box(a8, items, tk)
        H.meter(figP, float(d["mu"][i]), mu_peak, 0.5, "加速・減速・旋回の強さ", "G")
        return figP

    tp = cfg["tyre_path"]; font = ImageFont.truetype(cfg["font"], 13); fbig = ImageFont.truetype(cfg["font"], 18)
    fdir = out / f"{sc['name']}_frames"; fdir.mkdir()
    wet0, wet1 = sc["water"]["t"]
    for n, (tk, p) in enumerate(zip(frames_t, cam)):
        im = Image.open(p).convert("RGB").resize((1024, 544)); ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(ov)
        in_long = any(a0 <= tk <= a1 for a0, a1 in long_ev)
        if wet0 <= tk <= wet1:
            rgb = (224, 138, 46) if in_long else (62, 155, 214)
            for poly in tyre_paths(1024, 544, tp):   # 路面が見えるように、薄い塗り + フチの線
                dr.polygon(poly, fill=(*rgb, cfg["path_fill_alpha"])); dr.line(poly + [poly[0]], fill=(*rgb, 255), width=3)
            lab = f"自車のタイヤの通り道 ({wname})" + ("  ← 加減速中: タイヤのグリップが要る" if in_long else "")
            dr.rectangle([8, 500, 8 + 14 * len(lab) + 10, 532], fill=(31, 42, 68, 200)); dr.text((16, 504), lab, fill="white", font=fbig)
        im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
        figP = panel(tk); buf = io.BytesIO(); figP.savefig(buf, format="png"); plt.close(figP); pnl = Image.open(buf).convert("RGB")
        for l_ in curT: l_.set_xdata([tk, tk])
        buf2 = io.BytesIO(); figT.savefig(buf2, format="png"); ts = Image.open(buf2).convert("RGB")
        fr = Image.new("RGB", (1664, 544 + ts.height + 52), "white"); fr.paste(im, (0, 0)); fr.paste(pnl, (1024, 0)); fr.paste(ts, (0, 544))
        ImageDraw.Draw(fr).multiline_text((10, 544 + ts.height + 6), "\n".join(textwrap.wrap(sc["footnote"], 130)), fill=(107, 114, 128), font=font, spacing=4)
        fr.save(fdir / f"{n:03d}.png")
    plt.close(figT)
    rate = float(1 / np.median(np.diff(frames_t)))
    for suffix, rr in (("", rate), ("_slow3x", rate / 3)):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{rr:.3f}", "-i", str(fdir / "%03d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30", "-movflags", "+faststart", str(out / f"{sc['name']}{suffix}.mp4")], check=True)
    te = next((a0 + 0.5 * (a1 - a0) for a0, a1 in long_ev), (lo + hi) / 2)
    shutil.copy(fdir / f"{int(np.argmin(np.abs(frames_t - te))):03d}.png", out / f"{sc['name']}_still.png"); shutil.rmtree(fdir)
    return {"name": sc["name"], "id": sid, "mu_req_peak": round(mu_peak, 3), "items": [(n_, round(a, 1), round(b_, 1), ds) for n_, a, b_, ds, _ in items],
            "behavior": sc["behavior"], "controls": controls, "frames": int(len(frames_t)), "fps": round(rate, 2)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); ap.add_argument("--only")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(a.config)); rows = []
    for sc in cfg["scenes"]:
        if a.only and sc["name"] != a.only: continue
        if (out / f"{sc['name']}.mp4").exists(): raise SystemExit(f"既にある: {sc['name']}")
        rows.append(make(sc, cfg, out)); print(rows[-1])
    with open(out / "videos.jsonl", "a") as fh:
        for r_ in rows: fh.write(json.dumps(r_, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
