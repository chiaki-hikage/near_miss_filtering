#!/usr/bin/env python3
"""ZOD の雨の高速の危険な条件の場面 (種類 C) を、前方の映像 + 時系列 (車速・舵角・ヨーの残差・横滑り角) の動画にする。

  uv run --extra viz --with "zod==0.8.0" --with "dataclass-wizard==0.39.1" python scripts/hydroplaning/zod_risk_videos.py \\
      --config configs/hydroplaning/zod_risk_videos.yaml --out out/hydroplaning/<run>

上の帯: 場面の説明、水の状態 (AI の暫定の目視)、根拠の数値 (車速・基準に対する分位)、「ハイドロプレーニングの発生は確認されていない」。
時系列はカメラの 20 s とその前後、今のフレームの時刻に縦線。時刻の対応はカメラと OXTS で ±1 s までしか確かめられていない (docs/zod_signals.md)。
"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parent))
import zod_rain_review as Z  # noqa: E402
plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "DejaVu Sans"]
WATER = {"normal_wet": "通常の湿潤路面", "heavy_spray": "多量の水しぶき", "rut_water": "わだちの水", "heavy_spray+rut_water": "多量の水しぶき + わだちの水"}

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
out = Path(a.out)
if out.exists(): raise SystemExit(f"{out} が既にある")
out.mkdir(parents=True)
cfg = yaml.safe_load(open(a.config)); rv = yaml.safe_load(open(cfg["review"])); root = Path(rv["seq_root"])
inv = pd.read_csv(rv["inventory"], dtype={"id": str}).set_index("id")
hi = inv[(inv.oxts_speed_kmh_p50 >= rv["high_speed_kmh"]) & inv.excited.astype(bool) & (inv.yaw_fit_R2 > 0.9)]
coef = hi.groupby("car")[["model_a", "model_b"]].median()
water = pd.read_csv(cfg["water"], dtype={"id": str}).set_index("id")
font = lambda s: ImageFont.truetype(cfg["font"], s)
W_ = cfg["width"]; made = []
for sc in cfg["scenes"]:
    sid = sc["id"]; s = inv.loc[sid]
    info = json.loads((root / sid / "info.json").read_text())["camera_frames"]["front_blur"]
    imgdir = next(Path(r) / sid / "camera_front_blur" for r in cfg["img_roots"] if (Path(r) / sid / "camera_front_blur").exists())
    ft = np.array([pd.Timestamp(f["time"]).timestamp() for f in info]); fp = [imgdir / Path(f["filepath"]).name for f in info]
    t, steer, torque, v, r, beta = Z.seq_arrays(root, sid, rv)
    _, res = Z.metrics(t, steer, torque, v, r, beta, coef.loc[s.car, "model_a"], coef.loc[s.car, "model_b"], s.model_c_deg, rv)
    tc = t - ft[0]; m = (tc >= -5) & (tc <= 25)
    # 時系列の図 (1 回だけ描き、縦線は PIL で足す)
    fig, axs = plt.subplots(4, 1, figsize=(W_ / 100, 3.6), dpi=100, sharex=True)
    for ax_, (y, lab, col) in zip(axs, [(v * 3.6, "車速 [km/h]", "#1F2A44"), (steer, "舵角 [deg]", "#2F6FB0"), (res, "ヨーの残差 [deg/s]", "#C0392B"), (beta, "横滑り角 [deg]", "#E08A2E")]):
        ax_.plot(tc[m], y[m], lw=1.0, color=col); ax_.set_ylabel(lab, fontsize=7, rotation=0, ha="right", va="center"); ax_.tick_params(labelsize=6)
        ax_.axvspan(sc["focus_s"][0], sc["focus_s"][1], color="#E08A2E", alpha=0.12)
    ref = rv and None
    axs[-1].set_xlabel("カメラの開始からの時刻 [s] (橙: 場面の注目の区間)", fontsize=7); axs[-1].set_xlim(-5, 25)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.98, bottom=0.12, hspace=0.15)
    tmp = Path(tempfile.mkdtemp()); fig.savefig(tmp / "ts.png"); plt.close(fig)
    ts = Image.open(tmp / "ts.png").convert("RGB")
    x0, x1 = int(0.13 * W_), int(0.99 * W_); xpix = lambda tt: x0 + (tt + 5) / 30 * (x1 - x0)
    wr = water.loc[sid]
    lines = [f"ZOD {sid}  {s.country}  {str(s.cam_start_utc)[:16]}Z  {sc['title']}",
             f"路面の水 (映像の AI の暫定の目視): {WATER.get(wr.water_class, wr.water_class)}   最高速度 {s.oxts_speed_kmh_max:.0f} km/h",
             f"挙動の指標の最大: 普段の {wr.max_pct:.0f}% 点 ({wr.max_metric}、{'映像の中' if wr.max_in_cam else '映像の外'})  →  普段の範囲",
             "種類 C: ハイドロプレーニングの起きうる危険な条件の場面。ハイドロプレーニングの発生は確認されていない (輪速なし)"]
    hdr_h = 112; frames_dir = tmp / "f"; frames_dir.mkdir()
    durs = list(np.diff(ft)) + [np.median(np.diff(ft))]
    with open(tmp / "list.txt", "w") as lf:
        for k, (p, tt, du) in enumerate(zip(fp, ft - ft[0], durs)):
            im = Image.open(p).convert("RGB"); im = im.resize((W_, int(im.height * W_ / im.width)))
            canvas = Image.new("RGB", (W_, hdr_h + im.height + ts.height), "white"); d = ImageDraw.Draw(canvas)
            d.rectangle([0, 0, W_, hdr_h], fill="#1F2A44")
            for j, L in enumerate(lines):
                d.text((12, 8 + j * 25), L, fill="#FFD166" if j == 3 else "white", font=font(17 if j == 0 else 15))
            canvas.paste(im, (0, hdr_h)); d.text((14, hdr_h + 10), f"t = {tt:4.1f} s", fill="white", font=font(22))
            if sc["focus_s"][0] <= tt <= sc["focus_s"][1]:
                d.rectangle([W_ - 210, hdr_h + 8, W_ - 10, hdr_h + 42], fill="#C0392B"); d.text((W_ - 200, hdr_h + 12), "注目の区間", fill="white", font=font(20))
            canvas.paste(ts, (0, hdr_h + im.height)); x = xpix(tt); d.line([x, hdr_h + im.height, x, canvas.height], fill="#C0392B", width=2)
            fn = frames_dir / f"{k:04d}.jpg"; canvas.save(fn, quality=88)
            lf.write(f"file '{fn}'\nduration {du:.4f}\n")
        lf.write(f"file '{fn}'\n")
    mp4 = out / f"{sid}_risk.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-fps_mode", "vfr",
                    "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-crf", "20", str(mp4)], check=True)
    made.append(dict(id=sid, mp4=str(mp4), frames=len(fp), title=sc["title"])); print("->", mp4)
pd.DataFrame(made).to_csv(out / "videos.csv", index=False)
