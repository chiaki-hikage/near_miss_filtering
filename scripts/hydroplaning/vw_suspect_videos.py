#!/usr/bin/env python3
"""VW のハイドロプレーニングの疑い (推定) の輪速の異常を、信号の動画にする (映像は無い)。

  uv run python scripts/hydroplaning/vw_suspect_videos.py --compare out/hydroplaning/20261202_r10_vw_drivetrain_compare --out out/hydroplaning/<run>

対象: 同じ車両の普段の駆動系の応答では説明しにくかった候補 (候補以上の窓が 0)。前後 8 s の、各輪の速度のずれ (4 輪平均に対する、較正後)・
車速・エンジントルク・アクセル・ワイパーを 10 Hz で描き、今の時刻に縦線。上の帯に根拠と限界。
"""
import argparse, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vw_screen as VS  # noqa: E402
plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "DejaVu Sans"]
FONT = "/System/Library/Fonts/ヒラギノ角ゴシック W4.ttc"

ap = argparse.ArgumentParser(); ap.add_argument("--compare", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
out = Path(a.out)
if out.exists(): raise SystemExit(f"{out} が既にある")
out.mkdir(parents=True)
cfg = yaml.safe_load(open("configs/hydroplaning/vw_screen.yaml")); sig = yaml.safe_load(open(cfg["signals_config"]))["signals"]; hz = cfg["grid_hz"]
C = pd.read_csv(Path(a.compare) / "candidates_vs_same_vehicle.csv"); C = C[(C.n_ref > 0) & (C.n_ref_ge == 0)]
E = pd.read_csv("out/hydroplaning/20261202_r7_vw_screen/dev_events_classified.csv")
W_ = 1280
for _, c in C.iterrows():
    e = E[(E.segment == c.segment) & (E.t_start == c.t_start)].iloc[0]
    rf = Path("data/comma_car_segments_vw_refetch/segments") / c.segment / "rlog.zst"
    f = rf if rf.exists() else Path("data/comma_car_segments_vw/segments") / c.segment / "rlog.zst"
    can = VS.V.read_rlog(f).can; t0 = float(can.t.min()); g = np.arange(t0, float(can.t.max()), 1 / hz); x = VS.on_grid(can, sig, g); tt = g - t0
    Wm = np.vstack([x["WS_VL"], x["WS_VR"], x["WS_HL"], x["WS_HR"]]); v = np.nanmean(Wm, 0)
    cm = (np.abs(x["YAW"]) <= 1) & (np.abs(x["AX"]) <= 0.5) & (v >= 50) & (x["DRIVER_BRAKE"] < 0.5)
    rel = Wm / v; rel = (rel / np.nanmedian(rel[:, cm], axis=1, keepdims=True) - 1) * 100
    lo, hi_ = max(0, c.t_start - 8), min(tt[-1], c.t_start + e.duration_s + 8); m = (tt >= lo) & (tt <= hi_)
    fig, axs = plt.subplots(4, 1, figsize=(W_ / 100, 6.2), dpi=100, sharex=True)
    for j, (lab, col) in enumerate(zip(["前左", "前右", "後左", "後右"], ["#1F2A44", "#2F6FB0", "#E08A2E", "#C0392B"])):
        axs[0].plot(tt[m], rel[j][m], lw=1.1, color=col, label=lab)
    axs[0].axhline(1, color="#888", lw=0.7, ls="--"); axs[0].axhline(-1, color="#888", lw=0.7, ls="--")
    axs[0].set_ylabel("各輪の速度のずれ [%]\n(4 輪平均に対して)", fontsize=8); axs[0].legend(fontsize=8, ncol=4, loc="upper left")
    axs[1].plot(tt[m], v[m], color="#1F2A44"); axs[1].set_ylabel("車速 [km/h]", fontsize=8)
    axs[2].plot(tt[m], x["ENG_TORQUE"][m], color="#2F6FB0", label="エンジントルク [Nm]"); axs[2].plot(tt[m], x["ACCEL_PEDAL"][m], color="#E08A2E", label="アクセル [%]"); axs[2].legend(fontsize=7, loc="upper left")
    axs[3].plot(tt[m], x["YAW"][m], color="#C0392B", label="ヨー [deg/s]"); axs[3].plot(tt[m], x["WIPER_FRONT"][m] * 2, color="#3E9BD6", label="ワイパー (作動 = 2)"); axs[3].legend(fontsize=7, loc="upper left")
    for ax_ in axs: ax_.axvspan(c.t_start, c.t_start + e.duration_s, color="#E08A2E", alpha=0.18); ax_.tick_params(labelsize=7); ax_.set_xlim(lo, hi_)
    axs[-1].set_xlabel("セグメントの中の時刻 [s] (橙: 事象の区間)", fontsize=8)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.98, bottom=0.08, hspace=0.12)
    tmp = Path(tempfile.mkdtemp()); fig.savefig(tmp / "ts.png"); plt.close(fig); ts = Image.open(tmp / "ts.png").convert("RGB")
    x0, x1 = int(0.11 * W_), int(0.99 * W_); xp = lambda t_: x0 + (t_ - lo) / (hi_ - lo) * (x1 - x0)
    lines = [f"VW {e.platform}  {c.segment}  (commaCarSegments、映像なし)",
             f"雨 (ワイパー作動)・{c.v:.0f} km/h・外気温 {e.temp:.1f} ℃・ブレーキ / 旋回 / ABS・ESC なし。前後の輪速の比が {c.dfr:.2f}% 振れた",
             f"同じ車両の同程度の車速・トルク変化の {int(c.n_ref)} 窓 (最大 {c.ref_dfr_max:.2f}%) をすべて上回る → 普段の駆動系の応答では説明しにくい",
             "ハイドロプレーニングの疑い (推定): 水の観測はワイパーだけ、映像なし。前後どちらの軸が滑ったかは分けられない" + ("。外気温 0 ℃ で雪の可能性あり" if e.temp <= 3 else "")]
    hdr = 112; fd = tmp / "f"; fd.mkdir()
    for k, t_ in enumerate(np.arange(lo, hi_, 0.1)):
        cv = Image.new("RGB", (W_, hdr + ts.height), "white"); d = ImageDraw.Draw(cv); d.rectangle([0, 0, W_, hdr], fill="#1F2A44")
        for j, L in enumerate(lines): d.text((12, 8 + j * 25), L, fill="#FFD166" if j == 3 else "white", font=ImageFont.truetype(FONT, 17 if j == 0 else 14))
        cv.paste(ts, (0, hdr)); d.line([xp(t_), hdr, xp(t_), cv.height], fill="#C0392B", width=2)
        d.text((W_ - 150, hdr + 6), f"t = {t_:5.1f} s", fill="#C0392B", font=ImageFont.truetype(FONT, 20))
        cv.save(fd / f"{k:04d}.png")
    mp4 = out / f"{c.segment.replace('/', '_')}_{c.t_start:.0f}_suspect.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "10", "-i", str(fd / "%04d.png"), "-pix_fmt", "yuv420p",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-crf", "20", str(mp4)], check=True)
    Image.open(fd / f"{int((c.t_start - lo) * 10):04d}.png").save(out / (mp4.stem + "_frame.png")); print("->", mp4)
