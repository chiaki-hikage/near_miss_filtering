#!/usr/bin/env python3
"""VW の雨の輪速のずれの事象の上位を、信号の動画にする (映像は無い)。観測・同じ車両との比較・物理の解釈・危険性・残る代替説明を上の帯に出す。

  uv run python scripts/hydroplaning/vw_rank_videos.py --rank out/hydroplaning/<rank run> --top 6 --out out/hydroplaning/<run>

時系列 (前後 8 s、10 Hz の動画): 各輪のずれ (旋回の幾何を引いた、4 輪平均に対して) と前後の比のずれ・車速・トルクとアクセル・
ブレーキの圧力・ヨーと横加速度・ASR/ESC/ABS とワイパー。今の時刻に縦線。
"""
import argparse, subprocess, sys, tempfile, textwrap
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vw_rain_features as VF  # noqa: E402
plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "DejaVu Sans"]
FONT = "/System/Library/Fonts/ヒラギノ角ゴシック W4.ttc"


def wrap(s, n=70):
    return textwrap.wrap(s, n) or [""]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rank", required=True); ap.add_argument("--top", type=int, default=6); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out)
    if out.exists(): raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    sc = yaml.safe_load(open("configs/hydroplaning/vw_screen.yaml")); sig = yaml.safe_load(open(sc["signals_config"]))["signals"]; hz = sc["grid_hz"]
    K = pd.read_csv(Path(a.rank) / "rain_events_ranked_full.csv").head(a.top)
    W_ = 1280
    for _, e in K.iterrows():
        d = VF.load(e.segment, sig, sc, hz); x = d["x"]; tt = d["tt"]
        geo = np.vstack([s * (e.k1_geo * d["rv"] + e.k2_geo * d["ay"]) * 100 for s in (1, -1, 1, -1)]); wg = d["wdev"] - geo
        lo, hi_ = max(0, e.t_start - 8), min(tt[-1], e.t_start + e.duration_s + 8); m = (tt >= lo) & (tt <= hi_)
        fig, axs = plt.subplots(5, 1, figsize=(W_ / 100, 6.6), dpi=100, sharex=True)
        for j, (lab, col) in enumerate(zip(["前左", "前右", "後左", "後右"], ["#1F2A44", "#2F6FB0", "#E08A2E", "#C0392B"])):
            axs[0].plot(tt[m], wg[j][m], lw=1.0, color=col, label=lab)
        axs[0].plot(tt[m], d["fr_dev"][m], lw=1.6, color="#7F8C8D", ls="--", label="前後の比")
        for y in (1, -1): axs[0].axhline(y, color="#888", lw=0.6, ls=":")
        axs[0].set_ylabel("輪速のずれ [%]\n(幾何を引いた)", fontsize=8); axs[0].legend(fontsize=7, ncol=5, loc="upper left")
        axs[1].plot(tt[m], d["v"][m], color="#1F2A44"); axs[1].set_ylabel("車速 [km/h]", fontsize=8)
        axs[2].plot(tt[m], x["ENG_TORQUE"][m], color="#2F6FB0", label="エンジントルク [Nm]"); axs[2].plot(tt[m], x["ACCEL_PEDAL"][m], color="#E08A2E", label="アクセル [%]")
        axs[2].plot(tt[m], x["BRAKE_P"][m], color="#C0392B", label="ブレーキ圧 [bar]"); axs[2].legend(fontsize=7, loc="upper left", ncol=3)
        axs[3].plot(tt[m], x["YAW"][m], color="#C0392B", label="ヨー [deg/s]"); axs[3].plot(tt[m], d["ay"][m], color="#2F6FB0", label="横加速度 [m/s²]")
        axs[3].plot(tt[m], x["AX"][m], color="#1F2A44", label="縦加速度 [m/s²]"); axs[3].legend(fontsize=7, loc="upper left", ncol=3)
        for k_, (key, lab, col) in enumerate([("ASR_REQ", "ASR", "#E08A2E"), ("ESP_ACTIVE", "ESC", "#C0392B"), ("ABS_ACTIVE", "ABS", "#7B241C"), ("WIPER_FRONT", "ワイパー", "#3E9BD6")]):
            axs[4].plot(tt[m], np.nan_to_num(x[key][m]) * 0.8 + k_, color=col, label=lab)
        axs[4].set_yticks(range(4)); axs[4].set_yticklabels(["ASR", "ESC", "ABS", "ワイパー"], fontsize=7)
        for ax_ in axs: ax_.axvspan(e.t_start, e.t_start + e.duration_s, color="#E08A2E", alpha=0.18); ax_.tick_params(labelsize=7); ax_.set_xlim(lo, hi_)
        axs[-1].set_xlabel("セグメントの中の時刻 [s] (橙: 事象の区間)", fontsize=8)
        fig.subplots_adjust(left=0.11, right=0.99, top=0.98, bottom=0.07, hspace=0.12)
        tmp = Path(tempfile.mkdtemp()); fig.savefig(tmp / "ts.png"); plt.close(fig); ts = Image.open(tmp / "ts.png").convert("RGB")
        x0, x1 = int(0.11 * W_), int(0.99 * W_); xp = lambda t_: x0 + (t_ - lo) / (hi_ - lo) * (x1 - x0)
        lines = [(f"#{int(e['rank'])}  VW {e.platform}  {e.segment}  (commaCarSegments、映像なし)  可能性の点 {int(e.possibility)}・危険度の点 {int(e.danger)}", "white", 16), (f"形: {e.pattern}", "#BFE3FF", 13)]
        for lab, key, col in [("観測", "observed", "white"), ("比較", "comparison", "white"), ("解釈", "interpretation", "#BFE3FF"),
                              ("危険性", "danger_text", "#FFD166"), ("代替説明", "alternatives", "#F5B7B1")]:
            for i, L in enumerate(wrap(str(e[key]), 78)):
                lines.append(((f"{lab}: " if i == 0 else "　　") + L, col, 13))
        lines.append(("ハイドロプレーニングの疑い (推定)。原因は確定していない", "#FFD166", 13))
        hdr = 14 + sum(19 if s_ == 13 else 24 for _, _, s_ in lines); fd = tmp / "f"; fd.mkdir()
        for k, t_ in enumerate(np.arange(lo, hi_, 0.1)):
            cv = Image.new("RGB", (W_, hdr + ts.height), "white"); dr = ImageDraw.Draw(cv); dr.rectangle([0, 0, W_, hdr], fill="#1F2A44"); y = 8
            for L, col, s_ in lines:
                dr.text((12, y), L, fill=col, font=ImageFont.truetype(FONT, s_)); y += 19 if s_ == 13 else 24
            cv.paste(ts, (0, hdr)); dr.line([xp(t_), hdr, xp(t_), cv.height], fill="#C0392B", width=2)
            dr.text((W_ - 150, hdr + 6), f"t = {t_:5.1f} s", fill="#C0392B", font=ImageFont.truetype(FONT, 20))
            cv.save(fd / f"{k:04d}.png")
        mp4 = out / f"rank{int(e['rank']):02d}_{e.segment.replace('/', '_')}_{e.t_start:.0f}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "10", "-i", str(fd / "%04d.png"), "-pix_fmt", "yuv420p",
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-crf", "20", str(mp4)], check=True)
        Image.open(fd / f"{int((e.t_start - lo) * 10):04d}.png").save(out / (mp4.stem + "_frame.png")); print("->", mp4)


if __name__ == "__main__":
    main()
