#!/usr/bin/env python3
"""physics-reviewer の結果の確認 (2026-12-02) を受けた、VW の雨の候補の読み直しと率の検算。

  uv run python scripts/hydroplaning/vw_candidate_recheck.py --screen out/hydroplaning/20261202_r7_vw_screen --out out/hydroplaning/<run>

- 雨の中の説明の付かない候補 (dev_events_classified.csv) ごとに、各輪の絶対の輪速と、事象の 1 s 前を起点に縦加速度を積分した速度の差 [%]、
  エンジントルク・アクセルを並べる (比では前後のどちらが動いたか分からないため)。図は較正後のずれと x_vehicle_ref で描く
- 率比の 95% 区間 (条件付きの二項分布、Clopper-Pearson)、文脈 (ASR など) ごとの雨・雨なしの件数
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
from scipy.stats import binomtest
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vw_screen as VS  # noqa: E402
plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "DejaVu Sans"]

ap = argparse.ArgumentParser(); ap.add_argument("--screen", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
scr, out = Path(a.screen), Path(a.out)
cfg = yaml.safe_load(open("configs/hydroplaning/vw_screen.yaml")); sig = yaml.safe_load(open(cfg["signals_config"]))["signals"]; hz = cfg["grid_hz"]
E = pd.read_csv(scr / "dev_events_classified.csv"); S = pd.read_csv(scr / "segments.csv")
# 率比
rain_h = S.wiper_s.sum() / 3600; dry_h = (S.moving_s.sum() - S.wiper_s.sum()) / 3600
k_r = int((E.unexplained & E.rain & (E.x_vehicle_ref >= 3)).sum()); k_d = int((E.unexplained & ~E.rain & (E.x_vehicle_ref >= 3)).sum())
bt = binomtest(k_r, k_r + k_d, rain_h / (rain_h + dry_h)); ci = bt.proportion_ci()
conv = lambda p: p / (1 - p) * dry_h / rain_h
rr = dict(rain=k_r, dry=k_d, rain_h=round(rain_h, 2), dry_h=round(dry_h, 2), rate_ratio=round(conv(k_r / (k_r + k_d)), 2),
          ci95=[round(conv(ci.low), 2), round(conv(ci.high), 2)], p_value_two_sided=round(bt.pvalue, 3),
          rain_events_vehicles=int(E[E.unexplained & E.rain & (E.x_vehicle_ref >= 3)].dongle.nunique()))
ctx = {}
for col in ["asr", "abs", "esp", "esp_wheel", "brake", "accel", "turning"]:
    ctx[col] = dict(rain=int((E[col].astype(bool) & E.rain).sum()), dry=int((E[col].astype(bool) & ~E.rain).sum()),
                    rain_per_h=round(float((E[col].astype(bool) & E.rain).sum() / rain_h), 2), dry_per_h=round(float((E[col].astype(bool) & ~E.rain).sum() / dry_h), 2))
# 候補の読み直し
C = E[E.unexplained & E.rain].sort_values("x_vehicle_ref", ascending=False)
rows = []
for _, e in C.iterrows():
    rf = Path("data/comma_car_segments_vw_refetch/segments") / e.segment / "rlog.zst"
    f = rf if rf.exists() else Path("data/comma_car_segments_vw/segments") / e.segment / "rlog.zst"
    can = VS.V.read_rlog(f).can; t0 = float(can.t.min()); g = np.arange(t0, float(can.t.max()), 1 / hz); x = VS.on_grid(can, sig, g); tt = g - t0
    W = np.vstack([x["WS_VL"], x["WS_VR"], x["WS_HL"], x["WS_HR"]])
    i0 = int(np.searchsorted(tt, e.t_start - 1.0)); i1 = int(np.searchsorted(tt, e.t_start + e.duration_s + 1.0))
    vint = W[:, i0].mean() / 3.6 + np.nancumsum(np.nan_to_num(x["AX"][i0:i1])) / hz        # 縦加速度の積分 (比力。勾配を含む)
    d = (W[:, i0:i1] / 3.6) / vint - 1                                                       # 各輪の、積分の速度に対する差
    ia, ib = int(np.searchsorted(tt, e.t_start)) - i0, int(np.searchsorted(tt, e.t_start + e.duration_s)) - i0
    peak = d[:, ia:ib + 1]; k = np.nanargmax(np.abs(peak).max(0))
    rows.append(dict(segment=e.segment, t_start=e.t_start, platform=e.platform, v_kmh=round(e.v_kmh, 1), x_vehicle_ref=round(e.x_vehicle_ref, 2),
                     temp=e.temp, quattro=e.quattro, d_front_pct=round(float(peak[:2, k].mean() * 100), 2), d_rear_pct=round(float(peak[2:, k].mean() * 100), 2),
                     eng_torque_range_nm=float(np.nanmax(x["ENG_TORQUE"][i0:i1]) - np.nanmin(x["ENG_TORQUE"][i0:i1])), pedal_max=float(np.nanmax(x["ACCEL_PEDAL"][i0:i1]))))
    # 図 (前後 8 s)
    win = (tt >= e.t_start - 8) & (tt <= e.t_start + e.duration_s + 8)
    cm = (np.abs(x["YAW"]) <= 1) & (np.abs(x["AX"]) <= 0.5) & (np.nanmean(W, 0) >= 50) & (x["DRIVER_BRAKE"] < 0.5)
    rel = W / np.nanmean(W, 0); rel = rel / np.nanmedian(rel[:, cm], axis=1, keepdims=True) - 1 if cm.sum() > 100 else rel - 1
    fig, axs = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    for j, lab in enumerate(["前左", "前右", "後左", "後右"]):
        axs[0].plot(tt[win], rel[j][win] * 100, lw=0.8, label=lab)
    axs[0].axhline(1, color="#C0392B", lw=0.6, ls="--"); axs[0].axhline(-1, color="#C0392B", lw=0.6, ls="--")
    axs[0].set_ylabel("輪速 / 4 輪平均 [%]\n(較正後)", fontsize=8); axs[0].legend(fontsize=7, ncol=4)
    seg = slice(i0, i1); tw = tt[seg]
    for j, lab in enumerate(["前左", "前右", "後左", "後右"]):
        axs[1].plot(tw, d[j] * 100, lw=0.8, label=lab)
    axs[1].set_ylabel("輪速 / 縦加速度の積分 − 1 [%]\n(事象の 1 s 前が起点)", fontsize=8); axs[1].legend(fontsize=7, ncol=4)
    axs[2].plot(tt[win], np.nanmean(W, 0)[win], lw=0.9, label="車速 [km/h]"); axs[2].legend(fontsize=7)
    ax2 = axs[3]; ax2.plot(tt[win], x["ENG_TORQUE"][win], lw=0.8, label="エンジントルク [Nm]"); ax2.plot(tt[win], x["AX"][win] * 100, lw=0.8, label="縦加速度 ×100 [m/s²]")
    ax2.plot(tt[win], x["ACCEL_PEDAL"][win], lw=0.8, label="アクセル [%]"); ax2.legend(fontsize=7)
    for ax_ in axs: ax_.axvspan(e.t_start, e.t_start + e.duration_s, color="#E08A2E", alpha=0.15); ax_.tick_params(labelsize=7)
    axs[-1].set_xlabel("セグメントの中の時刻 [s]", fontsize=8)
    fig.suptitle(f"{e.platform} {e.segment} {e.v_kmh:.0f} km/h ワイパーあり 外気温 {e.temp:.1f} ℃ 4WD 印 {e.quattro:.0f}  "
                 f"車両の普段の {e.x_vehicle_ref:.1f} 倍  前輪 {rows[-1]['d_front_pct']:+.2f}% 後輪 {rows[-1]['d_rear_pct']:+.2f}% (積分の速度に対して)", fontsize=8.5, x=0.02, ha="left")
    fig.savefig(out / "plots" / f"{e.segment.replace('/', '_')}_{e.t_start:.0f}.png", dpi=100); plt.close(fig)
R = pd.DataFrame(rows); R.to_csv(out / "rain_candidates_recheck.csv", index=False)
summ = dict(rate_ratio=rr, context=ctx); (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
print(json.dumps(summ, ensure_ascii=False, indent=1)); print(R.to_string())
