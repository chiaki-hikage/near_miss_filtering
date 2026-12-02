#!/usr/bin/env python3
"""vw_screen.py の結果の集計と図 (成果物 1: VW の輪速の異常の候補)。

  uv run python scripts/hydroplaning/vw_screen_report.py --run out/hydroplaning/<screen run> [--top 12]

- 有効な観測時間 (輪速が届いていた時間) を分母に、条件 (雨 = ワイパー、高速、外気温) ごとの事象の頻度
- 事象の文脈の分類: ブレーキ・ABS/ESC/ASR・加減速・旋回のどれも無いものを「説明の付かない」ずれとして分ける
- 車両 (dongle) ごとの普段のばらつき (定常の巡航の p99.9) に対する倍率
- 縦加速度の確かめ (傾き・相関・遅れ) と、4 輪駆動の印の確かめ (強い加速での前後の比の動き、印ごと・車種ごと)
- 上位の候補の時系列の図
原因は推定にとどめる (水の観測はワイパーだけ)。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vw_screen as VS  # noqa: E402
plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "DejaVu Sans"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--config", default="configs/hydroplaning/vw_screen.yaml"); a = ap.parse_args()
    run = Path(a.run); cfg = yaml.safe_load(open(a.config)); rc = cfg["rain"]
    S = pd.read_csv(run / "segments.csv"); E = pd.read_csv(run / "dev_events.csv"); D = pd.read_csv(run / "direct_slip_events.csv") if (run / "direct_slip_events.csv").stat().st_size > 1 else pd.DataFrame()
    ok = S[S.get("error").isna()] if "error" in S else S
    H = lambda c: float(ok[c].sum() / 3600)
    obs = dict(valid_h=H("valid_s"), moving_h=H("moving_s"), hi_h=H("hi_s"), wiper_h=H("wiper_s"), wiper_hi_h=H("wiper_hi_s"),
               segments=len(S), errors=int(S["error"].notna().sum()) if "error" in S else 0,
               refetched=int(S.get("refetched", pd.Series(dtype=bool)).fillna(False).sum()),
               can_span_lt_55s=int((ok.can_span_s < 55).sum()), valid_lt_55s=int((ok.valid_s < 55).sum()))
    # 事象の分類
    E["explained_by"] = ""
    for col, lab in [("brake", "ブレーキ"), ("abs", "ABS"), ("esp", "ESC"), ("asr", "ASR"), ("esp_wheel", "ESC の車輪の介入"), ("accel", "加減速"), ("turning", "旋回")]:
        E.loc[E[col].astype(bool), "explained_by"] += lab + "|"
    E["unexplained"] = E.explained_by == ""
    E["rain"] = E.wiper.astype(bool); E["hi"] = E.v_kmh >= rc["hi_speed_kmh"]; E["cold"] = E.temp <= rc["min_temp_c"]
    E["peak"] = np.maximum(E.fr_dev_peak.abs(), E.w_dev_peak.abs()); E["x_vehicle_p999"] = E.peak / E.vehicle_p999
    E.to_csv(run / "dev_events_classified.csv", index=False)
    def rate(m, hours): return dict(n=int(m.sum()), per_h=round(float(m.sum() / hours), 3) if hours > 0 else None)
    # 時間の分母: 雨・高速 = wiper_hi_h、高速 (雨を除く) = hi_h − wiper_hi_h
    dry_hi_h = obs["hi_h"] - obs["wiper_hi_h"]
    freq = {"全体 (50 km/h 以上の事象 / 動いていた時間)": rate(E.index >= 0, obs["moving_h"]),
            "雨 × 高速": rate(E.rain & E.hi, obs["wiper_hi_h"]), "雨なし × 高速": rate(~E.rain & E.hi, dry_hi_h),
            "雨 × 高速 × 説明の付かない": rate(E.rain & E.hi & E.unexplained, obs["wiper_hi_h"]),
            "雨なし × 高速 × 説明の付かない": rate(~E.rain & E.hi & E.unexplained, dry_hi_h)}
    ctx = E.explained_by.str.split("|").explode().replace("", np.nan).dropna().value_counts().to_dict()
    # 縦加速度・4 輪駆動の印の確かめ
    axc = ok.dropna(subset=["ax_slope"])
    ax_check = dict(segments=len(axc), slope_median=float(axc.ax_slope.median()), slope_iqr=[float(axc.ax_slope.quantile(.25)), float(axc.ax_slope.quantile(.75))],
                    corr_median=float(axc.ax_corr.median()), offset_median=float(axc.ax_offset.median()), lag_s_median=float(axc.ax_lag_s.median()))
    q = ok.dropna(subset=["accel_fr_shift"]).copy(); q["qflag"] = (q.quattro > 0.5).astype(int)
    quattro = dict(by_flag=q.groupby("qflag").accel_fr_shift.describe()[["count", "25%", "50%", "75%"]].round(4).to_dict("index"),
                   by_platform_flag=ok.assign(qflag=(ok.quattro > 0.5)).groupby("platform").qflag.mean().round(2).to_dict(),
                   dongles_mixed=int(ok.assign(qflag=(ok.quattro > 0.5)).groupby("dongle").qflag.nunique().gt(1).sum()),
                   dongles=int(ok.dongle.nunique()))
    summ = dict(observation=obs, frequency=freq, context_counts=ctx, n_events=len(E), n_unexplained=int(E.unexplained.sum()),
                n_direct_slip=len(D), direct_slip_grades=D.grade.value_counts().to_dict() if len(D) else {}, ax_check=ax_check, quattro_check=quattro)
    (run / "report_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str)); print(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    # 図: 説明の付かない事象を、雨 × 高速を先に、倍率の大きい順に
    top = E[E.unexplained].sort_values(["rain", "hi", "x_vehicle_p999"], ascending=False).head(a.top)
    top.to_csv(run / "top_candidates.csv", index=False)
    sig = yaml.safe_load(open(cfg["signals_config"]))["signals"]; seg_root = Path("data/comma_car_segments_vw/segments"); rf = Path("data/comma_car_segments_vw_refetch/segments")
    (run / "plots").mkdir(exist_ok=True)
    for _, e in top.iterrows():
        f = (rf if (rf / e.segment / "rlog.zst").exists() else seg_root) / e.segment / "rlog.zst"
        can = VS.V.read_rlog(f).can; t0 = float(can.t.min()); g = np.arange(t0, float(can.t.max()), 1 / cfg["grid_hz"]); x = VS.on_grid(can, sig, g); tt = g - t0
        W = np.vstack([x["WS_VL"], x["WS_VR"], x["WS_HL"], x["WS_HR"]]); v = np.nanmean(W, 0)
        win = (tt >= e.t_start - 8) & (tt <= e.t_start + e.duration_s + 8)
        fig, axs = plt.subplots(5, 1, figsize=(11, 9), sharex=True)
        for k, lab in zip(range(4), ["前左", "前右", "後左", "後右"]):
            axs[0].plot(tt[win], (W[k] / v - 1)[win] * 100, lw=0.8, label=lab)
        axs[0].axhline(1, color="#C0392B", lw=0.6, ls="--"); axs[0].axhline(-1, color="#C0392B", lw=0.6, ls="--"); axs[0].set_ylabel("輪速 / 4 輪平均 − 1 [%]", fontsize=8); axs[0].legend(fontsize=7, ncol=4)
        axs[1].plot(tt[win], v[win], lw=0.9); axs[1].set_ylabel("車速 [km/h]", fontsize=8)
        axs[2].plot(tt[win], x["AX"][win], lw=0.8, label="縦加速度"); axs[2].plot(tt[win], x["BRAKE_P"][win] / 10, lw=0.8, label="ブレーキ圧 / 10"); axs[2].legend(fontsize=7); axs[2].set_ylabel("[m/s²]", fontsize=8)
        axs[3].plot(tt[win], x["YAW"][win], lw=0.8, label="ヨー [deg/s]"); axs[3].plot(tt[win], x["STEER"][win] / 10, lw=0.8, label="舵角 / 10 [deg]"); axs[3].legend(fontsize=7)
        axs[4].plot(tt[win], x["ACCEL_PEDAL"][win], lw=0.8, label="アクセル [%]"); axs[4].plot(tt[win], x["WIPER_FRONT"][win] * 50, lw=0.8, label="ワイパー (×50)"); axs[4].plot(tt[win], x["EPS_TORQUE"][win], lw=0.8, label="操舵トルク [cNm]"); axs[4].legend(fontsize=7)
        for ax_ in axs: ax_.axvspan(e.t_start, e.t_start + e.duration_s, color="#E08A2E", alpha=0.15); ax_.tick_params(labelsize=7)
        axs[-1].set_xlabel("セグメントの中の時刻 [s]", fontsize=8)
        fig.suptitle(f"{e.platform}  {e.segment}  ずれ {e.peak*100:.2f}% ({e.wheel}、車両の普段の {e.x_vehicle_p999:.1f} 倍)  {e.v_kmh:.0f} km/h  "
                     f"ワイパー {'あり' if e.rain else 'なし'}  外気温 {e.temp:.1f} ℃  4WD 印 {e.quattro:.0f}", fontsize=8.5, x=0.02, ha="left")
        fig.savefig(run / "plots" / f"{e.segment.replace('/', '_')}_{e.t_start:.0f}.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    main()
