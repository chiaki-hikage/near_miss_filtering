#!/usr/bin/env python3
"""VW の雨の輪速のずれの事象 1 件を、説明用の 1 枚の図にする (新しい解析の閾値は無い。r7・r16 の事象をそのまま描く)。

  uv run python scripts/hydroplaning/vw_case_figure.py --config configs/hydroplaning/vw_case_figure.yaml --out out/hydroplaning/<run>

段:
  1. 前後の輪速の比のずれ [%] (r7 と同じ較正・0.25 s 平均) と、r7 の閾値
  2. エンジン回転数 ÷ 前輪・後輪の平均の速度 (事象の前の中央値に対する %)。ギアが変われば段差が出る (変速の有無の確かめ)
  3. エンジントルクと縦加速度
  4. 車速 (4 輪平均)
出力: 図 (png)、描いた系列 (csv)、要約 (summary.json)。
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vw_rain_features as VF  # noqa: E402
import vw_screen as VS  # noqa: E402
plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "DejaVu Sans"]
NAVY, BLUE, LIGHT, ORANGE, RED, GREY = "#1F2A44", "#2F6FB0", "#7FB3E0", "#E08A2E", "#C0392B", "#7F8C8D"


def series(cfg):
    sc = yaml.safe_load(open("configs/hydroplaning/vw_screen.yaml"))
    sig = yaml.safe_load(open(sc["signals_config"]))["signals"]; sig.update(cfg["extra_signals"])
    VS.KEYS = list(dict.fromkeys(VS.KEYS + list(cfg["extra_signals"])))
    d = VF.load(cfg["segment"], sig, sc, sc["grid_hz"])
    if d is None:
        raise SystemExit("読み出し・較正ができない")
    x, tt = d["x"], d["tt"]
    vf = (x["WS_VL"] + x["WS_VR"]) / 2; vr = (x["WS_HL"] + x["WS_HR"]) / 2
    with np.errstate(all="ignore"):
        rf, rr = x["RPM"] / vf, x["RPM"] / vr
    ref = (tt >= cfg["ratio_ref_s"][0]) & (tt <= cfg["ratio_ref_s"][1])
    n = int(sc["dev"]["smooth_s"] * sc["grid_hz"])
    df = pd.DataFrame(dict(t=tt, fr_dev_pct=d["fr_dev"], v_kmh=d["v"], rpm=x["RPM"],
                           rpm_per_vf_pct=VS.roll((rf / np.nanmedian(rf[ref]) - 1) * 100, n),
                           rpm_per_vr_pct=VS.roll((rr / np.nanmedian(rr[ref]) - 1) * 100, n),
                           rpm_per_vf_raw=rf, eng_torque_nm=x["ENG_TORQUE"], ax_mps2=x["AX"], accel_pedal=x["ACCEL_PEDAL"],
                           brake_p=x["BRAKE_P"], wiper=x["WIPER_FRONT"], tsk=x["TSK_STATUS"], ge_ziel=x["GE_ZIEL"], ge_schalt=x["GE_SCHALT"]))
    w0, w1 = cfg["window_s"]
    return df[(df.t >= w0) & (df.t <= w1)].reset_index(drop=True), float(np.nanmedian(rf[ref]))


def plot(df, cfg, path):
    e0 = cfg["event"]["t_start"]; e1 = e0 + cfg["event"]["duration_s"]; t = df.t
    fig, axs = plt.subplots(4, 1, figsize=(10, 7.2), dpi=150, sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1.1, 1.0, 0.8]))
    a = axs[0]
    a.plot(t, df.fr_dev_pct, color=NAVY, lw=1.8, label="前後の輪速の比のずれ")
    a.axhline(cfg["threshold_pct"], color=RED, lw=0.8, ls="--"); a.text(t.iloc[0] + 0.1, cfg["threshold_pct"] + 0.06, f"抽出の閾値 {cfg['threshold_pct']:.0f}%", color=RED, fontsize=8)
    k = df.fr_dev_pct.idxmax(); a.annotate(f"最大 +{df.fr_dev_pct[k]:.2f}% ({df.t[k]:.1f} s)", (df.t[k], df.fr_dev_pct[k]), xytext=(df.t[k] + 1.0, df.fr_dev_pct[k] - 0.1),
                                           fontsize=9, color=NAVY, arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.8))
    a.set_ylabel("前後の比のずれ [%]\n(+: 前輪が相対的に速い)", fontsize=8.5); a.set_ylim(-0.6, 2.2)
    a = axs[1]
    a.plot(t, df.rpm_per_vf_pct, color=BLUE, lw=1.4, label="エンジン回転数 ÷ 前輪 (駆動輪) の速度")
    a.plot(t, df.rpm_per_vr_pct, color=ORANGE, lw=1.4, label="エンジン回転数 ÷ 後輪の速度")
    a.set_ylabel("事象の前に対する\n変化 [%]", fontsize=8.5); a.set_ylim(-3, 3); a.legend(fontsize=8, loc="lower left", ncol=2)
    a.text(0.995, 0.93, "ギアが変われば、この比が段差状に変わる", transform=a.transAxes, ha="right", va="top", fontsize=8, color=GREY)
    a = axs[2]
    a.plot(t, df.eng_torque_nm, color=BLUE, lw=1.4, label="エンジントルク [Nm]")
    a.set_ylabel("エンジントルク [Nm]", fontsize=8.5, color=BLUE)
    b = a.twinx(); b.plot(t, df.ax_mps2, color=NAVY, lw=1.0, ls="-", alpha=0.8); b.set_ylabel("縦加速度 [m/s²]", fontsize=8.5, color=NAVY); b.set_ylim(-1, 1)
    b.tick_params(labelsize=8)
    a = axs[3]
    a.plot(t, df.v_kmh, color=NAVY, lw=1.4); a.set_ylabel("車速 [km/h]", fontsize=8.5)
    for a in axs:
        a.axvspan(e0, e1, color=ORANGE, alpha=0.18, lw=0); a.tick_params(labelsize=8); a.grid(alpha=0.25, lw=0.5)
    axs[0].text(e0 + cfg["event"]["duration_s"] / 2, 2.12, "事象の区間 (0.4 s)", ha="center", va="top", fontsize=8, color=ORANGE)
    axs[-1].set_xlabel("セグメントの中の時刻 [s]", fontsize=9); axs[-1].set_xlim(*cfg["window_s"])
    fig.suptitle(cfg["label"], fontsize=11, x=0.01, ha="left")
    fig.text(0.01, 0.005, "ブレーキなし・ABS/ESC/ASR の作動なし。ACC (クルーズ) の作動中で、事象の区間のアクセルは 0%。比は較正後 (定常の巡航の中央値で割る)、0.25 s 平均。"
             "回転数 ÷ 輪速は 0.25 s 平均", fontsize=7.5, color=GREY)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96)); fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} が既にある (上書きしない)")
    cfg = yaml.safe_load(open(a.config)); df, ref = series(cfg)
    out.mkdir(parents=True)
    plot(df, cfg, out / "golf_case.png"); df.to_csv(out / "golf_case_series.csv", index=False, float_format="%.4f")
    e0 = cfg["event"]["t_start"]; e1 = e0 + cfg["event"]["duration_s"]
    ev = df[(df.t >= e0 - 1.0) & (df.t <= e1 + 0.5)]; k = df.fr_dev_pct.idxmax()
    s = dict(segment=cfg["segment"], fr_dev_max_pct=float(df.fr_dev_pct[k]), t_fr_dev_max=float(df.t[k]),
             rpm_per_vf_ref=ref, rpm_per_vf_pct_range_window=[float(df.rpm_per_vf_pct.min()), float(df.rpm_per_vf_pct.max())],
             rpm_per_vf_pct_range_event=[float(ev.rpm_per_vf_pct.min()), float(ev.rpm_per_vf_pct.max())],
             rpm_per_vr_pct_max_event=float(ev.rpm_per_vr_pct.max()),
             ge_ziel_values=sorted(map(int, df.ge_ziel.dropna().unique())), ge_schalt_values=sorted(map(int, df.ge_schalt.dropna().unique())),
             torque_range_event_nm=[float(ev.eng_torque_nm.min()), float(ev.eng_torque_nm.max())], ax_range_event=[float(ev.ax_mps2.min()), float(ev.ax_mps2.max())],
             wiper_on_frac=float(np.nanmean(df.wiper)), brake_p_max=float(np.nanmax(df.brake_p)), accel_pedal_max=float(np.nanmax(df.accel_pedal)),
             tsk_values=sorted(map(int, df.tsk.dropna().unique())))
    json.dump(s, open(out / "summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(s, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
