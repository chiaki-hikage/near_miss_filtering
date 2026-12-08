"""ACC の加減速の指令に対する実際の車両応答の不足・遅延 (電気・電子制御の候補 D1)。

トヨタの走査の窓 (scripts/acc_handover/toyota_scan.py) で、運転者の上書きの無い ACC の作動中の時刻だけを使い、
  1. 窓ごとに 1 次遅れ a = cmd/(τs+1) + offset の τ を格子で当てはめる (応答の遅れの分布)
  2. 減速の指令に対して、遅れを入れた指令より実際の減速が大きく足りない区間 (応答の不足) を探す
を行う。勾配は分からないので、窓ごとの定常のずれ (|指令| が小さい区間の実際 − 指令の中央値) を引く。

使い方: uv run python scripts/electrical/acc_tracking.py --config configs/electrical/acc_tracking.yaml --out out/electrical/<run>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.signal import lfilter

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "acc_handover"))
from handover_metrics import load  # noqa: E402

NAVY, BLUE, LIGHT, ORANGE, RED, GREEN, GRAY = "#1f3864", "#2e75b6", "#9dc3e6", "#e07b39", "#c00000", "#548235", "#a6a6a6"


def movavg(x, n):
    if n <= 1:
        return x.copy()
    k = np.ones(n) / n; good = np.isfinite(x)
    num = np.convolve(np.where(good, x, 0.0), k, mode="same"); den = np.convolve(good.astype(float), k, mode="same")
    out = num / np.where(den > 0, den, np.nan); out[den < 0.99] = np.nan
    return out


def lag1(x, tau, hz):
    """1 次遅れ (欠測は直前の値を保って通す。先頭の欠測は NaN のまま)"""
    v = pd.Series(x).ffill().to_numpy()
    first = np.argmax(np.isfinite(v)) if np.isfinite(v).any() else v.size
    y = np.full_like(v, np.nan)
    if first < v.size:
        a = 1.0 / (1.0 + tau * hz)
        y[first:] = lfilter([a], [1, -(1 - a)], v[first:], zi=[(1 - a) * v[first]])[0]
    return y


def series(A, k, m, cfg):
    """1 つの窓の指令・実際・使える印"""
    hz = cfg["grid_hz"]; vc = cfg["valid"]
    sp = A["speed_kmh"][k].astype(float)
    a = np.gradient(movavg(sp / 3.6, max(int(cfg["accel_smooth_s"] * hz), 1)), 1 / hz)
    openg = np.nan_to_num(A["op_engaged"][k]) > 0.5
    if bool(m.op_long):
        cmd = A["accel_cmd_tx"][k].astype(float); ctrl = "openpilot"
        active = openg & (np.nan_to_num(A["cruise_active"][k]) > 0.5)
    else:
        b0 = A["accel_cmd_bus0"][k].astype(float)
        cmd = b0 if np.isfinite(b0).any() else A["accel_cmd_cam"][k].astype(float); ctrl = "純正 ACC"
        active = np.nan_to_num(A["cruise_active"][k]) > 0.5   # 純正の縦制御 (openpilot は横方向だけのことがある)
    gas = np.fmax(np.nan_to_num(A["gas_pedal_hyb"][k]), np.nan_to_num(A["gas_pedal_ice"][k]))
    brk = (np.nan_to_num(A["brake_pressed_550"][k]) > 0.5) | (np.nan_to_num(A["brake_pressed_548"][k]) > 0.5)
    pcs = (np.nan_to_num(A["pcs_state_bus0"][k]) > 0) | (np.nan_to_num(A["pcs_state_cam"][k]) > 0)
    ok = active & (sp >= vc["min_speed_kmh"]) & (gas <= vc["gas_max"]) & ~brk & ~pcs & np.isfinite(cmd) & np.isfinite(a)
    return sp, a, cmd, ok, ctrl, gas, brk


def fit_tau(a, cmd, ok, cfg):
    hz = cfg["grid_hz"]; lc = cfg["lag"]
    if ok.sum() < 100 or np.nanstd(cmd[ok]) < 0.2:
        return np.nan, np.nan, np.nan
    small = ok & (np.abs(cmd) <= lc["offset_cmd_abs_max"])
    off = float(np.nanmedian((a - cmd)[small])) if small.sum() >= 20 else 0.0
    best = (np.inf, np.nan)
    for tau in lc["tau_grid_s"]:
        e = a - (lag1(cmd, tau, hz) + off)
        r = float(np.sqrt(np.nanmean(e[ok] ** 2)))
        if r < best[0]:
            best = (r, tau)
    return best[1], best[0], off


def deficits(a, cmd, ok, off, cfg):
    hz = cfg["grid_hz"]; d = cfg["deficit"]
    ref = lag1(cmd, d["tau_s"], hz) + off
    dec_ref, dec_act = -ref, -a
    short = dec_ref - dec_act
    cond = ok & (-cmd >= d["cmd_decel_min"]) & (short >= d["shortfall_min"]) & (short >= d["shortfall_frac"] * dec_ref)
    out = []; i = 0; n = cond.size
    while i < n:
        if cond[i]:
            j = i
            while j + 1 < n and cond[j + 1]:
                j += 1
            if (j - i + 1) / hz >= d["min_duration_s"]:
                s = slice(i, j + 1)
                out.append({"i0": i, "i1": j, "dur_s": (j - i + 1) / hz, "cmd_min": float(np.nanmin(cmd[s])),
                            "ref_decel_mean": float(np.nanmean(dec_ref[s])), "act_decel_mean": float(np.nanmean(dec_act[s])),
                            "shortfall_mean": float(np.nanmean(short[s])), "dv_loss_mps": float(np.nansum(short[s]) / hz)})
            i = j + 1
        else:
            i += 1
    return out, ref


def fig(A, k, m, r, sp, a, cmd, ref, gas, brk, cfg, path):
    hz = cfg["grid_hz"]; t = (np.arange(sp.size) - sp.size // 2) / hz
    plt.rcParams["font.family"] = cfg["figures"]["font"]
    fig, ax = plt.subplots(4, 1, figsize=(8.5, 8), sharex=True)
    ax[0].plot(t, sp, color=NAVY, label="自車");
    vl = sp + A["lead_stk_v"][k].astype(float) * 3.6
    ax[0].plot(t, vl, color=ORANGE, label="先行車"); ax[0].set_ylabel("速度 [km/h]"); ax[0].legend(fontsize=7)
    ax[1].plot(t, cmd, color=BLUE, ls="-.", label="ACC の指令")
    ax[1].plot(t, ref, color=GRAY, label="遅れ (τ) と定常のずれを入れた指令")
    ax[1].plot(t, a, color=NAVY, lw=1.6, label="実際 (車速の微分)")
    ax[1].axvspan(t[r["i0"]], t[r["i1"]], color=RED, alpha=0.15); ax[1].set_ylabel("加速度 [m/s²]"); ax[1].legend(fontsize=7)
    ax[2].plot(t, A["lead_stk_d"][k], color=NAVY); ax[2].set_ylabel("車間距離 [m]")
    ax[3].plot(t, gas, color=GREEN, label="アクセル"); ax[3].fill_between(t, 0, brk * 0.8, step="post", color=RED, alpha=0.4, label="ブレーキ")
    ax[3].step(t, np.nan_to_num(A["cruise_active"][k]) * 0.9, where="post", color=BLUE, label="クルーズ作動")
    ax[3].step(t, np.nan_to_num(A["op_engaged"][k]) * 0.7, where="post", color=ORANGE, label="openpilot 作動")
    ax[3].legend(fontsize=7, ncol=4); ax[3].set_xlabel("窓の中心からの時間 [s]")
    for x in ax:
        x.grid(alpha=0.3)
    fig.suptitle(f"{m.key} {r['ctrl']}  減速の指令 {-r['cmd_min']:.1f} m/s² に対し、実際の減速の不足 平均 {r['shortfall_mean']:.2f} m/s² が {r['dur_s']:.1f} s", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); a_ = ap.parse_args()
    cfg = yaml.safe_load(open(a_.config)); out = Path(a_.out); out.mkdir(parents=True, exist_ok=False)
    meta, A = load([REPO / d for d in cfg["scan_dirs"]])
    hz = cfg["grid_hz"]; n = A["speed_kmh"].shape[1]
    fits, rows, keep = [], [], {}
    for k, m in meta.iterrows():
        sp, a, cmd, ok, ctrl, gas, brk = series(A, k, m, cfg)
        tau, rmse, off = fit_tau(a, cmd, ok, cfg)
        fits.append({"k": k, "key": m.key, "seg": m.seg, "win": m.win, "ctrl": ctrl, "n_ok": int(ok.sum()), "tau_s": tau, "rmse": rmse, "offset": off})
        if not np.isfinite(off):
            continue
        ds, ref = deficits(a, cmd, ok, off, cfg)
        for r in ds:
            t_abs = float(m.t0 + (r["i0"] - n // 2) / hz)
            rows.append({"k": k, "key": m.key, "seg": m.seg, "win": m.win, "ctrl": ctrl, "t_abs": t_abs, "v_kmh": float(sp[r["i0"]]), "offset": off, **r})
    F = pd.DataFrame(fits); F.to_csv(out / "fits.csv", index=False)
    D = pd.DataFrame(rows)
    if len(D):   # 窓の重なりで同じ区間を 2 回数えないよう、同じセグメントで 2 s 以内の始まりはまとめる
        D = D.sort_values(["seg", "t_abs"]); D["dup"] = (D.seg == D.seg.shift()) & ((D.t_abs - D.t_abs.shift()).abs() < 2.0)
        D = D[~D.dup].drop(columns="dup")
    D.to_csv(out / "deficits.csv", index=False)
    Fv = F.dropna(subset=["tau_s"])
    summ = {"windows": int(len(F)), "windows_fitted": int(len(Fv)),
            "valid_samples_by_ctrl": F.groupby("ctrl").n_ok.sum().to_dict(),
            "tau_by_key_ctrl": {f"{a} / {b}": {"n": int(len(g)), "median": float(g.tau_s.median()), "p90": float(g.tau_s.quantile(0.9)),
                                               "rmse_median": float(g.rmse.median())} for (a, b), g in Fv.groupby(["key", "ctrl"])},
            "deficit_episodes": int(len(D)),
            "deficit_by_key_ctrl": {f"{a} / {b}": int(len(g)) for (a, b), g in D.groupby(["key", "ctrl"])} if len(D) else {},
            "valid_hours_by_ctrl": {c: float(v / hz / 3600) for c, v in F.groupby("ctrl").n_ok.sum().items()},
            "config": cfg}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: v for k, v in summ.items() if k != "config"}, ensure_ascii=False, indent=1, default=str))
    if len(D):
        fd = out / "events"; fd.mkdir()
        top = D.nlargest(cfg["figures"]["top_n"], "dv_loss_mps")
        for j, r in top.iterrows():
            k = int(r.k); m = meta.loc[k]
            sp, a, cmd, ok, ctrl, gas, brk = series(A, k, m, cfg)
            _, ref = deficits(a, cmd, ok, r.offset, cfg)
            fig(A, k, m, r, sp, a, cmd, ref, gas, brk.astype(float), cfg, fd / f"{m.key}_{r.ctrl}_{j}.png")
        top.to_csv(fd / "index.csv")


if __name__ == "__main__":
    main()
