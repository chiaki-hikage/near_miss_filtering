"""HV の回生と摩擦ブレーキの掛け替えで、実際の減速が一時的に落ちる場面を探す (電気・電子制御の候補 A3)。

1. 信号の確認: 車種キーごとに a = α·FDRVREAL + β·BRAKE_FORCE + c0 + c2·v² を当てはめ、
   質量 1/α と係数の比 β/α (同じ目盛りなら −1) を出す (Prius の確認は docs/cold_regen_prius_signals.md)
2. 落ち込み: ペダルを戻していないのに、減速が直前の参照より dip_min 以上・割合 dip_min_frac 以上落ち、min_duration 以上続く区間
3. 原因の手がかり: 同じ区間で回生 (−FDRVREAL) が落ち、摩擦 (BRAKE_FORCE) が補いきれていないか。運動方程式の予測の減速にも同じ落ち込みが出るか
4. 物理の評価: 減速の不足の積分 (速度の損失 Δv) と、その後の止まるまでの距離の伸びの概算 (Δv × 止まるまでの時間)

使い方: uv run python scripts/electrical/hv_blend_dip.py --config configs/electrical/hv_blend_dip.yaml --out out/electrical/<run>
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
NAVY, BLUE, LIGHT, ORANGE, RED, GREEN, GRAY = "#1f3864", "#2e75b6", "#9dc3e6", "#e07b39", "#c00000", "#548235", "#a6a6a6"


def movavg(x, n):
    if n <= 1:
        return x.copy()
    k = np.ones(n) / n
    good = np.isfinite(x)
    num = np.convolve(np.where(good, x, 0.0), k, mode="same"); den = np.convolve(good.astype(float), k, mode="same")
    out = num / np.where(den > 0, den, np.nan); out[den < 0.5] = np.nan
    return out


def load(scan_dirs):
    metas, arrs = [], {}
    for d in scan_dirs:
        for sh in sorted(glob.glob(str(REPO / d / "shard_*"))):
            mp = Path(sh) / "blend_windows_meta.csv"
            if not mp.exists():
                continue
            m = pd.read_csv(mp)
            for ch in sorted(m.chunk.unique()):
                z = np.load(Path(sh) / f"blend_windows_{ch:03d}.npz")
                mm = m[m.chunk == ch].sort_values("idx")
                for k in z.files:
                    arrs.setdefault(k, []).append(z[k][mm.idx.values])
                metas.append(mm.assign(src_dir=sh))
    meta = pd.concat(metas, ignore_index=True)
    return meta, {k: np.concatenate(v) for k, v in arrs.items()}


def accel(speed_kmh, hz, n):
    v = speed_kmh / 3.6
    return np.gradient(movavg(v, n), 1.0 / hz, axis=-1) if v.ndim == 1 else np.stack([np.gradient(movavg(x, n), 1.0 / hz) for x in v])


def fit_key(A, idx, cfg):
    hz = cfg["grid_hz"]; f = cfg["fit"]; n = max(int(round(f["smooth_s"] * hz)), 1)
    rows = []
    for i in idx:
        sp = A["speed_kmh"][i].astype(float); a = accel(sp, hz, n)
        fd = A["fdrvreal"][i].astype(float); bf = A["brake_force"][i].astype(float); v = sp / 3.6
        ok = np.isfinite(a) & np.isfinite(fd) & np.isfinite(bf) & (sp >= f["min_speed_kmh"])
        rows.append(np.column_stack([a[ok], fd[ok], bf[ok], v[ok] ** 2]))
    X = np.concatenate(rows)
    if len(X) < 100:
        return None
    M = np.column_stack([X[:, 1], X[:, 2], np.ones(len(X)), X[:, 3]])
    coef, *_ = np.linalg.lstsq(M, X[:, 0], rcond=None)
    pred = M @ coef; res = X[:, 0] - pred
    r2 = 1 - res.var() / X[:, 0].var()
    return {"n_samples": int(len(X)), "alpha": float(coef[0]), "beta": float(coef[1]), "c0": float(coef[2]), "c2": float(coef[3]),
            "mass_kg": float(1 / coef[0]) if coef[0] > 0 else np.nan, "beta_over_alpha": float(coef[1] / coef[0]),
            "r2": float(r2), "resid_sd": float(res.std())}


def find_dips(sp, fd, bf, pos, fit, cfg):
    """1 つの窓の落ち込みの区間。戻り値は dict のリスト"""
    hz = cfg["grid_hz"]; d = cfg["dip"]; n = max(int(round(d["smooth_s"] * hz)), 1)
    v = sp / 3.6
    dec = -np.gradient(movavg(v, n), 1.0 / hz)
    model = -(fit["alpha"] * fd + fit["beta"] * bf + fit["c0"] + fit["c2"] * v ** 2) if fit else np.full(sp.size, np.nan)
    model = movavg(model, n)
    regen = np.clip(-fd, 0, None); fric = bf
    r0, r1 = int(d["ref_window_s"][0] * hz), int(d["ref_window_s"][1] * hz)
    N = sp.size; stop = cfg["stop_index"]
    ref = np.full(N, np.nan); pref = np.full(N, np.nan); rref = np.full(N, np.nan); fref = np.full(N, np.nan); mref = np.full(N, np.nan)
    for i in range(-r0, min(stop, N)):
        s = slice(i + r0, i + r1 + 1)
        ref[i] = np.nanmedian(dec[s]); pref[i] = np.nanmedian(pos[s]); rref[i] = np.nanmedian(regen[s]); fref[i] = np.nanmedian(fric[s]); mref[i] = np.nanmedian(model[s])
    dip = ref - dec
    pedal_ok = pos >= pref * (1 - d["pedal_drop_max_frac"])
    cond = (np.isfinite(dip) & (dip >= d["dip_min_mps2"]) & (dip >= d["dip_min_frac"] * ref) & (ref >= d["ref_min_mps2"])
            & (sp >= d["min_speed_kmh"]) & pedal_ok)
    cond[stop:] = False
    out = []
    i = 0
    while i < N:
        if cond[i]:
            j = i
            while j + 1 < N and cond[j + 1]:
                j += 1
            dur = (j - i + 1) / hz
            if dur >= d["min_duration_s"]:
                s = slice(i, j + 1); k = i + int(np.nanargmax(dip[s]))
                dv = float(np.nansum(dip[s]) / hz)                       # 速度の損失 (m/s)
                t_rem = float((stop - j) / hz)                           # 落ち込みの後、止まるまでの時間
                out.append({"i0": i, "i1": j, "i_peak": k, "dur_s": dur, "t_peak_to_stop_s": float((stop - k) / hz),
                            "v_kmh": float(sp[k]), "ref_decel": float(ref[k]), "decel_min": float(dec[k]), "dip_max": float(dip[k]),
                            "dip_frac": float(dip[k] / ref[k]), "dv_loss_mps": dv, "extra_dist_m_approx": dv * t_rem,
                            "regen_ref_n": float(rref[k]), "regen_at_n": float(regen[k]), "regen_drop_n": float(rref[k] - regen[k]),
                            "fric_ref_n": float(fref[k]), "fric_at_n": float(fric[k]), "fric_rise_n": float(fric[k] - fref[k]),
                            "model_dip": float(mref[k] - model[k]) if np.isfinite(mref[k]) else np.nan,
                            "pedal_ref": float(pref[k]), "pedal_at": float(pos[k])})
            i = j + 1
        else:
            i += 1
    return out, dec, model, ref


def classify(r, cfg, has_pedal):
    """掛け替えの不足は「回生が落ち、摩擦は落ちていない (増えたが足りない)」に限る。
    摩擦も落ちたものは運転者がブレーキを緩めた形と同じなので、ペダルの変位が無い車種では区別できない"""
    d = cfg["dip"]
    regen_fell = r["regen_drop_n"] >= d["regen_drop_min_n"]
    fric_fell = r["fric_rise_n"] < -d["fric_fall_tol_n"]
    uncomp = r["regen_drop_n"] - max(r["fric_rise_n"], 0)
    if regen_fell and not fric_fell and uncomp >= d["regen_drop_min_n"]:
        return "回生の低下を摩擦が補いきれていない"
    if regen_fell and not fric_fell:
        return "回生は落ちたが摩擦が補った (減速の落ち込みは他の要因)"
    if fric_fell and not has_pedal:
        return "摩擦も落ちた (ペダルが無く、運転者の緩めと区別できない)"
    if np.isfinite(r["model_dip"]) and r["model_dip"] >= 0.5 * r["dip_max"]:
        return "力の信号にも落ち込み (回生以外: 摩擦の力の低下)"
    return "力の信号に落ち込みなし (路面・車体の揺れ・信号の揺れの可能性)"


def fig_dip(A, i, r, meta_row, dec, model, ref, cfg, path):
    hz = cfg["grid_hz"]; stop = cfg["stop_index"]
    t = (np.arange(A["speed_kmh"].shape[1]) - stop) / hz
    plt.rcParams["font.family"] = cfg["figures"]["font"]
    fig, ax = plt.subplots(4, 1, figsize=(8.5, 8.5), sharex=True)
    ax[0].plot(t, A["speed_kmh"][i], color=NAVY); ax[0].set_ylabel("車速 [km/h]")
    ax[1].plot(t, dec, color=NAVY, lw=1.6, label="実際の減速 (車速の微分)")
    ax[1].plot(t, model, color=ORANGE, lw=1.2, label="力の信号からの減速 (運動方程式)")
    ax[1].plot(t, ref, color=GRAY, ls="--", lw=1, label="参照 (直前 1 s の中央値)")
    ax[1].axvspan(t[r["i0"]], t[r["i1"]], color=RED, alpha=0.15)
    ax[1].set_ylabel("減速 [m/s²]"); ax[1].legend(fontsize=7)
    ax[2].plot(t, np.clip(-A["fdrvreal"][i], 0, None), color=GREEN, label="回生 (−FDRVREAL の正の側)")
    ax[2].plot(t, A["brake_force"][i], color=RED, label="摩擦 (BRAKE_FORCE)")
    ax[2].plot(t, np.clip(-A["fdrvreal"][i], 0, None) + A["brake_force"][i], color=NAVY, ls=":", label="合計")
    ax[2].axvspan(t[r["i0"]], t[r["i1"]], color=RED, alpha=0.15); ax[2].set_ylabel("力 [N] (ECU の値)"); ax[2].legend(fontsize=7)
    ax[3].plot(t, A["brake_pos_550"][i], color=BLUE); ax[3].set_ylabel("ペダルの変位\n(単位不明)")
    ax[3].axvspan(t[r["i0"]], t[r["i1"]], color=RED, alpha=0.15); ax[3].set_xlabel("止まった時刻からの時間 [s]")
    for x in ax:
        x.grid(alpha=0.3); x.axvline(0, color="k", ls=":", lw=0.8)
    fig.suptitle(f"{meta_row.key}  {r['cls']}\n{r['v_kmh']:.0f} km/h で減速が {r['ref_decel']:.2f} → {r['decel_min']:.2f} m/s² "
                 f"({r['dur_s']:.2f} s)、速度の損失 {r['dv_loss_mps']:.2f} m/s、止まるまでの距離の伸び 約 {r['extra_dist_m_approx']:.1f} m (概算)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    meta, A = load(cfg["scan_dirs"])
    fits = {}
    for key, g in meta.groupby("key"):
        fits[key] = fit_key(A, g.index.values, cfg)
    pd.DataFrame(fits).T.to_csv(out / "fit_by_key.csv")
    rows = []; keep = {}
    for i, m in meta.iterrows():
        pos = A["brake_pos_550"][i].astype(float)
        has_pedal = bool(np.nanmax(np.nan_to_num(pos)) > 0)
        dips, dec, model, ref = find_dips(A["speed_kmh"][i].astype(float), A["fdrvreal"][i].astype(float), A["brake_force"][i].astype(float),
                                          A["brake_pos_550"][i].astype(float), fits.get(m.key), cfg)
        for r in dips:
            r["cls"] = classify(r, cfg, has_pedal)
            r["has_pedal"] = has_pedal
            rows.append({"win": i, "key": m.key, "seg": m.seg, "t_stop": m.t_stop, "v_start": m.v_start, **r})
            keep[len(rows) - 1] = (dec, model, ref)
    D = pd.DataFrame(rows)
    D.to_csv(out / "dips.csv", index=False)
    n_win = meta.groupby("key").size()
    summ = {"windows_by_key": n_win.to_dict(), "fit_by_key": fits,
            "dips": int(len(D)), "windows_with_dip": int(D.win.nunique()) if len(D) else 0,
            "dips_by_class": D.groupby(["key", "cls"]).size().to_dict() if len(D) else {},
            "dip_quantiles": D[["dip_max", "dur_s", "dv_loss_mps", "extra_dist_m_approx", "v_kmh"]].quantile([0.5, 0.9, 0.99]).to_dict() if len(D) else {},
            "config": cfg}
    summ = {k: ({" / ".join(map(str, kk)) if isinstance(kk, tuple) else str(kk): vv for kk, vv in v.items()} if isinstance(v, dict) and k != "config" else v)
            for k, v in summ.items()}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: v for k, v in summ.items() if k not in ("config", "dip_quantiles")}, ensure_ascii=False, indent=1, default=str))
    if len(D):
        fd = out / "events"; fd.mkdir()
        D["rank"] = D.dv_loss_mps
        top = D[D.cls == "回生の低下を摩擦が補いきれていない"].nlargest(cfg["figures"]["top_n"], "rank")
        top = pd.concat([top, D[D.cls != "回生の低下を摩擦が補いきれていない"].nlargest(4, "rank")])
        for j, r in top.iterrows():
            dec, model, ref = keep[j]
            fig_dip(A, int(r.win), r, meta.loc[int(r.win)], dec, model, ref, cfg, fd / f"{r.key}_{j}.png")
        top.to_csv(fd / "index.csv")


if __name__ == "__main__":
    main()
