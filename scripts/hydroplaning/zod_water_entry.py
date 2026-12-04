#!/usr/bin/env python3
"""ZOD: 映像で時刻を付けた水の区間の前後の短時間の挙動を、同じ車の濡れていない高速のシーケンスの「同じ長さの区間の最大」の分布と比べる。

  uv run --extra viz --with "zod==0.8.0" --with "dataclass-wizard==0.39.1" python scripts/hydroplaning/zod_water_entry.py \\
      --config configs/hydroplaning/zod_water_entry.yaml --out out/hydroplaning/<run>

量は zod_short_window.py と同じ (ヨーの残差・横滑り角の変化・舵角の変化・横加速度の残差、幅 0.2〜1.0 s)。
これまで (r11) はシーケンス全体の最大どうしを比べた。ここでは、区間 [t0 − pre, t1 + post] の最大を、基準のシーケンスを同じ長さで
重ならないように切った区間の最大の分布と比べる (区間の長さで最大は大きくなるので、長さをそろえる)。
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
import zod_rain_review as Z  # noqa: E402
NAMES = ("yaw_res", "dbeta", "dsteer", "ay_res")


def series(root, s, coef, bc, widths):
    """シーケンスの、量 × 幅ごとの時系列 (50 km/h 未満は NaN) と、カメラの開始からの時刻"""
    t, steer, torque, v, r, beta = Z.seq_arrays(root, s.id, bc)
    ox = Z.S.load_oxts(root / s.id / "oxts.hdf5")
    c = s.model_c_deg if np.isfinite(s.model_c_deg) else 0.0
    with np.errstate(all="ignore"):
        rss = v * np.radians(steer - c) / (coef.loc[s.car, "model_a"] + coef.loc[s.car, "model_b"] * v ** 2)
    res = np.degrees(r - Z.D.first_order(np.nan_to_num(rss), bc["yaw_tau_s"], 0.01))
    ay = -Z.S.moving(ox.accelerationY.to_numpy(float), 20)
    ayres = np.abs(np.abs(ay) - np.abs(v * r))
    m = v * 3.6 >= bc["min_speed_kmh"]
    out = {}
    for w in widths:
        n = int(w * 100)
        for name, x in (("yaw_res", np.abs(pd.Series(res).rolling(n, center=True).mean().to_numpy())),
                        ("dbeta", np.abs(beta - np.roll(beta, n))), ("dsteer", np.abs(steer - np.roll(steer, n))),
                        ("ay_res", pd.Series(ayres).rolling(n, center=True).mean().to_numpy())):
            out[f"{name}_{w}"] = np.where(m & (np.arange(len(x)) >= n), x, np.nan)
    return t - pd.Timestamp(s.cam_start_utc).timestamp(), out, v * 3.6


def chunk_max(x, L):
    """重ならない長さ L (サンプル) の区間の最大 (有効が半分以上の区間だけ)"""
    k = len(x) // L; y = x[: k * L].reshape(k, L); ok = np.isfinite(y).sum(1) >= L // 2
    with np.errstate(all="ignore"):
        return np.nanmax(np.where(ok[:, None], y, np.nan), 1)[ok] if ok.any() else np.array([])


def chunk_max_keep(x, L):
    """chunk_max と同じだが、有効でない区間も NaN で残す (量どうしの区間をそろえるため)"""
    k = len(x) // L; y = x[: k * L].reshape(k, L); ok = np.isfinite(y).sum(1) >= L // 2
    with np.errstate(all="ignore"):
        return np.where(ok, np.nanmax(np.where(ok[:, None], y, np.nan), 1), np.nan) if k else np.array([])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)   # sheets/ は先に作った (同じ run)
    if (out / "summary.json").exists(): raise SystemExit("結果が既にある")
    cfg = yaml.safe_load(open(a.config)); bc = yaml.safe_load(open(cfg["base_config"])); root = Path(bc["seq_root"]); W = cfg["windows_s"]
    inv = pd.read_csv(bc["inventory"], dtype={"id": str})
    hi = inv[(inv.oxts_speed_kmh_p50 >= bc["high_speed_kmh"]) & inv.excited.astype(bool) & (inv.yaw_fit_R2 > 0.9)]
    coef = hi.groupby("car")[["model_a", "model_b"]].median()
    vis = pd.read_csv(bc["visual"], dtype={"id": str}); wet = set(vis[vis.ai_visual == "wet_visible"].id)
    base = inv[(inv.oxts_speed_kmh_p50 >= bc["high_speed_kmh"]) & inv.car.isin(coef.index)].set_index("id", drop=False)
    # 基準: 濡れていないシーケンス (映像で濡れていたもの以外。路面の状態は混ざる) の時系列
    ref = {}
    for _, s in base[~base.id.isin(wet)].iterrows():
        try:
            ref[s.id] = (s.car, series(root, s, coef, bc, W)[1])
        except Exception:
            continue
    targets = [dict(e, mode="event") for e in cfg["events"]] + [dict(e, mode="continuous", t0=0.0, t1=20.0) for e in cfg["continuous"]]
    rows = []
    for e in targets:
        s = base.loc[e["id"]]; tc, X, vk = series(root, s, coef, bc, W)
        lo, hi_ = (e["t0"] - cfg["pre_s"], e["t1"] + cfg["post_s"]) if e["mode"] == "event" else (0.0, 20.0)
        sel = (tc >= lo) & (tc <= hi_); L = int(sel.sum())
        row = dict(id=e["id"], mode=e["mode"], kind=e["kind"], t0=lo, t1=hi_, v_kmh=float(np.nanmean(vk[sel])), n_ref_seq=sum(1 for c_, _ in ref.values() if c_ == s.car))
        for k, x in X.items():
            xv = x[sel]
            if not np.isfinite(xv).any(): continue
            j = int(np.nanargmax(xv)); val = float(xv[j])
            dist = np.concatenate([chunk_max(rx[k], L) for c_, rx in ref.values() if c_ == s.car and k in rx])
            row[k] = val; row[k + "_t"] = float(tc[sel][j]); row[k + "_pct"] = float((dist < val).mean() * 100) if len(dist) else np.nan
            row[k + "_n_ref"] = len(dist)
            # 同じシーケンスの水の区間の外 (カメラの中) と比べる (区間の中が外より大きいか)
            if e["mode"] == "event":
                outside = x[(tc >= 0) & (tc <= 20) & ~sel]; om = chunk_max(outside, L)
                row[k + "_pct_in_seq"] = float((om < val).mean() * 100) if len(om) else np.nan
        rows.append(row)
    R = pd.DataFrame(rows); R.to_csv(out / "water_entry_vs_ref.csv", index=False)
    pc = [c for c in R.columns if c.endswith("_pct") and not c.endswith("in_seq_pct")]
    n_tests = int(R[pc].notna().sum().sum()); over99 = int((R[pc] > 99).sum().sum()); over95 = int((R[pc] > 95).sum().sum())
    summ = dict(targets=len(R), tests=n_tests, over_p99=over99, expected_p99=round(n_tests * 0.01, 1), over_p95=over95, expected_p95=round(n_tests * 0.05, 1),
                max_pct=R.set_index(R.id + "_" + R["mode"])[pc].max(axis=1).round(1).to_dict(),
                max_metric=R.set_index(R.id + "_" + R["mode"])[pc].idxmax(axis=1).to_dict())
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1)); print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
