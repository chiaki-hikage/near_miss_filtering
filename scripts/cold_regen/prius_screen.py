"""TOYOTA_PRIUS (commaCarSegments) から、低温時の回生制限の種類 2 の候補を抽出する (cold_regen、candidate-screen)。

設計: docs/cold_regen_prius_screen.md (r2)。設定: configs/cold_regen/prius_screen.yaml。

    uv run python scripts/cold_regen/prius_screen.py extract --out out/cold_regen/<run>
    uv run python scripts/cold_regen/prius_screen.py score   --run out/cold_regen/<run>
    uv run python scripts/cold_regen/prius_screen.py plot    --run out/cold_regen/<run>

extract: 車ごとに全セグメントを読み、E1 (アクセルを離した区間) の点と事象、E2 (ブレーキ) の点と事象、
         遅れの見積もり、ヨーレートの整合を csv.gz に出す。
score:   車ごとに、別のルートの事象で基準 a_base(v, τ)・F_base(v, τ) を当てはめ、D・ΔF・残差 r、
         余分に進んだ距離、4 軸の列、候補の判定、試しの確認 (S1〜S4) を出す。
plot:    候補ごとの時系列の図 (rlog を読み直す)。
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from near_miss.config import REPO_ROOT, load_yaml
from near_miss.io.rlog import read_rlog
from near_miss.io.rlog_signals import decode_frame, radar_tracks

import prius_signal_check as PSC

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cold_regen" / "prius_screen.yaml"


# ---------------------------------------------------------------- 共通

def load_cfg(path: str) -> tuple[dict, dict]:
    cfg = load_yaml(path)
    sig = load_yaml(REPO_ROOT / cfg["signals_config"])
    return cfg, sig


def choose_vehicles(cfg: dict, signs: pd.DataFrame) -> dict[str, list[str]]:
    p = cfg["pilot"]
    names = json.load(open(PSC.DB))["TOYOTA_PRIUS"]
    by = collections.defaultdict(list)
    for s in names:
        by[s.split("/")[0]].append(s)
    ok = [d for d, v in sorted(by.items()) if len(v) >= p["min_segments_per_vehicle"]
          and d in signs.index and signs.loc[d, "accel_x_status"] == "ok"]
    pick = random.Random(p["seed"]).sample(ok, min(p["n_vehicles"], len(ok)))
    return {d: sorted(by[d]) for d in sorted(pick)}


def seg_ids(name: str) -> tuple[str, str, int]:
    dg, rt, n, _ = name.split("/")
    return dg, f"{dg}/{rt}", int(n)


def frame(path: Path, cfg: dict, sig: dict, sign: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    can = read_rlog(path).can
    specs = {**sig["signals"], **cfg["extra_signals"]}
    df = decode_frame(can, specs, hz=cfg["grid_hz"], max_hold_s=cfg["max_hold_s"])
    dt = 1.0 / cfg["grid_hz"]
    df["v"] = df[["WHEEL_SPEED_FL", "WHEEL_SPEED_FR", "WHEEL_SPEED_RL", "WHEEL_SPEED_RR"]].mean(axis=1) / 3.6
    n = max(1, int(round(cfg["smooth_s"] * cfg["grid_hz"])))
    vs = df.v.rolling(n, center=True, min_periods=1).mean()
    df["dvdt"] = np.gradient(vs.values, dt)
    df["ax"] = sign * df.ACCEL_X.rolling(n, center=True, min_periods=1).mean()
    tr = radar_tracks(can, sig["radar"])
    lead = PSC.lead_series(df, tr, {"check": {"lead_max_lat_m": cfg["candidate"]["lead_max_lat_m"]}})
    df["lead_long"], df["lead_rel"] = lead.lead_long.values, lead.lead_rel.values
    df["ttc"] = np.where((df.lead_rel < 0) & (df.lead_long > 0), df.lead_long / -df.lead_rel, np.nan)
    df["thw"] = np.where(df.v > 1, df.lead_long / df.v, np.nan)
    df["drac"] = np.where((df.lead_rel < 0) & (df.lead_long > 0), df.lead_rel ** 2 / (2 * df.lead_long), np.nan)
    df["t_rel"] = df.t - df.t.iloc[0]
    return df, tr


def runs_of(mask: np.ndarray) -> list[tuple[int, int]]:
    """True が続く区間 [i, j) の一覧。"""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


# ---------------------------------------------------------------- extract

KEY = ["v", "ax", "FDRVREAL", "GAS_PEDAL", "BRAKE_PRESSED", "CRUISE_ACTIVE", "GEAR_HYBRID"]


def e1_events(df: pd.DataFrame, cfg: dict, ids: dict) -> tuple[list[dict], list[pd.DataFrame], list[dict]]:
    c = cfg["e1"]
    hz = cfg["grid_hz"]
    n = len(df)
    gas = df.GAS_PEDAL.values
    valid = df[KEY].notna().all(axis=1).values & (df.t_rel.values >= cfg["skip_segment_start_s"])
    ok_state = valid & (df.CRUISE_ACTIVE.values == 0) & (df.GEAR_HYBRID.values == 3) & \
        (np.abs(df.YAW_RATE.fillna(0).values) <= c["max_abs_yaw_dps"])
    rel = np.where((gas[:-1] > 0) & (gas[1:] <= 0))[0] + 1
    events, samples, lags = [], [], []
    guard = int(round(c["cruise_guard_s"] * hz))
    for i in rel:
        if not ok_state[i] or df.v.values[i] * 3.6 < c["min_start_speed_kmh"]:
            continue
        if i - guard < 0 or (df.CRUISE_ACTIVE.values[i - guard:i] != 0).any():
            continue
        jmax = min(n, i + int(round(c["max_window_s"] * hz)))
        j, reason = i, "max_window"
        while j < jmax:
            if df.BRAKE_PRESSED.values[j] == 1:
                reason = "brake"; break
            if gas[j] > 0:
                reason = "gas"; break
            if df.v.values[j] * 3.6 < c["min_speed_kmh"]:
                reason = "low_speed"; break
            if not ok_state[j]:
                reason = "invalid"; break
            j += 1
        if j == n:
            reason = "segment_end"
        T = (j - i) / hz
        if T < c["min_window_s"]:
            continue
        eid = f"{ids['segment']}#{i}"
        w = df.iloc[i:j]
        s = pd.DataFrame({"event": eid, "tau": (np.arange(j - i)) / hz, "v": w.v.values, "ax": w.ax.values,
                          "dvdt": w.dvdt.values, "fdrv": w.FDRVREAL.values})
        samples.append(s)
        fend = min(n, j + int(round(c["brake_follow_s"] * hz)))
        f = df.iloc[j:fend]
        allw = df.iloc[i:fend]
        bpos = f.BRAKE_POSITION.values if reason == "brake" else np.array([])
        jerk = np.gradient(f.ax.values, 1 / hz) if reason == "brake" and len(f) > 2 else np.array([np.nan])
        ev = {**{k: ids[k] for k in ("dongle", "route", "seg_no", "segment")}, "event": eid, "i0": int(i), "i1": int(j),
              "t0_rel": float(df.t_rel.values[i]), "T": T, "end": reason, "v0": float(df.v.values[i]), "v1": float(df.v.values[j - 1]),
              "lead_frac": float(allw.lead_long.notna().mean()),
              "min_ttc": float(np.nanmin(allw.ttc)) if allw.ttc.notna().any() else np.nan,
              "min_thw": float(np.nanmin(allw.thw)) if allw.thw.notna().any() else np.nan,
              "max_drac": float(np.nanmax(allw.drac)) if allw.drac.notna().any() else np.nan,
              "gap_t1": float(df.lead_long.values[j - 1]),
              "brake_pos_max": float(np.nanmax(bpos)) if bpos.size and np.isfinite(bpos).any() else np.nan,
              "brake_pos_rate_max": float(np.nanmax(np.diff(bpos)) * hz) if bpos.size > 1 and np.isfinite(bpos).any() else np.nan,
              "follow_min_ax": float(np.nanmin(f.ax)) if reason == "brake" and f.ax.notna().any() else np.nan,
              "follow_min_jerk": float(np.nanmin(jerk)) if np.isfinite(jerk).any() else np.nan,
              "abs_any": float(np.nanmax(allw.ABSACT)) if allw.ABSACT.notna().any() else np.nan,
              "vsc_any": float(np.nanmax(allw.VSCACT)) if allw.VSCACT.notna().any() else np.nan}
        events.append(ev)
        # 遅れ: 離す前と後の平均の中点を、FDRVREAL・ax が横切る時刻 (t0 からの秒)
        a0, a1 = (int(round(x * hz)) for x in c["lag_pre_s"])
        b0, b1 = (int(round(x * hz)) for x in c["lag_post_s"])
        if i + a0 >= 0 and j >= i + b1:
            lg = {"event": eid}
            for col in ("FDRVREAL", "ax", "GAS_PEDAL"):
                x = df[col].values
                pre, post = np.nanmean(x[i + a0:i + a1]), np.nanmean(x[i + b0:i + b1])
                if col == "FDRVREAL" and pre - post < c["lag_min_drop_n"]:
                    lg = None; break
                mid = (pre + post) / 2
                seg = x[i + a0:i + b1]
                k = np.where((seg <= mid) if pre > post else (seg >= mid))[0]
                lg[f"lag_{col}"] = (k[0] + a0) / hz if k.size else np.nan
            if lg:
                lags.append(lg)
    return events, samples, lags


def e2_points(df: pd.DataFrame, cfg: dict, ids: dict) -> tuple[pd.DataFrame, list[dict]]:
    c = cfg["e2"]
    hz = cfg["grid_hz"]
    valid = df[KEY + ["BRAKE_FORCE", "BRAKE_POSITION"]].notna().all(axis=1).values & (df.t_rel.values >= cfg["skip_segment_start_s"])
    m = valid & (df.BRAKE_PRESSED.values == 1) & (df.CRUISE_ACTIVE.values == 0) & (df.GEAR_HYBRID.values == 3) & \
        (df.v.values * 3.6 >= c["min_speed_kmh"])
    pts = df.loc[m, ["v", "ax", "FDRVREAL", "BRAKE_FORCE", "BRAKE_POSITION"]].assign(dongle=ids["dongle"], route=ids["route"])
    evs = []
    for i, j in runs_of(m):
        if j - i < 5:
            continue
        w = df.iloc[i:j]
        regen = (-w.FDRVREAL).clip(lower=0)
        tot = w.BRAKE_FORCE + regen
        evs.append({**{k: ids[k] for k in ("dongle", "route", "segment")}, "i0": int(i), "T": (j - i) / hz, "v0": float(w.v.iloc[0]),
                    "friction_share_med": float((w.BRAKE_FORCE / tot.where(tot > 200)).median()),
                    "regen_med": float(regen.median()), "brake_force_med": float(w.BRAKE_FORCE.median()),
                    "ax_mean": float(w.ax.mean()), "brake_pos_max": float(w.BRAKE_POSITION.max())})
    return pts, evs


def seg_checks(df: pd.DataFrame, ids: dict) -> dict:
    mv = df.v > 5
    yaw_rad = np.deg2rad(df.YAW_RATE)
    out = {**ids, "n": len(df), "abs_frac": float(df.ABSACT[mv].mean()) if df.ABSACT.notna().any() else np.nan,
           "vsc_frac": float(df.VSCACT[mv].mean()) if df.VSCACT.notna().any() else np.nan,
           "cruise_frac": float(df.CRUISE_ACTIVE[mv].mean()) if df.CRUISE_ACTIVE.notna().any() else np.nan,
           "yaw_abs_gt5_frac": float((df.YAW_RATE[mv].abs() > 5).mean()) if df.YAW_RATE.notna().any() else np.nan}
    ok = mv & df.YAW_RATE.notna() & df.STEER_ANGLE.notna()
    if ok.sum() > 100 and df.STEER_ANGLE[ok].std() > 0 and yaw_rad[ok].std() > 0:
        x = (df.v * np.deg2rad(df.STEER_ANGLE))[ok]   # 車速 × 舵角 (定数倍は問わない。整合の向きと相関だけ見る)
        out["corr_yaw_vsteer"] = float(np.corrcoef(yaw_rad[ok], x)[0, 1])
    f = PSC.fit_force(df, "ax")
    out.update({f"fit_{k}": v for k, v in f.items()})
    return out


def cmd_extract(a) -> None:
    cfg, sig = load_cfg(a.config)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} が既にある (上書きしない)")
    out.mkdir(parents=True)
    signs = pd.read_csv(PSC.SIGN_CSV).set_index("dongle_id")
    veh = choose_vehicles(cfg, signs)
    pd.DataFrame([{"dongle": d, "n_segments": len(v)} for d, v in veh.items()]).to_csv(out / "vehicles.csv", index=False)
    E1, S1, LG, E2, P2, SC = [], [], [], [], [], []
    t_start = time.time()
    k = 0
    for d, names in veh.items():
        sign = float(signs.loc[d, "accel_x_sign"])
        for name in names:
            k += 1
            dg, route, sno = seg_ids(name)
            ids = {"dongle": dg, "route": route, "seg_no": sno, "segment": name.rsplit("/", 1)[0]}
            p = PSC.seg_path(name)
            if p is None:
                SC.append({**ids, "error": "no_file"}); continue
            t1 = time.time()
            try:
                df, _ = frame(p, cfg, sig, sign)
                ev, sm, lg = e1_events(df, cfg, ids)
                pts, e2 = e2_points(df, cfg, ids)
                sc = seg_checks(df, ids)
            except Exception as e:  # noqa: BLE001  1 セグメントの失敗で全体を止めない。理由を残す
                SC.append({**ids, "error": repr(e)[:200]}); continue
            sc["sec"] = time.time() - t1
            E1 += ev; S1 += sm; LG += lg; E2 += e2; P2.append(pts); SC.append(sc)
            if k % 50 == 0:
                print(f"{k} segments, {time.time() - t_start:.0f} s, E1 {len(E1)}", flush=True)
    pd.DataFrame(E1).to_csv(out / "e1_events.csv.gz", index=False)
    pd.concat(S1, ignore_index=True).to_csv(out / "e1_samples.csv.gz", index=False)
    pd.DataFrame(LG).to_csv(out / "e1_lags.csv.gz", index=False)
    pd.DataFrame(E2).to_csv(out / "e2_events.csv.gz", index=False)
    pd.concat(P2, ignore_index=True).to_csv(out / "e2_points.csv.gz", index=False)
    pd.DataFrame(SC).to_csv(out / "segment_checks.csv", index=False)
    meta = {"config": a.config, "n_vehicles": len(veh), "n_segments": k, "elapsed_s": time.time() - t_start,
            "n_e1": len(E1), "n_e2": len(E2)}
    (out / "extract_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps(meta, ensure_ascii=False))


# ---------------------------------------------------------------- score

def tau_bin(tau: pd.Series, edges: list[float]) -> pd.Series:
    return pd.cut(tau, edges, right=False, labels=False)


def fit_poly(v: np.ndarray, y: np.ndarray, deg: int) -> np.ndarray | None:
    m = np.isfinite(v) & np.isfinite(y)
    if m.sum() < deg + 3:
        return None
    try:
        return np.polyfit(v[m], y[m], deg)
    except (np.linalg.LinAlgError, ValueError):
        return None


def baseline_loro(S: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """事象 × τ の区切りの平均の行から、車ごと・τ の区切りごとに、そのルートを除いて a_base(v)・F_base(v) を当てはめる。"""
    b = cfg["baseline"]
    eb = S.groupby(["dongle", "route", "event", "tb"], as_index=False)[["v", "ax", "fdrv"]].mean()
    S = S.copy()
    S["a_base"] = np.nan
    S["F_base"] = np.nan
    for (dg, tb), g in eb.groupby(["dongle", "tb"]):
        for rt in g.route.unique():
            tr = g[g.route != rt]
            if len(tr) < b["min_rows_per_tau_bin"]:
                continue
            pa, pf = fit_poly(tr.v.values, tr.ax.values, b["poly_deg"]), fit_poly(tr.v.values, tr.fdrv.values, b["poly_deg"])
            m = (S.dongle == dg) & (S.tb == tb) & (S.route == rt) & S.v.between(tr.v.min(), tr.v.max())
            if pa is not None:
                S.loc[m, "a_base"] = np.polyval(pa, S.v[m])
            if pf is not None:
                S.loc[m, "F_base"] = np.polyval(pf, S.v[m])
    return S


def tau_ss_from(S: pd.DataFrame, cfg: dict) -> tuple[float, pd.DataFrame]:
    """S1: 車ごとに τ の区切りの FDRVREAL の中央値から、3 s 以降の値を引いたもの (速度の違いは区切りの中央値で粗くならす)。"""
    c = cfg["e1"]
    edges = c["tau_bins_s"]
    S = S[S.tau >= 0].copy()
    S["vb"] = pd.cut(S.v * 3.6, [20, 40, 60, 80, 200])
    settled = S[S.tau >= c["tau_ss_rule"]["settled_from_s"]].groupby(["dongle", "vb"], observed=True).fdrv.median().rename("f_set")
    S = S.join(settled, on=["dongle", "vb"])
    S["df_rel"] = S.fdrv - S.f_set
    tab = S.groupby("tb").agg(tau_lo=("tau", "min"), n=("tau", "size"), fdrv_minus_settled_med=("df_rel", "median"),
                              ax_med=("ax", "median"), fdrv_med=("fdrv", "median")).reset_index()
    ok = tab[tab.fdrv_minus_settled_med.abs() <= c["tau_ss_rule"]["tol_n"]]
    tau_ss = float(edges[int(ok.tb.min())]) if len(ok) else float(edges[-2])
    return tau_ss, tab


def event_summary(S: pd.DataFrame, E: pd.DataFrame, alpha: pd.Series, tau_ss: float, cfg: dict) -> pd.DataFrame:
    hz = cfg["grid_hz"]
    cc = cfg["candidate"]
    S = S.copy()
    S["D"] = S.ax - S.a_base
    S["dF"] = S.fdrv - S.F_base
    S["r"] = S.D - S.dongle.map(alpha) * S.dF
    rows = []
    for eid, g in S.groupby("event", sort=False):
        d = g.D.values
        ok = np.isfinite(d)
        ss = g[g.tau >= tau_ss]
        Dz = np.where(ok, d, 0.0)
        dv = np.cumsum(Dz) / hz                      # ∫D
        ds = float(np.sum(dv) / hz)                  # ∫∫D
        rows.append({"event": eid, "cover": float(ok.mean()), "D_mean": float(np.nanmean(d)) if ok.any() else np.nan,
                     "D_ss": float(ss.D.mean()), "dF_mean": float(g.dF.mean()), "dF_ss": float(ss.dF.mean()),
                     "r_ss": float(ss.r.mean()), "F_base_ss": float(ss.F_base.mean()), "n_ss": int(ss.D.notna().sum()),
                     "P_dem_kw": float((-g.fdrv * g.v).mean() / 1000), "dv_t1": float(dv[-1]), "ds_t1": ds})
    X = E.merge(pd.DataFrame(rows), on="event", how="left")
    X["stop_extra_m"] = X.ds_t1 + X.v1 * X.dv_t1.clip(lower=0) / cc["stop_decel_assumed_mps2"]
    X["err_band_m"] = 0.5 * cc["baseline_bias_mps2"] * X["T"] ** 2
    return X


def cmd_score(a) -> None:
    cfg, _ = load_cfg(a.config)
    run = Path(a.run)
    outd = run / "score"
    if outd.exists():
        raise SystemExit(f"{outd} が既にある (上書きしない)")
    outd.mkdir()
    cc, c = cfg["candidate"], cfg["e1"]
    E = pd.read_csv(run / "e1_events.csv.gz")
    S = pd.read_csv(run / "e1_samples.csv.gz").merge(E[["event", "dongle", "route"]], on="event")
    S["tb"] = tau_bin(S.tau, c["tau_bins_s"])
    SC = pd.read_csv(run / "segment_checks.csv")
    alpha = SC.groupby("dongle").fit_a_fdrv.median()

    tau_ss, s1_tau = tau_ss_from(S, cfg)
    s1_tau.to_csv(outd / "S1_tau_transient.csv", index=False)
    S = baseline_loro(S, cfg)
    X = event_summary(S, E, alpha, tau_ss, cfg)

    # 異常度: 同じ車の事象の分布での分位 (基準は別のルートなので、各事象の D は自分を含まない基準からの差)
    X["n_veh"] = X.groupby("dongle").D_ss.transform(lambda x: x.notna().sum())
    X["q_D"] = X.groupby("dongle").D_ss.rank(pct=True)
    X["q_dF"] = X.groupby("dongle").dF_ss.rank(pct=True)
    mad = X.groupby("dongle").D_ss.transform(lambda x: np.nanmedian(np.abs(x - np.nanmedian(x))) * 1.4826)
    X["floor_mad"] = cc["floor_mad_k"] * mad
    X["dF_frac"] = X.dF_ss / X.F_base_ss.abs()
    fa = X.D_ss >= X.floor_mad
    fb = X.dF_frac >= cc["floor_phys_frac"]
    X["pass_floor"] = {"mad": fa, "phys": fb, "both": fa & fb, "either": fa | fb}[cc["floor_rule"]]
    X["eligible"] = X.n_veh >= cfg["baseline"]["min_events_for_quantile"]
    X["L23"] = X.eligible & (X.q_D > cc["anom_quantile"]) & (X.q_dF > cc["anom_quantile"]) & X.pass_floor
    X["L4_lead"] = (X.lead_frac > 0) & (X.min_ttc < cc["ttc_max_s"])
    X["L4_brake"] = X.end == "brake"
    X["candidate"] = X.L23 & (X.L4_lead | X.L4_brake)
    X["route_dF_median"] = X.groupby("route").dF_ss.transform("median")
    X["route_n_e1"] = X.groupby("route").event.transform("size")
    X["half"] = X.route.map(lambda r: int(hashlib.sha1(r.encode()).hexdigest(), 16) % 2)
    # 4 軸 (別の列)
    X["axis_anomaly"] = X.q_D.round(3).astype(str) + "/" + X.q_dF.round(3).astype(str)
    X["axis_cause"] = "判断できない (種類 2)"
    X["axis_evidence"] = np.where(X.r_ss.abs() <= mad, "ECU と加速度計が整合", "残差が大きい (風・積載・路面の疑い)")
    X.to_csv(outd / "e1_scored.csv.gz", index=False)
    X[X.candidate].sort_values("stop_extra_m", ascending=False).to_csv(outd / "candidates.csv", index=False)

    # S1 (窓の長さ T・先行車の有無ごとの D)
    X["Tb"] = pd.cut(X["T"], [1, 2, 3, 5, 8.01])
    X["has_lead"] = X.lead_frac > 0
    s1_T = X.groupby(["Tb", "has_lead"], observed=True).agg(n=("event", "size"), D_mean_med=("D_mean", "median"),
                                                            D_ss_med=("D_ss", "median"), dF_mean_med=("dF_mean", "median")).reset_index()
    s1_T.to_csv(outd / "S1_by_window_lead.csv", index=False)
    # S2 (車速の区切りの中の D の傾き。基準の当てはめの後に残る傾き)
    S["D"] = S.ax - S.a_base
    S["vb"] = pd.cut(S.v * 3.6, [20, 40, 60, 80, 200])
    s2 = []
    for vb, g in S.dropna(subset=["D"]).groupby("vb", observed=True):
        p = fit_poly(g.v.values, g.D.values, 1)
        s2.append({"vbin": str(vb), "n": len(g), "slope_D_per_mps": float(p[0]) if p is not None else np.nan, "D_med": float(g.D.median())})
    pd.DataFrame(s2).to_csv(outd / "S2_slope_in_speed_bin.csv", index=False)
    # S3 (ΔF と D の相関、条件を合わせた帰無の割合)
    el = X[X.eligible & X.D_ss.notna() & X.dF_ss.notna()]
    s3 = {"n_events": int(len(el)), "corr_D_dF_pearson": float(el[["D_ss", "dF_ss"]].corr().iloc[0, 1]) if len(el) > 5 else None,
          "frac_qD_gt": float((el.q_D > cc["anom_quantile"]).mean()), "frac_both_q_gt": float(((el.q_D > cc["anom_quantile"]) & (el.q_dF > cc["anom_quantile"])).mean()),
          "frac_L23": float(el.L23.mean()), "frac_L23_by_half": el.groupby("half").L23.mean().round(4).to_dict(),
          "frac_candidate_by_half": el.groupby("half").candidate.mean().round(4).to_dict()}
    # S4 (ブレーキの区間だけの運動方程式)
    P2 = pd.read_csv(run / "e2_points.csv.gz")
    s4 = []
    for dg, g in P2.groupby("dongle"):
        if len(g) < 200:
            continue
        Xm = np.c_[g.FDRVREAL, g.BRAKE_FORCE, np.ones(len(g)), g.v ** 2]
        bb, *_ = np.linalg.lstsq(Xm, g.ax.values, rcond=None)
        res = g.ax.values - Xm @ bb
        s4.append({"dongle": dg, "n": len(g), "alpha": bb[0], "beta": bb[1], "beta_over_alpha": bb[1] / bb[0] if bb[0] else np.nan,
                   "m_kg": 1 / bb[0] if bb[0] > 0 else np.nan, "r2": 1 - res.var() / g.ax.var()})
    S4 = pd.DataFrame(s4)
    S4.to_csv(outd / "S4_brake_fit.csv", index=False)
    LG = pd.read_csv(run / "e1_lags.csv.gz")
    # ランダムな E1 との比較 (層 2・3 だけで選んだ事象と、同じ車から同じ数)
    rng = np.random.default_rng(cc["random_seed"])
    L = X[X.L23]
    R = pd.concat([X[(X.dongle == d) & X.eligible & ~X.L23].sample(n=min(k, ((X.dongle == d) & X.eligible & ~X.L23).sum()), random_state=int(rng.integers(1e9)))
                   for d, k in L.dongle.value_counts().items()]) if len(L) else X.iloc[:0]

    def risk(df):
        return {"n": int(len(df)), "lead_frac_any": float((df.lead_frac > 0).mean()) if len(df) else None,
                "min_ttc_med": float(df.min_ttc.median()) if len(df) else None, "frac_ttc_lt": float((df.min_ttc < cc["ttc_max_s"]).mean()) if len(df) else None,
                "frac_end_brake": float((df.end == "brake").mean()) if len(df) else None, "T_med": float(df["T"].median()) if len(df) else None,
                "v0_kmh_med": float(df.v0.median() * 3.6) if len(df) else None, "stop_extra_med": float(df.stop_extra_m.median()) if len(df) else None,
                "follow_min_ax_med": float(df.follow_min_ax.median()) if len(df) else None}

    seg_ck = {k: [float(SC[k].quantile(q)) for q in (.1, .5, .9)] for k in ("abs_frac", "vsc_frac", "cruise_frac", "yaw_abs_gt5_frac", "corr_yaw_vsteer", "sec") if k in SC and SC[k].notna().any()}
    summ = {"tau_ss_s": tau_ss, "n_e1": int(len(X)), "n_e1_eligible": int(X.eligible.sum()), "n_vehicles_eligible": int(X[X.eligible].dongle.nunique()),
            "e1_end_reason": X.end.value_counts().to_dict(), "baseline_cover_med": float(X.cover.median()),
            "D_ss_quantiles": X.D_ss.quantile([.05, .25, .5, .75, .95]).round(4).tolist(),
            "dF_ss_quantiles": X.dF_ss.quantile([.05, .25, .5, .75, .95]).round(1).tolist(),
            "r_ss_quantiles": X.r_ss.quantile([.05, .25, .5, .75, .95]).round(4).tolist(),
            "mad_D_ss_by_vehicle_med": float(mad.groupby(X.dongle).first().median()),
            "route_abs_median_D_ss_med": float(X.groupby("route").D_ss.median().abs().median()),
            "P_dem_kw_quantiles": X.P_dem_kw.quantile([.05, .5, .95]).round(2).tolist(),
            "S3": s3, "S4_beta_over_alpha": S4.beta_over_alpha.quantile([.25, .5, .75]).round(3).tolist() if len(S4) else None,
            "S4_r2_med": float(S4.r2.median()) if len(S4) else None, "S4_m_kg": S4.m_kg.quantile([.25, .5, .75]).round(0).tolist() if len(S4) else None,
            "lags_s": {k: LG[k].quantile([.1, .5, .9]).round(2).tolist() for k in LG.columns if k.startswith("lag_")}, "n_lag_events": int(len(LG)),
            "n_L23": int(X.L23.sum()), "n_candidates": int(X.candidate.sum()),
            "null_expected_L23": float(X.eligible.sum() * s3["frac_both_q_gt"]),
            "compare_L23_vs_random": {"L23": risk(L), "random": risk(R)}, "segment_checks_p10_p50_p90": seg_ck,
            "e2": {"n_events": int(len(pd.read_csv(run / "e2_events.csv.gz")))}}
    (outd / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=str))


# ---------------------------------------------------------------- plot

def cmd_plot(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]

    cfg, sig = load_cfg(a.config)
    cc = cfg["candidate"]
    run = Path(a.run)
    figd = run / (a.figdir or "figures")
    if figd.exists():
        raise SystemExit(f"{figd} が既にある (上書きしない)")
    figd.mkdir()
    C = pd.read_csv(run / "score" / "candidates.csv").head(cc["max_figures"])
    if a.events:   # 候補でない事象を参考として描く (表題に明記する)
        Sx0 = pd.read_csv(run / "score" / "e1_scored.csv.gz")
        C = Sx0.set_index("event").loc[a.events.split(",")].reset_index()
    label = "参考 (候補ではない)" if a.events else "候補"
    S = pd.read_csv(run / "e1_samples.csv.gz")
    Sx = pd.read_csv(run / "score" / "e1_scored.csv.gz")
    tau_ss = json.loads((run / "score" / "summary.json").read_text())["tau_ss_s"]
    signs = pd.read_csv(PSC.SIGN_CSV).set_index("dongle_id")
    # 基準 (別のルート) を図に描くため、score と同じ当てはめを候補の事象に対して行う
    E = pd.read_csv(run / "e1_events.csv.gz")
    S = S.merge(E[["event", "dongle", "route"]], on="event")
    S["tb"] = tau_bin(S.tau, cfg["e1"]["tau_bins_s"])
    S = baseline_loro(S[S.dongle.isin(C.dongle.unique())], cfg)
    hz = cfg["grid_hz"]
    for k, ev in C.iterrows():
        name = next(n for n in json.load(open(PSC.DB))["TOYOTA_PRIUS"] if n.rsplit("/", 1)[0] == ev.segment)
        df, _ = frame(PSC.seg_path(name), cfg, sig, float(signs.loc[ev.dongle, "accel_x_sign"]))
        i0, i1 = int(ev.i0), int(ev.i1)
        lo, hi = max(0, i0 - int(cc["fig_pre_s"] * hz)), min(len(df), i1 + int(cc["fig_post_s"] * hz))
        w = df.iloc[lo:hi]
        tt = w.t.values - df.t.values[i0]
        g = S[S.event == ev.event]
        te = g.tau.values
        D = (g.ax - g.a_base).values
        dv = np.cumsum(np.where(np.isfinite(D), D, 0)) / hz
        fig, axs = plt.subplots(6, 1, figsize=(10, 12), sharex=True)
        axs[0].plot(tt, w.v * 3.6, label="実際")
        axs[0].plot(te, (g.v.values - dv) * 3.6, "--", label="普段の減速なら (v_cf)")
        axs[0].set_ylabel("車速 [km/h]")
        axs[1].plot(tt, w.ax, label="実際 a_obs")
        axs[1].plot(te, g.a_base, "--", label="期待 a_base(v, τ)")
        axs[1].set_ylabel("前後加速度 [m/s²]")
        axs[2].plot(tt, w.FDRVREAL, label="FDRVREAL")
        axs[2].plot(te, g.F_base, "--", label="F_base(v, τ)")
        axs[2].plot(tt, w.BRAKE_FORCE, label="BRAKE_FORCE")
        axs[2].set_ylabel("力 [N] (ECU の値)")
        axs[3].plot(tt, w.GAS_PEDAL * 100, label="アクセル [%]")
        axs[3].plot(tt, w.BRAKE_POSITION / max(1.0, np.nanmax(df.BRAKE_POSITION)) * 100, label="ブレーキの変位 [セグメントの最大に対する %]")
        axs[3].plot(tt, w.CRUISE_ACTIVE * 50, ":", label="ACC (50 = 作動)")
        axs[3].set_ylabel("操作")
        axs[4].plot(tt, w.lead_long, label="先行車の距離 [m]")
        axs[4].plot(tt, w.ttc.clip(upper=20), label="TTC [s] (20 で頭打ち)")
        axs[4].set_ylabel("先行車")
        ds = np.cumsum(dv) / hz
        axs[5].plot(te, ds, label="余分に進んだ距離 Δs")
        band = 0.5 * cc["baseline_bias_mps2"] * te ** 2
        axs[5].fill_between(te, ds - band, ds + band, alpha=.3, label=f"基準の偏り ±{cc['baseline_bias_mps2']} m/s² の幅")
        axs[5].set_ylabel("[m]")
        axs[5].set_xlabel("アクセルを離してからの時間 [s]")
        for ax in axs:
            ax.axvline(0, color="k", lw=.5)
            ax.axvline((i1 - i0) / hz, color="r", lw=.5)
            ax.axvline(tau_ss, color="g", lw=.5, ls=":")
            ax.legend(fontsize=7, loc="upper right")
        fig.suptitle(f"{label} {k + 1}: {ev.segment} t0={ev.t0_rel:.1f}s 終わり={ev.end}\n"
                     f"異常度 q_D={ev.q_D:.3f} q_dF={ev.q_dF:.3f} D_ss={ev.D_ss:.3f} m/s² ΔF_ss={ev.dF_ss:.0f} N / "
                     f"原因の確信度: 判断できない (種類 2)\n危険度: 最小 TTC={ev.min_ttc:.1f}s Δs(t1)={ev.ds_t1:.2f} m "
                     f"停止までの増分の見積もり={ev.stop_extra_m:.2f} m (a_b={cc['stop_decel_assumed_mps2']} m/s² の仮定) / 証拠の質: {ev.axis_evidence}・映像なし",
                     fontsize=7.5)
        fig.tight_layout()
        fig.savefig(figd / f"cand_{k + 1:02d}.png", dpi=110)
        plt.close(fig)
    print(f"{len(C)} figures")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("extract", "score", "plot"):
        p = sub.add_parser(n)
        p.add_argument("--config", default=str(DEFAULT_CONFIG))
        p.add_argument("--out" if n == "extract" else "--run", required=True)
        if n == "plot":
            p.add_argument("--events", default="", help="候補の代わりに描く事象 (カンマ区切り)")
            p.add_argument("--figdir", default="", help="図の出力先 (run の下の名前)")
    a = ap.parse_args()
    {"extract": cmd_extract, "score": cmd_score, "plot": cmd_plot}[a.cmd](a)


if __name__ == "__main__":
    main()
