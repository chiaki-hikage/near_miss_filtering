#!/usr/bin/env python3
"""TOYOTA_PRIUS (commaCarSegments) の、回生・制動・先行車の信号と 0x3CB の仮説を確かめる (skill signal-verify、cold_regen)。

使い方:
  uv run python scripts/cold_regen/prius_signal_check.py --out out/cold_regen/<run_id>

定義: configs/cold_regen/prius_signals.yaml (opendbc の定義と、0x3CB の仮説)。
標本: (V) 車両ごとに 1 セグメント (全車両) と、(C) 連続した 5〜10 セグメントのルート (値のつながりを見る)。

  F 運動方程式: dv/dt を [FDRVREAL, BRAKE_FORCE, 1, v²] に当てはめる。FDRVREAL が車輪の駆動力、BRAKE_FORCE が摩擦の力なら、
    係数は FDRVREAL が +1/m、BRAKE_FORCE が −1/m に近く、比は約 −1 になる。前後加速度 (KINEMATICS) でも同じことをする
  S 符号: アクセル 0・ブレーキなしの減速で FDRVREAL < 0 (回生・エンジンブレーキ)、ブレーキありで BRAKE_FORCE > 0
  B 制動の配分: ブレーキの区間で、摩擦の割合 BRAKE_FORCE / (BRAKE_FORCE + 回生の力) の車速ごとの変化。BRAKE_PRESSURE との関係
  H 0x3CB の仮説: 値の範囲・変化の速さ、セグメントの境目でのつながり、SOC の変化と車輪の回生のエネルギーの相関、CCL と SOC・温度の向き
  R レーダー: 先行車 (横 1.5 m 以内の最も近いトラック) がある時間の割合、相対速度と距離の変化率の相関 (符号と目盛り)
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

import _bootstrap  # noqa: F401

from near_miss.config import REPO_ROOT, load_yaml
from near_miss.io.rlog import read_rlog
from near_miss.io.rlog_signals import decode_frame, radar_tracks

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cold_regen" / "prius_signals.yaml"
SEG_DIR = REPO_ROOT / "raw_data" / "comma_car_segments" / "segments"
DB = REPO_ROOT / "raw_data" / "comma_car_segments" / "database.json"
SIGN_CSV = REPO_ROOT / "data" / "calibration" / "accel_sign" / "TOYOTA_PRIUS.csv"


def seg_path(name: str) -> Path | None:
    hits = glob.glob(str(SEG_DIR / name.rsplit("/", 1)[0] / "*rlog*"))
    return Path(hits[0]) if hits else None


def choose_samples(cfg: dict) -> tuple[list[str], list[list[str]]]:
    c = cfg["check"]
    names = json.load(open(DB))["TOYOTA_PRIUS"]
    by_dongle = collections.defaultdict(list)
    by_route = collections.defaultdict(dict)
    for s in names:
        dg, rt, n, _ = s.split("/")
        by_dongle[dg].append(s)
        by_route[(dg, rt)][int(n)] = s
    rng = random.Random(c["sample_seed"])
    V = [rng.choice(sorted(v)) for _, v in sorted(by_dongle.items())]
    runs = []
    for (dg, rt), segs in sorted(by_route.items()):
        idx = sorted(segs)
        cur = [idx[0]]
        best = cur
        for a, b in zip(idx, idx[1:]):
            cur = cur + [b] if b == a + 1 else [b]
            best = cur if len(cur) > len(best) else best
        if len(best) >= c["min_run_segments"]:
            runs.append([segs[i] for i in best[: c["max_run_segments"]]])
    return V, runs


def segment_frame(path: Path, cfg: dict, sign: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    c = cfg["check"]
    can = read_rlog(path).can
    df = decode_frame(can, cfg["signals"], hz=c["grid_hz"])
    dt = 1.0 / c["grid_hz"]
    df["v"] = df[["WHEEL_SPEED_FL", "WHEEL_SPEED_FR", "WHEEL_SPEED_RL", "WHEEL_SPEED_RR"]].mean(axis=1) / 3.6
    n = max(1, int(round(c["smooth_s"] * c["grid_hz"])))
    vs = df.v.rolling(n, center=True, min_periods=1).mean()
    df["dvdt"] = np.gradient(vs.values, dt)
    df["ax"] = sign * df.ACCEL_X.rolling(n, center=True, min_periods=1).mean() if np.isfinite(sign) else np.nan
    tr = radar_tracks(can, cfg["radar"])
    return df, tr


def lead_series(df: pd.DataFrame, tr: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """格子の各時刻で、横 lead_max_lat_m 以内の最も近い VALID のトラック (0.2 s 以内の観測)。"""
    out = pd.DataFrame({"t": df.t, "lead_long": np.nan, "lead_rel": np.nan, "lead_track": np.nan})
    if tr.empty:
        return out
    tr = tr[tr.lat_m.abs() <= cfg["check"]["lead_max_lat_m"]].sort_values("t")
    if tr.empty:
        return out
    m = pd.merge_asof(out[["t"]], tr.sort_values(["t"]), on="t", direction="backward", tolerance=0.2, by=None)
    # merge_asof は最後の 1 行しか取れないので、0.2 s の窓で最も近いものを選び直す
    tb = np.floor(tr.t * 5) / 5
    near = tr.assign(tb=tb).sort_values("long_m").groupby("tb").first()
    g = np.floor(out.t * 5) / 5
    out["lead_long"] = g.map(near.long_m)
    out["lead_rel"] = g.map(near.rel_speed_mps)
    out["lead_track"] = g.map(near.track)
    return out


def fit_force(df: pd.DataFrame, ycol: str) -> dict:
    m = (df.v * 3.6 >= 5) & df[["FDRVREAL", "BRAKE_FORCE", ycol]].notna().all(axis=1)
    if m.sum() < 100:
        return {}
    X = np.c_[df.FDRVREAL[m], df.BRAKE_FORCE[m], np.ones(m.sum()), df.v[m] ** 2]
    y = df[ycol][m].values
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    return {"a_fdrv": b[0], "b_brake": b[1], "c0": b[2], "c2": b[3], "m_from_fdrv_kg": 1 / b[0] if b[0] > 0 else np.nan,
            "brake_over_fdrv": b[1] / b[0] if b[0] != 0 else np.nan, "r2": 1 - r.var() / y.var(), "resid_std": r.std(), "n": int(m.sum())}


def check_segment(df: pd.DataFrame, lead: pd.DataFrame) -> dict:
    out = {}
    for y in ("dvdt", "ax"):
        out.update({f"F_{y}_{k}": v for k, v in fit_force(df, y).items()})
    mv = df.v * 3.6 >= 20
    coast = mv & (df.GAS_PEDAL <= 0) & (df.BRAKE_PRESSED == 0) & (df.dvdt < -0.2)
    brk = (df.v * 3.6 >= 2) & (df.GAS_PEDAL <= 0) & (df.BRAKE_PRESSED == 1)
    out["S_fdrv_median_coast_decel"] = float(df.FDRVREAL[coast].median()) if coast.any() else np.nan
    out["S_n_coast"] = int(coast.sum())
    out["S_brakeforce_median_pressed"] = float(df.BRAKE_FORCE[brk].median()) if brk.any() else np.nan
    out["S_brakeforce_frac_pos_not_pressed"] = float((df.BRAKE_FORCE[(df.BRAKE_PRESSED == 0) & (df.v > 1)] > 0).mean())
    out["S_frac_B_gear"] = float((df.GEAR_HYBRID == 4).mean())
    if brk.sum() >= 30:
        out["B_corr_pressure_brakeforce"] = float(np.corrcoef(df.BRAKE_PRESSURE[brk], df.BRAKE_FORCE[brk])[0, 1]) if df.BRAKE_PRESSURE[brk].std() > 0 else np.nan
        tot = df.BRAKE_FORCE - df.FDRVREAL.clip(upper=0)   # 摩擦 + 回生 (負の駆動力の大きさ)
        out["B_corr_pressure_total"] = float(np.corrcoef(df.BRAKE_PRESSURE[brk], tot[brk])[0, 1]) if tot[brk].std() > 0 else np.nan
    # レーダー
    lm = mv & lead.lead_long.notna()
    out["R_frac_lead_when_moving"] = float(lm.sum() / max(1, mv.sum()))
    d = lead.assign(dlong=np.gradient(lead.lead_long.values, 0.1))
    same = (lead.lead_track == lead.lead_track.shift()) & (lead.lead_track == lead.lead_track.shift(-1))
    ok = same & np.isfinite(d.dlong) & np.isfinite(d.lead_rel)
    if ok.sum() >= 50 and d.lead_rel[ok].std() > 0 and d.dlong[ok].std() > 0:
        out["R_corr_rel_vs_dlong"] = float(np.corrcoef(d.lead_rel[ok], d.dlong[ok])[0, 1])
        out["R_slope_dlong_on_rel"] = float(np.polyfit(d.lead_rel[ok], d.dlong[ok], 1)[0])
        out["R_n"] = int(ok.sum())
    return out


def h3cb_segment(df: pd.DataFrame, cfg: dict) -> dict:
    out = {}
    for k in ("H3CB_B0_CCL", "H3CB_B1_CDL", "H3CB_B2", "H3CB_B3_SOC", "H3CB_B4_TEMP1", "H3CB_B5_TEMP2"):
        x = df[k].dropna()
        if x.empty:
            continue
        out.update({f"{k}_first": x.iloc[0], f"{k}_last": x.iloc[-1], f"{k}_min": x.min(), f"{k}_max": x.max(),
                    f"{k}_n_unique": x.nunique(), f"{k}_changes_per_min": float((x.diff() != 0).sum() / (len(x) / 600))})
    # SOC の変化と車輪の回生のエネルギー
    w = int(cfg["check"]["soc_window_s"] * cfg["check"]["grid_hz"])
    E = (-(df.FDRVREAL * df.v) * 0.1).fillna(0)   # J。正 = 車輪が力を受け取る (回生・エンジンブレーキ)
    win = pd.DataFrame({"dsoc": df.H3CB_B3_SOC.shift(-w) - df.H3CB_B3_SOC, "E_kJ": E[::-1].rolling(w, min_periods=w).sum()[::-1] / 1000})
    win = win.iloc[::w].dropna()
    if len(win) >= 5 and win.dsoc.std() > 0:
        out["H_soc_vs_E_spearman"] = float(sps.spearmanr(win.E_kJ, win.dsoc).statistic)
        out["H_soc_vs_E_n"] = int(len(win))
        out["H_soc_up_when_E_gt_50kJ"] = float((win.dsoc[win.E_kJ > 50] > 0).mean()) if (win.E_kJ > 50).any() else np.nan
        out["H_soc_down_when_E_lt_m100kJ"] = float((win.dsoc[win.E_kJ < -100] < 0).mean()) if (win.E_kJ < -100).any() else np.nan
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-vehicles", type=int, default=0, help="0 なら全車両")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} が既にある (上書きしない)")
    out.mkdir(parents=True)
    cfg = load_yaml(a.config)
    signs = pd.read_csv(SIGN_CSV).set_index("dongle_id")
    V, runs = choose_samples(cfg)
    if a.max_vehicles:
        V = V[: a.max_vehicles]
    rows, brake_rows, ccl_rows = [], [], []
    for name in V:
        p = seg_path(name)
        if p is None:
            continue
        dg = name.split("/")[0]
        sign = float(signs.accel_x_sign.get(dg, np.nan)) if dg in signs.index and signs.loc[dg, "accel_x_status"] == "ok" else np.nan
        try:
            df, tr = segment_frame(p, cfg, sign)
        except Exception as e:  # noqa: BLE001  1 セグメントの失敗で全体を止めない。理由を残す
            rows.append({"segment": name, "error": repr(e)[:200]})
            continue
        lead = lead_series(df, tr, cfg)
        r = {"segment": name, "dongle": dg, "duration_s": float(df.t.iloc[-1] - df.t.iloc[0])}
        try:
            r.update(check_segment(df, lead))
            r.update(h3cb_segment(df, cfg))
        except Exception as e:  # noqa: BLE001
            r["error"] = repr(e)[:200]
        rows.append(r)
        brk = (df.v * 3.6 >= 2) & (df.GAS_PEDAL <= 0) & (df.BRAKE_PRESSED == 1)
        b = df[brk].assign(segment=name, regen_n=(-df.FDRVREAL[brk]).clip(lower=0))
        brake_rows.append(b[["segment", "v", "dvdt", "BRAKE_FORCE", "FDRVREAL", "regen_n", "BRAKE_PRESSURE", "BRAKE_POSITION"]])
        ccl_rows.append(df[["H3CB_B0_CCL", "H3CB_B1_CDL", "H3CB_B3_SOC", "H3CB_B4_TEMP1", "H3CB_B5_TEMP2"]].iloc[::50].assign(segment=name, dongle=dg))
    P = pd.DataFrame(rows)
    P.to_csv(out / "per_segment_vehicles.csv", index=False)
    BR = pd.concat(brake_rows, ignore_index=True)
    BR["vbin"] = pd.cut(BR.v * 3.6, [2, 10, 20, 40, 60, 200]).astype(str)
    tot = BR.BRAKE_FORCE + BR.regen_n
    BR["friction_share"] = np.where(tot > 200, BR.BRAKE_FORCE / tot.where(tot > 0), np.nan)
    blend = BR.groupby("vbin").agg(n=("v", "size"), friction_share_median=("friction_share", "median"),
                                   brake_force_median=("BRAKE_FORCE", "median"), regen_n_median=("regen_n", "median"),
                                   pressure_median=("BRAKE_PRESSURE", "median"), dvdt_median=("dvdt", "median")).reset_index()
    blend.to_csv(out / "brake_blending_by_speed.csv", index=False)
    CC = pd.concat(ccl_rows, ignore_index=True).dropna()
    CC.to_csv(out / "h3cb_samples.csv", index=False)

    # つながり (連続したセグメント)
    cont = []
    for run in runs:
        prev = None
        for name in run:
            p = seg_path(name)
            if p is None:
                prev = None
                continue
            df = decode_frame(read_rlog(p).can, {k: v for k, v in cfg["signals"].items() if k.startswith("H3CB")}, hz=cfg["check"]["grid_hz"])
            first, last = df.iloc[:20].median(numeric_only=True), df.iloc[-20:].median(numeric_only=True)
            if prev is not None:
                cont.append({"route": name.rsplit("/", 2)[0], "segment": name,
                             **{f"{k}_jump": float(first[k] - prev[k]) for k in first.index if k.startswith("H3CB")},
                             **{f"{k}_within": float(last[k] - first[k]) for k in first.index if k.startswith("H3CB")}})
            prev = last
    CT = pd.DataFrame(cont)
    CT.to_csv(out / "h3cb_continuity.csv", index=False)

    def med(c):
        return float(P[c].median()) if c in P and P[c].notna().any() else None

    def q(c, qq):
        return float(P[c].quantile(qq)) if c in P and P[c].notna().any() else None

    summ = {"config": a.config, "n_vehicle_segments": int(P.segment.nunique()), "n_errors": int(P.get("error", pd.Series()).notna().sum()),
            "n_runs": len(runs), "n_boundaries": int(len(CT)),
            "force_fit": {y: {k: [q(f"F_{y}_{k}", .25), med(f"F_{y}_{k}"), q(f"F_{y}_{k}", .75)] for k in ("m_from_fdrv_kg", "brake_over_fdrv", "r2", "resid_std", "c0")} for y in ("dvdt", "ax")},
            "signs": {k: med(k) for k in ("S_fdrv_median_coast_decel", "S_brakeforce_median_pressed", "S_brakeforce_frac_pos_not_pressed", "S_frac_B_gear")},
            "brake": {k: med(k) for k in ("B_corr_pressure_brakeforce", "B_corr_pressure_total")},
            "radar": {"frac_lead_when_moving": [q("R_frac_lead_when_moving", .25), med("R_frac_lead_when_moving"), q("R_frac_lead_when_moving", .75)],
                      "corr_rel_vs_dlong": med("R_corr_rel_vs_dlong"), "slope_dlong_on_rel": med("R_slope_dlong_on_rel"),
                      "n_segments_with_check": int(P.get("R_n", pd.Series()).notna().sum())},
            "h3cb": {k: [q(k, .05), med(k), q(k, .95)] for k in P.columns if k.startswith("H3CB") and (k.endswith("_min") or k.endswith("_max") or k.endswith("_changes_per_min"))},
            "h3cb_soc_vs_energy": {k: [q(k, .25), med(k), q(k, .75)] for k in ("H_soc_vs_E_spearman", "H_soc_up_when_E_gt_50kJ", "H_soc_down_when_E_lt_m100kJ")},
            "h3cb_soc_vs_energy_frac_positive_rho": float((P.H_soc_vs_E_spearman > 0).mean()) if "H_soc_vs_E_spearman" in P else None,
            "h3cb_continuity": {c: {"jump_abs_p50": float(CT[c].abs().median()), "jump_abs_p90": float(CT[c].abs().quantile(.9)),
                                    "within_abs_p50": float(CT[c.replace("_jump", "_within")].abs().median())} for c in CT.columns if c.endswith("_jump")} if len(CT) else {},
            "h3cb_ccl_relations_spearman": {"CCL_vs_SOC": float(sps.spearmanr(CC.H3CB_B0_CCL, CC.H3CB_B3_SOC).statistic),
                                            "CCL_vs_TEMP1": float(sps.spearmanr(CC.H3CB_B0_CCL, CC.H3CB_B4_TEMP1).statistic),
                                            "TEMP1_vs_TEMP2": float(sps.spearmanr(CC.H3CB_B4_TEMP1, CC.H3CB_B5_TEMP2).statistic),
                                            "n": int(len(CC))} if len(CC) > 30 else {},
            "brake_blending_by_speed": blend.round(3).to_dict("records")}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
