#!/usr/bin/env python3
"""r70 の 4 場面の追加の確かめ (physics-reviewer A 2026-12-16 の M1・M3・M5)。r70 の npz と lead_jumps.csv を読み、r70 に checks_*.csv を足す。

  uv run python scripts/electrical/acc_rejudge_checks.py --config configs/electrical/additional_survey.yaml --run out/electrical/20261216_r70_acc_rejudge

- M1: 先行車の減速 b から跳びの前後を除き、上限と継続を課して必要減速度を出し直す。b = 0 の値と、(d0, τ) の幅も並べる
- M3: 跳びの後の物体の横の距離を、自車の進路の座標 y ∓ d²·r/(2v) (r はヨーレート rad/s) に直す。レーダーの横とヨーレートの符号の向きの対応を確かめていないので、両方の符号 (y_path_p・y_path_m) を出す
- M5: アクセルの始まりの時点の必要減速度 (上書きの前に −3.5 を越えていたか)
式は physics-reviewer の示した areq_tau (headway.required_decel に応答の遅れ τ を足したもの。τ = 0 で同じ)
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from electrical.acc_rejudge import Ctx  # noqa: E402


def areq_tau(v_e, v_rel, d, b, d0, tau):
    with np.errstate(divide="ignore", invalid="ignore"):
        vL = v_e + v_rel; g = d - d0 - (-v_rel) * tau - 0.5 * b * tau ** 2; vL2 = np.maximum(vL - b * tau, 0); dv = v_e - vL2
        a1 = b + np.where(dv > 0, dv ** 2 / (2 * g), 0); a2 = v_e ** 2 / (2 * (g + vL2 ** 2 / (2 * np.maximum(b, 1e-3))))
        tm = np.where(dv > 0, 2 * g / dv, np.inf); ts = np.where(b > 0.05, vL2 / b, np.inf)
        a = np.where(b > 0.05, np.where((dv > 0) & (tm <= ts), a1, a2), np.where(dv > 0, dv ** 2 / (2 * g), 0))
    return np.where((g <= 0.5) | ~np.isfinite(d), np.nan, a)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--run", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); run = REPO / a.run; K = cfg["acc_rejudge_checks"]
    if (run / "checks_areq.csv").exists():
        raise SystemExit("checks_areq.csv が既にある")
    D = pd.read_csv(run / "acc16_class.csv"); J = pd.read_csv(run / "lead_jumps.csv")
    sc = pd.DataFrame([dict(scene_id=r.scene_id, src="acc16", make="TOYOTA", t=np.nan) for r in D.itertuples()])
    C = Ctx(cfg, run, sc); hz = C.hz; jm = cfg["p3"]["lead_check"]["jump_m"]
    r8 = pd.read_csv(REPO / cfg["p2"]["acc_scenes"]["csv"], low_memory=False); r8 = r8.rename(columns={r8.columns[0]: "scene"}).set_index("scene")
    rows, prow = [], []
    for x in D.itertuples(index=False):
        t_sc = float(r8.loc[x.r8_scene, "t0_from_seg_start"]); r = pd.Series(dict(scene_id=x.scene_id, src="acc16", make="TOYOTA", t=t_sc))
        S, G = C.grid(r); n = G["g"].size; ev = int(round(t_sc * hz))
        ib = int(round((t_sc + x.t_brake) * hz)) if np.isfinite(x.t_brake) else ev
        a0 = max(ib - int(5 * hz), 0)
        d = G["lead_d"]; b = np.clip(G["b_lead"].copy(), 0, K["b_cap"])
        e = int(K["jump_excl_s"] * hz)
        for j in np.flatnonzero(np.abs(np.diff(d)) > jm):
            b[max(j - e, 0):j + e + 2] = np.nan
        nb = max(int(K["b_persist_s"] * hz), 1)
        b = pd.Series(b).rolling(nb, center=True, min_periods=nb).min().to_numpy()
        res = dict(scene_id=x.scene_id, a_req_max_p3=x.a_req_max_before, t_need_p3=x.t_need)
        for d0, tau in [(d0, tau) for d0, tau in K["variants"]] + [("b0", 0.0)]:
            if d0 == "b0":
                A = areq_tau(G["spd"], G["lead_v"], d, np.zeros(n), 2.0, 0.0); lab = "b0_d2_t0"
            else:
                A = areq_tau(G["spd"], G["lead_v"], d, np.nan_to_num(b), d0, tau); lab = f"d{d0:g}_t{tau:g}"
            w = A[a0:ib]
            res[f"amax_{lab}"] = float(np.nanmax(w)) if np.isfinite(w).any() else np.nan
            k = np.flatnonzero(np.nan_to_num(w) > cfg["p3_final"]["acc16"]["need_on"])
            res[f"t_need_{lab}"] = float((a0 + k[0] - ev) / hz) if k.size else np.nan
            res[f"over35_s_{lab}"] = float(np.sum(np.nan_to_num(w) > 3.5) / hz)
            # M5: アクセルの始まりの時点
            gas = np.flatnonzero(np.nan_to_num(G["gas"][a0:ib]) > cfg["p3_final"]["gas_on"])
            if gas.size:
                ig = a0 + gas[0]; res["t_gas_on"] = float((ig - ev) / hz); res[f"a_at_gas_{lab}"] = float(A[ig]) if np.isfinite(A[ig]) else np.nan
                res["cmd_at_gas"] = float(G["acc_cmd"][ig])
        rows.append(res)
        # M3: 跳びの後の物体の横の距離を進路の座標に
        for jr in J[J.scene_id == x.scene_id].itertuples(index=False):
            if not np.isfinite(getattr(jr, "trk_lat", np.nan)):
                continue
            tj = (ib + jr.t_rel_brake * hz)
            for s_, lat, dd in [(0.0, jr.trk_lat, jr.trk_d), (0.5, jr._11, jr._12), (1.0, jr.lat_1s_before, jr.d_1s_before), (2.0, jr.lat_2s_before, jr.d_2s_before)]:
                i = int(round(tj - s_ * hz))
                if not (0 <= i < n) or not np.isfinite(lat):
                    continue
                v = G["spd"][i]; yaw = np.deg2rad(G["yaw"][i])
                prow.append(dict(scene_id=x.scene_id, t_rel_brake_jump=jr.t_rel_brake, s_before=s_, d=dd, lat_radar=lat, yaw_deg_s=float(G["yaw"][i]),
                                 v=float(v), y_path_p=float(lat - dd ** 2 * yaw / (2 * v)) if v > 1 else np.nan, y_path_m=float(lat + dd ** 2 * yaw / (2 * v)) if v > 1 else np.nan, far=bool(dd >= K["far_m"])))
    A_ = pd.DataFrame(rows); A_.to_csv(run / "checks_areq.csv", index=False)
    P = pd.DataFrame(prow); P.to_csv(run / "checks_path_lat.csv", index=False)
    pd.set_option("display.width", 250); print(A_.round(2).T.to_string()); print(P.round(2).to_string())


if __name__ == "__main__":
    main()
