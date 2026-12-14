"""P3 の結果の確認 (physics-reviewer 2026-12-11 の指摘 #1〜#10 への対応)。

A: TTC ≤ 1.5 s の場面のレーダーの物体 (トラックの枠を、距離の跳び・時間の切れで物体に分ける)。予測 (外挿) の点、物体の上の TTC・続いた TTC、
   横の変化と自車のヨーによる見かけの横のずれ d·Δψ、最小 TTC の後 1 s の自車の加速度の最小
B: VW の強いブレーキで落ち込みが比べる時刻の 95% 点を越えた全件の、落ち込みの時刻の前後の発電の電力の変化の符号
C: tres・VW の、作動の前後の落ち込みが 95% 点を越える割合の、車両ごとのまとまりのブートストラップの幅
D: ACC の 16 場面の、先行車の減速を入れた必要減速度の窓の最大 (acc_handover と同じ式)

  uv run python scripts/electrical/additional_p3_checks.py --config configs/electrical/additional_survey.yaml \
      --p1 out/electrical/20261211_r49_additional_p1_extract --p2 out/electrical/20261211_r50_additional_p2_screen --run out/electrical/20261211_r51_additional_p3_scenes
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from electrical.additional_screen import Seg, context_grid, hold  # noqa: E402
from near_miss import headway as H  # noqa: E402


def seg_file(r, P1, run, segs):
    return run / "acc16" / f"{r.scene_id}.npz" if r.src == "acc16" else P1 / segs.loc[r.seg, "file"]


def objects(W, ck):
    """トラックの枠を物体に分ける: 同じ枠で距離の跳び > jump_m か、間が gap_s を越えたら別の物体。"""
    W = W.sort_values(["trk", "t"]).copy()
    new = (W.trk != W.trk.shift()) | ((W.d - W.d.shift()).abs() > ck["jump_m"]) | ((W.t - W.t.shift()) > ck["gap_s"])
    W["obj"] = new.cumsum()
    # 予測の点: 横の距離と相対速度が前の点と同じ値のまま続く (pred_n 点以上)
    same = (W.lat == W.lat.shift()) & (W.vrel == W.vrel.shift()) & ~new
    run_id = (~same).cumsum()
    W["pred"] = same & (same.groupby(run_id).transform("sum") >= ck["pred_n"] - 1)
    return W


def check_a(sc, P1, run, segs, cfg):
    ck = cfg["p3"]["checks"]; hz = cfg["p2"]["grid_hz"]
    det = pd.read_csv(run / "lead_tracks_detail.csv")
    rows = []
    for r in sc[sc.scene_id.isin(det.scene_id.unique())].itertuples(index=False):
        W = objects(det[det.scene_id == r.scene_id], ck)
        tk = r.t_ttc_min
        near = W[(W.t - tk).abs() <= 0.15]
        near = near[near.lat.abs() <= ck["lane_half_m"]].sort_values("d")
        if near.empty:
            continue
        o = W[W.obj == near.obj.iloc[0]].sort_values("t")
        m = o[~o.pred]
        ttc = np.where(m.vrel < -0.1, m.d / -m.vrel, np.nan)
        n = max(int(ck["persist_s"] * 1 / max(np.median(np.diff(m.t)) if len(m) > 2 else 0.05, 1e-3)), 1)
        persist = float(pd.Series(ttc).rolling(n, min_periods=n).max().min()) if len(m) >= n else np.nan
        S = Seg(seg_file(r, P1, run, segs)); G = context_grid(S, r.make, cfg); g = G["g"]
        # 物体の最初の点からの自車のヨーの積分 (deg → rad)。見かけの横のずれ = d · Δψ (符号の向きは確かめていない。大きさで比べる)
        yaw = np.nan_to_num(G["yaw"], nan=0.0)
        a = int(np.clip(o.t.iloc[0] * hz, 0, g.size - 1)); b = int(np.clip(o.t.iloc[-1] * hz, 0, g.size - 1))
        dpsi = float(np.deg2rad(np.sum(yaw[a:b + 1]) / hz))
        i0 = int(np.clip(tk * hz, 0, g.size - 1)); i1 = min(i0 + int(hz), g.size)
        a_min = float(np.nanmin(-G["dec"][i0:i1])) if i1 > i0 else np.nan
        rows.append(dict(scene_id=r.scene_id, key=r.key, obj_t_first=float(o.t.iloc[0] - tk), obj_t_last=float(o.t.iloc[-1] - tk),
                         ends_at_ttc_min=float(o.t.iloc[-1] - tk <= 0.2), n_pts=len(o), n_pred=int(o.pred.sum()),
                         d_first=float(o.d.iloc[0]), lat_first=float(o.lat.iloc[0]), d_last=float(o.d.iloc[-1]), lat_last=float(o.lat.iloc[-1]),
                         d_last_meas=float(m.d.iloc[-1]) if len(m) else np.nan, lat_last_meas=float(m.lat.iloc[-1]) if len(m) else np.nan,
                         ttc_obj_min=float(np.nanmin(ttc)) if np.isfinite(ttc).any() else np.nan, ttc_obj_persist=persist,
                         areq_const_last=float(m.vrel.iloc[-1] ** 2 / (2 * m.d.iloc[-1])) if len(m) and m.vrel.iloc[-1] < 0 else np.nan,
                         dlat_abs=float(abs(o.lat.iloc[-1] - o.lat.iloc[0])), dpsi_deg=float(np.rad2deg(dpsi)),
                         yaw_shift_abs_m=float(abs(o.d.iloc[-1] * dpsi)), ego_ax_min_after_1s=a_min,
                         spd_kmh=float(G["spd"][i0] * 3.6)))
    return pd.DataFrame(rows)


def check_b(P1, P2, segs, cfg):
    ck = cfg["p3"]["checks"]
    a = pd.read_csv(P2 / "volt_act_scored.csv")
    a = a[(a.make == "VW") & (a.kind == "brake_bar") & (a.dip_gt_ctrl95 == 1)]
    rows = []
    for seg, g in a.groupby("seg"):
        S = Seg(P1 / segs.loc[seg, "file"])
        tt, p = S.sig("bem_p_gen")
        for r in g.itertuples(index=False):
            tm = r.t + r.t_min
            if not tt.size or not np.isfinite(tm):
                rows.append(dict(seg=seg, t=r.t, dip_mv=r.dip_mv, dp_w=np.nan)); continue
            pb = hold(tt, p, np.array([tm - ck["pgen_win_s"]]), 0.2)[0]; pa = hold(tt, p, np.array([tm + ck["pgen_win_s"]]), 0.2)[0]
            pbase = hold(tt, p, np.array([r.t - 1.0]), 0.2)[0]
            rows.append(dict(seg=seg, dongle=r.dongle, t=r.t, t_min=r.t_min, dip_mv=r.dip_mv, value=r.value, p_base=pbase, p_before=pb, p_after=pa, dp_w=pa - pb))
    d = pd.DataFrame(rows)
    thr = ck["pgen_step_w"]
    d["pgen_dir"] = np.select([d.dp_w <= -thr, d.dp_w >= thr, d.dp_w.abs() < thr], ["下がる (充電の終わりの形)", "上がる (負荷の増加の形)", "変化なし"], "欠け")
    return d


def check_c(P2, cfg):
    d = pd.read_csv(P2 / "volt_act_scored.csv")
    d = d[d.panda_type == "tres"]; d = d[d.moving == 1] if "moving" in d else d
    rng = np.random.default_rng(cfg["p3"]["checks"]["boot_seed"]); nb = cfg["p3"]["checks"]["boot_n"]
    rows = []
    for (mk, k), g in d.groupby(["make", "kind2"]):
        gs = [x.dip_gt_ctrl95.to_numpy() for _, x in g.groupby("dongle")]
        bs = [np.concatenate([gs[i] for i in rng.integers(0, len(gs), len(gs))]).mean() for _ in range(nb)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append(dict(make=mk, kind2=k, n=len(g), vehicles=len(gs), frac=g.dip_gt_ctrl95.mean(), ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def check_d(sc, P1, run, segs, cfg):
    mc = yaml.safe_load(open(REPO / cfg["lead_config"]))["metrics"]; hz = cfg["p2"]["grid_hz"]; n_s = int(round(mc["smooth_s"] * hz))
    rows = []
    for r in sc[sc.src == "acc16"].itertuples(index=False):
        S = Seg(seg_file(r, P1, run, segs)); G = context_grid(S, r.make, cfg)
        v, vr, d = G["spd"], G["lead_v"], G["lead_d"]
        b = H.lead_decel(v, vr, hz, n_s)
        a, a_c, _ = H.required_decel(v, vr, d, b, mc["d0_m"], mc["g_min_m"])
        i0 = max(int((r.t - 3) * hz), 0); i1 = min(int((r.t + 5) * hz), v.size)
        sl = slice(i0, i1)
        k = i0 + int(np.nanargmax(np.where(np.isfinite(a[sl]), a[sl], -1))) if np.isfinite(a[sl]).any() else None
        lim = H.acc_limit(v, **mc["acc_limit"]) if hasattr(H, "acc_limit") else np.full(v.size, np.nan)
        rows.append(dict(scene_id=r.scene_id, tags=r.tags, a_req_max=float(np.nanmax(a[sl])) if k is not None else np.nan,
                         a_req_const_max=float(np.nanmax(a_c[sl])) if np.isfinite(a_c[sl]).any() else np.nan,
                         t_a_req_max=float(G["g"][k] - r.t) if k is not None else np.nan, b_lead_at=float(b[k]) if k is not None else np.nan,
                         acc_limit_at=float(lim[k]) if k is not None else np.nan, acc_cmd_min=float(np.nanmin(G["acc_cmd"][sl])) if np.isfinite(G["acc_cmd"][sl]).any() else np.nan,
                         ego_decel_max=float(np.nanmax(G["dec"][sl])), ttc_persist_min=r.ttc_persist_min, thw_persist_min=r.thw_persist_min))
    return pd.DataFrame(rows)


def check_e(sc, P1, run, segs, cfg):
    """図の窓 (場面の前後 pre_s〜post_s) 全体の、0.5 s 続いた TTC・車間時間 (跳びの前後を除く)。AI の図の読みと CSV の値を合わせるため。"""
    lc = cfg["p3"]["lead_check"]; hz = cfg["p2"]["grid_hz"]; n = max(int(lc["persist_s"] * hz), 1); e = int(lc["jump_excl_s"] * hz)
    rows = []
    for r in sc[sc.make == "TOYOTA"].itertuples(index=False):
        S = Seg(seg_file(r, P1, run, segs)); G = context_grid(S, r.make, cfg)
        i0 = max(int((r.t - cfg["p3"]["pre_s"]) * hz), 0); i1 = min(int((r.t + cfg["p3"]["post_s"]) * hz), G["g"].size)
        d = G["lead_d"][i0:i1].copy(); tt = G["ttc"][i0:i1].copy(); sp = G["spd"][i0:i1]
        for j in np.flatnonzero(np.abs(np.diff(d)) > lc["jump_m"]):
            d[max(j - e, 0):j + e + 2] = np.nan; tt[max(j - e, 0):j + e + 2] = np.nan
        thw = np.where(sp > cfg["p2"]["moving_kmh"] / 3.6, d / sp, np.nan)
        rt = pd.Series(tt).rolling(n, min_periods=n).max(); rh = pd.Series(thw).rolling(n, min_periods=n).max()
        rows.append(dict(scene_id=r.scene_id, ttc_persist_fig=float(rt.min()), t_ttc_persist_fig=float(G["g"][i0 + int(rt.idxmin())] - r.t) if rt.notna().any() else np.nan,
                         thw_persist_fig=float(rh.min()), t_thw_persist_fig=float(G["g"][i0 + int(rh.idxmin())] - r.t) if rh.notna().any() else np.nan,
                         decel_max_fig=float(np.nanmax(G["dec"][i0:i1]))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    for k in ("config", "p1", "p2", "run"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); P1, P2, run = REPO / a.p1, REPO / a.p2, REPO / a.run
    segs = pd.read_csv(P1 / "segments.csv", low_memory=False).set_index("seg")
    sc = pd.read_csv(run / "scenes.csv")
    pd.set_option("display.width", 250)
    A = check_a(sc, P1, run, segs, cfg); A.to_csv(run / "check_a_lead_objects.csv", index=False); print(A.round(2).to_string())
    B = check_b(P1, P2, segs, cfg); B.to_csv(run / "check_b_vw_brake_pgen.csv", index=False)
    print(B.pgen_dir.value_counts(), B.dongle.nunique())
    C = check_c(P2, cfg); C.to_csv(run / "check_c_volt_boot.csv", index=False); print(C.round(4).to_string())
    E = check_e(sc, P1, run, segs, cfg); E.to_csv(run / "check_e_fig_window.csv", index=False)
    D = check_d(sc, P1, run, segs, cfg); D.to_csv(run / "check_d_acc16_areq.csv", index=False); print(D.drop(columns="tags").round(2).to_string())


if __name__ == "__main__":
    main()
