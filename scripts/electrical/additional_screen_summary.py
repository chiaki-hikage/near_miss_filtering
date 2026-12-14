"""電気・電子系の追加調査の P2 の集計: additional_screen.py の表から、項目ごとの抽出の件数、比べる時刻との比較、有望な候補、P3 で詳しく見る場面の案を出す。

  uv run python scripts/electrical/additional_screen_summary.py --config configs/electrical/additional_survey.yaml --p2 out/electrical/<P2 の run>
出力 (同じフォルダ): summary_*.csv、candidates_p3.csv (詳しく見る場面の案)、acc_scenes_16.csv、summary.md (数値の一覧)
比べる時刻は、同じ車両 (dongle)・同じ車速のビン・同じ制御の状態 (ACC・操舵の要求) が ctrl_min_n 以上あればそれ、無ければ
車種 × panda の型 × 車速のビン × 状態に広げる (physics-reviewer #13)。どの階層を使ったかを列に残す。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]


def mdt(df: pd.DataFrame, index: bool = False) -> str:
    """markdown の表 (tabulate を使わない)。"""
    d = df.reset_index() if index else df
    f = lambda x: f"{x:.3g}" if isinstance(x, (float, np.floating)) else str(x)  # noqa: E731
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(f(x) for x in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(lines)


def rd(p2: Path, name: str) -> pd.DataFrame:
    f = p2 / f"{name}.csv"
    try:
        return pd.read_csv(f, low_memory=False)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def bins(df, w):
    return (df["spd_kmh"] // w).clip(lower=0).astype("Int64")


def expected(ev: pd.DataFrame, ctrl: pd.DataFrame, col_ev: str, col_ctrl: str, state: list[str], cfg) -> pd.DataFrame:
    """事象ごとに、比べる時刻での同じ指標の割合 (期待値) と使った階層。"""
    p2 = cfg["p2"]; w = p2["speed_bin_kmh"]; nmin = p2["ctrl_min_n"]
    ev = ev.copy(); ctrl = ctrl.copy()
    ev["sb"] = bins(ev, w); ctrl["sb"] = bins(ctrl, w)
    for s in state:
        ev[s] = ev[s].fillna(-1).round(); ctrl[s] = ctrl[s].fillna(-1).round()
    c = ctrl[np.isfinite(ctrl[col_ctrl])]
    k1 = ["dongle", "sb"] + state; k2 = ["key", "panda_type", "sb"] + state
    g1 = c.groupby(k1)[col_ctrl].agg(["mean", "size"]).rename(columns={"mean": "p1", "size": "n1"}).reset_index()
    g2 = c.groupby(k2)[col_ctrl].agg(["mean", "size"]).rename(columns={"mean": "p2", "size": "n2"}).reset_index()
    ev = ev.merge(g1, on=k1, how="left").merge(g2, on=k2, how="left")
    use1 = ev["n1"].fillna(0) >= nmin
    ev["p_ctrl"] = np.where(use1, ev["p1"], np.where(ev["n2"].fillna(0) >= nmin, ev["p2"], np.nan))
    ev["ctrl_level"] = np.where(use1, "same_vehicle", np.where(ev["n2"].fillna(0) >= nmin, "model_panda", "none"))
    ev["obs"] = ev[col_ev]
    return ev


def compare(ev, name, col_ev, col_ctrl, ctrl, state, cfg, by=None):
    """観測の割合と、比べる時刻からの期待の割合 (事象の車速・状態の分布にそろえた値)。"""
    rows = []
    if ev.empty:
        return rows
    e = expected(ev, ctrl, col_ev, col_ctrl, state, cfg)
    groups = [("all", e)] if by is None else list(e.groupby(by))
    for gk, d in groups:
        d2 = d[np.isfinite(d["p_ctrl"]) & np.isfinite(d["obs"])]
        rows.append(dict(item=name, group=str(gk), n=len(d), n_compared=len(d2), obs_frac=float(d2["obs"].mean()) if len(d2) else np.nan,
                         exp_frac=float(d2["p_ctrl"].mean()) if len(d2) else np.nan,
                         ratio=float(d2["obs"].mean() / d2["p_ctrl"].mean()) if len(d2) and d2["p_ctrl"].mean() > 0 else np.nan,
                         same_vehicle=int((d2["ctrl_level"] == "same_vehicle").sum()), model_panda=int((d2["ctrl_level"] == "model_panda").sum()),
                         n_vehicles=int(d["dongle"].nunique())))
    return rows


def boot_ci(ev_df, obs, exp, n=500, seed=0):
    """車両の単位のブートストラップで、(観測の割合 − 期待の割合) の 95% 区間。"""
    rng = np.random.default_rng(seed)
    d = ev_df[np.isfinite(ev_df[exp]) & np.isfinite(ev_df[obs])]
    if d.empty:
        return np.nan, np.nan
    g = d.groupby("dongle")[[obs, exp]].agg(["sum", "count"])
    so, se, cnt = g[(obs, "sum")].to_numpy(), g[(exp, "sum")].to_numpy(), g[(obs, "count")].to_numpy()
    vals = []
    for _ in range(n):
        k = rng.integers(0, len(g), len(g))
        vals.append(so[k].sum() / cnt[k].sum() - se[k].sum() / cnt[k].sum())
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--p2", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); p2c = cfg["p2"]
    P = REPO / a.p2
    ctrl = rd(P, "ctrl_times")
    ctrl_mov = ctrl[ctrl.spd_kmh >= p2c["moving_kmh"]] if not ctrl.empty else ctrl
    md = ["# P2 の集計 (additional_screen_summary.py の自動の出力)", ""]
    cmp_rows, cand = [], []

    def add_cand(df, item, why, score_col, k, asc=False):
        if df.empty:
            return
        d = df.sort_values(score_col, ascending=asc).head(k)
        for r in d.itertuples(index=False):
            cand.append(dict(item=item, why=why, seg=r.seg, t=r.t, key=r.key, dongle=r.dongle, score_col=score_col,
                             score=getattr(r, score_col), spd_kmh=getattr(r, "spd_kmh", np.nan),
                             ttc_min=getattr(r, "sc_ttc_min", np.nan), decel_max=getattr(r, "sc_decel_max", np.nan),
                             ay_max=getattr(r, "sc_ay_max", np.nan)))

    # ---- §8.1
    bus = rd(P, "bus_events")
    md += ["## §8.1 バスの負荷 (0.1 s)", ""]
    if not bus.empty:
        bus["moving"] = bus.spd_kmh >= p2c["moving_kmh"]
        bus["edge"] = (bus.t < 1.0) | (bus.t > 58.5)   # 本の先頭・終わりの 1 s (記録の始まり・終わりの見かけ)。件数は残し、候補と比較から外す
        s = bus.groupby(["make", "src"]).agg(events=("t", "size"), edge=("edge", "sum"), segs=("seg", "nunique"), vehicles=("dongle", "nunique"),
                                             f_ratio=("flag_ratio", "sum"), f_util=("flag_util", "sum"), f_rise=("flag_rise", "sum"),
                                             dur_med=("dur_s", "median"), dur_max=("dur_s", "max"), util_max=("util_max", "max"),
                                             ratio_max=("ratio_max", "max")).reset_index()
        s.to_csv(P / "summary_bus.csv", index=False); md += [mdt(s), ""]
        for c in ("chg_ca", "chg_req", "chg_lka", "chg_op", "chg_brake"):
            cmp_rows += compare(bus[bus.moving & ~bus.edge], f"bus_{c}", c, c, ctrl_mov, ["ca"], cfg, by="src")
        bus["any_chg"] = bus[["chg_ca", "chg_req", "chg_lka", "chg_op", "chg_brake"]].max(axis=1)
        bus["sc_any"] = bus["sc_flag_any"]
        add_cand(bus[bus.moving & (bus.any_chg == 0) & ~bus.edge & (bus.src == 0)], "8.1", "車側のバス: 状態の変化で説明できない、走行中の負荷の増加 (比の上位)", "ratio_max", 5)
        add_cand(bus[bus.moving & ~bus.edge], "8.1", "使用率の上位 (走行中)", "util_max", 3)
    tx = rd(P, "bus_txlost")
    if not tx.empty:
        t = tx.groupby("panda_type").agg(rows=("lost", "size"), lost=("lost", "sum"), resets=("resets", "sum"), err=("err", "sum"),
                                         lost_with_err_bins=("lost_with_err", "sum"), frac_top10_med=("frac_lost_in_top10_load", "median"),
                                         spearman_med=("spearman", "median")).reset_index()
        t.to_csv(P / "summary_txlost.csv", index=False)
        md += ["totalTxLostCnt と負荷の同時性 (負荷の上位 10% の窓に入る割合。独立なら約 0.10)", "", mdt(t), ""]

    # ---- §8.2
    act = rd(P, "volt_act"); vct = rd(P, "volt_ctrl")
    md += ["## §8.2 電圧", ""]
    if not act.empty and not vct.empty:
        act = act[act.moving == 1]; vct = vct[vct.moving == 1]
        act["kind2"] = act.kind.str.replace(r"^simul_.*", "simul", regex=True)
        # 比べる時刻の落ち込みの分布 (panda の型ごと)。事象の落ち込みが比べる時刻の 95% 点を越える割合
        q95 = vct.groupby("panda_type").dip_mv.quantile(0.95).to_dict()
        act["dip_gt_ctrl95"] = (act.dip_mv > act.panda_type.map(q95)).astype(float)
        vct["dip_gt_ctrl95"] = (vct.dip_mv > vct.panda_type.map(q95)).astype(float)
        s = act.groupby(["make", "panda_type", "kind2"]).agg(n=("t", "size"), vehicles=("dongle", "nunique"), dip_med=("dip_mv", "median"),
                                                            dip_p95=("dip_mv", lambda x: x.quantile(0.95)), dip_max=("dip_mv", "max"),
                                                            frac_gt_ctrl95=("dip_gt_ctrl95", "mean")).reset_index()
        c = vct.groupby(["make", "panda_type"]).agg(n=("t", "size"), dip_med=("dip_mv", "median"), dip_p95=("dip_mv", lambda x: x.quantile(0.95)),
                                                   dip_max=("dip_mv", "max")).reset_index().assign(kind2="(比べる時刻)", frac_gt_ctrl95=0.05)
        s = pd.concat([s, c]).sort_values(["make", "panda_type", "kind2"])
        s.to_csv(P / "summary_voltage.csv", index=False); md += [mdt(s), ""]
        # 同じ車両の中で、作動の大きさの順位と落ち込みの順位の相関 (量と反応)
        dr = []
        for kd in ("eps_abs", "cmd_slope", "brake_force", "brake_force_slope", "brake_pos_slope", "drv_abs_vw", "brake_bar"):
            d = act[act.kind == kd].dropna(subset=["dip_mv", "value"])
            if len(d) < 30:
                continue
            d = d.assign(rv=d.groupby("dongle").value.rank(pct=True), rd=d.groupby("dongle").dip_mv.rank(pct=True))
            dr.append(dict(kind=kd, n=len(d), spearman_within_vehicle=float(d[["rv", "rd"]].corr(method="spearman").iloc[0, 1])))
        if dr:
            dr = pd.DataFrame(dr); dr.to_csv(P / "summary_voltage_dose.csv", index=False)
            md += ["作動の大きさと落ち込みの、車両の中の順位の相関", "", mdt(dr), ""]
        cmp_rows += compare(act.assign(spd_kmh=act.spd_kmh), "volt_dip_gt_ctrl95", "dip_gt_ctrl95", "dip_gt_ctrl95",
                            vct.assign(spd_kmh=vct.spd_kmh), ["ca"], cfg, by="kind2")
        # 同じ車両の比べる時刻の 95% 点 (20 時刻以上。無ければ panda の型の値) からの超過で順位を付ける (車両ごとに雑音が違う)
        vq = vct.groupby("dongle").dip_mv.agg(q95=lambda x: x.quantile(0.95), n="size")
        act = act.merge(vq, left_on="dongle", right_index=True, how="left")
        act["ref95"] = np.where(act.n.fillna(0) >= p2c["ctrl_min_n"], act.q95, act.panda_type.map(q95))
        act["dip_excess"] = act.dip_mv - act.ref95
        act.to_csv(P / "volt_act_scored.csv", index=False)
        add_cand(act[act.kind2 != "simul"], "8.2", "作動の前後の落ち込み (同じ車両の比べる時刻の 95% 点からの超過の上位)", "dip_excess", 5)
        add_cand(act[act.kind2 == "simul"], "8.2", "複数の作動が同時の場面の落ち込み (超過の上位)", "dip_excess", 3)
    sp = rd(P, "volt_spikes")
    if not sp.empty:
        sp["near_act_05"] = (sp.nearest_act_s <= 0.5).astype(float)
        sp["edge"] = (sp.t < 1.0) | (sp.t > 58.5)
        s = sp.groupby(["make", "panda_type"]).agg(spikes=("t", "size"), edge=("edge", "sum"), single=("single", "sum"), segs=("seg", "nunique"),
                                                  k_med=("k", "median"), dv_abs_max=("dv_prev", lambda x: x.abs().max()),
                                                  frac_near_act=("near_act_05", "mean")).reset_index()
        s.to_csv(P / "summary_spikes.csv", index=False)
        md += ["生のスパイク (隣どうしの差が頑健な σ の k 倍以上、または 1 標本の外れ)", "", mdt(s), ""]
        add_cand(sp[(sp.spd_kmh >= p2c["moving_kmh"]) & ~sp.edge], "8.2", "生のスパイクの上位 (k)", "k", 3)
    pg = rd(P, "vw_pgen"); pgs = rd(P, "vw_pgen_seg")
    if not pgs.empty:
        s = pd.DataFrame([dict(segs=len(pgs), p_med=pgs.p_med.median(), p_max=pgs.p_max.max(),
                               segs_engine_off=int((pgs.n_engine_off > 0).sum()), p_engine_off_med=pgs.p_med_engine_off.median(),
                               segs_ss_stop=int((pgs.n_ss_stop > 0).sum()), p_ss_stop_med=pgs.p_med_ss_stop.median(),
                               corr_p_v_med=pgs.corr_p_v.median())])
        s.to_csv(P / "summary_vw_pgen_seg.csv", index=False)
        md += ["VW の発電の電力 (BEM_P_Generator) の性質", "", mdt(s), ""]
    if not pg.empty:
        pg["combo"] = np.where(pg.dv_mv < -50, "P↑V↓", np.where(pg.dv_mv > 50, "P↑V↑", "P↑V≈"))
        s = pg.groupby("combo").agg(n=("t", "size"), vehicles=("dongle", "nunique"), dp_med=("dp_w", "median"), di_med=("di_a_approx", "median"),
                                    dv_med=("dv_mv", "median"), brake_frac=("brake", "mean"), dec_med=("dec", "median")).reset_index()
        s.to_csv(P / "summary_vw_pgen.csv", index=False)
        md += ["VW の発電の電力の急増 (電圧の変化の符号の組。電流は ΔP / V の概算で、負荷と充電を断定しない)", "", mdt(s), ""]
        add_cand(pg.assign(spd_kmh=pg.spd_kmh), "8.2", "VW の発電の電力の急増の上位", "dp_w", 3)

    # ---- §8.3
    dv = rd(P, "drv_events")
    md += ["## §8.3 運転者の操作の繰り返し", ""]
    if not dv.empty:
        dv["moving"] = dv.spd_kmh >= p2c["moving_kmh"]
        s = dv.groupby(["make", "kind"]).agg(events=("t", "size"), moving=("moving", "sum"), vehicles=("dongle", "nunique"),
                                             count_med=("count", "median"), sc_any=("sc_flag_any", "sum"), sc_ttc3=("sc_flag_ttc3", "sum"),
                                             sc_ttc15=("sc_flag_ttc15", "sum")).reset_index()
        s.to_csv(P / "summary_driver.csv", index=False); md += [mdt(s), ""]
        if "disengage_causes" in dv:
            cz = dv[dv.kind == "acc_engage_repeat"].disengage_causes.dropna().str.split(";").explode().value_counts()
            md += ["ACC の作動の繰り返しの、解除の原因の候補 (トヨタ)", "", mdt(cz.to_frame("n"), index=True), ""]
        cmp_rows += compare(dv[dv.moving], "driver_safety_any", "sc_flag_any", "sc_flag_any", ctrl_mov, ["ca"], cfg, by="kind")
        cmp_rows += compare(dv[dv.moving], "driver_ttc3", "sc_flag_ttc3", "sc_flag_ttc3", ctrl_mov, ["ca"], cfg, by="kind")
        d = dv[dv.moving & (dv.sc_flag_any == 1)].copy()
        d["sev"] = (-d.sc_ttc_min.fillna(99)).rank() + d.sc_decel_max.fillna(0).rank() + d.sc_ay_max.fillna(0).rank()
        for kd, dd in d.groupby("kind"):
            add_cand(dd, "8.3", f"{kd}: 安全の文脈を伴う (TTC・減速・横加速度の順位の和の上位)", "sev", 3)

    # ---- §8.4
    cf = rd(P, "conflict_events"); man = rd(P, "manual_base")
    md += ["## §8.4 ADAS と運転者の対立・反転", ""]
    if not cf.empty:
        cf["dur03"] = cf.dur_s >= 0.3
        cf["blk"] = cf.blinker_any.fillna(0) > 0   # 対立の ±1 s にウインカー (左・右) が点いた。欠測は「なし」に入る
        # 応答: 同じ車両の手動の操舵 (運転者のトルク ±50・車速 ±10 km/h) の舵角の速さの中での順位
        pct = []
        for r in cf.itertuples(index=False):
            m = man[(man.dongle == r.dongle) & (np.abs(man.drv_abs - min(r.drv_abs_max, 600)) <= 50) & (np.abs(man.spd_kmh - r.spd_kmh) <= 10)]
            lvl = "same_vehicle"
            if len(m) < p2c["ctrl_min_n"]:
                m = man[(man.key == r.key) & (np.abs(man.drv_abs - min(r.drv_abs_max, 600)) <= 50) & (np.abs(man.spd_kmh - r.spd_kmh) <= 10)]
                lvl = "model"
            pct.append((float((m.rate_drv_dir < r.rate_drv_dir_med).mean()) if len(m) >= p2c["ctrl_min_n"] else np.nan, lvl if len(m) >= p2c["ctrl_min_n"] else "none"))
        cf["resp_pct_vs_manual"] = [x[0] for x in pct]; cf["resp_level"] = [x[1] for x in pct]
        cf.to_csv(P / "conflict_events_scored.csv", index=False)
        s = cf.groupby(["make", "blk"]).agg(events=("t", "size"), dur03=("dur03", "sum"), vehicles=("dongle", "nunique"),
                                            limit_frac_med=("limit_frac", "median"), drv_max_med=("drv_abs_max", "median"),
                                            driver_wins_med=("driver_wins_frac", "median"), resp_pct_med=("resp_pct_vs_manual", "median"),
                                            resp_low10=("resp_pct_vs_manual", lambda x: int((x < 0.1).sum())),
                                            post_rev_ge2=("post_reversals_2s", lambda x: int((x >= 2).sum())), sc_any=("sc_flag_any", "sum"),
                                            sc_ttc3=("sc_flag_ttc3", "sum")).reset_index()
        s.to_csv(P / "summary_conflict.csv", index=False); md += ["同時の対立 (操舵、0.1 s 以上。blk はウインカー)", "", mdt(s), ""]
        cmp_rows += compare(cf, "conflict_safety_any", "sc_flag_any", "sc_flag_any", ctrl_mov, ["req"], cfg, by="blk")
        cft = cf.copy(); cft["sev"] = (1 - cft.resp_pct_vs_manual.fillna(0.5)).rank() + cft.post_yaw_dev_max.fillna(0).rank() + cft.drv_abs_max.rank() + cft.sc_ay_max.fillna(0).rank()
        add_cand(cft[~cft.blk], "8.4", "同時の対立 (ウインカーなし): 応答の低下・解除の後の挙動・トルク・横加速度の順位の和", "sev", 5)
        add_cand(cft[cft.blk], "8.4", "同時の対立 (ウインカーあり)", "sev", 2)
    rv = rd(P, "reversal_events")
    if not rv.empty:
        s = rv.groupby(["make", "axis", "adas_dir"]).agg(onsets=("t", "size"), reversed=("reversed", "sum"), vehicles=("dongle", "nunique"),
                                                         delay_med=("delay_s", "median"), sc_any=("sc_flag_any", "sum")).reset_index()
        s.to_csv(P / "summary_reversal.csv", index=False); md += ["時間方向の反転 (ADAS の操作の後 0.15〜3 s の運転者の逆向きの操作)", "", mdt(s), ""]
        st = rv[rv.axis == "steer"]
        if not st.empty and "c_steer_rev" in ctrl:
            c = ctrl_mov[(ctrl_mov.c_steer_quiet == 1) & (ctrl_mov.req.round() == 1)]
            cmp_rows += compare(st, "steer_reversal", "reversed", "c_steer_rev", c, [], cfg, by="make")
        lg = rv[rv.axis == "long"]
        if not lg.empty and "c_long_ok" in ctrl:
            c = ctrl_mov[(ctrl_mov.c_long_ok == 1) & (ctrl_mov.ca.round() == 1)]
            cmp_rows += compare(lg[lg.adas_dir > 0], "long_accel_then_brake", "reversed", "c_brake_after", c, [], cfg, by="make")
            cmp_rows += compare(lg[lg.adas_dir < 0], "long_decel_then_gas", "reversed", "c_gas_after", c, [], cfg, by="make")
        r2 = rv[rv.reversed == 1].copy()
        r2["sev"] = (-r2.sc_ttc_min.fillna(99)).rank() + r2.sc_decel_max.fillna(0).rank() + r2.sc_ay_max.fillna(0).rank()
        for ax, dd in r2.groupby("axis"):
            add_cand(dd, "8.4", f"時間方向の反転 ({ax}): 安全の文脈の順位の和", "sev", 4)
    rq = rd(P, "req_events")
    if not rq.empty:
        s = rq.groupby(["make", "kind"]).agg(events=("t", "size"), vehicles=("dongle", "nunique"), with_lka_fault=("lka_tmp_fault_2s", "sum"),
                                             rate_max_med=("rate_max", "median"), spd_med=("spd_kmh", "median"), sc_any=("sc_flag_any", "sum")).reset_index()
        s.to_csv(P / "summary_req.csv", index=False); md += ["操舵の要求の切れの繰り返し・LKA の一時的な故障", "", mdt(s), ""]
        add_cand(rq[rq.kind == "lka_tmp_fault"].assign(sev=rq.spd_kmh), "8.4", "LKA の一時的な故障 (車速の上位)", "sev", 3)
    spec = rd(P, "op_spec_seg")
    if not spec.empty:
        s = spec.groupby("key").agg(segs=("n", "size"), inc_max=("inc_max", "max"), dec_max=("dec_max", "max"),
                                    frac_inc_gt15=("frac_inc_gt15", "max"), frac_dec_gt25=("frac_dec_gt25", "max"),
                                    grew_outside_350_med=("frac_grew_outside_350", "median"), grew_outside_350_max=("frac_grew_outside_350", "max"),
                                    cmd_abs_max=("cmd_abs_max", "max")).reset_index()
        s.to_csv(P / "summary_op_spec.csv", index=False); md += ["openpilot の指令の制限 (データでの確認)", "", mdt(s), ""]

    # ---- §8.5
    s85 = rd(P, "sec85_seg")
    md += ["## §8.5", ""]
    if not s85.empty:
        r = dict(segs=len(s85))
        for c in ("vsc_m_rises", "abs_rises"):
            if c in s85:
                r[c] = int(s85[c].fillna(0).sum()); r[c + "_segs"] = int((s85[c].fillna(0) > 0).sum()); r[c + "_veh"] = int(s85[s85[c].fillna(0) > 0].dongle.nunique())
        md += [mdt(pd.DataFrame([r])), ""]
        if "vsc_m_on_frac" in s85:
            v = s85[s85.vsc_m_on_frac.fillna(0) > 0][["dongle", "key", "vsc_m_rises", "vsc_m_on_frac", "vsc_m_brake_frac", "vsc_m_dec_mean", "vsc_m_spd_mean"]]
            v.to_csv(P / "summary_fvscm.csv", index=False)
            md += ["FVSCM が 1 になった本", "", v.groupby(["dongle", "key"]).agg(segs=("vsc_m_rises", "size"), rises=("vsc_m_rises", "sum"),
                                                                                 on_frac=("vsc_m_on_frac", "mean"), brake_frac=("vsc_m_brake_frac", "mean"),
                                                                                 dec_mean=("vsc_m_dec_mean", "mean"), spd=("vsc_m_spd_mean", "mean")).reset_index().pipe(mdt), ""]

    # ---- ACC の制動不足の未評価 16 場面
    ac = cfg["p2"]["acc_scenes"]
    sc = pd.read_csv(REPO / ac["csv"], low_memory=False)
    sc = sc.rename(columns={sc.columns[0]: "scene"})
    u = sc[~sc.scene.isin(ac["evaluated"])]
    cols = [c for c in ["scene", "key", "seg", "controller", "cause", "v0_kmh", "ttc_min_eval", "over_max_eval", "a_req_max_eval", "reduced_margin", "ttc_critical", "brake_kind"] if c in sc]
    u[cols].to_csv(P / "acc_scenes_16.csv", index=False)
    md += ["## ACC の制動不足 24 場面のうち未評価の 16 場面 (P3 の詳しい評価に含める)", "", f"未評価 {len(u)} 場面 (評価済み {sc.scene.isin(ac['evaluated']).sum()})", "",
           mdt(u[cols]), ""]

    cmp = pd.DataFrame(cmp_rows); cmp.to_csv(P / "summary_compare.csv", index=False)
    md += ["## 比べる時刻との比較 (obs: 事象での割合、exp: 同じ車両・車速・状態の比べる時刻での割合)", "", mdt(cmp), ""]
    cd = pd.DataFrame(cand); cd.to_csv(P / "candidates_p3.csv", index=False)
    md += ["## P3 で詳しく見る場面の案", "", mdt(cd), ""]
    (P / "summary.md").write_text("\n".join(md))
    print("\n".join(md)[:3000])


if __name__ == "__main__":
    main()
