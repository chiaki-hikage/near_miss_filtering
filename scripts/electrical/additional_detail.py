"""電気・電子系の追加調査の P3: P2 の候補から詳しく見る場面を選び、時系列の図と自動の確認 (先行車の取り違え・追跡の切り替えなど) を出す。

  uv run python scripts/electrical/additional_detail.py --config configs/electrical/additional_survey.yaml \
      --p1 out/electrical/20261211_r49_additional_p1_extract --p2 out/electrical/20261211_r50_additional_p2_screen --out out/electrical/<run>
出力: scenes.csv (場面・タグ・自動の確認)、review_list.csv (スコアを伏せた確認用の一覧)、figs/<scene>.png、acc16/<n>.npz
ACC の制動不足の未評価 16 場面は標本の外なので、その 16 本だけ rlog を読む (additional_extract.process と同じ処理)。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from electrical.additional_screen import Seg, context_grid  # noqa: E402
from electrical import additional_extract as AX  # noqa: E402
from near_miss.io.rlog import load_schema  # noqa: E402

plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "sans-serif"]


def pick(df, n, col, asc=False):
    return df.sort_values(col, ascending=asc).head(n) if len(df) else df


def select(P2: Path, cfg) -> pd.DataFrame:
    c = cfg["p3"]; mv = cfg["p2"]["moving_kmh"]
    rows = []

    def add(df, item, tag):
        for r in df.itertuples(index=False):
            rows.append(dict(item=item, tag=tag, seg=r.seg, t=float(r.t), make=r.make, key=r.key, dongle=r.dongle, src="p1"))
    d = pd.read_csv(P2 / "drv_events.csv"); d = d[d.spd_kmh >= mv]
    add(d[d.sc_ttc_min <= c["driver"]["ttc_max"]], "8.3", "TTC≤3")
    d["sev"] = d.sc_decel_max.fillna(0).rank() + d.sc_ay_max.fillna(0).rank()
    for kd, g in d[d.sc_flag_any == 1].groupby(["make", "kind"]):
        if kd[1] in ("vw_button_repeat", "vw_updown_repeat"):
            continue
        add(pick(g, c["driver"]["top_per_kind"], "sev"), "8.3", f"{kd[1]} 上位")
    vb = d[d.kind.isin(["vw_button_repeat", "vw_updown_repeat"])].assign(sev2=lambda x: x["count"] + x.sc_ay_max.fillna(0))
    for kd, g in vb.groupby("kind"):
        add(pick(g, c["driver"]["vw_switch_top"], "sev2"), "8.3", f"{kd}")
    if c["driver"]["acc_unknown_all"]:
        add(d[(d.kind == "acc_engage_repeat") & d.disengage_causes.fillna("").str.contains("unknown")], "8.3", "ACC の作動の繰り返し (原因不明)")
    cf = pd.read_csv(P2 / "conflict_events_scored.csv"); cf = cf[cf.make == "TOYOTA"]
    cf["sev"] = (1 - cf.resp_pct_vs_manual.fillna(0.5)).rank() + cf.post_yaw_dev_max.fillna(0).rank() + cf.drv_abs_max.rank() + cf.sc_ay_max.fillna(0).rank()
    blk = cf.blinker_any.fillna(0) > 0
    add(pick(cf[~blk], c["conflict"]["no_blinker_top"], "sev"), "8.4", "同時の対立 (ウインカーなし)")
    add(pick(cf[blk], c["conflict"]["blinker_top"], "sev"), "8.4", "同時の対立 (ウインカーあり)")
    add(pick(cf[cf.released_after == 1], c["conflict"]["released_ay_top"], "sc_ay_max"), "8.4", "対立の後に要求が切れた")
    q = pd.read_csv(P2 / "req_events.csv")
    add(q[q.kind == "lka_tmp_fault"], "8.4", "LKA の一時的な故障")
    rv = pd.read_csv(P2 / "reversal_events.csv")
    st = rv[(rv.axis == "steer") & (rv.reversed == 1)].copy()
    st["sev"] = st.drv_opp_max.rank() + st.sc_ay_max.fillna(0).rank() + st.sc_decel_max.fillna(0).rank()
    add(pick(st, c["reversal"]["steer_top"], "sev"), "8.4", "時間方向の反転 (操舵)")
    lg = rv[(rv.axis == "long") & (rv.reversed == 1)]
    add(lg[(lg.adas_dir < 0) & (lg.sc_ttc_min <= c["reversal"]["long_decel_gas_ttc"])], "8.4", "ACC の減速の後のアクセル (TTC≤3)")
    if c["reversal"]["long_accel_brake_all"]:
        add(lg[(lg.adas_dir > 0) & (lg.make == "TOYOTA")], "8.4", "ACC の加速の後のブレーキ")
    xp = c["voltage"].get("exclude_panda", [])
    va = pd.read_csv(P2 / "volt_act_scored.csv"); va = va[~va.panda_type.isin(xp)]
    add(pick(va[(va.make == "VW") & va.kind.isin(["brake_bar", "simul_drv_abs_vw+brake_bar"])], c["voltage"]["vw_brake_top"], "dip_excess"), "8.2", "VW の強いブレーキの前後の落ち込み")
    add(pick(va[va.make == "TOYOTA"], c["voltage"]["toyota_dip_top"], "dip_excess"), "8.2", "トヨタの落ち込みの上位")
    pg = pd.read_csv(P2 / "vw_pgen.csv")
    add(pick(pg, c["voltage"]["pgen_top"], "dp_w"), "8.2", "VW の発電の電力の急増")
    sp = pd.read_csv(P2 / "volt_spikes.csv"); sp = sp[(sp.spd_kmh >= mv) & (sp.t >= 1) & (sp.t <= 58.5) & ~sp.panda_type.isin(xp)]
    add(pick(sp, c["voltage"]["spike_lowest"], "v", asc=True), "8.2", "スパイク: 走行中の最低電圧")
    add(pick(sp, c["voltage"]["spike_drop"], "dv_prev", asc=True), "8.2", "スパイク: 走行中の落ち込み幅")
    # ACC の 16 場面
    ac = cfg["p2"]["acc_scenes"]
    sc = pd.read_csv(REPO / ac["csv"], low_memory=False); sc = sc.rename(columns={sc.columns[0]: "scene"})
    for r in sc[~sc.scene.isin(ac["evaluated"])].itertuples(index=False):
        rows.append(dict(item="ACC16", tag=f"ACC の制動不足 {r.scene}", seg=r.seg[:-2] if r.seg.endswith("/s") else r.seg,
                         t=float(r.t0_from_seg_start), make="TOYOTA", key=r.key, dongle=r.seg.split("/")[0], src="acc16"))
    S = pd.DataFrame(rows).sort_values(["seg", "t"]).reset_index(drop=True)
    # 重なりをまとめる
    out = []
    for seg, g in S.groupby("seg", sort=False):
        cur = None
        for r in g.itertuples(index=False):
            if cur is not None and r.t - cur["t_last"] <= cfg["p3"]["dedup_s"]:
                cur["tags"].add(f"{r.item}:{r.tag}"); cur["t_last"] = r.t
                if r.src == "acc16":
                    cur["src"] = "acc16"
            else:
                if cur:
                    out.append(cur)
                cur = dict(seg=seg, t=r.t, t_last=r.t, make=r.make, key=r.key, dongle=r.dongle, src=r.src, tags={f"{r.item}:{r.tag}"})
        out.append(cur)
    o = pd.DataFrame(out)
    o["tags"] = o.tags.apply(lambda x: " / ".join(sorted(x)))
    o["items"] = o.tags.str.findall(r"(8\.\d|ACC16):").apply(lambda x: ",".join(sorted(set(x))))
    return o.reset_index(drop=True)


def lead_check(S: Seg, G, i0, i1, cfg):
    """先行車の取り違え・追跡の切り替え: 最小 TTC の時刻の前後の、トラック ID の変化・距離の跳びと、LEAD_INFO (ACC の ECU の先行車) の距離との差。"""
    lc = cfg["p3"]["lead_check"]; hz = cfg["p2"]["grid_hz"]
    ttc = G["ttc"][i0:i1]
    if not np.isfinite(ttc).any():
        return dict(ttc_min=np.nan)
    k = i0 + int(np.nanargmin(ttc)); w = int(lc["window_s"] * hz)
    a, b = max(k - w, 0), min(k + w + 1, G["g"].size)
    ids = G["lead_id"][a:b]; d = G["lead_d"][a:b]
    ok = np.isfinite(d)
    jumps = np.abs(np.diff(d[ok])) if ok.sum() > 1 else np.empty(0)
    r = dict(ttc_min=float(G["ttc"][k]), t_ttc_min=float(G["g"][k]), d_at=float(G["lead_d"][k]), vrel_at=float(G["lead_v"][k]),
             lead_id_changes=int(np.sum(np.diff(ids[np.isfinite(ids)]) != 0)), lead_jump_max=float(jumps.max()) if jumps.size else np.nan,
             lead_gap_frac=float(np.mean(~ok)))
    r["lead_jump_flag"] = float(bool(jumps.size) and jumps.max() > lc["jump_m"])
    # 続いた値: 跳びの前後を除き、persist_s の窓の最大の最小
    n = max(int(lc["persist_s"] * hz), 1); e = int(lc["jump_excl_s"] * hz)
    dd = G["lead_d"][i0:i1].copy(); tt_ = G["ttc"][i0:i1].copy(); sp = G["spd"][i0:i1]
    jj = np.flatnonzero(np.abs(np.diff(dd)) > lc["jump_m"])
    for j in jj:
        dd[max(j - e, 0):j + e + 2] = np.nan; tt_[max(j - e, 0):j + e + 2] = np.nan
    thw = np.where(sp > cfg["p2"]["moving_kmh"] / 3.6, dd / sp, np.nan)
    roll = lambda x: pd.Series(x).rolling(n, min_periods=n).max().min()  # noqa: E731
    r["ttc_persist_min"] = float(roll(tt_)); r["thw_persist_min"] = float(roll(thw)); r["n_jumps"] = int(jj.size)
    tk = G["g"][k]
    for nm in ("lead_info_d_cam", "lead_info_d_bus0"):
        tt, v = S.sig(nm)
        if tt.size:
            j = np.argmin(np.abs(tt - tk))
            if abs(tt[j] - tk) < 0.5:
                ok_ = 0 < v[j] < lc["leadinfo_invalid_m"]
                r["leadinfo_d_at"] = float(v[j]) if ok_ else np.nan; r["leadinfo_none"] = float(not ok_)
                r["leadinfo_minus_radar_m"] = float(v[j] - r["d_at"]) if ok_ else np.nan
                break
    return r


def figure(S: Seg, G, make, row, path, cfg):
    pre, post = cfg["p3"]["pre_s"], cfg["p3"]["post_s"]; t0 = row["t"]
    a, b = t0 - pre, t0 + post
    sl = lambda x: (x >= a) & (x <= b)  # noqa: E731
    g = G["g"]; m = sl(g); x = g[m] - t0
    fig, ax = plt.subplots(6, 1, figsize=(10, 12), sharex=True)
    ax[0].plot(x, G["spd"][m] * 3.6, "k", label="車速 km/h"); ax0 = ax[0].twinx(); ax0.plot(x, -G["dec"][m], "C1", label="dv/dt m/s²"); ax0.axhline(0, color="C1", lw=0.5)
    ax[0].legend(loc="upper left", fontsize=8); ax0.legend(loc="upper right", fontsize=8)
    ax[1].plot(x, G["lead_d"][m], "C0", label="先行車の距離 m (レーダーのトラック)")
    if make == "TOYOTA":
        for nm in ("lead_info_d_cam", "lead_info_d_bus0"):
            tt, v = S.sig(nm)
            if tt.size:
                mm = sl(tt); ax[1].plot(tt[mm] - t0, np.where((v[mm] > 0) & (v[mm] < cfg["p3"]["lead_check"]["leadinfo_invalid_m"]), v[mm], np.nan), "C2", lw=0.8, label="LEAD_INFO 距離 m")
    a1 = ax[1].twinx(); a1.plot(x, np.clip(G["ttc"][m], 0, 10), "C3", label="TTC s (≤10)"); a1.plot(x, G["lead_v"][m], "C4", lw=0.8, label="相対速度 m/s")
    ids = G["lead_id"][m]
    for j in np.flatnonzero(np.diff(ids) != 0):
        if np.isfinite(ids[j + 1]):
            ax[1].axvline(x[j + 1], color="gray", ls=":", lw=0.8)
    ax[1].legend(loc="upper left", fontsize=8); a1.legend(loc="upper right", fontsize=8)
    ax[2].plot(x, G["brake"][m], "C3", label="ブレーキの印"); ax[2].plot(x, G["gas"][m], "C2", label="アクセル (0〜1)")
    ax[2].plot(x, G["ca"][m] * 0.9, "k--", lw=0.8, label="ACC 作動")
    if make == "TOYOTA":
        tt, v = S.sig("brake_pos_550")
        if tt.size and np.nanmax(v) > 0:
            mm = sl(tt); ax[2].plot(tt[mm] - t0, v[mm] / max(np.nanmax(v), 1), "C3", lw=0.6, alpha=0.6, label="ペダルの変位 (相対)")
    else:
        tt, v = S.sig("brake_bar")
        if tt.size:
            mm = sl(tt); ax[2].plot(tt[mm] - t0, v[mm] / 100, "C3", lw=0.6, alpha=0.6, label="ブレーキ圧 /100 bar")
        for nm, cc in (("gra_cancel", "C5"), ("gra_main", "C6"), ("gra_set", "C7"), ("gra_resume", "C8"), ("gra_up", "C9"), ("gra_down", "C0")):
            tt, v = S.sig(nm)
            if tt.size and v.max() > 0:
                mm = sl(tt); ax[2].plot(tt[mm] - t0, v[mm] * 0.5, color=cc, lw=0.8, label=nm)
    a2 = ax[2].twinx(); a2.plot(x, G["acc_cmd"][m], "C0", label="ACC の加速度の指令 m/s²"); a2.legend(loc="upper right", fontsize=8)
    ax[2].legend(loc="upper left", fontsize=7, ncol=2)
    scale = cfg["p2"]["eps_scale"].get(row["key"], cfg["p2"]["eps_scale"]["default"]) / 100.0 if make == "TOYOTA" else 1.0
    ax[3].plot(x, G["drv"][m], "C1", label="運転者のトルク"); ax[3].plot(x, G["cmd"][m], "C0", label="操舵の指令 (openpilot)")
    if make == "TOYOTA":
        ax[3].plot(x, G["eps"][m] * scale, "C2", lw=0.8, label="EPS のトルク × scale")
    rq = G["req"][m]; ax[3].fill_between(x, ax[3].get_ylim()[0], ax[3].get_ylim()[1], where=rq > 0.5, color="C0", alpha=0.08, label="操舵の要求")
    ax[3].legend(loc="upper left", fontsize=8, ncol=2)
    ax[4].plot(x, G["rate"][m], "C0", label="舵角の速さ deg/s"); a4 = ax[4].twinx(); a4.plot(x, G["ay_abs"][m], "C3", label="|横加速度| m/s²"); a4.plot(x, G["yaw"][m], "C4", lw=0.8, label="ヨーレート deg/s")
    ax[4].legend(loc="upper left", fontsize=8); a4.legend(loc="upper right", fontsize=8)
    pt = S.d.get("p_t", np.empty(0)); pv = S.d.get("p_voltage", np.empty(0))
    mm = sl(pt); ax[5].plot(pt[mm] - t0, pv[mm] / 1000.0, "k.-", ms=3, lw=0.6, label="panda の電圧 V (0.1 s ごとの瞬時の値)")
    if make == "VW":
        tt, v = S.sig("bem_p_gen")
        if tt.size:
            m2 = sl(tt); a5 = ax[5].twinx(); a5.plot(tt[m2] - t0, v[m2], "C1", label="発電の電力 W"); a5.legend(loc="upper right", fontsize=8)
    ax[5].plot(x, np.where(G["blinker"][m] > 0, np.nanmin(pv[mm]) / 1000.0 if mm.any() else 12, np.nan), "C2|", label="ウインカー")
    ax[5].legend(loc="upper left", fontsize=8)
    for a_ in ax:
        a_.axvline(0, color="r", lw=0.8)
    ax[-1].set_xlabel("場面の時刻からの秒")
    fig.suptitle(f"{row['scene_id']}  {row['key']}  {row['seg']}  t={t0:.1f}s\n{row['tags']}", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--p1", required=True); ap.add_argument("--p2", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config))
    P1, P2, out = REPO / a.p1, REPO / a.p2, REPO / a.out
    (out / "figs").mkdir(parents=True, exist_ok=True); (out / "acc16").mkdir(exist_ok=True)
    sc = select(P2, cfg)
    # 前の実行の場面の番号を保つ (判定の記録と合わせるため)。新しい場面は続きの番号、消えた場面は dropped_scenes.csv に残す
    prev = out / "scenes.csv"
    if prev.exists():
        pv = pd.read_csv(prev)[["scene_id", "seg", "t", "tags"]]
        key_prev = {(r.seg, round(r.t, 3)): r.scene_id for r in pv.itertuples()}
        sc["scene_id"] = [key_prev.get((r.seg, round(r.t, 3))) for r in sc.itertuples()]
        nxt = int(pv.scene_id.str[1:].astype(int).max()) + 1
        for i in sc.index[sc.scene_id.isna()]:
            sc.loc[i, "scene_id"] = f"S{nxt:03d}"; nxt += 1
        gone = pv[~pv.scene_id.isin(sc.scene_id)]
        if len(gone):
            old = out / "dropped_scenes.csv"
            gone.assign(reason="dos の電圧は電池の電圧として読めない値 (0.13〜0.32 V) のため、電圧の場面から外した").to_csv(old, index=False)
    else:
        sc["scene_id"] = [f"S{i:03d}" for i in range(len(sc))]
    segs = pd.read_csv(P1 / "segments.csv", low_memory=False).set_index("seg")
    survey = yaml.safe_load(open(REPO / cfg["survey_config"])); lead_cfg = yaml.safe_load(open(REPO / cfg["lead_config"]))
    specs = AX.toyota_specs(cfg, survey); schema = None
    rows = []
    for r in sc.to_dict("records"):
        if r["src"] == "acc16":
            f = out / "acc16" / f"{r['scene_id']}.npz"
            if not f.exists():
                schema = schema or load_schema()
                res = AX.process(r["seg"], "TOYOTA", r["key"], REPO / survey["sample"]["toyota_root"], specs, cfg, lead_cfg, schema)
                if not isinstance(res, tuple):
                    r["status"] = res["status"]; rows.append(r); continue
                np.savez_compressed(f, **res[1])
        else:
            f = P1 / segs.loc[r["seg"], "file"]
        S = Seg(f); G = context_grid(S, r["make"], cfg)
        hz = cfg["p2"]["grid_hz"]; i0 = max(int((r["t"] - 3) * hz), 0); i1 = min(int((r["t"] + 5) * hz), G["g"].size)
        r.update(lead_check(S, G, i0, i1, cfg))
        r["spd_kmh"] = float(np.nanmean(G["spd"][i0:i1]) * 3.6)
        figure(S, G, r["make"], r, out / "figs" / f"{r['scene_id']}.png", cfg)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "scenes.csv", index=False)
    df[["scene_id", "key", "seg", "t", "tags"]].to_csv(out / "review_list.csv", index=False)
    print(df.groupby("items").size()); print(len(df))


if __name__ == "__main__":
    main()
