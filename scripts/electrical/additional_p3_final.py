"""P3 の最終確認 (ユーザーの指定 2026-12-11)。既存の P1 の時系列と P3 の判定だけを使う。

1. driver: §8.3 の候補 6 場面の操作の時系列 (0.5 s ごと) と、操作の区間ごとの接近の変化
2. s041: S041 の ACC の指令・運転者のペダル・実加速度 (車速の微分)・車間の 0.25 s ごとの表と図
3. steer: 操舵の対立と、対立の無い操舵 (同じ車両・車速・旋回、運転者も操舵している) の比べ
4. acc16: ACC の制動不足の 16 場面の分類の材料 (必要減速度・指令の時刻・上書き・追跡)
5. risk: 候補 21 場面の危険度の根拠 (短い TTC 以外の根拠があるか)

  uv run python scripts/electrical/additional_p3_final.py --config configs/electrical/additional_survey.yaml --part all --out out/electrical/<run>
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
from electrical.additional_screen import Seg, context_grid, runs  # noqa: E402
from near_miss import headway as H  # noqa: E402

plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "sans-serif"]


class Ctx:
    def __init__(self, cfg, out):
        self.cfg = cfg; self.out = out; f = cfg["p3_final"]
        self.run = REPO / f["p3_run"]; self.P1 = REPO / cfg["p3_final"].get("p1", "out/electrical/20261211_r49_additional_p1_extract")
        self.sc = pd.read_csv(self.run / "scenes_judged.csv")
        self.segs = pd.read_csv(self.P1 / "segments.csv", low_memory=False)
        self.segi = self.segs.set_index("seg")
        self.hz = cfg["p2"]["grid_hz"]
        mc = yaml.safe_load(open(REPO / cfg["lead_config"]))["metrics"]; self.mc = mc

    def grid(self, r):
        f = self.run / "acc16" / f"{r.scene_id}.npz" if r.src == "acc16" else self.P1 / self.segi.loc[r.seg, "file"]
        S = Seg(f); G = context_grid(S, r.make, self.cfg)
        n_s = int(round(self.mc["smooth_s"] * self.hz))
        b = H.lead_decel(G["spd"], G["lead_v"], self.hz, n_s)
        G["b_lead"] = b
        G["a_req_L"], _, _ = H.required_decel(G["spd"], G["lead_v"], G["lead_d"], b, self.mc["d0_m"], self.mc["g_min_m"])
        G["acc_lim"] = H.acc_limit(G["spd"], **self.mc["acc_limit"])
        G["thw"] = np.where(G["spd"] * 3.6 >= self.cfg["p2"]["moving_kmh"], G["lead_d"] / G["spd"], np.nan)
        G["ax"] = -G["dec"]
        return S, G


def row_at(G, i):
    k = ("spd", "ax", "acc_cmd", "ca", "gas", "brake", "lead_d", "lead_v", "thw", "ttc", "a_req_L", "b_lead", "acc_lim", "drv", "cmd", "rate", "blinker")
    r = {k_: float(G[k_][i]) if np.isfinite(G[k_][i]) else np.nan for k_ in k}
    r["spd"] *= 3.6
    return r


# ---------------------------------------------------------------- 1
def part_driver(C):
    f = C.cfg["p3_final"]; hz = C.hz; rows = []; seg_rows = []
    for r in C.sc[C.sc.scene_id.isin(f["driver_ids"])].itertuples(index=False):
        S, G = C.grid(r); g = G["g"]
        a, b = f["timeline_s"]
        for tt in np.arange(a, b + 1e-9, f["timeline_step_s"]):
            i = int(round((r.t + tt) * hz))
            if 0 <= i < g.size:
                rows.append(dict(scene_id=r.scene_id, t_rel=tt, **row_at(G, i)))
        # 操作の区間 (ブレーキ・アクセルの踏んでいる区間) ごとの、始まりと終わりの車間・相対速度・加速度
        i0 = max(int((r.t + a) * hz), 0); i1 = min(int((r.t + b) * hz), g.size)
        for kind, m in (("brake", np.nan_to_num(G["brake"]) > 0.5), ("gas", np.nan_to_num(G["gas"]) > f["gas_on"])):
            for s_, e_ in runs(m[i0:i1]):
                s, e = i0 + s_, i0 + e_ - 1
                seg_rows.append(dict(scene_id=r.scene_id, op=kind, t_on=float(g[s] - r.t), t_off=float(g[e] - r.t), dur=float((e - s + 1) / hz),
                                     d_on=G["lead_d"][s], d_off=G["lead_d"][e], vrel_on=G["lead_v"][s], vrel_off=G["lead_v"][e],
                                     thw_on=G["thw"][s], thw_off=G["thw"][e], spd_on=G["spd"][s] * 3.6, spd_off=G["spd"][e] * 3.6,
                                     ax_mean=float(np.nanmean(G["ax"][s:e + 1])), ax_min=float(np.nanmin(G["ax"][s:e + 1])),
                                     gas_max=float(np.nanmax(G["gas"][s:e + 1])), ca_on=G["ca"][s]))
    pd.DataFrame(rows).to_csv(C.out / "driver_timeline.csv", index=False)
    D = pd.DataFrame(seg_rows).sort_values(["scene_id", "t_on"]); D.to_csv(C.out / "driver_ops.csv", index=False)
    return D


# ---------------------------------------------------------------- 2
def part_s041(C):
    f = C.cfg["p3_final"]["s041"]; r = next(C.sc[C.sc.scene_id == f["id"]].itertuples(index=False)); hz = C.hz
    S, G = C.grid(r); g = G["g"]; a, b = f["window_s"]
    rows = []
    for tt in np.arange(a, b + 1e-9, f["step_s"]):
        i = int(round((r.t + tt) * hz))
        if 0 <= i < g.size:
            rows.append(dict(t_rel=tt, **row_at(G, i)))
    T = pd.DataFrame(rows); T.to_csv(C.out / "s041_table.csv", index=False)
    m = (g >= r.t + a) & (g <= r.t + b); x = g[m] - r.t
    fig, ax = plt.subplots(5, 1, figsize=(10, 11), sharex=True)
    ax[0].plot(x, G["spd"][m] * 3.6, "k", label="車速 km/h"); ax[0].plot(x, (G["spd"][m] + G["lead_v"][m]) * 3.6, "C0", label="先行車の車速 km/h (自車 + 相対速度)")
    ax[0].legend(fontsize=8)
    ax[1].plot(x, G["acc_cmd"][m], "C0", label="ACC の加速度の指令 m/s²"); ax[1].plot(x, G["ax"][m], "k", label="実加速度 (車速の微分) m/s²")
    ax[1].plot(x, -G["a_req_L"][m], "C3", lw=0.8, label="−必要減速度 (先行車の減速を入れる)"); ax[1].plot(x, -G["acc_lim"][m], "C3:", lw=0.8, label="−ACC の上限の目安")
    ax[1].axhline(0, color="gray", lw=0.5); ax[1].legend(fontsize=7, ncol=2)
    ax[2].plot(x, G["gas"][m], "C2", label="アクセル (0〜1)"); ax[2].plot(x, G["brake"][m], "C3", label="ブレーキの印"); ax[2].plot(x, G["ca"][m] * 0.9, "k--", lw=0.8, label="ACC 作動")
    ax[2].legend(fontsize=8)
    ax[3].plot(x, G["lead_d"][m], "C0", label="車間距離 m"); a3 = ax[3].twinx(); a3.plot(x, G["thw"][m], "C1", label="車間時間 s"); a3.plot(x, np.clip(G["ttc"][m], 0, 10), "C3", lw=0.8, label="TTC s (≤10)")
    ax[3].legend(loc="upper left", fontsize=8); a3.legend(loc="upper right", fontsize=8)
    ax[4].plot(x, G["drv"][m], "C1", label="運転者のトルク"); ax[4].plot(x, G["cmd"][m], "C0", label="操舵の指令"); a4 = ax[4].twinx(); a4.plot(x, G["blinker"][m], "C2", label="ウインカー")
    ax[4].legend(loc="upper left", fontsize=8); a4.legend(loc="upper right", fontsize=8)
    for a_ in ax:
        a_.axvline(0, color="r", lw=0.8); a_.grid(alpha=0.3)
    ax[-1].set_xlabel("場面の時刻からの秒"); fig.suptitle(f"S041 {r.key} {r.seg} t={r.t:.1f}s", fontsize=9)
    fig.tight_layout(); fig.savefig(C.out / "s041.png", dpi=90); plt.close(fig)
    return T


# ---------------------------------------------------------------- 3
def win_metrics(G, i0, i1, ip):
    sl = slice(i0, i1); ps = slice(i1, ip)
    drv = np.abs(G["drv"][sl]); yaw = np.abs(G["yaw"][sl])
    return dict(spd=float(np.nanmean(G["spd"][sl]) * 3.6), yaw_max=float(np.nanmax(yaw)), ay_max=float(np.nanmax(G["ay_abs"][sl])),
                drv_max=float(np.nanmax(drv)), drv_mean=float(np.nanmean(drv)), rate_max=float(np.nanmax(np.abs(G["rate"][sl]))),
                yaw_per_drv=float(np.nanmax(yaw) / max(np.nanmean(drv), 1.0)),
                post_rate_max=float(np.nanmax(np.abs(G["rate"][ps]))) if ip > i1 else np.nan,
                post_yaw_change=float(np.nanmax(np.abs(G["yaw"][ps] - G["yaw"][i1 - 1]))) if ip > i1 else np.nan)


def part_steer(C):
    sc_ = C.cfg["p3_final"]["steer_compare"]; cc = C.cfg["p2"]["conflict"]; hz = C.hz
    cf = pd.read_csv(REPO / "out/electrical/20261211_r50_additional_p2_screen/conflict_events_scored.csv")
    cf = cf[(cf.make == "TOYOTA") & (cf.dur_s >= sc_["min_dur_s"])]
    half = int(sc_["win_s"] * hz / 2); post = int(sc_["post_s"] * hz); step = int(sc_["ctrl_step_s"] * hz)
    E, K = [], []
    T = C.segs[(C.segs.status == "ok") & C.segs.dongle.isin(cf.dongle.unique())]
    for k_, s in enumerate(T.itertuples(index=False)):
        S = Seg(C.P1 / s.file); G = context_grid(S, "TOYOTA", C.cfg); n = G["g"].size
        req = np.nan_to_num(G["req"]) > 0.5; mov = G["spd"] * 3.6 >= C.cfg["p2"]["moving_kmh"]
        cmd, drv = np.nan_to_num(G["cmd"]), np.nan_to_num(G["drv"])
        opp = req & (np.abs(cmd) >= cc["steer_cmd_min"]) & (np.abs(drv) >= cc["drv_min"]) & (np.sign(cmd) != np.sign(drv))
        # 対立 (P2 の事象)
        for e in cf[cf.seg == s.seg].itertuples(index=False):
            c = int(round((e.t + e.t_end) / 2 * hz)); i0, i1 = max(c - half, 0), min(c + half, n)
            if i1 - i0 < half:
                continue
            E.append(dict(seg=s.seg, dongle=s.dongle, key=s.key, t=e.t, blinker=float(e.blinker_any > 0), dur_s=e.dur_s, **win_metrics(G, i0, i1, min(i1 + post, n))))
        # 比べる相手: 走行中の旋回 (|ヨーレート| の最大 ≥ yaw_min)、前後 1 s に逆向きが無い。
        # 種類: manual = 窓の間ずっと要求なし (手動の旋回)、assist = ずっと要求中 (支援の旋回、対立なし)
        oppx = np.convolve(opp.astype(float), np.ones(2 * half + 2 * int(hz)), mode="same") > 0
        yawa = np.abs(np.nan_to_num(G["yaw"]))
        for c in range(half, n - half - post, step):
            i0, i1 = c - half, c + half
            if not mov[i0:i1].all() or oppx[c] or yawa[i0:i1].max() < sc_["yaw_min"]:
                continue
            rf = req[i0:i1].mean()
            if 0 < rf < 1:
                continue
            K.append(dict(seg=s.seg, dongle=s.dongle, key=s.key, t=float(G["g"][c]), ctype="assist" if rf == 1 else "manual",
                          blinker=float(np.nanmax(np.nan_to_num(G["blinker"][i0:i1])) > 0), **win_metrics(G, i0, i1, i1 + post)))
        if k_ % 200 == 0:
            print(k_, len(T), len(E), len(K), flush=True)
    E, K = pd.DataFrame(E), pd.DataFrame(K)
    K.to_csv(C.out / "steer_ctrl_windows.csv", index=False)
    mets = ["drv_max", "drv_mean", "rate_max", "yaw_per_drv", "post_rate_max", "post_yaw_change"]
    out = []
    for ct in ("manual", "assist"):
        Kc = K[K.ctype == ct]; Kd = dict(tuple(Kc.groupby("dongle"))); Kk = dict(tuple(Kc.groupby("key")))
        for e in E.itertuples(index=False):
            def match(k):
                return k[((k.spd - e.spd).abs() <= sc_["spd_tol_kmh"]) & ((k.yaw_max - e.yaw_max).abs() <= sc_["yaw_tol_frac"] * max(e.yaw_max, 1.0)) & (k.blinker == e.blinker)]
            m = match(Kd[e.dongle]) if e.dongle in Kd else Kc.iloc[:0]; lvl = "same_vehicle"
            if len(m) < sc_["min_ctrl"]:
                m = match(Kk[e.key]) if e.key in Kk else Kc.iloc[:0]; lvl = "same_model"
            rr = dict(e._asdict(), ctype=ct, level=lvl, n_ctrl=len(m))
            if len(m) >= sc_["min_ctrl"]:
                for mt in mets:
                    v = getattr(e, mt)
                    rr[f"{mt}_ctrl_med"] = float(m[mt].median()); rr[f"{mt}_pct"] = float((m[mt] < v).mean() + 0.5 * (m[mt] == v).mean()) if np.isfinite(v) else np.nan
            out.append(rr)
    R = pd.DataFrame(out); R.to_csv(C.out / "steer_compare.csv", index=False)
    ok = R[R.n_ctrl >= sc_["min_ctrl"]]
    summ = []
    for (ct, bl), g in ok.groupby(["ctype", "blinker"]):
        for mt in mets:
            p = g[f"{mt}_pct"].dropna()
            summ.append(dict(ctype=ct, blinker=bl, metric=mt, n=len(p), vehicles=g.dongle.nunique(), same_vehicle=int((g.level == "same_vehicle").sum()),
                             pct_median=float(p.median()), frac_gt90=float((p > 0.9).mean()),
                             frac_lt10=float((p < 0.1).mean()), conflict_median=float(g[mt].median()), ctrl_median_of_medians=float(g[f"{mt}_ctrl_med"].median())))
    S = pd.DataFrame(summ); S.to_csv(C.out / "steer_compare_summary.csv", index=False)
    print(f"conflicts {len(E)}, compared {len(ok)}"); print(S.round(3).to_string())
    return S


# ---------------------------------------------------------------- 4
def part_acc16(C):
    f = C.cfg["p3_final"]["acc16"]; hz = C.hz
    r8 = pd.read_csv(REPO / C.cfg["p2"]["acc_scenes"]["csv"], low_memory=False); r8 = r8.rename(columns={r8.columns[0]: "scene"}).set_index("scene")
    rows = []
    for r in C.sc[C.sc.src == "acc16"].itertuples(index=False):
        num = int(str(r.tags).split("ACC の制動不足 ")[1].split()[0])
        S, G = C.grid(r); g = G["g"]; n = g.size
        i_ev = int(round(r.t * hz)); a = max(i_ev - int(f["pre_brake_s"] * hz), 0); b = min(i_ev + int(5 * hz), n)
        # 運転者のブレーキ: 場面の時刻 (r8 の解除・ブレーキの時刻) に最も近い踏み始め
        bm = np.nan_to_num(G["brake"][a:b]) > 0.5
        ons = np.array([a + s_ for s_, _ in runs(bm)], int)
        i_br = int(ons[np.argmin(np.abs(ons - i_ev))]) if ons.size else None
        if i_br is not None:
            a = max(i_br - int(f["pre_brake_s"] * hz), 0)
        e = i_br if i_br is not None else b
        need = np.flatnonzero(np.nan_to_num(G["a_req_L"][a:e]) > f["need_on"]); i_need = a + int(need[0]) if need.size else None
        strong = np.flatnonzero(np.nan_to_num(G["acc_cmd"][a:e], nan=0) <= f["cmd_strong"]); i_strong = a + int(strong[0]) if strong.size else None
        over = np.nan_to_num(G["a_req_L"][a:e]) > np.nan_to_num(G["acc_lim"][a:e], nan=9)
        gas = np.nan_to_num(G["gas"][a:e]) > C.cfg["p3_final"]["gas_on"]
        d = G["lead_d"][a:b]
        jumps = int(np.sum(np.abs(np.diff(d[np.isfinite(d)])) > C.cfg["p3"]["lead_check"]["jump_m"])) if np.isfinite(d).sum() > 1 else 0
        lead_first = np.flatnonzero(np.isfinite(G["lead_d"][a:e]))
        q = r8.loc[num] if num in r8.index else None
        rows.append(dict(scene_id=r.scene_id, r8_scene=num, judgment=r.judgment, spd_kmh=float(G["spd"][e - 1] * 3.6) if e > a else np.nan,
                         t_brake=float(g[i_br] - r.t) if i_br is not None else np.nan,
                         ca_at_brake=float(G["ca"][e - 1]) if e > a else np.nan,
                         t_need=float(g[i_need] - r.t) if i_need is not None else np.nan,
                         t_cmd_strong=float(g[i_strong] - r.t) if i_strong is not None else np.nan,
                         lag_s=float((i_strong - i_need) / hz) if (i_need is not None and i_strong is not None) else np.nan,
                         cmd_min_before=float(np.nanmin(G["acc_cmd"][a:e])) if e > a and np.isfinite(G["acc_cmd"][a:e]).any() else np.nan,
                         a_req_max_before=float(np.nanmax(G["a_req_L"][a:e])) if e > a and np.isfinite(G["a_req_L"][a:e]).any() else np.nan,
                         over_limit_s=float(over.sum() / hz), gas_before_s=float(gas.sum() / hz), gas_last_t=float(g[a + np.flatnonzero(gas)[-1]] - r.t) if gas.any() else np.nan,
                         lead_seen_s_before=float((e - (a + lead_first[0])) / hz) if lead_first.size else 0.0, lead_jumps=jumps,
                         r8_event=q["event_type"] if q is not None else None, r8_cause=q["cause"] if q is not None else None,
                         r8_gas=q["gas_concurrent"] if q is not None else None, r8_lead_jump=q["lead_jump_in_eval"] if q is not None else None))
    D = pd.DataFrame(rows)
    lim = -3.5 + f["limit_margin"]
    def cls(x):
        tags = []
        recent_gas = np.isfinite(x.gas_last_t) and (not np.isfinite(x.t_brake) or x.gas_last_t >= x.t_brake - f["override_recent_s"])
        if x.ca_at_brake < 0.5 and recent_gas:
            tags.append("運転者の上書き (ACC 不作動・アクセル)")
        elif recent_gas:
            tags.append("運転者の上書き (アクセル)")
        if x.cmd_min_before <= lim:
            tags.append("上限への到達")
        elif np.isfinite(x.cmd_min_before) and x.cmd_min_before > f["short_cmd"]:
            tags.append("指令の不足")
        if np.isfinite(x.lag_s) and x.lag_s > f["lag_s"]:
            tags.append("制動の開始の遅れ")
        if x.lead_jumps > 0 or x.lead_seen_s_before < 1.0:
            tags.append("先行車の認識・追跡 (跳び・遅い出現)")
        return " / ".join(tags) if tags else "判定不能"
    D["class_auto"] = D.apply(cls, axis=1)
    D.to_csv(C.out / "acc16_class.csv", index=False)
    pd.set_option("display.width", 250); print(D.drop(columns=["r8_event"]).round(2).to_string())
    return D


# ---------------------------------------------------------------- 5
def part_risk(C):
    f = C.cfg["p3_final"]["risk_basis"]
    e = pd.read_csv(C.run / "check_e_fig_window.csv"); a = pd.read_csv(C.run / "check_a_lead_objects.csv")
    x = C.sc[C.sc.judgment == "整合"].merge(e, on="scene_id", how="left", suffixes=("", "_e")).merge(a[["scene_id", "ttc_obj_persist"]], on="scene_id", how="left")
    rows = []
    for r in x.itertuples(index=False):
        S, G = C.grid(r); hz = C.hz
        i0 = max(int((r.t - C.cfg["p3"]["pre_s"]) * hz), 0); i1 = min(int((r.t + C.cfg["p3"]["post_s"]) * hz), G["g"].size)
        over = np.nan_to_num(G["a_req_L"][i0:i1]) > np.nan_to_num(G["acc_lim"][i0:i1], nan=9)
        spd_at_thw = float(G["spd"][min(i0 + int(round((r.t_thw_persist_fig + C.cfg["p3"]["pre_s"]) * hz)), i1 - 1)] * 3.6) if np.isfinite(r.t_thw_persist_fig) else np.nan
        b = dict(scene_id=r.scene_id, key=r.key, ttc_inst_min=r.ttc_min, ttc_persist_fig=r.ttc_persist_fig, ttc_obj_persist=r.ttc_obj_persist,
                 thw_persist_fig=r.thw_persist_fig, spd_at_thw=spd_at_thw, decel_max_fig=r.decel_max_fig, a_req_over_limit_s=float(over.sum() / hz))
        b["basis_thw"] = bool(np.isfinite(b["thw_persist_fig"]) and b["thw_persist_fig"] <= f["thw_max_s"] and spd_at_thw >= f["thw_min_kmh"])
        b["basis_decel"] = bool(b["decel_max_fig"] >= f["decel_min"])
        tp = b["ttc_obj_persist"] if np.isfinite(b["ttc_obj_persist"]) else b["ttc_persist_fig"]
        b["basis_ttc_persist"] = bool(np.isfinite(tp) and tp <= f["ttc_obj_max"])
        b["basis_areq"] = bool(b["a_req_over_limit_s"] > 0)
        b["n_basis_non_inst"] = int(b["basis_thw"] + b["basis_decel"] + b["basis_ttc_persist"] + b["basis_areq"])
        rows.append(b)
    R = pd.DataFrame(rows); R.to_csv(C.out / "risk_basis.csv", index=False)
    print(R.round(2).to_string())
    return R


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); ap.add_argument("--part", default="all")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out; out.mkdir(parents=True, exist_ok=True)
    C = Ctx(cfg, out)
    parts = ["driver", "s041", "acc16", "risk", "steer"] if a.part == "all" else a.part.split(",")
    for p in parts:
        print("==", p); globals()[f"part_{p}"](C)


if __name__ == "__main__":
    main()
