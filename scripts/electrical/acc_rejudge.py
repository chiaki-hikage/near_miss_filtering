#!/usr/bin/env python3
"""ACC の 4 場面 (r8 の 5190・12007・968・2112) を P3 と同じ処理で見直す (ユーザーの指定 2026-12-16)。

  uv run python scripts/electrical/acc_rejudge.py --config configs/electrical/additional_survey.yaml --out out/electrical/<run>

再利用 (変えていない):
- rlog → P1 の形式: additional_extract.process (P3 の acc16 と同じ)
- 図・先行車の確認: additional_detail.figure / lead_check
- ACC の分類の材料と自動の分類: additional_p3_final.part_acc16 (p3_final.acc16 の閾値)
- 危険度の根拠: additional_p3_final.part_risk と同じ 4 条件 (ここでは図の窓 ±8 s の値を直接計算する)
足したもの (判定はしない。材料の列):
- 上書きの確かめ: アクセルの区間の ACC の指令が解かれたか、実加速度が指令より大きいか
- 先行車の距離の跳びの中身: レーダーの全トラックで、跳びの後の物体が跳びの前どこにいたか (横の距離)
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from electrical import additional_extract as AX  # noqa: E402
from electrical import additional_p3_final as P3F  # noqa: E402
from electrical.additional_detail import lead_check, figure  # noqa: E402
from electrical.additional_lead_lat import tracks  # noqa: E402
from electrical.additional_screen import Seg, runs  # noqa: E402
from near_miss.io.rlog import load_schema  # noqa: E402

plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "sans-serif"]


class Ctx(P3F.Ctx):
    def __init__(self, cfg, out, sc):
        self.cfg = cfg; self.out = out; self.run = out; self.sc = sc
        self.hz = cfg["p2"]["grid_hz"]; self.mc = yaml.safe_load(open(REPO / cfg["lead_config"]))["metrics"]


def persist_basis(G, i0, i1, cfg):
    """図の窓の 0.5 s 続いた TTC・車間時間 (跳びの前後を除く) と、その時刻の車速。additional_detail.lead_check と同じ除き方"""
    lc = cfg["p3"]["lead_check"]; hz = cfg["p2"]["grid_hz"]; n = max(int(lc["persist_s"] * hz), 1); e = int(lc["jump_excl_s"] * hz)
    dd = G["lead_d"][i0:i1].copy(); tt = G["ttc"][i0:i1].copy(); sp = G["spd"][i0:i1]
    for j in np.flatnonzero(np.abs(np.diff(dd)) > lc["jump_m"]):
        dd[max(j - e, 0):j + e + 2] = np.nan; tt[max(j - e, 0):j + e + 2] = np.nan
    thw = np.where(sp > cfg["p2"]["moving_kmh"] / 3.6, dd / sp, np.nan)
    rt = pd.Series(tt).rolling(n, min_periods=n).max(); rh = pd.Series(thw).rolling(n, min_periods=n).max()
    kh = int(np.nanargmin(rh.to_numpy())) if rh.notna().any() else None
    return dict(ttc_persist=float(rt.min()), thw_persist=float(rh.min()),
                spd_at_thw=float(sp[kh] * 3.6) if kh is not None else np.nan)


def override_check(G, i_br, ev_i, cfg):
    o = cfg["acc_rejudge"]["override"]; hz = cfg["p2"]["grid_hz"]; gas_on = cfg["p3_final"]["gas_on"]
    e = i_br if i_br is not None else ev_i; a = max(e - int(o["win_pre_s"] * hz), 0)
    gas = np.nan_to_num(G["gas"][a:e]) > gas_on
    if not gas.any():
        return dict(gas_s=0.0)
    c = G["acc_cmd"][a:e][gas]; ax_ = G["ax"][a:e][gas]; ca = G["ca"][a:e][gas]
    return dict(gas_s=float(gas.sum() / hz), gas_last_before_brake_s=float((e - (a + np.flatnonzero(gas)[-1])) / hz),
                ca_during_gas=float(np.nanmean(ca)), cmd_med_during_gas=float(np.nanmedian(c)) if np.isfinite(c).any() else np.nan,
                cmd_released_frac=float(np.nanmean(c >= o["cmd_released"])) if np.isfinite(c).any() else np.nan,
                ax_minus_cmd_med=float(np.nanmedian(ax_ - c)) if np.isfinite(c).any() else np.nan)


def jump_tracks(T, G, i_br, ev_i, t0_scene, cfg, lead_cfg):
    """格子の先行車の距離の跳びごとに、跳びの後の物体 (最も近い車線内のトラック) の、跳びの前の横の距離"""
    c = cfg["acc_rejudge"]["cutin"]; lc = cfg["p3"]["lead_check"]; hz = cfg["p2"]["grid_hz"]; lane = lead_cfg["select_any"]["lane_half_width_m"]
    w0, w1 = c["track_window_s"]; ref = i_br if i_br is not None else ev_i
    a = int(max(ref + int(w0 * hz), 1)); b = int(min(ref + int(w1 * hz), G["g"].size - 1))
    d = G["lead_d"]; rows = []
    for j in range(a, b):
        if np.isfinite(d[j - 1]) and np.isfinite(d[j]) and abs(d[j] - d[j - 1]) > lc["jump_m"] or (np.isfinite(d[j]) != np.isfinite(d[j - 1])):
            tj = float(G["g"][j]); near = T[(T.t >= tj) & (T.t <= tj + 0.15) & (np.abs(T.lat) <= lane)]
            r = dict(t_rel_brake=float((j - ref) / hz), d_before=float(d[j - 1]), d_after=float(d[j]))
            if np.isfinite(d[j]) and len(near):
                k = near.iloc[(near.d - d[j]).abs().argsort()].iloc[0]; r.update(trk=int(k.trk), trk_d=float(k.d), trk_lat=float(k.lat))
                h = T[T.trk == k.trk]
                for s in c["lat_hist_s"]:
                    hh = h[(h.t >= tj - s - 0.1) & (h.t <= tj - s + 0.1)]
                    r[f"lat_{s:g}s_before"] = float(hh.lat.median()) if len(hh) else np.nan
                    r[f"d_{s:g}s_before"] = float(hh.d.median()) if len(hh) else np.nan
            if np.isfinite(d[j - 1]):   # 跳びの前の物体は、跳びの後も車線の中にいたか
                prev = T[(T.t >= tj - 0.15) & (T.t <= tj) & (np.abs(T.lat) <= lane)]
                if len(prev):
                    k = prev.iloc[(prev.d - d[j - 1]).abs().argsort()].iloc[0]; h = T[(T.trk == k.trk) & (T.t > tj) & (T.t <= tj + 1.0)]
                    r["prev_trk"] = int(k.trk); r["prev_lat_after_1s"] = float(h.lat.median()) if len(h) else np.nan
                    r["prev_d_after_1s"] = float(h.d.median()) if len(h) else np.nan
            rows.append(r)
    return rows


def track_fig(T, G, ref_t, row, path, lead_cfg, cfg):
    w0, w1 = cfg["acc_rejudge"]["cutin"]["track_window_s"]
    W = T[(T.t >= ref_t + w0) & (T.t <= ref_t + w1) & (T.d < 120)]
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for k, g in W.groupby("trk"):
        ax[0].plot(g.t - ref_t, g.d, ".", ms=3, label=f"trk {k}"); ax[1].plot(g.t - ref_t, g.lat, ".", ms=3)
    m = (G["g"] >= ref_t + w0) & (G["g"] <= ref_t + w1)
    ax[0].plot(G["g"][m] - ref_t, G["lead_d"][m], "k-", lw=1.2, label="選ばれた先行車")
    hw = lead_cfg["select_any"]["lane_half_width_m"]; ax[1].axhspan(-hw, hw, color="gray", alpha=0.15)
    ax[0].set_ylabel("距離 m"); ax[1].set_ylabel("横の距離 m"); ax[1].set_xlabel("運転者のブレーキの踏み始めからの秒"); ax[0].legend(fontsize=6, ncol=5)
    for x in ax:
        x.axvline(0, color="r", lw=0.8)
    fig.suptitle(f"{row['scene_id']} {row['key']} {row['seg']}  レーダーの全トラック (valid)", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    (out / "acc16").mkdir(parents=True); (out / "figs").mkdir()
    survey = yaml.safe_load(open(REPO / cfg["survey_config"])); LC = yaml.safe_load(open(REPO / cfg["lead_config"])); lead_cfg = LC["lead"]
    root = REPO / survey["sample"]["toyota_root"]; specs = AX.toyota_specs(cfg, survey); schema = load_schema()
    r8 = pd.read_csv(REPO / cfg["p2"]["acc_scenes"]["csv"], low_memory=False); r8 = r8.rename(columns={r8.columns[0]: "scene"}).set_index("scene")
    sc = []
    for num in cfg["acc_rejudge"]["scenes"]:
        q = r8.loc[num]; sid = f"R{num}"; seg = q.seg[:-2] if q.seg.endswith("/s") else q.seg   # r8 の seg の末尾の /s を除く (additional_detail と同じ)
        res = AX.process(seg, "TOYOTA", q.key, root, specs, cfg, LC, schema)
        if not isinstance(res, tuple):
            print(num, res); continue
        np.savez_compressed(out / "acc16" / f"{sid}.npz", **res[1])
        sc.append(dict(scene_id=sid, seg=seg, t=float(q.t0_from_seg_start), make="TOYOTA", key=q.key, src="acc16",
                       tags=f"ACC16:ACC の制動不足 {num}", judgment="(再評価)", controller=q.controller, v0_kmh=float(q.v0_kmh)))
    sc = pd.DataFrame(sc); C = Ctx(cfg, out, sc)
    D = P3F.part_acc16(C)                         # acc16_class.csv (P3 と同じ分類の材料)
    hz = C.hz; rows, jumps = [], []
    for r in sc.itertuples(index=False):
        S, G = C.grid(r); n = G["g"].size; ev = int(round(r.t * hz))
        x = D[D.scene_id == r.scene_id].iloc[0]
        i_br = int(round((r.t + x.t_brake) * hz)) if np.isfinite(x.t_brake) else None
        i0 = max(int((r.t - cfg["p3"]["pre_s"]) * hz), 0); i1 = min(int((r.t + cfg["p3"]["post_s"]) * hz), n)
        lk = lead_check(S, G, int(max(ev - 3 * hz, 0)), int(min(ev + 5 * hz, n)), cfg)
        pb = persist_basis(G, i0, i1, cfg)
        over = np.nan_to_num(G["a_req_L"][i0:i1]) > np.nan_to_num(G["acc_lim"][i0:i1], nan=9)
        over35 = np.nan_to_num(G["a_req_L"][i0:i1]) > 3.5
        f = cfg["p3_final"]["risk_basis"]
        b = dict(scene_id=r.scene_id, key=r.key, seg=r.seg, controller=r.controller, v0_kmh=r.v0_kmh, ttc_inst_min=lk.get("ttc_min"), **pb,
                 decel_max_fig=float(np.nanmax(G["dec"][i0:i1])), a_req_over_limit_s=float(over.sum() / hz), a_req_over_3p5_s=float(over35.sum() / hz))
        b["basis_thw"] = bool(np.isfinite(b["thw_persist"]) and b["thw_persist"] <= f["thw_max_s"] and b["spd_at_thw"] >= f["thw_min_kmh"])
        b["basis_decel"] = bool(b["decel_max_fig"] >= f["decel_min"])
        b["basis_ttc_persist"] = bool(np.isfinite(b["ttc_persist"]) and b["ttc_persist"] <= f["ttc_obj_max"])
        b["basis_areq"] = bool(b["a_req_over_limit_s"] > 0)
        b["n_basis_non_inst"] = int(b["basis_thw"] + b["basis_decel"] + b["basis_ttc_persist"] + b["basis_areq"])
        b.update({f"lead_{k}": v for k, v in lk.items() if k != "ttc_min"})
        b.update(override_check(G, i_br, ev, cfg))
        rows.append(b)
        figure(S, G, "TOYOTA", dict(scene_id=r.scene_id, key=r.key, seg=r.seg, t=r.t, tags=r.tags), out / "figs" / f"{r.scene_id}.png", cfg)
        s = AX.read(root / r.seg / "rlog.zst", load_schema()); t0 = float(min(s.t[0], s.P[0, 0] if len(s.P) else s.t[0]))
        T = tracks(s, lead_cfg["radar"][r.key], lead_cfg["track_fields"]); T["t"] = T.t - t0; T = T[T.valid > 0]
        for j in jump_tracks(T, G, i_br, ev, r.t, cfg, lead_cfg):
            jumps.append(dict(scene_id=r.scene_id, **j))
        track_fig(T, G, float(G["g"][i_br]) if i_br is not None else r.t, dict(scene_id=r.scene_id, key=r.key, seg=r.seg), out / "figs" / f"{r.scene_id}_tracks.png", lead_cfg, cfg)
    B = pd.DataFrame(rows); B.to_csv(out / "risk_override.csv", index=False)
    J = pd.DataFrame(jumps); J.to_csv(out / "lead_jumps.csv", index=False)
    pd.set_option("display.width", 250)
    print(B.round(2).T.to_string()); print(J.round(2).to_string())


if __name__ == "__main__":
    main()
