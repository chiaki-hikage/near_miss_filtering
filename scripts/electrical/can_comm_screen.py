#!/usr/bin/env python3
"""CAN の通信の限界・異常の波及の調査: 段階の印を 0.1 s の格子で作り、エピソードにまとめ、段階・機構のラベル・競合する説明・
乱数の時刻との比べを出す (docs/electrical_can_comm.md §3。physics-reviewer A 2026-12-15 の要対応 #1〜#5・#13 を反映)。rlog は読まない。

  uv run python scripts/electrical/can_comm_screen.py --config configs/electrical/can_comm_survey.yaml --out out/electrical/<run>

段階 (0.1 s の格子 = pandaStates の間):
  L0a ホスト (記録) の側: 記録の途切れの間も panda の受信の計数が増えている / 受信の計数 − 記録の数の 1 s の和 / USB・SPI のバッファのあふれ
  L0b panda の側 (経路の中。外さない = 現象 F): 計数が戻る (panda の再起動)、CAN コアのリセット、普段流れているバスで受信 0、心拍の喪失
  L1  負荷: 物理の区間ごとの使用率 (区間 0 = src 0 + 128、区間 2 = src 2 + 130、バス 1 = src 1 + 129。ビットの下限) が車両の 99.9% 点以上かつ本の中央値の 1.3 倍以上
  L1e エラー: panda の検出したエラーの増加・バスオフ・TEC/REC > 0・エラーパッシブ。最後のエラーの種類を残す
  L2  欠け: 周期送信の ID の間隔 ≥ k × 周期 (k = 3・5・10 を別々に)。記録の途切れの重なりを除く。転送の対 (0↔130、2↔128) を同じメッセージとして、
      「送り手の側の欠け」(元のバスで欠ける) と「転送の欠け」(元は流れていて写しだけ欠ける) に分ける。同時に始まり同じ長さで欠けた ID は 1 つの束 (送り手の単位)
  L4  制御: トヨタ LKA の一時的な故障・ACC の故障・クルーズの解除・openpilot の操舵の要求の停止。VW HCA の故障・拒否、ACC の故障・解除、TSK の故障
ラベル (並べて持つ。原因とは書かない):
  spread         独立の束が 2 つ以上、または 2 つ以上の物理の区間に欠け
  common_cause   2 つ以上のバスで同時にエラー、または L0b とエラーが同時 (装置・ハーネス・電源の共通原因と整合)
  loss_to_error  ACK のエラーが最後の種類で TEC が増える、またはバスが沈黙した区間のエラー (相手の消失 → エラーと整合)
  l2_then_l4     L4 が最初の L2 の −0.1〜+3 s (順序を条件にするのは L2→L4 だけ)
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml

REPO = Path(__file__).resolve().parents[2]
ACK = 3
SEG_OF = {0: 0, 128: 0, 1: 1, 129: 1, 2: 2, 130: 2}       # src → 物理の区間
COPY = {130: 0, 128: 2}                                    # 写しの src → 元の src (130 = 車側の受信を panda がカメラ側へ、128 = カメラ側を車側へ + openpilot の送信)


def onsets(t, v, pred):
    if t is None or len(t) < 2:
        return np.empty(0)
    m = pred(v); return t[1:][m[1:] & ~m[:-1]]


def l4_events(z, make, C):
    g = lambda k: (z[f"s_{k}_t"].astype(float), z[f"s_{k}_v"].astype(float)) if f"s_{k}_t" in z.files and len(z[f"s_{k}_t"]) else (None, None)
    ev = []
    if make == "TOYOTA":
        t, v = g("lka_state"); ev += [(x, "lka_tmp_fault") for x in onsets(t, v, lambda a: np.isin(a, C["toyota_lka_fault"]))]
        t, v = g("acc_faulted"); ev += [(x, "acc_faulted") for x in onsets(t, v, lambda a: a > 0.5)]
        t, v = g("cruise_active"); ev += [(x, "cruise_off") for x in onsets(t, v, lambda a: a < 0.5)]
        t, v = g("steer_req_tx"); ev += [(x, "op_steer_req_off") for x in onsets(t, v, lambda a: a < 0.5)]
    else:
        t, v = g("hca_status"); ev += [(x, "hca_fault_rej") for x in onsets(t, v, lambda a: np.isin(a, C["vw_hca_fault"]))]
        t, v = g("acc_status_2")
        ev += [(x, "acc_fault") for x in onsets(t, v, lambda a: np.isin(a, C["vw_acc_fault"]))]
        ev += [(x, "acc_off") for x in onsets(t, v, lambda a: ~np.isin(a, C["vw_acc_active"]))]
        t, v = g("tsk_status"); ev += [(x, "tsk_fault") for x in onsets(t, v, lambda a: np.isin(a, C["vw_tsk_fault"]))]
    return ev


def interp(z, k, tq):
    if f"s_{k}_t" not in z.files or not len(z[f"s_{k}_t"]):
        return np.full(len(tq), np.nan)
    return np.interp(tq, z[f"s_{k}_t"].astype(float), z[f"s_{k}_v"].astype(float), left=np.nan, right=np.nan)


def bins_for_segment(z1, z2, harness, C):
    pt = z1["p_t"].astype(float); nb = len(pt) - 1
    if nb < 5:
        return None
    dt = np.diff(pt)
    cmap = {0: 2, 1: 1, 2: 0} if harness == "flipped" else {0: 0, 1: 1, 2: 2}      # canState の番号 → src (r30・r32)
    D = pd.DataFrame(dict(t0=pt[:-1], t1=pt[1:], dt=dt))
    bits = lambda s: z1[f"b_bitmin_{s}"].astype(float)[:nb] if f"b_bitmin_{s}" in z1.files else np.zeros(nb)
    nfr = lambda s: z1[f"b_n_{s}"].astype(float)[:nb] if f"b_n_{s}" in z1.files else np.zeros(nb)
    for s, tx in [(0, 128), (1, 129), (2, 130)]:
        D[f"util{s}"] = (bits(s) + bits(tx)) / (dt * C["bitrate"])       # 物理の区間の使用率 (受信 + panda の送信)
        D[f"utilrx{s}"] = bits(s) / (dt * C["bitrate"])
    P = pd.DataFrame(z2["px"].astype(float), columns=z2["px_cols"]) if "px" in z2.files else None
    if P is not None:
        idx = np.clip(np.searchsorted(P.t.to_numpy(), pt[1:] - 0.02), 0, len(P) - 1)
    reboot = np.zeros(nb, bool)
    for c, s in cmap.items():
        raw = z1[f"p_c{c}_totalRxCnt"].astype(float); rx = np.diff(raw)
        reboot |= rx < 0
        D[f"rx{s}"] = np.clip(rx, 0, None)
        D[f"rxdiff{s}"] = pd.Series(np.clip(rx, 0, None) - nfr(s)).rolling(C["rxdiff_win"], center=True, min_periods=1).sum().to_numpy()
        for f, nm in [("totalErrorCnt", "err"), ("busOffCnt", "boff"), ("canCoreResetCnt", "reset")]:
            D[f"{nm}{s}"] = np.clip(np.diff(z1[f"p_c{c}_{f}"].astype(float)), 0, None)
        D[f"tec{s}"] = z1[f"p_c{c}_transmitErrorCnt"].astype(float)[1:]
        D[f"rec{s}"] = z1[f"p_c{c}_receiveErrorCnt"].astype(float)[1:]
        if P is not None:
            D[f"lerr{s}"] = P[f"c{c}_lastStoredError"].to_numpy()[idx]
            D[f"state_bad{s}"] = (P[f"c{c}_busOff"].to_numpy()[idx] + P[f"c{c}_errorPassive"].to_numpy()[idx]) > 0
        else:
            D[f"lerr{s}"] = -1; D[f"state_bad{s}"] = False
        med = np.median(D[f"rx{s}"])
        D[f"rxstop{s}"] = (D[f"rx{s}"] == 0) & (med >= C["rxstop_min_med"])
    D["reboot"] = reboot
    if P is not None:
        for f in ["spiErrorCount", "rxBufferOverflow", "txBufferOverflow"]:
            v = P[f].to_numpy(); D[f"d_{f}"] = np.clip(np.diff(v[np.r_[max(idx[0] - 1, 0), idx]]), 0, None)
        D["hb_lost"] = P.heartbeatLost.to_numpy()[idx] > 0
    else:
        D["d_spiErrorCount"] = D["d_rxBufferOverflow"] = D["d_txBufferOverflow"] = 0; D["hb_lost"] = False
    lg_t, lg_d = z2["lg_t"].astype(float), z2["lg_dur"].astype(float)
    ov = np.zeros(nb)
    for a_, d_ in zip(lg_t, lg_d):
        ov += np.clip(np.minimum(pt[1:], a_ + d_) - np.maximum(pt[:-1], a_), 0, None)
    D["lg_overlap"] = ov
    return D


def gaps_for_segment(z2, C):
    E = C["gap"]
    I = pd.DataFrame(z2["ids"].astype(float), columns=z2["ids_cols"])
    G = pd.DataFrame(z2["gaps"].astype(float), columns=z2["gaps_cols"])
    if not len(G):
        return G
    G = G.join(I.set_index(["src", "addr"])[["band"]], on=["src", "addr"])
    G = G[(G.band >= E["band_min"]) & (G.period <= E["period_max_s"]) & G.src.isin(list(SEG_OF))].copy()
    G["k"] = G.dur / G.period
    G["recorder"] = G.logging_overlap_s >= 0.5 * (G.dur - G.period)
    G["bus_silent"] = G.n_same_src == 0
    G = G[~G.recorder].copy()
    # 転送の対: 写し (130・128) の欠けに、元 (0・2) の同じ ID の重なる欠けがあるか
    G["kind"] = "source"
    have = {(int(s), int(a)) for s, a in zip(I.src, I.addr)}
    for i, g in G[G.src.isin(list(COPY))].iterrows():
        o = COPY[int(g.src)]
        if (o, int(g.addr)) not in have:
            G.at[i, "kind"] = "op_tx"                      # 元に無い ID (openpilot 自身の送信)
            continue
        m = G[(G.src == o) & (G.addr == g.addr) & (G.t < g.t + g.dur) & (G.t + G.dur > g.t)]
        G.at[i, "kind"] = "copy_of_source" if len(m) else "forward_loss"
    G["seg_phys"] = G.src.map(SEG_OF)
    return G


def bundles(g, tol):
    """同時に始まり同じ長さで欠けた ID を 1 つの束にまとめる (送り手・転送の向きの単位)。写しの欠けは元の束に含める"""
    g = g[g.kind != "copy_of_source"].sort_values("t")
    out = []
    for r in g.itertuples():
        for b in out:
            if abs(b["t"] - r.t) <= tol and abs(b["dur"] - r.dur) <= max(tol, 0.2 * r.dur) and b["kind"] == r.kind:
                b["ids"].append((int(r.src), int(r.addr))); b["segs"].add(int(r.seg_phys)); break
        else:
            out.append(dict(t=r.t, dur=r.dur, kind=r.kind, ids=[(int(r.src), int(r.addr))], segs={int(r.seg_phys)}))
    return out


def load_cfg(path):
    sys.path.insert(0, str(REPO / "scripts"))
    from electrical.can_comm_extract import load_cfg as _l  # noqa: E402  base_config を土台にした設定 (全量)
    return _l(path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); cfg = load_cfg(REPO / a.config); C = cfg["screen"]
    out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    p1 = REPO / cfg["p1_dir"]; p59 = REPO / C["extract_dir"]
    S1 = pd.read_csv(p1 / "segments.csv"); S2 = pd.read_csv(p59 / "segments.csv")
    S = S1[S1.status == "ok"].merge(S2[S2.status.isin(["ok", "ok_prev"])][["seg", "file"]].rename(columns={"file": "file59"}), on="seg")
    if a.limit:
        S = S.head(a.limit)
    if C.get("counter_source") == "extract":   # 全量: 通信の抽出の npz のカウンタの事象 (r27 と同じ定義、間引きなし)
        r27g = None
    else:
        r27 = pd.read_csv(REPO / C["r27_events"], usecols=["kind", "t", "seg", "src", "addr"], low_memory=False)
        r27 = r27[r27.kind.isin(C["r27_kinds"])]; r27g = dict(tuple(r27.groupby("seg")))
    allD, allG, allL4 = [], [], []
    for r in S.itertuples(index=False):
        z1 = np.load(p1 / r.file); z2 = np.load(p59 / r.file59)
        D = bins_for_segment(z1, z2, r.harness, C)
        if D is None:
            continue
        mid = (D.t0 + D.t1).to_numpy() / 2
        D["spd"] = interp(z1, "speed_kmh", mid)
        op = interp(z1, "steer_req_tx", mid) if r.make == "TOYOTA" else interp(z1, "hca_req_tx", mid)
        D["op_tx"] = np.nan_to_num(op) > 0.5
        D["seg"] = r.seg; D["dongle"] = r.dongle; D["make"] = r.make; D["key"] = r.key; D["ptype"] = r.panda_type; D["bin"] = np.arange(len(D))
        D["edge"] = (D.t0 < D.t0.iloc[0] + C["edge_s"]) | (D.t1 > D.t1.iloc[-1] - C["edge_s"])
        G = gaps_for_segment(z2, C)
        if len(G):
            allG.append(G.assign(seg=r.seg, dongle=r.dongle, make=r.make))
        if r27g is None:
            x = pd.DataFrame(dict(kind=z2["cnt_kind"].astype(str), t=float(z2["t0"]) + z2["cnt_t"])) if "cnt_t" in z2.files else pd.DataFrame(columns=["kind", "t"])
            x = x[x.kind.isin(C["r27_kinds"])]
        else:
            x = r27g.get(r.seg)
        if x is not None and len(x):
            t0 = float(z1["t0"])
            for k_, y in x.groupby("kind"):
                b = np.clip(np.searchsorted(D.t0.to_numpy(), (y.t - t0).to_numpy(), side="right") - 1, 0, len(D) - 1)
                D[f"r27_{k_}"] = np.bincount(b, minlength=len(D))
        ev = l4_events(z1, r.make, C)
        if ev:
            allL4.append(pd.DataFrame(ev, columns=["t", "l4"]).assign(seg=r.seg, dongle=r.dongle, make=r.make))
        allD.append(D)
    D = pd.concat(allD, ignore_index=True).fillna({c: 0 for c in ["r27_counter_skip", "r27_counter_repeat", "r27_checksum_bad"]})
    for c in ["r27_counter_skip", "r27_counter_repeat", "r27_checksum_bad"]:
        if c not in D:
            D[c] = 0
    G = pd.concat(allG, ignore_index=True) if allG else pd.DataFrame()
    L4 = pd.concat(allL4, ignore_index=True) if allL4 else pd.DataFrame(columns=["t", "l4", "seg", "dongle", "make"])
    S3 = [0, 1, 2]
    for s in S3:
        u = D[f"util{s}"]
        D[f"uq{s}"] = D.groupby("dongle")[f"util{s}"].transform(lambda x: x.quantile(C["load_q"]))
        D[f"umed{s}"] = D.groupby("seg")[f"util{s}"].transform("median")
        D[f"L1_{s}"] = (u >= D[f"uq{s}"]) & (u >= C["load_ratio"] * D[f"umed{s}"]) & (D[f"umed{s}"] > C["min_bus_util"])
        D[f"L1e_{s}"] = (D[f"err{s}"] > 0) | (D[f"boff{s}"] > 0) | (D[f"tec{s}"] > 0) | (D[f"rec{s}"] > 0) | D[f"state_bad{s}"].astype(bool)
    D["L1"] = D[[f"L1_{s}" for s in S3]].any(axis=1); D["L1e"] = D[[f"L1e_{s}" for s in S3]].any(axis=1)
    D["L0a"] = ((D.lg_overlap > 0) & (D[[f"rx{s}" for s in S3]].sum(axis=1) > 0)) | (D[[f"rxdiff{s}" for s in S3]].abs().max(axis=1) > C["rxdiff_tol"]) | \
               (D.d_rxBufferOverflow > 0) | (D.d_txBufferOverflow > 0)
    D["L0b"] = D.reboot | (D[[f"reset{s}" for s in S3]].sum(axis=1) > 0) | D[[f"rxstop{s}" for s in S3]].any(axis=1) | D.hb_lost.astype(bool)
    D["L2cnt"] = (D.r27_counter_skip + D.r27_counter_repeat + D.r27_checksum_bad) > 0
    # 欠けを格子へ (k ごと)
    pos = {sg: (x.t0.to_numpy(), x.index.to_numpy()) for sg, x in D.groupby("seg")}
    for k in C["gap"]["k_list"]:
        D[f"L2_k{k}"] = False
    if len(G):
        G["bin_idx"] = -1
        for sg, x in G.groupby("seg"):
            tb, ix = pos[sg]; G.loc[x.index, "bin_idx"] = ix[np.clip(np.searchsorted(tb, x.t.to_numpy(), side="right") - 1, 0, len(tb) - 1)]
        for k in C["gap"]["k_list"]:
            D.loc[G[(G.k >= k) & (G.kind != "op_tx")].bin_idx.unique(), f"L2_k{k}"] = True
        G.to_csv(out / "gaps.csv.gz", index=False)
    km = C["gap"]["k_main"]
    D["L2"] = D[f"L2_k{km}"] | D.L2cnt
    # エピソード
    seedm = D.L0b | D.L1 | D.L1e | D.L2
    L4g = dict(tuple(L4.groupby("seg"))) if len(L4) else {}
    Gg = dict(tuple(G.groupby("seg"))) if len(G) else {}
    eps = []
    for sg, x in D[seedm].groupby("seg"):
        x = x.sort_values("t0"); grp = (x.t0.diff() > C["merge_s"]).cumsum()
        allb = D[D.seg == sg]
        for _, e in x.groupby(grp):
            ta, tb = e.t0.min(), e.t1.max()
            w = allb[(allb.t1 > ta - C["l0_window_s"]) & (allb.t0 < tb + C["l0_window_s"])]
            gs = Gg.get(sg); ge = gs[(gs.t >= ta - 0.05) & (gs.t <= tb) & (gs.k >= km) & (gs.kind != "op_tx")] if gs is not None else pd.DataFrame()
            bl = bundles(ge, C["bundle_tol_s"]) if len(ge) else []
            t_l2 = float(ge.t.min()) if len(ge) else (float(e[e.L2cnt].t0.min()) if e.L2cnt.any() else np.nan)
            l4 = L4g.get(sg)
            l4w = l4[(l4.t >= ta - C["l4_pre_s"]) & (l4.t <= tb + C["l4_post_s"])] if l4 is not None else pd.DataFrame()
            err_bus = [s for s in S3 if e[f"L1e_{s}"].any()]
            lerr = sorted({int(v) for s in S3 for v in e[f"lerr{s}"] if e[f"L1e_{s}"].any() and v >= 0})
            ack_tec = any(((e[f"lerr{s}"] == ACK) & (e[f"tec{s}"] > 0)).any() for s in S3)
            silent = bool(len(ge) and ge.bus_silent.any())
            segs = sorted({sgp for b in bl for sgp in b["segs"]})
            fwd = [b for b in bl if b["kind"] == "forward_loss"]
            eps.append(dict(
                seg=sg, dongle=e.dongle.iloc[0], make=e.make.iloc[0], key=e.key.iloc[0], ptype=e.ptype.iloc[0],
                t_start=ta, t_end=tb, dur=tb - ta, spd=float(np.nanmax(w.spd)) if w.spd.notna().any() else np.nan,
                edge=bool(e.edge.any()), op_tx=bool(w.op_tx.any()),
                L0a=bool(w.L0a.any()), L0b=bool(w.L0b.any()), L0b_kind=",".join(k_ for k_, c_ in [("reboot", w.reboot.any()), ("core_reset", (w[[f"reset{s}" for s in S3]].sum(axis=1) > 0).any()),
                                                                                                ("rx_stop", w[[f"rxstop{s}" for s in S3]].any(axis=1).any()), ("hb_lost", w.hb_lost.astype(bool).any())] if c_),
                L1=bool(e.L1.any()), max_util=float(max(e[f"util{s}"].max() for s in S3)), L1e=bool(e.L1e.any()), err_buses=str(err_bus),
                err_sum=float(sum(e[f"err{s}"].sum() for s in S3)), err_types=str(lerr), tec_max=float(max(e[f"tec{s}"].max() for s in S3)),
                rec_max=float(max(e[f"rec{s}"].max() for s in S3)),
                L2=bool(e.L2.any()), n_gap_ids=int(len(ge)), n_bundles=len(bl), n_fwd_bundles=len(fwd), gap_segs=str(segs), bus_silent=silent,
                gap_max_s=float(ge.dur.max()) if len(ge) else np.nan, cnt_events=int(e[["r27_counter_skip", "r27_counter_repeat", "r27_checksum_bad"]].sum().sum()),
                bundle_ids=" | ".join(",".join(f"{s_}:{hex(a_)}" for s_, a_ in b["ids"][:8]) + (f"(+{len(b['ids']) - 8})" if len(b["ids"]) > 8 else "") + f"[{b['kind']}]" for b in bl)[:500],
                t_L2=t_l2, L4=";".join(f"{q.l4}@{q.t - ta:+.2f}" for q in l4w.itertuples()) if len(l4w) else "",
                spread=bool(len(bl) >= 2 or len(segs) >= 2),
                common_cause=bool(len(err_bus) >= 2 or (w.L0b.any() and e.L1e.any())),
                loss_to_error=bool(ack_tec or (silent and e.L1e.any())),
                l2_then_l4=bool(np.isfinite(t_l2) and len(l4w) and ((l4w.t >= t_l2 - C["order_tol_s"]) & (l4w.t <= t_l2 + C["l4_post_s"])).any())))
    EP = pd.DataFrame(eps)
    if len(EP):
        EP["stages"] = EP.apply(lambda q: "+".join(s for s, c in [("L0b", q.L0b), ("L1", q.L1), ("L1e", q.L1e), ("L2", q.L2)] if c) + ("→L4" if q.L4 else ""), axis=1)
    EP.to_csv(out / "episodes.csv", index=False); L4.to_csv(out / "l4_events.csv", index=False)
    # 乱数の時刻: 同じ車両の動いている bin (端・エピソードの ±l4_post_s・L0a を除く)。同じ本の中を優先
    rng = np.random.default_rng(C["seed"])
    D["near_ep"] = False
    for sg, x in EP.groupby("seg") if len(EP) else []:
        m = (D.seg == sg)
        for q in x.itertuples():
            D.loc[m & (D.t1 > q.t_start - C["l4_post_s"]) & (D.t0 < q.t_end + C["l4_post_s"]), "near_ep"] = True
    pool = D[(D.spd >= C["min_speed_kmh"]) & ~D.edge & ~D.near_ep & ~D.L0a]
    poolg = dict(tuple(pool.groupby("dongle")))
    def l4hit(sg, ta, tb):
        l4 = L4g.get(sg); return l4 is not None and bool(((l4.t >= ta - C["l4_pre_s"]) & (l4.t <= tb + C["l4_post_s"])).any())
    RND = []
    EPm = EP[(EP.spd >= C["min_speed_kmh"]) & ~EP.edge] if len(EP) else EP
    for q in EPm.itertuples():
        p = poolg.get(q.dongle)
        if p is None or not len(p):
            continue
        ps = p[p.seg == q.seg]; src = ps if len(ps) >= C["n_random"] else p
        for b in src.sample(n=min(len(src), C["n_random"]), random_state=int(rng.integers(1e9))).itertuples():
            RND.append(dict(ep_seg=q.seg, ep_t=q.t_start, dongle=q.dongle, make=q.make, seg=b.seg, t=b.t0, same_seg=len(ps) >= C["n_random"], L4=l4hit(b.seg, b.t0, b.t1)))
    RND = pd.DataFrame(RND); RND.to_csv(out / "random_times.csv", index=False)
    # 要約 (部分集合ごとに、エピソードの L4 の割合と乱数の時刻の割合、車両ごとの一括の bootstrap の差の 95% 区間)
    def boot(ep, rd):
        if not len(ep) or not len(rd):
            return None
        e1 = ep.assign(h=(ep.L4 != "")).groupby("dongle").h.agg(["sum", "size"]); r1 = rd.groupby("dongle").L4.agg(["sum", "size"])
        dg = e1.index.to_numpy(); diffs = []
        for _ in range(C["n_boot"]):
            pick = rng.choice(dg, size=len(dg), replace=True)
            ee = e1.loc[pick]; rr = r1.reindex(pick).dropna()
            if ee["size"].sum() and rr["size"].sum():
                diffs.append(ee["sum"].sum() / ee["size"].sum() - rr["sum"].sum() / rr["size"].sum())
        return [round(float(np.quantile(diffs, 0.025)), 4), round(float(np.quantile(diffs, 0.975)), 4)] if diffs else None
    summ = dict(bins_moving={}, util={}, episodes={})
    mv = D[D.spd >= C["min_speed_kmh"]]
    for mk, x in mv.groupby("make"):
        summ["bins_moving"][mk] = dict(hours=round(len(x) * 0.1 / 3600, 2), **{c: int(x[c].sum()) for c in ["L0a", "L0b", "L1", "L1e", "L2", "L2cnt"] + [f"L2_k{k}" for k in C["gap"]["k_list"]]})
        summ["util"][mk] = {f"seg{s}": dict(p50=round(float(x[f"util{s}"].median()), 3), p999=round(float(x[f"util{s}"].quantile(0.999)), 3), max=round(float(x[f"util{s}"].max()), 3),
                                            rx_only_p50=round(float(x[f"utilrx{s}"].median()), 3)) for s in S3}
    subsets = {"all": lambda q: q.index == q.index, "L1e": lambda q: q.L1e, "L2": lambda q: q.L2, "L1": lambda q: q.L1, "L0b": lambda q: q.L0b,
               "spread": lambda q: q.spread, "common_cause": lambda q: q.common_cause, "loss_to_error": lambda q: q.loss_to_error,
               "L1e_and_L2": lambda q: q.L1e & q.L2, "L1_and_L2": lambda q: q.L1 & q.L2}
    for mk in sorted(EPm.make.unique()) if len(EPm) else []:
        em = EPm[EPm.make == mk]; rm = RND[RND.make == mk] if len(RND) else RND
        summ["episodes"][mk] = {}
        for nm, f in subsets.items():
            ee = em[f(em)]
            rr = rm[rm.set_index(["ep_seg", "ep_t"]).index.isin(ee.set_index(["seg", "t_start"]).index)] if len(rm) and len(ee) else rm.iloc[0:0] if len(rm) else rm
            summ["episodes"][mk][nm] = dict(n=int(len(ee)), vehicles=int(ee.dongle.nunique()), with_L4=int((ee.L4 != "").sum()),
                                            l2_then_l4=int(ee.l2_then_l4.sum()), L4_frac=round(float((ee.L4 != "").mean()), 4) if len(ee) else None,
                                            random_L4_frac=round(float(rr.L4.mean()), 4) if len(rr) else None, random_n=int(len(rr)),
                                            diff_ci95_vehicle_boot=boot(ee, rr))
    json.dump(summ, open(out / "summary.json", "w"), ensure_ascii=False, indent=1, default=str)
    cols = ["seg", "bin", "t0", "t1", "spd", "make", "dongle", "ptype", "op_tx", "edge"] + [f"util{s}" for s in S3] + [f"err{s}" for s in S3] + \
           ["L0a", "L0b", "L1", "L1e", "L2", "L2cnt"] + [f"L2_k{k}" for k in C["gap"]["k_list"]]
    D[cols].to_csv(out / "bins.csv.gz", index=False)
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
