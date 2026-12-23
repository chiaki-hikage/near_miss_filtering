#!/usr/bin/env python3
"""電気・電子系の二次抽出: 一次の候補を場面にまとめ、現象・余裕の低下・因果を別々の列に出して、区分を自動で決める。rlog は読まない。

  uv run python scripts/electrical/stage2_classify.py --config configs/electrical/stage2.yaml --stage1 out/electrical/<一次の run> \
      --p1 out/electrical/<P1 の run> --out out/electrical/<run> [--pop full]

設定: configs/electrical/stage2.yaml (区分の定義と閾値)。計画: docs/electrical_full_plan.md §1.6・§4
- 場面: 同じ本の dedup_s 以内の一次の候補 (a・b・c) を 1 つにまとめる (同じ事象の重複計上を避ける)
- 現象: 主の項目ごとの確かめ (ACC の指令の上限・応答の不足、割り込み・止まった物の横の位置 (レーダーの全トラック)、上書きの事実 など)
- 余裕の低下: 同じ物の上の続いた TTC・車間時間 (跳びの前後を除く)、運転者の回避の制動、横加速度・運転者のトルク
- 因果: 時間の順序、競合する原因 (現象の前の運転者のアクセル・運転者が先に制動)
- 危険度は別の列 (区分の理由にしない)
出力: scenes.csv (場面ごとの全列)、class_counts.csv (型 × 区分 × 車種)、item_class.csv (主の項目 × 区分)、timing.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from electrical.additional_screen import Seg, context_grid, runs, nmax, nmin  # noqa: E402
from electrical.stage1_screen import acc_grid  # noqa: E402

RANK = ["有力", "有力候補", "参考", "潜在的リスク", "判定不能", "該当なし"]
FUNC = {"can_loss", "fchg_acc_fault", "bus_load", "volt_dip", "volt_spike", "vw_pgen", "req_lka", "acc_cmd_limit"}
CTYPE = {"acc_override", "conflict", "reversal_long", "reversal_steer"}
MARGIN_X = set()    # v2.3: 設定の extra_items の kind: margin (現象 + 余裕。sat_steer と同じ区分。有力にしない)
ITYPE = {}          # v2.3: 設定の extra_items の型


def make_scenes(E, dedup_s, prio):
    f = E[E.flagged & E.type.isin(["a", "b", "c"])].sort_values(["seg", "t"])
    rows = []
    for seg, g in f.groupby("seg", sort=False):
        cur = None
        for r in g.itertuples(index=False):
            te = r.t_end if np.isfinite(r.t_end) else r.t
            if cur is not None and r.t - cur["t1"] <= dedup_s:
                cur["t1"] = max(cur["t1"], te); cur["items"].append(r.item); cur["types"].add(r.type); cur["t_items"].append((r.item, r.t)); continue
            if cur is not None:
                rows.append(cur)
            cur = dict(seg=seg, make=r.make, key=r.key, t0=r.t, t1=te, items=[r.item], types={r.type}, t_items=[(r.item, r.t)])
        rows.append(cur)
    for c in rows:
        c["item"] = min(c["items"], key=lambda x: prio.index(x) if x in prio else 99)
        c["t_item"] = min(t for i, t in c["t_items"] if i == c["item"])
        first = {}
        for i, t in c["t_items"]:
            first[i] = min(first.get(i, t), t)
        c["item_times"] = ";".join(f"{i}:{t:.2f}" for i, t in first.items())
        c["items"] = " ".join(sorted(set(c["items"]))); c["types"] = "".join(sorted(c["types"])); del c["t_items"]
    return pd.DataFrame(rows)


def tracks(S):
    if "trk_t" not in S.d:
        return None
    return pd.DataFrame(dict(t=S.d["trk_t"].astype(float), k=S.d["trk_k"].astype(int), d=S.d["trk_d"].astype(float),
                             lat=S.d["trk_lat"].astype(float), v=S.d["trk_v"].astype(float)))


def lat_of(T, t, d, k=None, tol_t=0.15, tol_d=3.0):
    """時刻 t の距離 d の物 (k があればそのトラック) の横の位置。"""
    if T is None or not np.isfinite(d):
        return np.nan
    w = T[(T.t >= t - tol_t) & (T.t <= t + tol_t)]
    if k is not None and np.isfinite(k):
        w = w[w.k == int(k)]
    w = w[(w.d - d).abs() <= tol_d]
    return float(w.iloc[(w.d - d).abs().argsort()].lat.iloc[0]) if len(w) else np.nan


def margin(G, a, b, M, hz):
    """余裕の低下の根拠と、その始まりの時刻 (格子の番号)。"""
    n = max(int(M["persist_s"] * hz), 1); e = int(M["jump_excl_s"] * hz)
    dd = G["lead_d"][a:b].copy(); tt = G["ttc"][a:b].copy(); sp = G["spd"][a:b]
    for j in np.flatnonzero(np.abs(np.diff(dd)) > M["jump_m"]):
        dd[max(j - e, 0):j + e + 2] = np.nan; tt[max(j - e, 0):j + e + 2] = np.nan
    thw = np.where(sp > 10 / 3.6, dd / np.maximum(sp, 0.1), np.nan)
    rt = pd.Series(tt).rolling(n, min_periods=n).max().to_numpy(); rh = pd.Series(thw).rolling(n, min_periods=n).max().to_numpy()
    out = dict(ttc_persist=nmin(rt), thw_persist=nmin(rh))
    cand = []
    ok_t = np.flatnonzero(np.nan_to_num(rt, nan=99) <= M["ttc_s"]); ok_h = np.flatnonzero(np.nan_to_num(rh, nan=99) <= M["thw_s"])
    if ok_t.size:
        cand.append(("TTC", a + ok_t[0] - n + 1))
    if ok_h.size:
        cand.append(("車間時間", a + ok_h[0] - n + 1))
    br = np.nan_to_num(G["brake"]) > 0.5
    on = [a + s for s, _ in runs(br[a:b]) if s > 0 or not br[max(a - 1, 0)]]
    avoid = [(i, nmax(G["dec"][i:i + int(3 * G["hz"])])) for i in on]
    av = [i for i, dm in avoid if dm >= M["avoid_decel"]]
    out["avoid_decel_max"] = max([dm for _, dm in avoid], default=np.nan)
    if av:
        cand.append(("回避の制動", av[0]))
    ay, dv = G["ay_abs"][a:b], np.abs(G["drv"][a:b])
    lat = np.flatnonzero((np.nan_to_num(ay) >= M["ay"]) | (np.nan_to_num(dv) >= M["drv"]))
    out.update(ay_max=nmax(ay), drv_max=nmax(dv))
    out["margin_long"] = bool([c for c in cand if c[0] in ("TTC", "車間時間", "回避の制動")])
    out["long_basis_strong"] = bool([c for c in cand if c[0] in ("TTC", "回避の制動")])     # 車間時間だけでない前後の余裕の低下
    out["margin_lat"] = bool(lat.size)
    if lat.size:
        cand.append(("横加速度・運転者のトルク", a + lat[0]))
    out["margin_basis"] = " ".join(sorted({c[0] for c in cand}))
    out["i_margin_long"] = min([i for k, i in cand if k != "横加速度・運転者のトルク"], default=None)
    out["i_margin_lat"] = a + int(lat[0]) if lat.size else None
    out["i_brake_on"] = on[0] if on else None
    # 止まった物も含む前方の物の TTC (acc_static の場面だけで余裕の根拠に使う。動く先行車の TTC は止まった物を含まない)
    out["i_margin_static"] = None; out["ttc_static_persist"] = np.nan
    if "any_d" in G:
        ad = G["any_d"][a:b].copy(); av_ = G["any_v"][a:b]
        for j in np.flatnonzero(np.abs(np.diff(ad)) > M["jump_m"]):
            ad[max(j - e, 0):j + e + 2] = np.nan
        ts = np.where(np.isfinite(ad) & (av_ < -0.1) & (sp > 5.0), ad / np.maximum(-av_, 0.1), np.nan)
        rs = pd.Series(ts).rolling(n, min_periods=n).max().to_numpy(); out["ttc_static_persist"] = nmin(rs)
        ok_s = np.flatnonzero(np.nan_to_num(rs, nan=99) <= M["ttc_s"])
        if ok_s.size:
            out["i_margin_static"] = a + ok_s[0] - n + 1
    return out


def first_detect(G, i, jump_m):
    """前方の物の距離が、i から過去へ跳び (> jump_m / 1 刻み) なく続く区間の始まり (最初の検出)。i で距離が無ければ None。"""
    d = G.get("any_d")
    if d is None:
        return None
    m = np.flatnonzero(np.isfinite(d[:i + 1]))
    if not m.size:
        return None
    k = m[-1]
    while k > 0 and np.isfinite(d[k - 1]) and abs(d[k] - d[k - 1]) <= jump_m:
        k -= 1
    return int(k)


def phenomenon(r, G, T, S, P, hz, cfg1):
    """主の項目の現象の確かめ。戻り: (状態 確認/未確認/判定不能, 説明, 現象の始まりの格子の番号, 測れたか (直接))"""
    g = G["g"]; it = r.item; i0 = int(np.clip(np.searchsorted(g, r.t_item), 0, g.size - 1)); w = slice(max(i0 - int(3 * hz), 0), min(i0 + int(5 * hz), g.size))
    if it in FUNC - {"acc_cmd_limit"} or it in ("conflict", "reversal_long", "reversal_steer"):
        return "確認", "一次の印 + 機能の変化 / 対立 (一次の規則)", i0, True
    if it == "acc_cmd_limit":
        return "確認", f"ACC の指令の下限への到達 (最小 {nmin(G['acc_cmd'][w]):.2f})", i0, True
    if it == "sat_steer":
        return "確認", "操舵の指令の上限への張り付き", i0, True
    if it in MARGIN_X:
        return "確認", "一次の印 (標本調査だった行の指標が閾値を超えた)", i0, True
    if it == "acc_need":
        cmd = G["acc_cmd"][w]; ast = G["a_star"][w]
        lim = nmin(cmd) <= -3.5 + P["acc_cmd_limit_tol"]
        sf = np.nan_to_num(ast) - np.nan_to_num(-cmd, nan=0) >= P["shortfall"]
        k = np.flatnonzero(np.nan_to_num(ast) >= 3.0)
        lat = lat_of(T, g[w][k[0]] if k.size else np.nan, G["lead_d"][w][k[0]] if k.size else np.nan, G["lead_id"][w][k[0]] if k.size else None)
        same = (np.isfinite(lat) and abs(lat) <= P["lane_half_m"])
        desc = ("指令が下限に到達" if lim else "指令が必要減速度に届かない" if sf.any() else "指令は不足していない") + (f"、先行車の横 {lat:.1f} m" if np.isfinite(lat) else "、横の位置は不明")
        st = "確認" if (lim or sf.any()) and (same or T is None) else "未確認" if not (lim or sf.any()) else "未確認"
        if T is not None and np.isfinite(lat) and not same:
            desc += " (車線の外の物)"
        return st, desc, (w.start + int(k[0])) if k.size else i0, T is not None and np.isfinite(lat)
    if it == "acc_cutin":
        j = i0; kk = G["lead_id"][j]
        if T is None:
            return "確認", "割り込みの印 (横の位置の履歴なし)", j, False
        h = T[(T.k == int(kk)) & (T.t >= g[j] - P["cutin_hist_s"] - 0.15) & (T.t <= g[j] - P["cutin_hist_s"] + 0.15)] if np.isfinite(kk) else T.iloc[:0]
        lat_b = float(h.lat.median()) if len(h) else np.nan
        if not np.isfinite(lat_b):
            return "確認", "割り込みの印 (1 s 前のトラックなし: 先行車なしからの出現か、新しい物)", j, False
        if abs(lat_b) > P["adj_lat_m"]:
            w3 = slice(j, min(j + int(3 * hz), g.size))
            sf = np.nan_to_num(G["a_star"][w3]) - np.maximum(-np.nan_to_num(G["acc_cmd"][w3]), 0) >= P["shortfall"]
            k = int(P["cutin_short_persist_s"] * hz); short = bool(sf.size >= k and np.convolve(sf, np.ones(k), "valid").max() >= k)
            return "確認", f"隣の車線から割り込み (1 s 前の横 {lat_b:.1f} m)" + ("。ACC の応答の不足あり" if short else "。ACC の応答の不足なし (他車が主因)"), j, short
        return "未確認", f"1 s 前から車線の中 (横 {lat_b:.1f} m): 先行車の選び直し", j, True
    if it == "acc_static":
        if T is None:
            return "判定不能", "止まった物の横の位置が無い", i0, False
        d = G.get("any_d", np.full(g.size, np.nan)); m = np.flatnonzero(np.isfinite(d[w]))
        if not m.size:
            return "判定不能", "前方の物の距離が無い", i0, False
        jj = w.start + int(m[np.argmin(d[w][m])]); lat = lat_of(T, g[jj], d[jj])
        vabs = G["spd"][jj] + (G["any_v"][jj] if "any_v" in G else np.nan)
        br = np.nan_to_num(G["brake"][w]) > 0.5; kb = np.flatnonzero(br)
        cmd_pre = nmin(G["acc_cmd"][w.start:(w.start + int(kb[0]) + 1) if kb.size else w.stop])   # 場面の初めから運転者の制動の前まで (一次の cmd_min_pre_brake と同じ考え)
        ie = (w.start + int(kb[0]) + 1) if kb.size else w.stop
        dd_ = d[w.start:ie]; vv_ = G["spd"][w.start:ie]
        ar = np.where(np.isfinite(dd_), vv_ ** 2 / (2 * np.maximum(dd_ - 2.0, 0.5)), np.nan)
        a_req_s = nmax(ar)       # 運転者の制動の前までに、止まった物に止まるのに要った減速の最大 (余白 2 m)
        if np.isfinite(cmd_pre) and np.isfinite(a_req_s) and a_req_s - max(-cmd_pre, 0) < P["shortfall"]:
            # ACC 自身が要る減速に近い制動をした: 応答不足ではない (physics-reviewer 最終 要4。絶対の境 −2.0 から変えた)
            return "未確認", f"ACC 自身が制動した (指令の最小 {cmd_pre:.2f}、要る減速 {a_req_s:.1f})", i0, True
        if np.isfinite(lat) and abs(lat) <= P["path_lat_m"] and abs(vabs) <= P["static_vabs_mps"]:
            yc = float(getattr(r, "y_curv", np.nan))
            unc = np.isfinite(yc) and abs(yc) > P["curve_lat_unc_m"]                # 曲がりで進路の上かが不確か (要4)
            return "確認", f"進路の上の止まった物 (横 {lat:.1f} m、絶対速度 {vabs:.1f} m/s)。ACC の指令の最小 {cmd_pre:.2f}" + ("。曲がりで進路の判定が不確か" if unc else ""), i0, not unc
        return "未確認", f"進路の外か動く物 (横 {lat:.1f} m、絶対速度 {vabs:.1f} m/s)", i0, True
    if it == "vw_acc_decel":
        st = [x for x in ("acc_cmd_2", "acc07_cmd_2") if S.has(x)]
        if not st:
            return "判定不能", "VW: 先行車の距離・純正 ACC の要求が無い", i0, False
        from electrical.additional_screen import hold
        v = np.fmin.reduce([hold(*S.sig(x), g, 0.25) for x in st])[w]
        ro = hold(*S.sig("acc_rel_obj_2"), g, 0.5)[w] if S.has("acc_rel_obj_2") else np.full(v.size, np.nan)
        if nmin(v) <= P["vw_stock_limit_cmd"]:
            return "確認", f"VW: 純正 ACC の要求が下限付近 (最小 {nmin(v):.2f})。関連する物の表示 {nmax(ro):.0f}", i0, False
        return "判定不能", f"VW: 純正 ACC の要求の最小 {nmin(v):.2f} (下限に届かない)。先行車の距離が無く余裕の低下を測れない", i0, False
    if it == "acc_override":
        a = i0; b = min(i0 + int(3 * hz), g.size)
        rel = nmax(G["acc_cmd"][a:b]) >= P["override_release_cmd"]
        a0 = nmax(G["a_star"][max(i0 - int(0.5 * hz), 0):i0 + int(0.5 * hz) + 1])   # 上書きの始まり ±0.5 s の必要減速度 (§1.3 ②、M4・M5)
        pre = np.isfinite(a0) and a0 >= 3.5 - P["acc_cmd_limit_tol"]
        cb = nmin(G["acc_cmd"][max(i0 - int(1.0 * hz), 0):i0 + 1])                   # 上書きの直前 1 s の ACC の指令 (制動していたか)
        braking = np.isfinite(cb) and cb <= P["override_braking_cmd"]
        kind = "pre_limit" if pre else "cancel_braking" if braking else "other"
        return ("確認" if rel else "未確認"), (("上書きで ACC の減速の指令が解かれた" if rel else "上書きの間も指令が減速のまま")
                                              + f"。上書きの始まりの必要減速度 {a0:.1f}" + (" (既に上限を越えていた)" if pre else "")
                                              + f"、直前の指令の最小 {cb:.2f}"), i0, kind
    return "判定不能", "未定義の項目", i0, False


def classify(r, ph, M, C, hz):
    st, desc, ip, direct = ph
    it = r["item"]       # r は Series (r.item は Series のメソッドになる)
    ml = M["margin_long"] and M["i_margin_long"] is not None and M["i_margin_long"] >= ip - int(C["order_tol_s"] * hz)
    mt = M["margin_lat"] and M["i_margin_lat"] is not None and M["i_margin_lat"] >= ip - int(C["order_tol_s"] * hz)
    comp = []
    if r["gas_before"] and it != "acc_override":
        comp.append("現象の前に運転者のアクセル")
    if r["driver_first"] and it not in CTYPE and it != "acc_cutin":   # 割り込みは運転者が先に応じうる (r76 M046)
        comp.append("運転者が先に制動")
    if st == "判定不能":
        return "判定不能", ml or mt, comp
    if st == "未確認":
        return "該当なし", ml or mt, comp
    if it in FUNC:
        if ml or mt:
            return ("参考" if comp else ("有力" if ml else "有力候補")), True, comp
        return "潜在的リスク", False, comp
    if it in MARGIN_X:      # v2.3: 前後の現象 (HV の揺れ) は前後の余裕だけを見る (横の重なりは機構の上で関係が無い: physics-reviewer 要3)
        return (("参考" if comp else "有力候補") if ml else "潜在的リスク"), ml, comp
    if it == "sat_steer":
        return (("参考" if comp else "有力候補") if (mt or ml) else "潜在的リスク"), mt or ml, comp
    if it in ("conflict", "reversal_steer"):
        return (("有力候補") if (mt or ml) else "該当なし"), mt or ml, comp
    if it == "acc_override" and (ml or mt):
        # 型 c の上書き: 有力は (1) 上書きの始まりに必要減速度が既に上限を越えていた、または (2) ACC が制動していた (直前 1 s の指令 ≤ override_braking_cmd) のを上書きで解き、前後の余裕が下がった。
        # それ以外 (ACC が制動していない上書き: 追い越しの準備の加速を含む) は有力候補 (physics-reviewer 最終 重1)。上書きの後の車線変更は調べていない (限界)
        strong = ml and direct in ("pre_limit", "cancel_braking")
        return ("有力" if strong else "有力候補"), True, comp + ([] if strong else ["上書き: 必要減速度は上限の内で、ACC は制動していなかった"])
    if it in ("acc_override", "reversal_long"):
        return ("有力" if ml else "有力候補" if mt else "該当なし"), ml or mt, comp
    if it == "vw_acc_decel":
        return (("参考" if comp else "有力候補") if ml else "判定不能"), ml, comp
    if it == "acc_cutin" and not direct and ml:
        return "参考", True, comp + ["割り込みで ACC の応答の不足なし (他車が主因)"]
    # acc_need・acc_cutin・acc_static
    if ml:
        return ("参考" if comp else ("有力" if direct else "有力候補")), True, comp
    return "該当なし", False, comp


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--stage1", required=True)
    ap.add_argument("--p1", required=True); ap.add_argument("--out", required=True); ap.add_argument("--pop", default="sample")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    cfg1 = yaml.safe_load(open(REPO / cfg["stage1_config"])); cfg1["screen"] = yaml.safe_load(open(REPO / cfg["screen_config"]))
    for k, X in cfg.get("extra_items", {}).items():     # v2.3: 標本調査だった行の項目 (無ければ v2.2 と同じ)
        (FUNC if X["kind"] == "func" else MARGIN_X).add(k); ITYPE[k] = X["type"]
    hz = cfg1["screen"]["p2"]["grid_hz"]
    E = pd.read_csv(REPO / a.stage1 / "events_all.csv", low_memory=False); E = E[E["pop"] == a.pop]
    Sc = make_scenes(E, cfg["scene"]["dedup_s"], cfg["scene"]["item_priority"])
    if a.limit:
        Sc = Sc.head(a.limit)
    P1 = pd.read_csv(REPO / a.p1 / "segments.csv", low_memory=False); P1 = P1[P1.status.astype(str).str.startswith("ok")].set_index("seg")
    Ms, Cc, Pp = cfg["margin"], cfg["cause"], cfg["phen"]
    rows = []; t_start = time.perf_counter()
    for seg, grp in Sc.groupby("seg", sort=False):
        S = Seg(REPO / a.p1 / P1.loc[seg, "file"]); mk = grp.make.iloc[0]
        G = context_grid(S, mk, cfg1["screen"]); acc_grid(S, G, mk, cfg1, hz); G["hz"] = hz
        T = tracks(S); g = G["g"]
        for r in grp.itertuples(index=False):
            ia = int(np.clip(np.searchsorted(g, r.t0 - cfg["scene"]["pre_s"]), 0, g.size - 1)); ib = int(np.clip(np.searchsorted(g, r.t1 + cfg["scene"]["post_s"]), 1, g.size))
            M = margin(G, ia, ib, Ms, hz)
            per = []      # 場面の中の項目ごとに区分を出し、いちばん強い区分を場面の区分にする (主の項目だけでは S041 の上書きを落とした)
            for it_t in r.item_times.split(";"):
                it, tt = it_t.rsplit(":", 1)
                ri = r._replace(item=it, t_item=float(tt))
                ph = phenomenon(ri, G, T, S, Pp, hz, cfg1); ip = ph[2]
                gas = G["gas_on"][max(ip - int(Cc["gas_before_s"] * hz), 0):ip + 1]
                gas_before = bool(np.nan_to_num(gas.astype(float)).any())
                driver_first = M["i_brake_on"] is not None and M["i_brake_on"] < ip - int(Cc["driver_first_s"] * hz)
                if it == "acc_static" and M["i_brake_on"] is not None:
                    k1 = first_detect(G, ip, Ms["jump_m"])
                    # 物を最初に検出してから static_lead_s 以内に運転者が制動: ACC が応じる時間が無い (physics-reviewer 最終 重3。TTC ≤ 3 s の時刻でなく検出の時刻から)
                    driver_first = k1 is None or M["i_brake_on"] < k1 + int(Cc["static_lead_s"] * hz)
                if it == "acc_cutin" and M["i_brake_on"] is not None:      # 運転者が先に制動した割り込み: 現象の始まりを制動の始まりに (M046)
                    ph = (ph[0], ph[1], min(ip, M["i_brake_on"]), ph[3]); ip = ph[2]
                Mi = M
                if it == "acc_static" and M["i_margin_static"] is not None:   # 止まった物への TTC を前後の余裕の根拠に足す
                    Mi = dict(M, margin_long=True, i_margin_long=min([x for x in (M["i_margin_long"], M["i_margin_static"]) if x is not None]))
                cls, mflag, comp = classify(pd.Series(dict(ri._asdict(), gas_before=gas_before, driver_first=driver_first)), ph, Mi, Cc, hz)
                typ = ITYPE[it] if it in ITYPE else "b?" if it == "vw_acc_decel" else "b" if (it.startswith("acc") and it != "acc_override") or it in ("sat_steer", "req_lka") else "c" if it in CTYPE else "a"
                per.append(dict(item_cls=it, type_main=typ, phen=ph[0], phen_desc=ph[1], phen_direct=ph[3], t_phen=float(g[ip]), margin_found=mflag,
                                cause_competing=" / ".join(comp), gas_before=gas_before, driver_first=driver_first, cls=cls,
                                danger_spd_kmh=float(G["spd"][ip] * 3.6), rank=RANK.index(cls)))
            best = min(per, key=lambda x: x["rank"])
            rows.append(dict(r._asdict(), **{k: v for k, v in best.items() if k != "rank"}, all_item_cls=" ".join(f"{x['item_cls']}={x['cls']}" for x in per),
                             margin_basis=M["margin_basis"], has_tracks=T is not None, danger_ttc_persist=M["ttc_persist"],
                             danger_thw_persist=M["thw_persist"], danger_ttc_static_persist=M["ttc_static_persist"], danger_avoid_decel=M["avoid_decel_max"], danger_ay_max=M["ay_max"], danger_drv_max=M["drv_max"]))
    t_all = time.perf_counter() - t_start
    R = pd.DataFrame(rows); R.to_csv(out / "scenes.csv", index=False)
    R.groupby(["type_main", "cls", "make"]).size().unstack(fill_value=0).to_csv(out / "class_counts.csv")
    R.groupby(["item_cls", "cls"]).size().unstack(fill_value=0).to_csv(out / "item_class.csv")
    pd.DataFrame([dict(stage="stage2_total", s=t_all, n_scenes=len(R), n_segs=R.seg.nunique(), s_per_scene=t_all / max(len(R), 1))]).to_csv(out / "timing.csv", index=False)
    print(R.groupby(["type_main", "cls"]).size().unstack(fill_value=0).to_string()); print(R.groupby(["item_cls", "cls"]).size().unstack(fill_value=0).to_string())
    print(f"{len(R)} scenes, {R.seg.nunique()} segs, {t_all:.0f} s")


if __name__ == "__main__":
    main()
