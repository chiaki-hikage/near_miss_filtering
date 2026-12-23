#!/usr/bin/env python3
"""標本調査だった 4 行 (HV のエンジン始動・停止、走行中の低電圧、センサーの固着・舵角 2 系統、ABS と ADAS) の事象の表を、
全量の P1 の特徴量 (r77 の npz) から作る。rlog は読まない。一次 (stage1_screen.py の tables) の入力。

  uv run python scripts/electrical/extra_rows_screen.py --config configs/electrical/extra_rows.yaml \
      --p1 out/electrical/20261216_r77_full_p1_extract --out out/electrical/<run> [--segs <seg の一覧の csv>] [--limit N]

設定: configs/electrical/extra_rows.yaml (定義は標本の調査 r10・r16・r27 と同じ)。
出力:
  engine_start_events.csv  HV の ENGINE_RUNNING の切り替え (運転者の要求が一定・ブレーキなし) の指標と印 (mark)
  engine_start_controls.csv 同じ条件の比べる時刻の指標 (分位の計算用)
  thresholds.json          エンジンの印の閾値 (r10 の標本の本の比べる時刻だけで決めた、車種キーごとの 99.5 % 点)
  low_volt_events.csv      走行中に 11.0 V 未満が続いた区間 (tres の panda)
  sensor_events.csv        固着 (kind = stuck_<信号>)
  angle_pair_events.csv    舵角 2 系統の不一致 (トヨタ)
  abs_events.csv           ABS・ESP の作動の立ち上がりと、その時の ADAS の作動
  observable.csv           本ごとに、各項目の信号を観測できたか (一次の率の分母)
  timing.csv
各表の事象には、安全の文脈 (additional_screen.safety の sc_* 列、前後 3 s) を付ける。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from electrical.additional_screen import Seg, context_grid, hold, runs, merge_runs, nmax, nmin, safety  # noqa: E402
from electrical.hv_engine_start import metrics as es_metrics, movavg  # noqa: E402  (r10 と同じ指標の関数)


def leading_run(v, val):
    """本の始めから続く val の標本 (初期化中の値)。"""
    m = np.zeros(v.size, bool)
    k = np.flatnonzero(v != val)
    m[:k[0] if k.size else v.size] = True
    return m


def trailing_any(x, n):
    return pd.Series(np.nan_to_num(x, nan=0.0)).rolling(max(n, 1), min_periods=1).max().to_numpy() > 0.5


def idx_of(g, t):
    return int(np.clip(np.searchsorted(g, t), 0, g.size - 1))


def state(G, i):
    return dict(spd_kmh=float(G["spd"][i] * 3.6), ca=float(G["ca"][i]), req=float(G["req"][i]), op=float(G["op"][i]))


# ---------------------------------------------------------------- HV のエンジン始動・停止 (r10 と同じ定義)
def engine_start(S, G, base, cfg):
    E = cfg["engine_start"]; g = G["g"]; hz = E["grid_hz"]
    rng = np.random.default_rng([E["seed"], zlib.crc32(base["seg"].encode())])   # 本ごとの乱数 (処理する本の集合・順に依らない。physics-reviewer 重4)
    if not (S.has("fdrvreal") and S.has("engine_running")):
        return [], [], False
    h = lambda n: hold(*S.sig(n), g, E["max_hold_s"])  # noqa: E731
    c = {"speed_kmh": h("speed_kmh"), "engine_running": h("engine_running"), "fdrvreal": h("fdrvreal"), "brake_force": h("brake_force"),
         "gas_pedal_hyb": h("gas_hyb"), "cruise_active": h("cruise_active")}
    v = c["speed_kmh"] / 3.6
    c["_a"] = np.gradient(movavg(v, max(int(E["accel_smooth_s"] * hz), 1)), 1 / hz)
    c["_ahp"] = c["_a"] - movavg(c["_a"], int(E["hp_window_s"] * hz) + 1)
    c["_jerk"] = np.gradient(c["_a"], 1 / hz)
    mcfg = {"events": E, "grid_hz": hz}
    eng = c["engine_running"]; ok = np.isfinite(eng)
    sw = np.where(ok[1:] & ok[:-1] & (eng[1:] != eng[:-1]))[0] + 1
    ev, ctl = [], []
    for i in sw:
        m = es_metrics(c, i, mcfg)
        if m is None:
            continue
        ev.append(dict(base, t=float(g[i]), t_end=float(g[i]), kind="始動" if eng[i] > 0.5 else "停止", **m, **state(G, i), **safety(G, i, i, cfg["screen"])))
    far = np.ones(g.size, bool)
    for i in sw:
        far[max(i - int(E["controls_exclude_s"] * hz), 0): i + int(E["controls_exclude_s"] * hz) + 1] = False
    cand = np.where(far)[0]; rng.shuffle(cand); got = 0
    for i in cand[:400]:
        m = es_metrics(c, i, mcfg)
        if m is None:
            continue
        ctl.append(dict(base, t=float(g[i]), engine_on=float(eng[i]), **m)); got += 1
        if got >= E["controls_per_segment"]:
            break
    return ev, ctl, True


# ---------------------------------------------------------------- 走行中の低電圧 (tres の panda だけ)
def low_volt(S, G, base, cfg):
    L = cfg["low_volt"]; g = G["g"]
    if base["panda_type"] != "tres" or "p_t" not in S.d:
        return [], False
    pt = S.d["p_t"].astype(float); pv = S.d["p_voltage"].astype(float) / 1000.0
    sp = hold(g, G["spd"], pt, 0.25) * 3.6
    edge = cfg["edge_s"]; dur = S.dur
    mov = (sp >= cfg["moving_kmh"]) & (pt > edge) & (pt < dur - edge)
    vmed = float(np.nanmedian(pv[mov])) if mov.any() else np.nan
    # 絶対の下限と、その本の走行中の中央値からの落ち (本の普段の水準を測らないため。physics-reviewer 重1)
    m = (pv < L["below_v"]) & (vmed - pv >= L["rel_drop_v"]) & mov
    rr = [(a, b) for a, b in runs(m) if (b - a) >= max(int(round(L["min_s"] / 0.1)), 1)]
    out = []
    for a, b in merge_runs(rr, int(L["merge_s"] / 0.1)):
        i = idx_of(g, pt[a]); j = idx_of(g, pt[b - 1])
        out.append(dict(base, t=float(pt[a]), t_end=float(pt[b - 1]), v_min=float(np.nanmin(pv[a:b])), dur_s=float(pt[b - 1] - pt[a] + 0.1),
                        v_seg_median=vmed, drop_v=float(vmed - np.nanmin(pv[a:b])),
                        **state(G, i), **safety(G, i, j, cfg["screen"])))
    return out, True


# ---------------------------------------------------------------- センサーの固着・舵角 2 系統 (r27 と同じ値。元の周期で見る)
def sensor(S, G, make, base, cfg):
    C = cfg["sensor"]; g = G["g"]; edge = cfg["edge_s"]; dur = S.dur
    refs = C["stuck_ref_range"].get(make, {})
    st, n_obs = [], 0
    ts_, vs_ = S.sig("speed_kmh")
    for name, (ref, thr) in refs.items():
        t, v = S.sig(name)
        if t.size < 10:
            continue
        sp = hold(ts_, vs_, t, 0.25)
        mv = sp >= C["min_kmh"]
        if name in C.get("init_value", {}):
            mv &= ~leading_run(v, C["init_value"][name])   # 本の始めから続く初期化の値だけ除く (途中の 0 は故障の形として残す。physics-reviewer 重6)
        if not mv.any() or np.nanmax(v[mv]) - np.nanmin(v[mv]) <= C["unpopulated_range"]:
            continue                       # 埋まっていない信号 (Prius の 0x260 の舵角など)
        n_obs += 1
        tr, vr = S.sig(ref)
        same = np.r_[False, (np.diff(v) == 0)] & mv & (t > edge) & (t < dur - edge)
        for a, b in runs(same):
            t_a, t_b = t[a - 1], t[b - 1]          # 同じ値の続き: 標本 a−1 〜 b−1
            if t_b - t_a < C["stuck_s"]:
                continue
            w = (tr >= t_a) & (tr <= t_b)
            rng_ = float(np.nanpercentile(vr[w], 95) - np.nanpercentile(vr[w], 5)) if w.sum() >= 5 else np.nan   # 1 点のとげで満たさない (要2)
            if np.isfinite(rng_) and rng_ >= thr:
                i, j = idx_of(g, t_a), idx_of(g, t_b)
                st.append(dict(base, t=float(t_a), t_end=float(t_b), kind=f"stuck_{name}", signal=name, value=float(v[a]), dur_s=float(t_b - t_a),
                               ref=ref, ref_range=rng_, **state(G, i), **safety(G, i, j, cfg["screen"])))
    ap, ap_obs = [], False
    if make == "TOYOTA" and S.has("angle_37") and S.has("angle_608"):
        hz = C["angle_pair_grid_hz"]; gg = np.arange(0.0, dur, 1.0 / hz)
        a37 = hold(*S.sig("angle_37"), gg, 0.1); a608 = hold(*S.sig("angle_608"), gg, 0.1)
        sp = hold(ts_, vs_, gg, 0.25); rate = hold(*S.sig("rate_37"), gg, 0.1)
        ok = (sp >= C["min_kmh"]) & np.isfinite(a37) & np.isfinite(a608) & (gg > edge) & (gg < dur - edge)
        z0 = np.zeros(gg.size, bool)
        if "angle_608" in C.get("init_value", {}):
            t6, v6 = S.sig("angle_608"); lr = leading_run(v6, C["init_value"]["angle_608"])
            if lr.any():
                z0 = gg <= t6[lr][-1] + 0.1                # 本の始めから続く初期化の区間だけ除く (重6)
            ok &= ~z0
        if ok.sum() > 100 and np.nanmax(a608[ok]) - np.nanmin(a608[ok]) > C["unpopulated_range"]:
            ap_obs = True
            d = a37 - a608; off = float(np.median(d[ok])); dev = np.abs(d - off)
            allow = C["angle_pair_jump_deg"] + np.abs(np.nan_to_num(rate)) * C["angle_pair_tau_s"]   # 2 つのメッセージの時刻のずれ × 舵角の速さを許す (重5)
            for a, b in runs(ok & (dev >= allow)):
                if (b - a) / hz < C["angle_pair_min_s"]:
                    continue
                i, j = idx_of(g, gg[a]), idx_of(g, gg[b - 1])
                ap.append(dict(base, t=float(gg[a]), t_end=float(gg[b - 1]), dev_max=nmax(dev[a:b]), offset=off, dur_s=float((b - a) / hz),
                               zero_608_frac=float(np.mean(a608[a:b] == 0)),
                               angle=float(np.nanmean(a37[a:b])), rate_max=nmax(np.abs(rate[a:b])), **state(G, i), **safety(G, i, j, cfg["screen"])))
    return st, n_obs > 0, ap, ap_obs


# ---------------------------------------------------------------- ABS・ESP の作動と ADAS
def abs_adas(S, G, make, base, cfg, hz):
    A = cfg["abs_adas"]; g = G["g"]; edge = cfg["edge_s"]; dur = S.dur
    sigs = [n for n in A["signals"].get(make, []) if S.has(n)]
    if not sigs:
        return [], False
    adas = trailing_any(np.fmax(np.fmax(np.nan_to_num(G["ca"]), np.nan_to_num(G["req"])), np.nan_to_num(G["op"])), int(A["adas_recent_s"] * hz))
    vsc = hold(*S.sig("vsc_m"), g, 0.25) if S.has("vsc_m") else np.full(g.size, np.nan)
    on = []
    for n in sigs:
        t, v = S.sig(n); x = v > 0.5
        for k in np.flatnonzero(x[1:] & ~x[:-1]) + 1:
            i = idx_of(g, t[k])
            if G["spd"][i] * 3.6 >= cfg["moving_kmh"] and edge < t[k] < dur - edge:
                off = np.flatnonzero(~x[k:]); te = float(t[k + off[0]]) if off.size else float(t[-1])
                on.append((float(t[k]), n, i, min(te, float(t[k]) + A["max_on_s"])))
    on.sort(); out = []
    for t0, n, i, te in on:
        if out and t0 - out[-1]["t"] <= A["merge_s"]:
            if n not in out[-1]["signals"].split(","):
                out[-1]["signals"] += "," + n
            out[-1]["t_end"] = max(out[-1]["t_end"], te); continue
        out.append(dict(base, t=t0, t_end=te, signals=n, adas=int(adas[i]), vsc_m=float(vsc[i]), brake=float(G["brake"][i]),
                        acc_cmd=float(G["acc_cmd"][i]), **state(G, i), **safety(G, i, i, cfg["screen"])))
    for r in out:     # 作動中の ADAS の指令 (制御が干渉している証拠。設計どおりの解除と分ける: physics-reviewer 重3)
        i, j = idx_of(g, r["t"]), idx_of(g, r["t_end"]) + 1
        r["acc_cmd_max_abs"] = nmax(np.where(np.nan_to_num(G["ca"][i:j]) >= 0.5, G["acc_cmd"][i:j], np.nan))
        r["req_during_abs"] = float(np.nan_to_num(G["req"][i:j]).max(initial=0) >= 0.5); r["abs_on_s"] = r["t_end"] - r["t"]
    return out, True


# ---------------------------------------------------------------- エンジンの閾値 (標本の本の比べる時刻だけで決める)
def es_thresholds(ctl, cfg):
    E = cfg["engine_start"]; cal = REPO / E["calibration_segments"]
    segs = set(pd.concat([pd.read_csv(f, usecols=["seg"]) for f in sorted(cal.glob("shard_*/segments.csv"))]).seg.str.replace("/s", "", regex=False))
    C = ctl[ctl.seg.isin(segs)]
    q = E["control_quantile"]
    th = {k: dict(a_hp_ptp=float(g.a_hp_ptp.quantile(q)), jerk_max=float(g.jerk_max.quantile(q)), n_controls=int(len(g)), n_segs=int(g.seg.nunique()))
          for k, g in C.groupby("key")}
    return th, len(segs & set(ctl.seg))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--p1", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--segs", default="", help="この csv の seg 列の本だけ (試し)"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    cfg["screen"] = yaml.safe_load(open(REPO / "configs/electrical/additional_survey.yaml")); hz = cfg["screen"]["p2"]["grid_hz"]
    P = REPO / a.p1
    P1 = pd.read_csv(P / "segments.csv", low_memory=False); P1 = P1[P1.status.astype(str).str.startswith("ok")]
    if a.segs:
        P1 = P1[P1.seg.isin(set(pd.read_csv(REPO / a.segs).seg))]
    if a.limit:
        P1 = P1.head(a.limit)
    out.mkdir(parents=True)
    R = {k: [] for k in ("es", "ctl", "lv", "st", "ap", "ab")}; obs = []; t0 = time.perf_counter(); tl = 0.0
    for n, r in enumerate(P1.itertuples(index=False), 1):
        t1 = time.perf_counter(); S = Seg(P / r.file); tl += time.perf_counter() - t1
        base = dict(make=r.make, key=r.key, seg=r.seg, panda_type=r.panda_type)
        if S.dur < 5:
            obs.append(dict(seg=r.seg, make=r.make, short=True)); continue
        G = context_grid(S, r.make, cfg["screen"])
        es, ctl, o_es = engine_start(S, G, base, cfg) if r.make == "TOYOTA" else ([], [], False)
        lv, o_lv = low_volt(S, G, base, cfg)
        st, o_st, apr, o_ap = sensor(S, G, r.make, base, cfg)
        ab, o_ab = abs_adas(S, G, r.make, base, cfg, hz)
        R["es"] += es; R["ctl"] += ctl; R["lv"] += lv; R["st"] += st; R["ap"] += apr; R["ab"] += ab
        obs.append(dict(seg=r.seg, make=r.make, short=False, engine_start=o_es, low_volt=o_lv, sensor_stuck=o_st, angle_pair=o_ap, abs_adas=o_ab,
                        abs_adas_active_s=float((G["spd"] * 3.6 >= cfg["moving_kmh"]).sum() / hz)))
        if n % 2000 == 0:
            print(f"{n}/{len(P1)} {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    t_pass = time.perf_counter() - t0
    D = {k: pd.DataFrame(v) for k, v in R.items()}
    cal, n_cal = es_thresholds(D["ctl"], cfg) if len(D["ctl"]) else ({}, 0)
    th = cfg["engine_start"].get("thresholds") or {}      # 印に使うのは設定に書いた固定の値 (無ければ印を出さない: 標本の試しで値を決める段階)
    json.dump(dict(thresholds_used=th, calibration_this_run=cal, n_calibration_segs_found=n_cal, quantile=cfg["engine_start"]["control_quantile"],
                   note="印は thresholds_used (設定の固定値)。calibration_this_run はこの実行の r10 の標本の本の比べる時刻の分位 (確かめ用)"),
              open(out / "thresholds.json", "w"), ensure_ascii=False, indent=1)
    es = D["es"]
    if len(es):
        qa = es.key.map(lambda k: th.get(k, {}).get("a_hp_ptp", np.inf)); qj = es.key.map(lambda k: th.get(k, {}).get("jerk_max", np.inf))
        es["over_ahp"] = (es.a_hp_ptp > qa).astype(int); es["over_jerk"] = (es.jerk_max > qj).astype(int)
        es["mark"] = ((es.over_ahp + es.over_jerk) > 0).astype(int); es["score_ratio"] = np.fmax(es.a_hp_ptp / qa, es.jerk_max / qj)
    names = dict(es="engine_start_events", ctl="engine_start_controls", lv="low_volt_events", st="sensor_events", ap="angle_pair_events", ab="abs_events")
    for k, nm in names.items():
        D[k].to_csv(out / f"{nm}.csv", index=False)
    pd.DataFrame(obs).to_csv(out / "observable.csv", index=False)
    pd.DataFrame([dict(stage="pass_total", s=t_pass, n=len(P1)), dict(stage="load_total", s=tl, n=len(P1))]).to_csv(out / "timing.csv", index=False)
    O = pd.DataFrame(obs)
    print({k: len(v) for k, v in D.items()}, {c: int(O[c].fillna(False).sum()) for c in ("engine_start", "low_volt", "sensor_stuck", "angle_pair", "abs_adas") if c in O},
          f"{t_pass:.0f} s", sep="\n")


if __name__ == "__main__":
    main()
