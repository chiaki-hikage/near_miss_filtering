#!/usr/bin/env python3
"""「正常な範囲内だが、電気・電子的に過渡的で安全余裕の小さい状態」の横断的な予備調査 (標本、1 回の読み出し)。

本ごとに次を数え、候補の時刻を events.csv に残す。故障の判定はしない (閾値は暫定。configs/electrical/transient_margin_survey.yaml)。
  通信 (両メーカー): panda の CAN の健全性の計数、ID ごとの欠け (記録の途切れ・装置の送信と分ける)、カウンタの飛び・重複、
        トヨタのチェックサム、バスの使用率と急増。各候補に、同じ時刻の panda の取りこぼし・あふれ・CAN コアのリセットの増分を付ける
  トヨタの信号: 0/1 のチャタリング、ACC の作動・解除の繰り返し、輪速 (タイヤ径を補正)・舵角 2 系統・ヨーレートと横加速度・
        前後加速度 2 系統の不整合、生の値の固着・飽和、操舵の指令と運転者のトルクの逆向きの競合 (符号の約束を本ごとに確認)、
        ブレーキ・アクセルと ACC の指令の競合、指令の上限への張り付き、操舵の速さの上限の近く・LKA の一時的な故障、
        ABS・VSC の作動と ACC・LKA・回生の重なり、電圧 (絶対の最小・低い時間・短い落ち込みと負荷・運転の局面)
  トヨタの候補には、危険度の文脈 (制御の作動・速度・加速度・摩擦の使用率・運転者の関与・2 s 以内の解除と LKA の一時的な故障・ジャーク) を付ける。

  uv run python scripts/electrical/transient_margin_survey.py --config configs/electrical/transient_margin_survey.yaml --out out/electrical/<run>

記録の時刻 (logMonoTime) は USB でまとめて届いた時刻で、バス上の時刻ではない。ms 単位の周期のゆらぎ (ジッタ) は測らない。
候補は種類ごと・本ごとに最大 event_cap 件を乱数で残す (件数は全部数える)。
physics-reviewer の設計の確認 (2026-12-09) の指摘 #1〜#13 を反映した版。
"""
from __future__ import annotations

import argparse, hashlib, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from near_miss.io.rlog import load_schema, _decompress, complete_prefix, _payloads_to_u64, NS  # noqa: E402
from near_miss.io.can_decode import extract_bits  # noqa: E402
from electrical.vw_scan import le_bits  # noqa: E402

DT = 0.02  # 格子の刻み [s]
PANDA_COLS = ["t", "voltage", "ignition", "controls_allowed", "safety_rx_invalid", "safety_tx_blocked", "rx_buf_ovf", "tx_buf_ovf",
              "heartbeat_lost", "fault_status", "n_faults", "spi_err", "interrupt_load", "panda_type", "harness", "rx_checks_invalid"]
CS_FIELDS = ["totalErrorCnt", "totalRxLostCnt", "totalTxLostCnt", "busOffCnt", "busOff", "errorPassive", "receiveErrorCnt",
             "transmitErrorCnt", "canCoreResetCnt", "totalRxCnt", "totalTxCnt", "canSpeed"]
CUMULATIVE = ["safety_rx_invalid", "safety_tx_blocked", "rx_buf_ovf", "tx_buf_ovf", "spi_err"] + \
             [f"c{k}_{f}" for k in range(3) for f in ("totalErrorCnt", "totalRxLostCnt", "totalTxLostCnt", "busOffCnt", "canCoreResetCnt")]
LOSS_COLS = ["rx_buf_ovf"] + [f"c{k}_{f}" for k in range(3) for f in ("totalRxLostCnt", "canCoreResetCnt", "totalErrorCnt")]


# ---------------------------------------------------------------- 読み出し
class Seg:
    pass


def read_segment(path: Path, schema) -> Seg:
    raw = complete_prefix(_decompress(path))
    T, A, D, S, P = [], [], [], [], []
    for msg in schema.Event.read_multiple_bytes(raw):
        w = msg.which()
        if w == "can":
            t = msg.logMonoTime * NS
            for f in msg.can:
                T.append(t); A.append(f.address); D.append(bytes(f.dat)); S.append(f.src)
        elif w == "pandaStates":
            if len(msg.pandaStates) == 0:
                continue
            ps = msg.pandaStates[0]
            row = [msg.logMonoTime * NS, ps.voltage, int(ps.ignitionLine), int(ps.controlsAllowed), ps.safetyRxInvalid,
                   ps.safetyTxBlocked, ps.rxBufferOverflow, ps.txBufferOverflow, int(ps.heartbeatLost), str(ps.faultStatus),
                   len(ps.faults), ps.spiErrorCount, ps.interruptLoad, str(ps.pandaType), str(ps.harnessStatus),
                   int(ps.safetyRxChecksInvalid)]
            for k in range(3):
                cs = getattr(ps, f"canState{k}")
                row += [int(getattr(cs, f)) for f in CS_FIELDS]
            P.append(row)
    s = Seg()
    s.t = np.asarray(T, float); s.addr = np.asarray(A, np.int64); s.src = np.asarray(S, np.int64)
    s.dlc = np.asarray([len(d) for d in D], np.int64); s.u64 = _payloads_to_u64(D)
    s.panda = pd.DataFrame(P, columns=PANDA_COLS + [f"c{k}_{f}" for k in range(3) for f in CS_FIELDS])
    return s


def dec(s: Seg, spec: dict, intel: bool = False):
    m = (s.addr == int(spec["can_id"])) & np.isin(s.src, spec["src"])
    if not m.any():
        return np.empty(0), np.empty(0)
    if intel:
        raw = le_bits(s.u64[m], int(spec["start_bit"]), int(spec["length"]))
    else:
        raw = extract_bits(s.u64[m], int(spec["start_bit"]), int(spec["length"]), bool(spec.get("signed", False)))
    return s.t[m], raw * float(spec.get("factor", 1.0)) + float(spec.get("offset", 0.0))


def on_grid(t, v, grid, hold=0.2):
    out = np.full(grid.size, np.nan)
    if t.size == 0:
        return out
    j = np.searchsorted(t, grid, side="right") - 1
    ok = j >= 0
    ok[ok] &= (grid[ok] - t[j[ok]]) <= hold
    out[ok] = v[j[ok]]
    return out


def runs(mask: np.ndarray):
    """True の続きの (開始, 終了の次) の組。"""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def widen(mask: np.ndarray, k: int) -> np.ndarray:
    return np.convolve(np.asarray(mask, float), np.ones(2 * k + 1), "same") > 0


def nmax(x):
    x = np.asarray(x, float)
    return float(np.nanmax(x)) if np.isfinite(x).any() else np.nan


def nmin(x):
    x = np.asarray(x, float)
    return float(np.nanmin(x)) if np.isfinite(x).any() else np.nan


def nmean(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan


# ---------------------------------------------------------------- panda
def panda_inc_fn(P: pd.DataFrame):
    """時刻 t の ±w の、取りこぼし・あふれ・CAN コアのリセット・エラーの増分の合計を返す関数。"""
    if P.empty:
        return lambda t, w=0.2: np.nan
    tt = P.t.to_numpy()
    cum = np.zeros(len(P))
    for c in LOSS_COLS:
        x = P[c].to_numpy(float); d = np.diff(x, prepend=x[0]); cum += np.cumsum(np.where(d > 0, d, 0))
    def f(t, w=0.2):
        i0 = max(np.searchsorted(tt, t - w) - 1, 0); i1 = min(np.searchsorted(tt, t + w), len(tt) - 1)
        return float(cum[i1] - cum[i0])
    return f


def panda_checks(s: Seg, cfg, spd_fn, ev, cnt):
    P = s.panda
    if P.empty:
        return
    edge = cfg["edge_s"]; tt = P.t.to_numpy()
    inner = (tt > tt[0] + edge) & (tt < tt[-1] - edge)
    cnt["panda_type"] = P.panda_type.mode().iloc[0]
    for c in CUMULATIVE:
        x = P[c].to_numpy(float); d = np.diff(x)
        inc = np.where((d > 0) & inner[1:], d, 0)   # 減ったら panda の再起動 (数えない)。本の始めと終わりは数えない
        cnt[f"inc_{c}"] = float(inc.sum())
        for i in np.flatnonzero(inc > 0):
            ev.append(dict(kind=f"panda_{c}", t=tt[i + 1], value=float(inc[i]), spd=spd_fn(tt[i + 1])))
    for c in ["heartbeat_lost", "rx_checks_invalid"] + [f"c{k}_{f}" for k in range(3) for f in ("busOff", "errorPassive")]:
        cnt[f"any_{c}"] = int(P[c][inner].max()) if inner.any() else 0
    cnt["max_rx_err"] = int(P.loc[inner, [f"c{k}_receiveErrorCnt" for k in range(3)]].to_numpy().max()) if inner.any() else 0
    cnt["max_tx_err"] = int(P.loc[inner, [f"c{k}_transmitErrorCnt" for k in range(3)]].to_numpy().max()) if inner.any() else 0
    cnt["fault_status_not_none"] = int((P.fault_status != "none").sum()); cnt["max_n_faults"] = int(P.n_faults.max())
    cnt["interrupt_load_max"] = float(P.interrupt_load.max())
    sp = np.array([spd_fn(t) for t in tt])
    mv = sp >= cfg["moving_kmh"]
    off = (P.ignition == 0).to_numpy() & mv
    cnt["ignition_off_moving"] = int(off.sum())
    for i in np.flatnonzero(off)[:1]:
        ev.append(dict(kind="ignition_off_moving", t=tt[i], spd=float(sp[i])))
    # バスの使用率 (panda が数えた受信 + 送信のフレーム数 × 1 フレームの概算のビット数 / ビットレート)
    w = cfg["load"]["win_s"]
    for k in range(3):
        x = (P[f"c{k}_totalRxCnt"] + P[f"c{k}_totalTxCnt"]).to_numpy(float)
        if x.size < 30 or np.any(np.diff(x) < 0):
            continue
        edges = np.arange(tt[0] + edge, tt[-1] - edge, w)
        if edges.size < 5:
            continue
        rate = np.diff(np.interp(edges, tt, x)) / w
        kbps = float(P[f"c{k}_canSpeed"].median())
        util = rate * cfg["load"]["bits_per_frame"] / (kbps * 1000) if kbps > 0 else rate * np.nan
        med = np.median(rate)
        if med <= 0:
            continue
        r = rate / med
        cnt[f"load_bus{k}_kbps"] = kbps; cnt[f"load_bus{k}_med_fps"] = float(med)
        cnt[f"load_bus{k}_util_med"] = float(np.median(util)); cnt[f"load_bus{k}_util_max"] = float(np.max(util))
        cnt[f"load_bus{k}_max_ratio"] = float(r.max())
        for i in np.flatnonzero(r >= cfg["load"]["jump_ratio"]):
            ev.append(dict(kind="load_jump", t=edges[i], src=k, value=float(r[i]), util=float(util[i]), spd=spd_fn(edges[i])))


# ---------------------------------------------------------------- 通信
def logging_gaps(s: Seg, cfg) -> np.ndarray:
    ut = np.unique(s.t)
    d = np.diff(ut)
    k = np.flatnonzero(d > cfg["logging_gap_s"])
    return np.stack([ut[k], ut[k + 1]], axis=1) if k.size else np.empty((0, 2))


def overlaps(gaps, a, b) -> bool:
    return bool(gaps.size) and bool(np.any((gaps[:, 0] < b) & (gaps[:, 1] > a)))


def comm_checks(s: Seg, cfg, spd_fn, pinc, ev, cnt, counters):
    g = cfg["gap"]; edge = cfg["edge_s"]
    t0, t1 = s.t.min(), s.t.max()
    lg = logging_gaps(s, cfg)
    cnt["n_logging_gaps"] = int(len(lg)); cnt["logging_gap_max_s"] = float((lg[:, 1] - lg[:, 0]).max()) if len(lg) else 0.0
    for src in np.unique(s.src):
        ms = s.src == src
        ts_bus = s.t[ms]; ad_bus = s.addr[ms]
        dur = ts_bus.max() - ts_bus.min() if ts_bus.size > 1 else 0
        tx = src >= 128
        for a in np.unique(ad_bus):
            if a >= g["diag_min_id"]:      # 診断の要求・応答 (周期送信ではない)
                continue
            ta = ts_bus[ad_bus == a]
            if ta.size < g["min_frames"]:
                continue
            dt = np.diff(ta)
            per = float(np.median(dt[dt > 0])) if np.any(dt > 0) else np.inf
            if per > g["max_period_s"]:
                continue
            for i in np.flatnonzero(dt > max(g["factor"] * per, g["min_s"])):
                a0, b0 = ta[i], ta[i + 1]
                if a0 < t0 + edge or b0 > t1 - edge:
                    continue
                if overlaps(lg, a0, b0):
                    cnt["id_gap_logging"] = cnt.get("id_gap_logging", 0) + 1
                    continue
                n_other = np.count_nonzero((ts_bus > a0) & (ts_bus < b0) & (ad_bus != a))
                rate_other = np.count_nonzero(ad_bus != a) / max(dur, 1e-6)
                local = n_other >= g["other_frac"] * rate_other * (b0 - a0)
                key = ("tx_gap_" if tx else "id_gap_") + ("local" if local else "bus")
                cnt[key] = cnt.get(key, 0) + 1
                ev.append(dict(kind=key, t=a0, src=int(src), addr=int(a), dur=b0 - a0, period=per, spd=spd_fn(a0),
                               panda_loss=pinc(a0) + pinc(b0)))
        # カウンタ
        for a, (sb, ln, intel) in counters.items():
            sel = ad_bus == a
            if np.count_nonzero(sel) < g["min_frames"]:
                continue
            u = s.u64[ms][sel]; ta = ts_bus[sel]
            c = (le_bits(u, sb, ln) if intel else extract_bits(u, sb, ln, False)).astype(np.int64)
            d = np.mod(np.diff(c), 1 << ln)
            if np.mean(d == 1) < cfg["counter"]["seq_frac_min"]:
                continue
            cnt["n_counter_streams"] = cnt.get("n_counter_streams", 0) + 1
            for i in np.flatnonzero(d != 1):
                if ta[i] < t0 + edge or ta[i + 1] > t1 - edge:
                    continue
                key = ("tx_" if tx else "") + ("counter_repeat" if d[i] == 0 else "counter_skip")
                cnt[key] = cnt.get(key, 0) + 1
                ev.append(dict(kind=key, t=ta[i], src=int(src), addr=int(a), dur=ta[i + 1] - ta[i], value=int(d[i]), spd=spd_fn(ta[i]),
                               logging_overlap=int(overlaps(lg, ta[i], ta[i + 1])), panda_loss=pinc(ta[i])))


def toyota_checksum(s: Seg, cfg, spd_fn, pinc, ev, cnt):
    for a, L in cfg["toyota_checksum_ids"].items():
        m = (s.addr == int(a)) & (s.src < 128) & (s.dlc == int(L))
        if not m.any():
            continue
        u = s.u64[m]
        by = np.stack([((u >> np.uint64(8 * (7 - i))) & np.uint64(0xFF)).astype(np.int64) for i in range(8)], axis=1)
        calc = (by[:, :L - 1].sum(1) + (int(a) & 0xFF) + (int(a) >> 8) + L) & 0xFF
        bad = calc != by[:, L - 1]
        cnt[f"cksum_n_{a}"] = int(m.sum()); cnt[f"cksum_bad_{a}"] = int(bad.sum())
        for i in np.flatnonzero(bad):
            ev.append(dict(kind="checksum_bad", t=s.t[m][i], src=int(s.src[m][i]), addr=int(a), spd=spd_fn(s.t[m][i]), panda_loss=pinc(s.t[m][i])))


# ---------------------------------------------------------------- トヨタの信号
def binary_pulses(t, v, short_s, edge_lo, edge_hi):
    """両側を反対の値に挟まれた short_s 未満の続き (チャタリング) の (開始の時刻, 値, 長さ, フレーム数)。"""
    if t.size < 3:
        return []
    b = (v > 0.5).astype(np.int8)
    ch = np.flatnonzero(np.diff(b) != 0) + 1
    out = []
    for k in range(len(ch) - 1):
        i0, i1 = ch[k], ch[k + 1]
        dur = t[i1] - t[i0]
        if dur < short_s and edge_lo < t[i0] < edge_hi:
            out.append((t[i0], int(b[i0]), dur, int(i1 - i0)))
    return out


def toyota_signals(s: Seg, cfg):
    C = cfg["toyota"]
    t0, t1 = s.t.min(), s.t.max()
    grid = np.arange(t0, t1, DT)
    G = {name: on_grid(*dec(s, spec), grid) for name, spec in C.items()}
    G["yaw"] = G["yaw_raw"] * 0.244 - 125.0; G["ay"] = G["ay_raw"] * 0.03589 - 18.375; G["ax"] = G["ax_raw"] * 0.03589 - 18.375
    G["brake"] = np.where(np.isfinite(G["brake_548"]), G["brake_548"], G["brake_550"])
    G["gas"] = np.where(np.isfinite(G["gas_hyb"]), G["gas_hyb"], G["gas_ice"])
    # ACC の加速度の指令: openpilot の送信があればそれ、無ければ標準の ACC (TSS2 はカメラ = バス 2、TSS-P は DSU = バス 0)
    has = {k: np.isfinite(G[k]).sum() > 100 for k in ("accel_cmd_tx", "accel_cmd_cam", "accel_cmd_bus0")}
    src = next((k for k in ("accel_cmd_tx", "accel_cmd_cam", "accel_cmd_bus0") if has[k]), None)
    G["acc_cmd"] = G[src] if src else np.full(grid.size, np.nan)
    G["acc_cmd_src"] = src or "none"
    # ax の平滑と、ジャーク
    k = int(round(cfg["context"]["smooth_s"] / DT))
    axs = pd.Series(G["ax"]).rolling(k, center=True, min_periods=k).mean().to_numpy()
    G["jerk"] = np.gradient(axs, DT)
    G["mu_use"] = np.sqrt(G["ax"] ** 2 + G["ay"] ** 2) / 9.81
    return grid, G


def context(grid, G, t, cfg):
    """候補の時刻 t の危険度の文脈。"""
    cx = cfg["context"]
    i = int(np.clip(round((t - grid[0]) / DT), 0, grid.size - 1))
    a, b = max(i - int(0.5 / DT), 0), min(i + int(0.5 / DT) + 1, grid.size)
    f = min(i + int(cx["outcome_s"] / DT) + 1, grid.size)
    ca = G["cruise_active"]
    return dict(
        c_spd=float(G["speed_kmh"][i]), c_acc_active=float(ca[i]), c_steer_req=float(G["steer_req_tx"][i]),
        c_lka=float(G["lka_state"][i]), c_op=float(G["op_engaged"][i]) if "op_engaged" in G else np.nan,
        c_ax=nmean(G["ax"][a:b]), c_ay_abs=nmax(np.abs(G["ay"][a:b])), c_mu_use=nmax(G["mu_use"][a:b]),
        c_drv_abs=nmax(np.abs(G["drv_torque"][a:b])), c_brake=nmax(G["brake"][a:b]), c_gas=nmax(G["gas"][a:b]),
        o_acc_off=float(ca[i] == 1 and nmin(ca[i:f]) == 0), o_lka_tmpfault=float(np.isin(G["lka_state"][i:f], cx["lka_tmp_fault"]).any()),
        o_jerk_abs=nmax(np.abs(G["jerk"][i:f])), o_ax_min=nmin(G["ax"][i:f]))


def toyota_checks(s: Seg, cfg, grid, G, ev, cnt):
    C = cfg["toyota"]
    t0, t1 = grid[0], grid[-1]; edge = cfg["edge_s"]
    spd = G["speed_kmh"]; yaw, ay, ax, brake, gas = G["yaw"], G["ay"], G["ax"], G["brake"], G["gas"]
    moving = spd >= cfg["moving_kmh"]
    cnt["moving_s"] = float(np.nansum(moving) * DT)
    cnt["acc_cmd_src"] = G["acc_cmd_src"]
    cnt["brake_src"] = "548" if np.isfinite(G["brake_548"]).any() else ("550" if np.isfinite(G["brake_550"]).any() else "none")
    def spd_at(x):
        return float(spd[int(np.clip(round((x - t0) / DT), 0, grid.size - 1))])

    def add_runs(kind, mask, min_s, extra=lambda a, b: {}):
        n = 0
        for a, b in runs(mask):
            if (b - a) * DT < min_s or grid[a] < t0 + edge or grid[min(b, grid.size - 1)] > t1 - edge:
                continue
            n += 1
            ev.append(dict(kind=kind, t=grid[a], dur=(b - a) * DT, spd=nmax(spd[a:b]), **extra(a, b)))
        cnt[kind] = n

    # チャタリング (生のフレームで)
    ch = cfg["chatter"]
    for name in ch["signals"]:
        t, v = dec(s, C[name])
        if t.size == 0:
            continue
        pl = binary_pulses(t, v, ch["short_s"], t0 + edge, t1 - edge)
        cnt[f"chatter_{name}"] = len(pl)
        for (tt, val, dur, nf) in pl:
            ev.append(dict(kind=f"chatter_{name}", t=tt, value=val, dur=dur, nframes=nf, spd=spd_at(tt)))
    t, v = dec(s, C["lka_state"])
    if t.size:
        pl = binary_pulses(t, (v == ch["lka_active_value"]).astype(float), ch["short_s"], t0 + edge, t1 - edge)
        cnt["chatter_lka_active"] = len(pl)
        for (tt, val, dur, nf) in pl:
            ev.append(dict(kind="chatter_lka_active", t=tt, value=val, dur=dur, nframes=nf, spd=spd_at(tt)))
        # LKA の一時的な故障 (25・9) の立ち上がり
        tf = np.isin(v, cfg["context"]["lka_tmp_fault"]).astype(np.int8)
        up = t[np.flatnonzero(np.diff(tf) == 1) + 1]
        up = up[(up > t0 + edge) & (up < t1 - edge)]
        cnt["lka_tmp_fault_onset"] = int(up.size)
        for tt in up:
            i = int(np.clip(round((tt - t0) / DT), 0, grid.size - 1)); a = max(i - int(1 / DT), 0)
            ev.append(dict(kind="lka_tmp_fault_onset", t=tt, spd=spd_at(tt), value=nmax(np.abs(G["rate_37"][a:i + 1])),
                           cmd=nmax(np.abs(G["steer_cmd_tx"][a:i + 1]))))
    t, v = dec(s, C["cruise_active"])
    if t.size > 2:
        b = (v > 0.5).astype(np.int8); up = t[np.flatnonzero(np.diff(b) == 1) + 1]; dn = t[np.flatnonzero(np.diff(b) == -1) + 1]
        n = 0
        for u in up:
            prev_dn = dn[dn < u]
            if prev_dn.size:
                prev_up = up[up < prev_dn[-1]]
                if prev_up.size and u - prev_up[-1] <= ch["engage_cycle_s"]:
                    n += 1
                    ev.append(dict(kind="engage_cycle", t=prev_up[-1], dur=u - prev_up[-1], spd=spd_at(u)))
        cnt["engage_cycle"] = n

    sc = cfg["sensor"]
    absvsc = (np.nan_to_num(G["abs"]) + np.nan_to_num(G["vsc_m"])) > 0
    absvsc_w = widen(absvsc, int(1.0 / DT))
    # 輪速: 本ごとの各輪の比 (タイヤ径・表示の速度の差) を補正してから、1 輪だけ・同じ軸・同じ側に分ける
    W = np.stack([G["wheel_fr"], G["wheel_fl"], G["wheel_rr"], G["wheel_rl"]], 1)
    base = (spd >= sc["min_kmh"]) & (np.abs(yaw) < sc["wheel_max_yaw_dps"]) & ~absvsc_w & np.isfinite(W).all(1)
    if base.sum() > 200:
        ratio = np.nanmedian(W[base] / spd[base, None], 0)
        cnt.update({f"wheel_ratio_{n}": float(r) for n, r in zip(["fr", "fl", "rr", "rl"], ratio)})
        cnt["wheel_ratio_spread"] = float(ratio.max() - ratio.min())
        Wn = W / ratio
        dev = np.stack([Wn[:, i] - np.nanmedian(np.delete(Wn, i, 1), 1) for i in range(4)], 1)
        thr = np.maximum(sc["wheel_dev_kmh"], sc["wheel_dev_frac"] * spd)[:, None]
        over = (np.abs(dev) >= thr) & base[:, None]
        names = np.array(["FR", "FL", "RR", "RL"])
        def wextra(a, b):
            ws = names[over[a:b].any(0)]
            pat = "1輪" if len(ws) == 1 else ("同じ軸" if set(ws) in ({"FR", "FL"}, {"RR", "RL"}) else ("同じ側" if set(ws) in ({"FR", "RR"}, {"FL", "RL"}) else "その他"))
            return dict(value=nmax(np.abs(dev[a:b])), wheels="".join(ws), pattern=pat)
        add_runs("wheel_dev", over.any(1), sc["wheel_dev_min_s"], wextra)
    for nm in ("wheel_fault_fr", "wheel_fault_fl", "wheel_fault_rr", "wheel_fault_rl"):
        cnt[f"any_{nm}"] = int(np.nansum(G[nm][moving]) > 0)
    # 固着 (生の値が stuck_s 以上同じで、関連する量が動いた)
    refs = {"yaw": yaw, "angle_37": G["angle_37"], "speed": spd}
    init_ok = G["angle_init_608"] == 0
    for name, (ref, thr) in sc["stuck_ref_range"].items():
        cols = ["wheel_fr", "wheel_fl", "wheel_rr", "wheel_rl"] if name == "wheel" else [{"yaw": "yaw_raw", "ay": "ay_raw"}.get(name, name)]
        n = 0
        for col in cols:
            x = G[col]
            same = np.concatenate([[False], (np.diff(x) == 0) & np.isfinite(x[1:])]) & (spd >= sc["min_kmh"])
            if col == "angle_608":
                same &= init_ok      # 初期化中 (Prius は常に) は値が埋まっていない
            for a, b in runs(same):
                if (b - a) * DT < sc["stuck_s"]:
                    continue
                r = refs[ref][a:b]
                if np.isfinite(r).any() and np.nanmax(r) - np.nanmin(r) >= thr:
                    n += 1
                    ev.append(dict(kind=f"stuck_{col}", t=grid[a], dur=(b - a) * DT, value=float(np.nanmax(r) - np.nanmin(r)), spd=nmean(spd[a:b])))
        cnt[f"stuck_{name}"] = n
    # 2 つの舵角 (0x25 は 1.5 deg 刻み。2 つのメッセージの時刻の差 × 操舵の速さで差が出るので、操舵の速さを付ける)
    d = G["angle_37"] - G["angle_608"]
    ok = (spd >= sc["min_kmh"]) & init_ok & np.isfinite(d)
    if ok.sum() > 100:
        off = np.median(d[ok])
        add_runs("angle_pair", ok & (np.abs(d - off) >= sc["angle_pair_jump_deg"]), sc["angle_pair_min_s"],
                 lambda a, b: dict(value=nmax(np.abs(d[a:b] - off)), angle=nmean(G["angle_37"][a:b]), rate=nmax(np.abs(G["rate_37"][a:b]))))
    # ヨーレートと横加速度
    v_ms = spd / 3.6; x = v_ms * np.deg2rad(yaw)
    ok = (spd >= sc["yaw_ay_min_kmh"]) & (np.abs(ay) < sc["yaw_ay_max_ay"]) & np.isfinite(x) & np.isfinite(ay)
    if ok.sum() > 500 and np.std(x[ok]) > 0.2:
        cc = np.corrcoef(x[ok], ay[ok])[0, 1]; sgn = np.sign(cc); b0 = np.median(ay[ok] - sgn * x[ok])
        res = ay - sgn * x - b0
        cnt["yaw_ay_sign"] = float(sgn); cnt["yaw_ay_corr"] = float(abs(cc))
        add_runs("yaw_ay_mismatch", ok & (np.abs(res) >= sc["yaw_ay_resid"]), sc["yaw_ay_min_s"],
                 lambda a, b: dict(value=nmax(np.abs(res[a:b])), resid_same_sign_as_ay=float(np.sign(nmean(res[a:b])) == np.sign(nmean(ay[a:b]))),
                                   curve=float(nmax(np.abs(ay[a:b])) >= 1.0), yaw=nmean(yaw[a:b]), ay=nmean(ay[a:b])))
    # 前後加速度 2 系統 (0x24 ACCEL_X と 0x320 GVC)。尺度と符号は本ごとの回帰で
    g2 = G["gvc"]
    ok = moving & np.isfinite(ax) & np.isfinite(g2)
    if ok.sum() > 500 and np.std(g2[ok]) > 0.1:
        A = np.vstack([g2[ok], np.ones(ok.sum())]).T
        coef = np.linalg.lstsq(A, ax[ok], rcond=None)[0]
        res = ax - (coef[0] * g2 + coef[1])
        cnt["ax_gvc_slope"] = float(coef[0]); cnt["ax_gvc_corr"] = float(np.corrcoef(g2[ok], ax[ok])[0, 1])
        add_runs("ax_gvc_mismatch", ok & (np.abs(res) >= sc["ax_gvc_resid"]), sc["ax_gvc_min_s"],
                 lambda a, b: dict(value=nmax(np.abs(res[a:b])), ax=nmean(ax[a:b]), gvc=nmean(g2[a:b])))
    # 飽和 (生の符号の端)
    for col, lo, hi in [("yaw_raw", 0, 1023), ("ay_raw", 0, 1023), ("ax_raw", 0, 1023), ("angle_37", -2048 * 1.5, 2047 * 1.5),
                        ("drv_torque", -32768, 32767), ("eps_torque", -32768, 32767)]:
        xx = G[col]
        cnt[f"sat_{col}"] = int((moving & ((xx <= lo) | (xx >= hi))).sum())

    # 操舵の競合: 指令と EPS のトルクの符号の約束を、運転者のトルクが小さい区間で本ごとに確かめる
    cf = cfg["conflict"]
    req = G["steer_req_tx"] == 1; cmd = G["steer_cmd_tx"]; drv = G["drv_torque"]; eps = G["eps_torque"]
    calm = req & (np.abs(drv) < cf["calm_drv_max"]) & (np.abs(cmd) >= cf["steer_cmd_min"]) & np.isfinite(eps)
    conv = 1.0
    if calm.sum() > 50:
        agree = float(np.mean(np.sign(cmd[calm]) == np.sign(eps[calm])))
        cnt["cmd_eps_sign_agree"] = agree
        conv = 1.0 if agree >= 0.5 else -1.0
    acc_ang = np.gradient(on_grid(*dec(s, C["rate_37"]), grid), DT)   # 舵角の角加速度 [deg/s²] (ハンドルの慣性で出る反力を見分けるため)
    m = req & (np.abs(cmd) >= cf["steer_cmd_min"]) & (np.abs(drv) >= cf["drv_torque_min"]) & (np.sign(conv * cmd) != np.sign(drv))
    add_runs("conflict_steer", m, cf["steer_min_s"],
             lambda a, b: dict(value=nmax(np.abs(cmd[a:b])), drv=nmax(np.abs(drv[a:b])), eps=nmax(np.abs(eps[a:b])),
                               yaw=nmax(np.abs(yaw[a:b])), ang_acc=nmax(np.abs(acc_ang[a:b])), rate=nmax(np.abs(G["rate_37"][a:b])),
                               lka=nmin(G["lka_state"][a:b]), override=nmax(G["steer_override"][a:b]), blinker=nmax(G["blinker"][a:b])))
    # 前後の競合 (ACC の作動中)
    acc = G["acc_cmd"]; ca = G["cruise_active"] == 1
    add_runs("conflict_brake", ca & (brake == 1) & (acc >= cf["brake_cmd_pos"]), cf["long_min_s"],
             lambda a, b: dict(value=nmax(acc[a:b])))
    def gas_extra(a, b):
        f = min(b + int(1.0 / DT), grid.size)
        return dict(value=nmin(acc[a:b]), gas=nmax(gas[a:b]), ax_after=nmin(ax[b:f]), jerk_after=nmax(np.abs(G["jerk"][b:f])))
    add_runs("conflict_gas", ca & (gas >= cf["gas_min"]) & (acc <= cf["gas_cmd_neg"]), cf["long_min_s"], gas_extra)
    # 張り付き
    sa = cfg["saturation"]
    add_runs("sat_steer_cmd", req & (np.abs(cmd) >= sa["steer_cmd_abs"]) & (spd >= sa["steer_min_kmh"]), sa["steer_min_s"],
             lambda a, b: dict(value=nmax(np.abs(cmd[a:b])), eps=nmax(np.abs(eps[a:b])), drv=nmax(np.abs(drv[a:b])),
                               yaw=nmax(np.abs(yaw[a:b])), ay=nmax(np.abs(ay[a:b]))))
    add_runs("sat_accel_cmd", ca & (acc <= sa["accel_cmd"]), sa["accel_min_s"], lambda a, b: dict(value=nmin(acc[a:b]), ax_min=nmin(ax[a:b])))
    add_runs("steer_rate_near_limit", req & (np.abs(G["rate_37"]) >= sa["steer_rate_dps"]) & moving, sa["steer_rate_min_s"],
             lambda a, b: dict(value=nmax(np.abs(G["rate_37"][a:b])), lka=nmin(G["lka_state"][a:b])))
    # 干渉: ABS・VSC の立ち上がり (FVSCM の意味は DBC に注記が無く未確認)
    for nm in ("abs", "vsc_m"):
        xx = np.nan_to_num(G[nm]) > 0
        up = [i for i in np.flatnonzero(np.diff(xx.astype(np.int8)) == 1) + 1 if moving[i] and t0 + edge < grid[i] < t1 - edge]
        cnt[f"{nm}_onsets"] = len(up)
        for i in up:
            ev.append(dict(kind=f"{nm}_onset", t=grid[i], spd=float(spd[i]), fdrv=float(G["fdrvreal"][i]), brake_force=float(G["brake_force"][i]),
                           acc_cmd=float(acc[i])))

    # 電圧 (panda が tres のときだけ)
    P = s.panda
    if not P.empty and P.panda_type.mode().iloc[0] == "tres":
        vc = cfg["voltage"]
        vt = P.t.to_numpy(); vv = P.voltage.to_numpy(float) / 1000
        gi = np.clip(np.round((vt - t0) / DT).astype(int), 0, grid.size - 1)
        mvv = spd[gi] >= cfg["moving_kmh"]
        inner = (vt > t0 + edge) & (vt < t1 - edge)
        if (mvv & inner).any():
            cnt["v_min_moving"] = float(vv[mvv & inner].min())
            for thr in vc["below_v"]:
                cnt[f"v_below_{thr}_s"] = float(((vv < thr) & mvv & inner).sum() * 0.1)
        k = int(round(vc["ref_s"] * 10))
        ref = pd.Series(vv).shift(1).rolling(k, min_periods=k).median().to_numpy()
        drop = ((ref - vv) >= vc["drop_v"]) & inner
        axv = ax[gi]
        cls = np.where(axv > vc["ax_class"], "acc", np.where(axv < -vc["ax_class"], "dec", "cru"))
        epsabs = np.abs(G["eps_torque"]); hi = np.nanpercentile(epsabs[moving], vc["eps_pct"]) if np.isfinite(epsabs[moving]).sum() > 100 else np.inf
        w = int(vc["load_window_s"] / DT)
        loads = {"eps": widen(epsabs >= hi, w), "brake": widen(np.nan_to_num(G["brake_force"]) >= vc["brake_force_high"], w),
                 "absvsc": widen(absvsc, w)}
        for nm, L in loads.items():
            lv = L[gi]
            for c in ("acc", "dec", "cru"):
                sel = mvv & np.isfinite(ref) & (cls == c)
                cnt[f"v_n_{nm}_{c}"] = int((sel & lv).sum()); cnt[f"v_drop_{nm}_{c}"] = int((sel & lv & drop).sum())
                cnt[f"v_n_no{nm}_{c}"] = int((sel & ~lv).sum()); cnt[f"v_drop_no{nm}_{c}"] = int((sel & ~lv & drop).sum())
        # エンジンの始動 (走行の条件で絞らない。HV は MG1 で始動するので 12 V の始動の負荷が無い)
        eng = np.nan_to_num(G["engine_running"]); up = np.flatnonzero(np.diff(eng) > 0) + 1
        es = widen(np.isin(np.arange(grid.size), up), int(0.5 / DT))[gi]
        cnt["v_n_engstart"] = int((es & np.isfinite(ref)).sum()); cnt["v_drop_engstart"] = int((es & drop).sum())
        onset = drop & ~np.concatenate([[False], drop[:-1]])
        for i in np.flatnonzero(onset & mvv):
            ev.append(dict(kind="voltage_drop", t=vt[i], value=float(ref[i] - vv[i]), v=float(vv[i]), spd=float(spd[gi[i]]),
                           ax_before=nmean(ax[max(gi[i] - int(1 / DT), 0):gi[i]]), ax_after=nmean(ax[gi[i]:gi[i] + int(0.5 / DT)]),
                           **{f"load_{nm}": int(L[gi[i]]) for nm, L in loads.items()}))


# ---------------------------------------------------------------- 全体
def dbc_counters(paths, intel: bool) -> dict:
    out = {}
    for p in paths:
        cur = None
        for line in open(p, errors="ignore"):
            mb = re.match(r"BO_ (\d+) ", line)
            if mb:
                cur = int(mb.group(1)); continue
            mc = re.match(r"\s*SG_ \w*COUNTER\w* : (\d+)\|(\d+)@([01])", line)
            if mc and cur is not None and cur not in out:
                out[cur] = (int(mc.group(1)), int(mc.group(2)), mc.group(3) == "1")
    return out


def check_dbcs(cfg) -> list[str]:
    paths = []
    for p, h in cfg["counter"]["dbcs"].items():
        fp = Path(p) if p.startswith("/") else REPO / p
        got = hashlib.sha256(fp.read_bytes()).hexdigest()
        if got != h:
            raise SystemExit(f"DBC の sha256 が違う: {fp} {got}")
        paths.append(str(fp))
    return paths


def cap_events(ev, cap, rng):
    if not ev:
        return ev
    df = pd.DataFrame(ev)
    keep = []
    for _, g in df.groupby("kind"):
        keep.append(g if len(g) <= cap else g.iloc[np.sort(rng.permutation(len(g))[:cap])])
    return pd.concat(keep).to_dict("records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config))
    out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    sm = cfg["sample"]
    S = pd.read_csv(REPO / sm["source_csv"])
    rng = np.random.default_rng(sm["seed"])
    pick = [g.iloc[rng.permutation(len(g))[:sm["per_vehicle_max"]]] for _, g in S.groupby(["make", "dongle"])]
    S = pd.concat(pick).reset_index(drop=True)
    if a.limit:
        S = S.iloc[:a.limit]
    S.to_csv(out / "sample.csv", index=False)
    dbcs = check_dbcs(cfg)
    cnt_vw = dbc_counters([p for p in dbcs if "vw" in p], True)
    cnt_ty = dbc_counters([p for p in dbcs if "toyota" in p], False)
    schema = load_schema()
    print(f"標本 {len(S)} 本 (VW {int((S.make == 'VW').sum())}、トヨタ {int((S.make == 'TOYOTA').sum())})。カウンタの定義 VW {len(cnt_vw)}・トヨタ {len(cnt_ty)} ID", flush=True)
    rows, events, t_start = [], [], time.time()
    for i, r in S.iterrows():
        root = sm["vw_root"] if r.make == "VW" else sm["toyota_root"]
        cnt = {"make": r.make, "key": r.key, "dongle": r.dongle, "seg": r.seg}
        ev = []
        try:
            s = read_segment(REPO / root / r.seg / "rlog.zst", schema)
            cnt["dur_s"] = float(s.t.max() - s.t.min())
            pinc = panda_inc_fn(s.panda)
            if r.make == "VW":
                ts, v = dec(s, cfg["vw"]["speed_kmh"], intel=True)
                def spd_fn(x, ts=ts, v=v):
                    j = np.searchsorted(ts, x) - 1
                    return float(v[j]) if 0 <= j < v.size else np.nan
                cnt["moving_s"] = float(np.sum(np.diff(ts)[v[:-1] >= cfg["moving_kmh"]])) if ts.size > 1 else 0.0
                counters, grid = cnt_vw, None
            else:
                grid, G = toyota_signals(s, cfg)
                G["op_engaged"] = on_grid(s.panda.t.to_numpy(), s.panda.controls_allowed.to_numpy(float), grid, 0.3) if not s.panda.empty else np.full(grid.size, np.nan)
                spd_fn = lambda x, g=grid, sp=G["speed_kmh"]: float(sp[int(np.clip(round((x - g[0]) / DT), 0, g.size - 1))])
                toyota_checks(s, cfg, grid, G, ev, cnt)
                toyota_checksum(s, cfg, spd_fn, pinc, ev, cnt)
                counters = cnt_ty
            comm_checks(s, cfg, spd_fn, pinc, ev, cnt, counters)
            panda_checks(s, cfg, spd_fn, ev, cnt)
            ev = cap_events(ev, cfg["event_cap"], rng)
            if grid is not None:
                for e in ev:
                    e.update(context(grid, G, e["t"], cfg))
        except Exception as e:  # 壊れた本は理由を残して飛ばす
            cnt["error"] = repr(e)[:200]
        rows.append(cnt)
        for e in ev:
            e.update(seg=r.seg, make=r.make, key=r.key)
        events += ev
        if (i + 1) % 200 == 0 or i + 1 == len(S):
            print(f"{i + 1}/{len(S)} {time.time() - t_start:.0f} s", flush=True)
            pd.DataFrame(rows).to_csv(out / "segments.csv", index=False)
            pd.DataFrame(events).to_csv(out / "events.csv", index=False)
    print(f"終了 {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
