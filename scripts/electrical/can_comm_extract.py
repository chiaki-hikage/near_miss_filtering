#!/usr/bin/env python3
"""CAN の通信の限界・異常の波及の調査: 標本の rlog を 1 回読み、ID ごとの記録の間隔の統計と、長い間隔 (欠けの候補)、
記録の途切れ、P1 (r49) に無い pandaStates の項目を本ごとに残す。判定はしない (can_comm_screen.py)。

  uv run python scripts/electrical/can_comm_extract.py --config configs/electrical/can_comm_survey.yaml --out out/electrical/<run> [--limit N]

時刻は rlog の記録の時刻 (logMonoTime。約 10 ms ごとのまとまり)。バス上の受信時刻ではない (busTime は全フレームで 0: 2026-12-15 の確認)。
本ごとの npz:
  ids_*      (src, addr) ごと: フレームの数・DLC の最頻値・周期 (間隔の中央値。10 ms 未満は数の率)・帯の中の割合・間隔の分位・最大
  gap_*      周期の gap_keep_ratio 倍以上かつ gap_keep_min_s 以上の間隔: 始まりの時刻・長さ・その間の同じ src のほかの ID の数・ほかの src の数・記録の途切れとの重なり
  lg_*       記録の途切れ (can の記録の間 ≥ logging_gap_s)
  px_*       pandaStates の追加の項目 (SPI のエラー・心拍の喪失・安全の rx 確認・faults・割り込みの率・各バスのエラーの状態)
"""
from __future__ import annotations
import argparse, sys, time, traceback
from pathlib import Path
import numpy as np, pandas as pd, yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from near_miss.io.rlog import load_schema, _decompress, complete_prefix, NS, _payloads_to_u64  # noqa: E402
from near_miss.io.can_decode import extract_bits  # noqa: E402
from near_miss import shard  # noqa: E402

PX = ["spiErrorCount", "heartbeatLost", "safetyRxChecksInvalid", "interruptLoad", "rxBufferOverflow", "txBufferOverflow"]
PXC = ["busOff", "errorPassive", "errorWarning", "irq0CallRate", "irq1CallRate"]
ERR = {"noError": 0, "stuffError": 1, "formError": 2, "ackError": 3, "bit1Error": 4, "bit0Error": 5, "crcError": 6, "noChange": 7}


def le_bits(u, start, length):
    """Intel (@1) のビットの取り出し。r27 と同じ関数 (scripts/electrical/vw_scan.le_bits: バイトを逆にしてから取る)。"""
    sys.path.insert(0, str(REPO / "scripts"))
    from electrical.vw_scan import le_bits as _le  # noqa: E402
    return _le(u, start, length)


def counter_events(t, addr, src, u64, dlc, make, C):
    """カウンタの飛び・重複とトヨタのチェックサムの不一致 (r27 の transient_margin_survey.comm_checks・toyota_checksum と同じ定義)。
    r27 と違い、種類ごと・本ごとの上限 (event_cap) で間引かない。t は本の先頭からの秒。"""
    T, K, Sx, Ax = [], [], [], []
    edge = C["edge_s"]; t0, t1 = t.min(), t.max()
    for sx in np.unique(src):
        ms = src == sx; ts_bus = t[ms]; ad_bus = addr[ms]; ub = u64[ms]; tx = sx >= 128
        for a, (sb, ln, intel) in C["counters"][make].items():
            sel = ad_bus == a
            if np.count_nonzero(sel) < C["min_frames"]:
                continue
            u = ub[sel]; ta = ts_bus[sel]
            c = (le_bits(u, sb, ln) if intel else extract_bits(u, sb, ln, False)).astype(np.int64)
            d = np.mod(np.diff(c), 1 << ln)
            if np.mean(d == 1) < C["seq_frac_min"]:
                continue
            for i in np.flatnonzero(d != 1):
                if ta[i] < t0 + edge or ta[i + 1] > t1 - edge:
                    continue
                T.append(ta[i]); K.append(("tx_" if tx else "") + ("counter_repeat" if d[i] == 0 else "counter_skip")); Sx.append(sx); Ax.append(a)
    if make == "TOYOTA":
        for a, L in C["toyota_checksum_ids"].items():
            m = (addr == int(a)) & (src < 128) & (dlc == int(L))
            if not m.any():
                continue
            u = u64[m]
            by = np.stack([((u >> np.uint64(8 * (7 - i))) & np.uint64(0xFF)).astype(np.int64) for i in range(8)], axis=1)
            calc = (by[:, :L - 1].sum(1) + (int(a) & 0xFF) + (int(a) >> 8) + L) & 0xFF
            for i in np.flatnonzero(calc != by[:, L - 1]):
                T.append(t[m][i]); K.append("checksum_bad"); Sx.append(int(src[m][i])); Ax.append(int(a))
    return {"cnt_t": np.asarray(T, np.float64), "cnt_kind": np.asarray(K, dtype="U20"), "cnt_src": np.asarray(Sx, np.int32), "cnt_addr": np.asarray(Ax, np.int32)}


def read(path: Path, schema, keep_payload=False):
    raw = complete_prefix(_decompress(path))
    T, A, S, L, P, faults, D = [], [], [], [], [], [], []
    for msg in schema.Event.read_multiple_bytes(raw):
        w = msg.which()
        if w == "can":
            t = msg.logMonoTime * NS
            for f in msg.can:
                T.append(t); A.append(f.address); S.append(f.src); L.append(len(f.dat))
                if keep_payload:
                    D.append(bytes(f.dat))
        elif w == "pandaStates" and len(msg.pandaStates):
            ps = msg.pandaStates[0]
            row = [msg.logMonoTime * NS] + [float(getattr(ps, k)) for k in PX]
            for k in range(3):
                c = getattr(ps, f"canState{k}")
                row += [float(getattr(c, f)) for f in PXC] + [ERR.get(str(c.lastError), -1), ERR.get(str(c.lastStoredError), -1)]
            P.append(row); faults.append(",".join(str(x) for x in ps.faults))
    t = np.asarray(T, float); o = np.argsort(t, kind="stable")
    u = _payloads_to_u64(D)[o] if keep_payload else None
    return t[o], np.asarray(A, np.int64)[o], np.asarray(S, np.int64)[o], np.asarray(L, np.int64)[o], np.asarray(P, float), faults, u


def process(path: Path, cfg, schema, make=None) -> dict:
    E = cfg["extract"]; CC = cfg.get("counter_events")
    t, addr, src, dlc, P, faults, u64 = read(path, schema, keep_payload=bool(CC))
    if t.size == 0:
        return {}
    t0 = float(t[0]); t = t - t0
    out = {"t0": np.float64(t0)}
    if CC:
        out.update(counter_events(t, addr, src, u64, dlc, make, CC))
    # 記録の途切れ (can の記録の時刻の間)
    tu = np.unique(t); dtu = np.diff(tu); lg = np.where(dtu >= E["logging_gap_s"])[0]
    out["lg_t"] = tu[lg].astype(np.float32); out["lg_dur"] = dtu[lg].astype(np.float32)
    lg_s, lg_e = tu[lg], tu[lg + 1]
    # ID ごと
    key = src * (1 << 32) + addr
    o = np.lexsort((t, key)); ks, ts, ds = key[o], t[o], dlc[o]
    uk, first, cnt = np.unique(ks, return_index=True, return_counts=True)
    qs = E["jitter_q"]; rows = []; gaps = []
    src_t = {s_: t[src == s_] for s_ in np.unique(src)}
    for k_, f_, n_ in zip(uk, first, cnt):
        tt = ts[f_:f_ + n_]; s_, a_ = int(k_ >> 32), int(k_ & 0xFFFFFFFF)
        dl = int(np.bincount(ds[f_:f_ + n_]).argmax())
        if n_ < E["periodic"]["min_frames"]:
            rows.append([s_, a_, n_, dl, np.nan, np.nan] + [np.nan] * len(qs) + [np.nan]); continue
        dt = np.diff(tt); med = float(np.median(dt)); span = float(tt[-1] - tt[0])
        per = med if med >= E["periodic"]["min_period_s"] else span / max(n_ - 1, 1)
        band = float(np.mean((dt >= 0.5 * per) & (dt <= 1.5 * per))) if med >= E["periodic"]["min_period_s"] else np.nan
        rows.append([s_, a_, n_, dl, per, band] + list(np.quantile(dt, qs)) + [float(dt.max())])
        thr = max(E["gap_keep_ratio"] * per, E["gap_keep_min_s"])
        for i in np.where(dt >= thr)[0]:
            a0, a1 = tt[i], tt[i + 1]
            same = src_t[s_]; n_same = int(np.sum((same > a0) & (same < a1)))
            n_other = int(sum(np.sum((v > a0) & (v < a1)) for s2, v in src_t.items() if s2 != s_))
            ov = float(np.sum(np.clip(np.minimum(lg_e, a1) - np.maximum(lg_s, a0), 0, None)))
            gaps.append([s_, a_, a0, a1 - a0, per, n_same, n_other, ov])
    R = np.asarray(rows, float)
    out["ids"] = R.astype(np.float32)
    out["ids_cols"] = np.array(["src", "addr", "n", "dlc", "period", "band"] + [f"q{int(q*100):02d}" for q in qs] + ["dtmax"])
    G = np.asarray(gaps, float) if gaps else np.empty((0, 8))
    out["gaps"] = G; out["gaps_cols"] = np.array(["src", "addr", "t", "dur", "period", "n_same_src", "n_other_src", "logging_overlap_s"])
    if len(P):
        P[:, 0] -= t0; out["px"] = P.astype(np.float32)
        out["px_cols"] = np.array(["t"] + PX + [f"c{k}_{f}" for k in range(3) for f in PXC + ["lastError", "lastStoredError"]])
        out["px_faults"] = np.array(faults)
    return out


def load_cfg(path: Path) -> dict:
    """設定を読む。base_config があれば土台にして鍵を上書きする。counter_events があれば、DBC の COUNTER の定義を読む (sha256 を確かめる)。"""
    cfg = yaml.safe_load(open(path))
    if "base_config" in cfg:
        base = yaml.safe_load(open(REPO / cfg["base_config"]))
        for k, v in cfg.items():          # 1 段だけ深く合わせる (screen・review の一部の鍵だけを変えるため)
            if k == "base_config":
                continue
            base[k] = {**base[k], **v} if isinstance(v, dict) and isinstance(base.get(k), dict) else v
        cfg = base
    CC = cfg.get("counter_events")
    if CC:
        sys.path.insert(0, str(REPO / "scripts"))
        from electrical.transient_margin_survey import check_dbcs, dbc_counters  # noqa: E402  r27 と同じ定義
        tm = yaml.safe_load(open(REPO / CC["survey_config"]))
        paths = check_dbcs(tm)
        CC["counters"] = {"VW": dbc_counters([p for p in paths if "vw" in p], True), "TOYOTA": dbc_counters([p for p in paths if "toyota" in p], False)}
        CC.update(edge_s=tm["edge_s"], min_frames=tm["gap"]["min_frames"], seq_frac_min=tm["counter"]["seq_frac_min"],
                  toyota_checksum_ids=tm["toyota_checksum_ids"])
    return cfg


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0); shard.add_args(ap)
    a = ap.parse_args(); cfg = load_cfg(REPO / a.config); out = REPO / a.out
    (out / "seg").mkdir(parents=True, exist_ok=True)
    segs = shard.select(REPO, cfg["segments_csv"], a); sfx = shard.suffix(a)
    if a.limit:
        segs = pd.concat([segs[segs.make == "TOYOTA"].head(a.limit), segs[segs.make == "VW"].head(max(1, a.limit // 4))])
    schema = load_schema(); rows = []; t_start = time.time(); log = open(out / f"progress{sfx}.log", "a")
    prev = shard.previous_rows(out / f"segments{sfx}.csv")
    for k, r in enumerate(segs.itertuples(index=False)):
        i = r.idx
        f = out / "seg" / f"{i:05d}.npz"
        base = dict(idx=i, make=r.make, key=r.key, dongle=r.dongle, seg=r.seg, file=f"seg/{i:05d}.npz")
        if f.exists():
            rows.append(prev.get(i, dict(base, status="ok_prev"))); continue
        if i in prev and prev[i].get("status") == "no_can":
            rows.append(prev[i]); continue
        t1 = time.time()
        try:
            res = process(REPO / cfg["roots"][r.make] / r.seg / "rlog.zst", cfg, schema, r.make)
            if res:
                shard.atomic_savez(f, **res); rows.append(dict(base, status="ok", n_gaps=len(res["gaps"]), n_lg=len(res["lg_t"]), read_s=round(time.time() - t1, 2)))
            else:
                rows.append(dict(base, status="no_can"))
        except Exception as e:  # noqa: BLE001
            rows.append(dict(base, status=f"error: {type(e).__name__}: {e}")); traceback.print_exc(file=log)
        if k % 200 == 0:
            print(f"{k}/{len(segs)} {time.time() - t_start:.0f}s", file=log, flush=True)
            shard.atomic_csv(pd.DataFrame(rows), out / f"segments{sfx}.csv")
    shard.atomic_csv(pd.DataFrame(rows), out / f"segments{sfx}.csv")
    print(f"done {len(rows)} {time.time() - t_start:.0f}s", file=log, flush=True)


if __name__ == "__main__":
    main()
