"""電気・電子系の追加調査の P1: 標本 (6,066 本) の rlog を 1 回だけ読み、P2 のスクリーニングに要る値を本ごとに残す。

計画: docs/electrical_additional_plan.md §3.2 (P1)・§3.6 (P0)・§3.7 (physics-reviewer の要対応 5 点)。
本ごとに seg/<番号>.npz (圧縮) を出す。
  - 元の周期の信号: s_<名前>_t (本の先頭の記録時刻 t0 からの秒、float32。t0 は float64 で別に持つ)、s_<名前>_v (float32)。
    20 Hz に載せ替えない (過渡のピーク・変化の速さを失わないため)
  - pandaStates の生の値: p_t、p_voltage (mV、そのまま)、許可・送信の遮断・あふれ、canState 0〜2 の累積の計数 (受信・送信・転送・
    totalTxLostCnt・受信の取りこぼし・エラー・コアのリセット・バスオフ・TEC・REC)。差も率も取らない (P2 で Δt で割る: 要対応 #5)
  - pandaStates の間 (約 0.1 s) ごとの、記録のフレームの数とビット数 (src ごと)。ビット数は標準 ID の 47 + 8·DLC (スタッフィングなし) と、
    スタッフィングの最悪の値を足した上限の 2 つ (正確なスタッフィングはデータのビット列が要り、計算が重いので上下の範囲で持つ)
  - 同じ間ごとの ID ごとのフレームの数 (src·4096 + ID の列)
  - トヨタ: レーダーのトラックからの先行車 (20 Hz。acc_handover の lead_tracks と同じ)
ProcessPoolExecutor は使わない (Sandbox)。途中で止まっても、出力済みの本は読み飛ばして続きから流せる。
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from near_miss.io.rlog import load_schema, _decompress, complete_prefix, _payloads_to_u64, NS  # noqa: E402
from near_miss.io.can_decode import extract_bits  # noqa: E402
from electrical.vw_scan import le_bits  # noqa: E402
from acc_handover.toyota_scan import lead_tracks  # noqa: E402

PANDA_SCALARS = ["voltage", "controlsAllowed", "safetyTxBlocked", "safetyRxInvalid", "rxBufferOverflow", "txBufferOverflow", "ignitionLine"]
CS = ["totalRxCnt", "totalTxCnt", "totalFwdCnt", "totalTxLostCnt", "totalRxLostCnt", "totalErrorCnt", "canCoreResetCnt", "busOffCnt",
      "transmitErrorCnt", "receiveErrorCnt", "canSpeed"]


def read(path: Path, schema):
    raw = complete_prefix(_decompress(path))
    T, A, D, S, P, meta = [], [], [], [], [], {}
    for msg in schema.Event.read_multiple_bytes(raw):
        w = msg.which()
        if w == "can":
            t = msg.logMonoTime * NS
            for f in msg.can:
                T.append(t); A.append(f.address); D.append(bytes(f.dat)); S.append(f.src)
        elif w == "pandaStates" and len(msg.pandaStates):
            ps = msg.pandaStates[0]
            row = [msg.logMonoTime * NS] + [int(getattr(ps, k)) for k in PANDA_SCALARS]
            for k in range(3):
                c = getattr(ps, f"canState{k}")
                row += [int(getattr(c, f)) for f in CS]
            P.append(row)
            meta.setdefault("panda_type", str(ps.pandaType)); meta.setdefault("harness", str(ps.harnessStatus))
    s = SimpleNamespace()
    s.t = np.asarray(T, float); s.addr = np.asarray(A, np.int64); s.src = np.asarray(S, np.int64)
    s.dlc = np.asarray([len(d) for d in D], np.int64); s.u64 = _payloads_to_u64(D)
    s.P = np.asarray(P, float) if P else np.empty((0, 1 + len(PANDA_SCALARS) + 3 * len(CS)))
    s.meta = meta
    o = np.argsort(s.t, kind="stable")
    for k in ("t", "addr", "src", "dlc", "u64"):
        setattr(s, k, getattr(s, k)[o])
    return s


def decode(s, spec: dict, intel: bool):
    m = (s.addr == int(spec["can_id"])) & np.isin(s.src, spec["src"])
    if not m.any():
        return np.empty(0), np.empty(0)
    if intel:
        raw = le_bits(s.u64[m], int(spec["start_bit"]), int(spec["length"])).astype(float)
        if "sign_bit" in spec:
            raw = np.where(le_bits(s.u64[m], int(spec["sign_bit"]), 1) == 1, -raw, raw)
    else:
        raw = extract_bits(s.u64[m], int(spec["start_bit"]), int(spec["length"]), bool(spec.get("signed", False))).astype(float)
    return s.t[m], raw * float(spec.get("factor", 1.0)) + float(spec.get("offset", 0.0))


def toyota_specs(cfg, survey):
    sp = {k: v for k, v in survey["toyota"].items() if k not in cfg["toyota_drop"]}
    sp.update(cfg["toyota_extra"])
    return sp


def frame_bins(s, edges: np.ndarray, srcs: list[int]):
    """pandaStates の時刻の間 (edges[i-1], edges[i]] ごとの、src ごとのフレームの数とビット数 (下限・上限)、ID ごとの数。"""
    nb = edges.size - 1
    b = np.searchsorted(edges, s.t, side="left") - 1          # t が (edges[b], edges[b+1]] に入る
    ok = (b >= 0) & (b < nb)
    ext = s.addr > 0x7FF
    base = np.where(ext, 67, 47) + 8 * s.dlc                    # SOF〜IFS (スタッフィングなし)
    stuff_max = (np.where(ext, 54, 34) + 8 * s.dlc - 1) // 4    # スタッフィングの最悪 (SOF〜CRC)
    out = {}
    for src in srcs:
        m = ok & (s.src == src)
        out[f"b_n_{src}"] = np.bincount(b[m], minlength=nb).astype(np.int32)
        out[f"b_bitmin_{src}"] = np.bincount(b[m], weights=base[m], minlength=nb).astype(np.int32)
        out[f"b_bitmax_{src}"] = np.bincount(b[m], weights=(base + stuff_max)[m], minlength=nb).astype(np.int32)
    key = s.src * 4096 + s.addr
    keys, inv = np.unique(key[ok], return_inverse=True)
    mat = np.zeros((nb, keys.size), np.uint16)
    np.add.at(mat, (b[ok], inv), 1)
    out["id_keys"] = keys.astype(np.int32); out["id_counts"] = mat
    return out


def process(seg: str, make: str, key: str, root: Path, specs: dict, cfg, lead_cfg, schema) -> dict:
    s = read(root / seg / "rlog.zst", schema)
    if s.t.size == 0:
        return dict(status="no_can")
    t0 = float(min(s.t[0], s.P[0, 0] if len(s.P) else s.t[0]))
    out = {"t0": np.float64(t0)}
    nsig = {}
    for name, spec in specs.items():
        t, v = decode(s, spec, intel=(make == "VW"))
        nsig[name] = t.size
        if t.size:
            out[f"s_{name}_t"] = (t - t0).astype(np.float32); out[f"s_{name}_v"] = v.astype(np.float32)
    if make == "TOYOTA":   # 0x24 の生の値を物理量に (r27 と同じ式。ax の符号は車両で逆のことがある: r46)
        for raw, (name, a, b) in {"yaw_raw": ("yaw", 0.244, -125.0), "ay_raw": ("ay", 0.03589, -18.375), "ax_raw": ("ax", 0.03589, -18.375)}.items():
            if f"s_{raw}_v" in out:
                out[f"s_{name}_t"] = out.pop(f"s_{raw}_t"); out[f"s_{name}_v"] = (out.pop(f"s_{raw}_v") * a + b).astype(np.float32)
    # pandaStates (生の値)
    P = s.P
    out["p_t"] = (P[:, 0] - t0).astype(np.float64)
    for j, k in enumerate(PANDA_SCALARS):
        out[f"p_{k}"] = P[:, 1 + j].astype(np.int64)
    off = 1 + len(PANDA_SCALARS)
    for c in range(3):
        for j, f in enumerate(CS):
            out[f"p_c{c}_{f}"] = P[:, off + c * len(CS) + j].astype(np.int64)
    if len(P) >= 2:
        out.update(frame_bins(s, P[:, 0], cfg["bin_srcs"]))
    # 先行車 (トヨタ、20 Hz)
    if make == "TOYOTA" and "s_speed_kmh_t" in out:
        hz = float(cfg["lead_grid_hz"])
        grid = np.arange(s.t[0], s.t[-1], 1.0 / hz)
        st, sv = out["s_speed_kmh_t"].astype(float) + t0, out["s_speed_kmh_v"].astype(float)
        j = np.clip(np.searchsorted(st, grid, side="right") - 1, 0, st.size - 1)
        spd = np.where(np.abs(grid - st[j]) <= 0.5, sv[j] / 3.6, np.nan)
        rx = SimpleNamespace(can=SimpleNamespace(address=s.addr, src=s.src, payload_u64=s.u64, t=s.t))
        lc = dict(lead_cfg); lc["grid_hz"] = hz
        L = lead_tracks(rx, grid, spd, key, lc)
        out["lead_t0"] = np.float64(grid[0] - t0) if grid.size else np.float64(0); out["lead_dt"] = np.float64(1.0 / hz)
        for k, v in L.items():
            out[k] = np.asarray(v, np.float32)
    row = dict(status="ok", n_frames=int(s.t.size), n_panda=int(len(P)), dur_s=float(s.t[-1] - s.t[0]), **s.meta)
    row.update({f"n_{k}": v for k, v in nsig.items()})
    return row, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="試しの本数 (0 で全部)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config))
    survey = yaml.safe_load(open(REPO / cfg["survey_config"]))
    lead_cfg = yaml.safe_load(open(REPO / cfg["lead_config"]))   # lead_tracks は lead と grid_hz を読む
    segs = pd.read_csv(REPO / cfg["segments_csv"], low_memory=False)[["make", "key", "dongle", "seg"]]
    if a.limit:
        segs = pd.concat([segs[segs.make == "TOYOTA"].head(a.limit), segs[segs.make == "VW"].head(max(1, a.limit // 4))])
    out = REPO / a.out
    (out / "seg").mkdir(parents=True, exist_ok=True)
    schema = load_schema()
    specs = {"TOYOTA": toyota_specs(cfg, survey), "VW": cfg["vw"]}
    roots = {"TOYOTA": REPO / survey["sample"]["toyota_root"], "VW": REPO / survey["sample"]["vw_root"]}
    rows, t_start = [], time.time()
    log = open(out / "progress.log", "a")
    for i, r in enumerate(segs.itertuples(index=False)):
        f = out / "seg" / f"{i:05d}.npz"
        base = dict(idx=i, make=r.make, key=r.key, dongle=r.dongle, seg=r.seg, file=f"seg/{i:05d}.npz")
        if f.exists():
            rows.append(dict(base, status="ok_prev")); continue
        t1 = time.time()
        try:
            res = process(r.seg, r.make, r.key, roots[r.make], specs[r.make], cfg, lead_cfg, schema)
            if isinstance(res, dict):
                rows.append(dict(base, **res))
            else:
                row, arrs = res
                np.savez_compressed(f, **arrs)
                rows.append(dict(base, **row, read_s=round(time.time() - t1, 3)))
        except Exception as e:  # noqa: BLE001  本ごとの失敗は記録して続ける
            rows.append(dict(base, status=f"error: {type(e).__name__}: {e}"))
            traceback.print_exc(file=log)
        if (i + 1) % 100 == 0 or i + 1 == len(segs):
            el = time.time() - t_start
            print(f"{i + 1}/{len(segs)} {el / 60:.1f} min", file=log, flush=True)
            pd.DataFrame(rows).to_csv(out / "segments.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "segments.csv", index=False)
    print(f"done {len(segs)} in {(time.time() - t_start) / 60:.1f} min", file=log, flush=True)


if __name__ == "__main__":
    main()
