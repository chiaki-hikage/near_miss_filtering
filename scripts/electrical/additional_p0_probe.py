#!/usr/bin/env python3
"""追加調査の P0: 40 本の試し読み (docs/electrical_additional_plan.md §3.2)。

  uv run python scripts/electrical/additional_p0_probe.py --config configs/electrical/additional_p0_probe.yaml --out out/electrical/<run>

本ごとに次を出す (分析はしない。前提の確認だけ):
- pandaStates の記録の間隔・電圧の分解能と隣どうしの差・電流が 0 か・canState の計数 (送受信・転送・取りこぼし) が動くか
- フレームの記録の時刻のまとまり (同じ時刻のフレームの数、まとまりの間隔)
- 0.1 s ごとの、panda の受信の計数の差と、rlog のフレームの数の一致 (canState の番号と src の対応はハーネスの向きで入れ替わるので、相関の高い組を選ぶ)
- 指定のメッセージの src ごとの数・周期 (元の記録の周期)
- 特徴量のファイルの大きさの見積もり (指定のメッセージの元の周期のフレームの数)
出力: segments.csv (本ごと)、messages.csv (本 × メッセージ × src)、panda_bins.csv (本 × canState × src の一致)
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
from near_miss.io.rlog import load_schema, _decompress, complete_prefix, NS  # noqa: E402

CS = ["totalRxCnt", "totalTxCnt", "totalFwdCnt", "totalTxLostCnt", "totalRxLostCnt", "totalErrorCnt", "canCoreResetCnt", "busOffCnt", "canSpeed"]


def read(path: Path, schema):
    raw = complete_prefix(_decompress(path))
    T, A, S, L, P = [], [], [], [], []
    for msg in schema.Event.read_multiple_bytes(raw):
        w = msg.which()
        if w == "can":
            t = msg.logMonoTime * NS
            for f in msg.can:
                T.append(t); A.append(f.address); S.append(f.src); L.append(len(f.dat))
        elif w == "pandaStates" and len(msg.pandaStates):
            ps = msg.pandaStates[0]
            row = [msg.logMonoTime * NS, ps.voltage, ps.current, int(ps.controlsAllowed), ps.safetyTxBlocked, ps.txBufferOverflow,
                   str(ps.pandaType), str(ps.harnessStatus)]
            for k in range(3):
                c = getattr(ps, f"canState{k}")
                row += [int(getattr(c, f)) for f in CS]
            P.append(row)
    fr = pd.DataFrame(dict(t=np.asarray(T, float), addr=np.asarray(A, np.int64), src=np.asarray(S, np.int64), dlc=np.asarray(L, np.int64)))
    pc = ["t", "voltage", "current", "allowed", "tx_blocked", "tx_buf_ovf", "panda_type", "harness"] + [f"c{k}_{f}" for k in range(3) for f in CS]
    return fr, pd.DataFrame(P, columns=pc)


def probe(seg: str, root: Path, ids: dict, schema, bin_s: float):
    fr, P = read(root / seg / "rlog.zst", schema)
    row = dict(seg=seg, n_frames=len(fr), n_panda=len(P))
    if len(P) > 2:
        dt = np.diff(P.t.to_numpy())
        row.update(panda_type=P.panda_type.mode().iloc[0], harness=P.harness.mode().iloc[0],
                   panda_dt_med=float(np.median(dt)), panda_dt_p01=float(np.percentile(dt, 1)), panda_dt_p99=float(np.percentile(dt, 99)),
                   panda_dt_max=float(dt.max()), panda_dt_in_0p09_0p11=float(np.mean((dt > 0.09) & (dt < 0.11))))
        v = P.voltage.to_numpy(float)
        u = np.unique(v[v > 0])
        dv = np.abs(np.diff(v))
        row.update(voltage_zero_frac=float(np.mean(v == 0)), voltage_step_mV=float(np.min(np.diff(u))) if u.size > 1 else np.nan,
                   voltage_n_unique=int(u.size), dv_p50_mV=float(np.median(dv)), dv_p99_mV=float(np.percentile(dv, 99)), dv_max_mV=float(dv.max()),
                   current_nonzero_frac=float(np.mean(P.current.to_numpy() != 0)))
        for k in range(3):
            for f in ["totalRxCnt", "totalTxCnt", "totalFwdCnt", "totalTxLostCnt", "canCoreResetCnt"]:
                x = P[f"c{k}_{f}"].to_numpy(float)
                row[f"c{k}_{f}_inc"] = float(x[-1] - x[0])
            row[f"c{k}_canSpeed"] = float(P[f"c{k}_canSpeed"].median())
    # フレームの記録の時刻のまとまり
    if len(fr):
        ut, cnt = np.unique(fr.t.to_numpy(), return_counts=True)
        row.update(frame_groups=int(ut.size), frames_per_group_med=float(np.median(cnt)), group_dt_med=float(np.median(np.diff(ut))) if ut.size > 1 else np.nan,
                   group_dt_p99=float(np.percentile(np.diff(ut), 99)) if ut.size > 1 else np.nan)
    # panda の受信の計数の差と、rlog のフレームの数の 0.1 s ごとの一致
    bins = []
    if len(P) > 10 and len(fr):
        tp = P.t.to_numpy()
        for k in range(3):
            d = np.diff(P[f"c{k}_totalRxCnt"].to_numpy(float))
            if np.all(d == 0):
                continue
            for src in (0, 1, 2):
                n = np.histogram(fr.t[fr.src == src].to_numpy(), tp)[0].astype(float)
                if n.sum() == 0:
                    continue
                ok = d >= 0
                r = float(np.corrcoef(d[ok], n[ok])[0, 1]) if ok.sum() > 5 and np.std(n[ok]) > 0 and np.std(d[ok]) > 0 else np.nan
                bins.append(dict(seg=seg, canState=k, src=src, corr=r, panda_rx=float(d[ok].sum()), rlog_frames=float(n[ok].sum()),
                                 ratio=float(n[ok].sum() / d[ok].sum()) if d[ok].sum() > 0 else np.nan))
    # メッセージ
    msgs = []
    for cid, name in ids.items():
        m = fr.addr == int(cid)
        for src in sorted(set(fr.src[m])):
            tt = fr.t[m & (fr.src == src)].to_numpy()
            msgs.append(dict(seg=seg, can_id=int(cid), name=name, src=int(src), n=int(tt.size),
                             period_med=float(np.median(np.diff(tt))) if tt.size > 1 else np.nan))
    return row, msgs, bins


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); scfg = yaml.safe_load(open(REPO / cfg["survey_config"]))
    out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    segs = pd.read_csv(REPO / cfg["segments_csv"], low_memory=False)
    rng = np.random.default_rng(cfg["seed"])
    pick = []
    for (key, pt), g in segs[segs.make == "TOYOTA"].groupby(["key", "panda_type"]):
        pick.append(g.iloc[rng.permutation(len(g))[: cfg["toyota_per_key_per_panda"]]])
    vw = segs[segs.make == "VW"]
    pick.append(vw.iloc[rng.permutation(len(vw))[: cfg["vw_n"]]])
    pick = pd.concat(pick)
    schema = load_schema()
    rows, msgs, bins = [], [], []
    t0 = time.time()
    for _, r in pick.iterrows():
        root = REPO / (scfg["sample"]["toyota_root"] if r.make == "TOYOTA" else scfg["sample"]["vw_root"])
        ids = cfg["toyota_ids"] if r.make == "TOYOTA" else cfg["vw_ids"]
        t1 = time.time()
        row, m, b = probe(r.seg, root, ids, schema, cfg["bin_s"])
        row.update(make=r.make, key=r.key, read_s=time.time() - t1)
        rows.append(row); msgs += m; bins += b
    pd.DataFrame(rows).to_csv(out / "segments.csv", index=False)
    pd.DataFrame(msgs).to_csv(out / "messages.csv", index=False)
    pd.DataFrame(bins).to_csv(out / "panda_bins.csv", index=False)
    print(f"{len(rows)} 本 {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
