#!/usr/bin/env python3
"""CAN の通信の異常の波及の調査: 1 本の rlog を記録のまとまり (logMonoTime、約 10 ms) の単位で読み直し、
pandaStates の全項目・バス (src) ごとのフレームの数と使用率・ID ごとの到着・復号した車両の信号を同じ時間軸に並べる。
対象は Octavia の事象 (docs/electrical_can_comm.md §4.2)。設定は configs/electrical/can_comm_survey.yaml の octavia の節。

  uv run python scripts/electrical/can_comm_octavia.py --config configs/electrical/can_comm_survey.yaml --out out/electrical/<run>

判定はしない。値と時刻を残し、図を描く。
- canState の番号と src の対応: 本の中で、canState k の totalRxCnt の増分と、src ごとの記録のフレームの数の相関で決める
  (ハーネスの向きで canState0 と 2 が入れ替わる: r30)
- 使用率: 物理の区間 (seg0 = src 0+128、bus1 = 1+129、seg2 = 2+130) のフレームのビット数 (最悪のスタッフィング、古典 CAN) / (500 kbps × 間隔)。
  エラーフレーム・送り直しは入らない
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from near_miss.io.rlog import load_schema, _decompress, complete_prefix, _payloads_to_u64, NS  # noqa: E402
from electrical.vw_scan import le_bits  # noqa: E402

SEGS = {"seg0": [0, 128], "bus1": [1, 129], "seg2": [2, 130]}
CS_FIELDS = ["totalErrorCnt", "transmitErrorCnt", "receiveErrorCnt", "errorPassive", "errorWarning", "busOff", "busOffCnt", "lastError",
             "lastStoredError", "canCoreResetCnt", "totalRxCnt", "totalTxCnt", "totalFwdCnt", "totalTxLostCnt", "totalRxLostCnt",
             "irq0CallRate", "irq1CallRate", "canfdEnabled", "canSpeed"]
PS_FIELDS = ["voltage", "controlsAllowed", "safetyTxBlocked", "safetyRxInvalid", "rxBufferOverflow", "txBufferOverflow", "spiErrorCount",
             "interruptLoad", "heartbeatLost", "uptime"]
ERR = {"noError": 0, "stuffError": 1, "formError": 2, "ackError": 3, "bit1Error": 4, "bit0Error": 5, "crcError": 6, "noChange": 7}


def dbc_names(path):
    d = {}
    for line in open(path, encoding="latin-1"):
        m = re.match(r"BO_ (\d+) (\w+): \d+ (\w+)", line)
        if m:
            d[int(m.group(1))] = (m.group(2), m.group(3))
    return d


def read(path, schema):
    raw = complete_prefix(_decompress(path))
    T, A, S, D, P, F, meta = [], [], [], [], [], [], {}
    for msg in schema.Event.read_multiple_bytes(raw):
        w = msg.which()
        if w == "can":
            t = msg.logMonoTime * NS
            for f in msg.can:
                T.append(t); A.append(f.address); S.append(f.src); D.append(bytes(f.dat))
        elif w == "pandaStates" and len(msg.pandaStates):
            ps = msg.pandaStates[0]
            row = {"t": msg.logMonoTime * NS}
            for k in PS_FIELDS:
                row[k] = float(getattr(ps, k))
            for k in range(3):
                c = getattr(ps, f"canState{k}")
                for f in CS_FIELDS:
                    v = getattr(c, f)
                    row[f"c{k}_{f}"] = ERR.get(str(v), -1) if f in ("lastError", "lastStoredError") else float(v)
            P.append(row); F.append(",".join(str(x) for x in ps.faults))
            meta.setdefault("panda_type", str(ps.pandaType)); meta.setdefault("harness", str(ps.harnessStatus))
            meta.setdefault("safety_model", str(ps.safetyModel))
    o = np.argsort(np.asarray(T), kind="stable")
    fr = pd.DataFrame(dict(t=np.asarray(T)[o], addr=np.asarray(A, np.int64)[o], src=np.asarray(S, np.int64)[o],
                           dlc=np.asarray([len(x) for x in D])[o]))
    u64 = _payloads_to_u64(D)[o]
    P = pd.DataFrame(P); P["faults"] = F
    return fr, u64, P, meta


def frame_bits(addr, dlc):
    e = addr > 0x7FF
    return (np.where(e, 67, 47) + 8 * dlc) + (np.where(e, 54, 34) + 8 * dlc - 1) // 4


def decode(fr, u64, spec):
    m = (fr.addr.to_numpy() == int(spec["can_id"])) & np.isin(fr.src.to_numpy(), spec["src"])
    if not m.any():
        return np.empty(0), np.empty(0)
    raw = le_bits(u64[m], int(spec["start_bit"]), int(spec["length"])).astype(float)
    if "sign_bit" in spec:
        raw = np.where(le_bits(u64[m], int(spec["sign_bit"]), 1) == 1, -raw, raw)
    return fr.t.to_numpy()[m], raw * float(spec.get("factor", 1.0)) + float(spec.get("offset", 0.0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); O = cfg["octavia"]; br = cfg["screen"]["bitrate"]
    out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    schema = load_schema()
    fr, u64, P, meta = read(REPO / O["rlog"], schema)
    t0 = fr.t.min(); fr["t"] -= t0; P["t"] -= t0
    names = dbc_names(REPO / O["dbc"])
    # --- 記録のまとまりごとの src のフレームの数・ビット数
    fr["bits"] = frame_bits(fr.addr.to_numpy(), fr.dlc.to_numpy())
    batches = np.unique(fr.t.to_numpy())
    B = pd.DataFrame({"t": batches})
    for s in sorted(fr.src.unique()):
        g = fr[fr.src == s].groupby("t").agg(n=("addr", "size"), bits=("bits", "sum"))
        B[f"n{s}"] = g.n.reindex(batches).fillna(0).to_numpy(); B[f"bits{s}"] = g.bits.reindex(batches).fillna(0).to_numpy()
    dt = np.diff(batches, append=batches[-1] + np.median(np.diff(batches)))
    B["dt"] = dt
    for k, ss in SEGS.items():
        B[f"util_{k}"] = sum(B.get(f"bits{s}", 0) for s in ss) / (br * B.dt)
    B.to_csv(out / "batches.csv.gz", index=False)
    # --- canState と src の対応 (pandaStates の間の、受信の増分と記録の数の相関)
    edges = P.t.to_numpy(); cnt = {}
    for s in (0, 1, 2):
        x = fr[fr.src == s].t.to_numpy(); cnt[s] = np.histogram(x, bins=edges)[0]
    cmap = {}
    for k in range(3):
        d = np.diff(P[f"c{k}_totalRxCnt"].to_numpy())
        cor = {s: float(np.corrcoef(d, cnt[s])[0, 1]) if d.std() > 0 and cnt[s].std() > 0 else np.nan for s in cnt}
        cmap[k] = dict(best_src=int(max(cor, key=lambda s: -1 if np.isnan(cor[s]) else cor[s])), corr={str(s): round(v, 3) for s, v in cor.items()},
                       rx_per_s=round(float(d.sum() / (edges[-1] - edges[0])), 1))
    for s in (0, 1, 2):
        cmap.setdefault("logged_per_s", {})[str(s)] = round(float(cnt[s].sum() / (edges[-1] - edges[0])), 1)
    # 差 (pandaStates の間ごと) を足した表
    Pd = P.copy()
    for k in range(3):
        for f in ["totalErrorCnt", "busOffCnt", "canCoreResetCnt", "totalRxCnt", "totalTxCnt", "totalFwdCnt", "totalTxLostCnt", "totalRxLostCnt"]:
            Pd[f"d_c{k}_{f}"] = Pd[f"c{k}_{f}"].diff()
    Pd["dt"] = Pd.t.diff()
    Pd.to_csv(out / "panda_states.csv", index=False)
    # --- ID ごとの到着 (窓の中)
    w0, w1 = O["window_s"]
    W = fr[(fr.t >= w0) & (fr.t <= w1)]
    ids = W.groupby(["src", "addr"]).size().rename("n").reset_index()
    rows = []
    for r in ids.itertuples():
        x = fr[(fr.src == r.src) & (fr.addr == r.addr)].t.to_numpy()
        per = float(np.median(np.diff(x))) if len(x) > 2 else np.nan
        xw = x[(x >= w0) & (x <= w1)]; dd = np.diff(xw) if len(xw) > 1 else np.array([np.nan])
        i = int(np.nanargmax(dd)) if len(xw) > 1 else 0
        nm, snd = names.get(int(r.addr), ("?", "?"))
        rows.append(dict(src=r.src, addr=r.addr, addr_hex=f"0x{r.addr:x}", name=nm, sender=snd, period=per, n_win=len(xw),
                         max_gap_s=float(dd[i]) if len(xw) > 1 else np.nan, gap_start=float(xw[i]) if len(xw) > 1 else np.nan,
                         gap_ratio=float(dd[i] / per) if len(xw) > 1 and per > 0 else np.nan))
    I = pd.DataFrame(rows).sort_values(["gap_ratio"], ascending=False); I.to_csv(out / "id_gaps_window.csv", index=False)
    # --- 復号の信号
    sig = {}
    for k, spec in O["signals"].items():
        t, v = decode(fr, u64, spec)
        sig[k] = (t, v)
        pd.DataFrame({"t": t, "v": v}).to_csv(out / f"sig_{k}.csv.gz", index=False)
    # --- 図
    e0, e1 = O["plot_s"]
    plt.rcParams["font.family"] = "YuGothic"
    fig, ax = plt.subplots(8, 1, figsize=(11, 15), sharex=True)
    Bp = B[(B.t >= e0) & (B.t <= e1)]
    for k, c in zip(SEGS, ["#1f4e79", "#7f7f7f", "#d9534f"]):
        ax[0].plot(Bp.t, Bp[f"util_{k}"], lw=0.8, label=k, color=c)
    ax[0].set_ylabel("使用率\n(記録の 10 ms ごと)"); ax[0].legend(fontsize=7, ncol=3)
    Pp = Pd[(Pd.t >= e0) & (Pd.t <= e1)]
    for k, c in zip(range(3), ["#1f4e79", "#7f7f7f", "#d9534f"]):
        lab = f"canState{k} (= src {cmap[k]['best_src']})"
        ax[1].step(Pp.t, Pp[f"d_c{k}_totalErrorCnt"], where="pre", color=c, label=lab)
        ax[2].step(Pp.t, Pp[f"c{k}_transmitErrorCnt"], where="post", color=c, label="TEC " + lab)
        ax[2].step(Pp.t, Pp[f"c{k}_receiveErrorCnt"], where="post", color=c, ls=":", label="REC " + lab)
        ax[3].step(Pp.t, Pp[f"d_c{k}_totalFwdCnt"], where="pre", color=c, label="転送 " + lab)
    ax[1].set_ylabel("エラーの割り込み\n(pandaStates の間)"); ax[1].legend(fontsize=7); ax[1].set_yscale("symlog")
    ax[2].set_ylabel("TEC・REC"); ax[2].legend(fontsize=6, ncol=2)
    ax[3].set_ylabel("転送の数\n(pandaStates の間)"); ax[3].legend(fontsize=7)
    # ID の到着 (ラスター)
    key_ids = O["raster_ids"]; yl = []
    for j, (s, adr) in enumerate(key_ids):
        x = fr[(fr.src == s) & (fr.addr == adr) & (fr.t >= e0) & (fr.t <= e1)].t
        ax[4].plot(x, np.full(len(x), j), "|", ms=6, color="#1f4e79")
        yl.append(f"{s}:{names.get(adr, ('0x%x' % adr,))[0]}")
    ax[4].set_yticks(range(len(key_ids))); ax[4].set_yticklabels(yl, fontsize=6); ax[4].set_ylabel("到着")
    for k, lab, axi in [("acc_status_1", "ACC_06 状態 src1", 5), ("acc_status_2", "ACC_06 状態 src2", 5), ("acc_status_0", "ACC_06 状態 src0", 5),
                        ("tsk_status", "TSK_06 状態", 5)]:
        t, v = sig.get(k, (np.empty(0), np.empty(0))); m = (t >= e0) & (t <= e1)
        ax[axi].step(t[m], v[m], where="post", label=lab, lw=0.9)
    ax[5].set_ylabel("状態 (生の値)"); ax[5].legend(fontsize=7, ncol=2)
    t, v = sig["speed_kmh"]; m = (t >= e0) & (t <= e1); ax[6].plot(t[m], v[m], color="#1f4e79"); ax[6].set_ylabel("車速 km/h")
    t, v = sig["ax"]; m = (t >= e0) & (t <= e1); ax[7].plot(t[m], v[m], color="#1f4e79", label="前後加速度 m/s²")
    t, v = sig["acc_cmd_1"]; m = (t >= e0) & (t <= e1); ax[7].plot(t[m], v[m], color="#e08a2c", lw=0.8, label="ACC_06 加速度の要求 src1")
    t, v = sig["brake_bar"]; m = (t >= e0) & (t <= e1); ax[7].plot(t[m], v[m] / 10, color="#d9534f", lw=0.8, label="ブレーキ圧 /10 bar")
    ax[7].legend(fontsize=7); ax[7].set_xlabel("本の始めからの時刻 s")
    for a_ in ax:
        for x in O["marks_s"]:
            a_.axvline(x, color="k", lw=0.4, ls="--")
    fig.suptitle(f"{O['label']}  (パンダ {meta.get('panda_type')}、ハーネス {meta.get('harness')})", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "timeline.png", dpi=130); plt.close(fig)
    summ = dict(meta=meta, canstate_map=cmap, n_frames=int(len(fr)), n_batches=int(len(B)), panda_dt_median=float(Pd.dt.median()),
                faults=sorted(set(",".join(P.faults).split(",")) - {""}),
                window_top_gaps=I.head(40).round(4).to_dict("records"))
    json.dump(summ, open(out / "summary.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: v for k, v in summ.items() if k != "window_top_gaps"}, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
