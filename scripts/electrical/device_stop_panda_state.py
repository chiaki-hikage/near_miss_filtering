#!/usr/bin/env python3
"""後付けの装置の停止 (RAV4 116 km/h、configs/electrical/device_stop_event.yaml) の前後の、panda の CAN の健全性の時系列。

canState の番号と rlog の src の対応を、本の受信の計数の率で決めてから、事象の前後の各 canState の状態を出す (図と表)。
  uv run python scripts/electrical/device_stop_panda_state.py --config configs/electrical/device_stop_event.yaml --out out/electrical/<run>
出力: panda_state.csv (t_rel、各 canState の busOff・errorPassive・受信/送信のエラーの数・最後のエラー・受信/送信の計数、
      送信バッファのあふれ、SPI のエラー、電圧、openpilot の許可)、bus_map.json、panda_state.png
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from near_miss.io.rlog import load_schema, _decompress, complete_prefix, NS  # noqa: E402

plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "sans-serif"]
WIN = (-3.0, 3.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); tr = float(cfg["t_ref"])
    seg = cfg.get("segment") or cfg.get("seg")
    path = REPO / "raw_data/comma_car_segments/segments" / seg / "rlog.zst"
    out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    sch = load_schema(); raw = complete_prefix(_decompress(path))
    rows, srcn, t_first, t_last = [], {}, None, None
    for m in sch.Event.read_multiple_bytes(raw):
        w = m.which(); t = m.logMonoTime * NS
        if w == "can":
            t_first = t if t_first is None else t_first; t_last = t
            for f in m.can:
                srcn[f.src] = srcn.get(f.src, 0) + 1
        elif w == "pandaStates" and len(m.pandaStates):
            ps = m.pandaStates[0]; r = dict(t=t, t_rel=t - tr, voltage=ps.voltage / 1000, controls_allowed=int(ps.controlsAllowed),
                                            tx_buf_ovf=ps.txBufferOverflow, rx_buf_ovf=ps.rxBufferOverflow, spi_err=ps.spiErrorCount)
            for k in range(3):
                c = getattr(ps, f"canState{k}")
                r.update({f"c{k}_busOff": int(c.busOff), f"c{k}_errorPassive": int(c.errorPassive), f"c{k}_rxErr": c.receiveErrorCnt,
                          f"c{k}_txErr": c.transmitErrorCnt, f"c{k}_lastStoredError": str(c.lastStoredError),
                          f"c{k}_totalRx": c.totalRxCnt, f"c{k}_totalTx": c.totalTxCnt, f"c{k}_totalErr": c.totalErrorCnt})
            rows.append(r)
    P = pd.DataFrame(rows)
    # 事象より前 (−60〜−5 s) の率で対応を決める
    pre = P[(P.t_rel > -60) & (P.t_rel < -5)]
    d = pre.t.iloc[-1] - pre.t.iloc[0]
    src_rate = {k: srcn.get(k, 0) / (t_last - t_first) for k in range(3)}
    cs_rate = {k: float((pre[f"c{k}_totalRx"].iloc[-1] - pre[f"c{k}_totalRx"].iloc[0]) / d) for k in range(3)}
    mp = {k: int(min(src_rate, key=lambda j: abs(src_rate[j] - cs_rate[k]))) for k in range(3)}
    json.dump(dict(canState_to_src=mp, canState_rx_fps_pre=cs_rate, note="src の率は本の全体 (停止の後の 0 を含む) の平均なので、対応は canState の率と大小の関係で見る"),
              open(out / "bus_map.json", "w"), ensure_ascii=False, indent=1)
    W = P[(P.t_rel >= WIN[0]) & (P.t_rel <= WIN[1])].copy()
    W.to_csv(out / "panda_state.csv", index=False)
    role = {0: "車側 (src 0)", 1: "src 1", 2: "カメラ側 (src 2)"}
    fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    for k in range(3):
        x = W[f"c{k}_totalRx"].diff() / W.t.diff(); y = W[f"c{k}_totalTx"].diff() / W.t.diff()
        ax[0].plot(W.t_rel, x, label=f"canState{k} = {role[mp[k]]} の受信 [フレーム/s]")
        ax[0].plot(W.t_rel, y, ls="--", label=f"canState{k} の送信")
        ax[1].plot(W.t_rel, W[f"c{k}_rxErr"], label=f"canState{k} 受信のエラーの数"); ax[1].plot(W.t_rel, W[f"c{k}_txErr"], ls="--", label=f"canState{k} 送信のエラーの数")
    ax[0].legend(fontsize=7, ncol=2); ax[1].legend(fontsize=7, ncol=2); ax[1].set_ylabel("数 (127 = エラーパッシブの上限)")
    ax[2].plot(W.t_rel, W.tx_buf_ovf - W.tx_buf_ovf.iloc[0], label="送信バッファのあふれ (累計の増分)")
    ax[2].plot(W.t_rel, W.spi_err - W.spi_err.iloc[0], label="SPI のエラー (累計の増分)")
    ax[2].step(W.t_rel, W.controls_allowed * 500, where="post", label="openpilot の許可 ×500"); ax[2].legend(fontsize=7)
    ax[3].plot(W.t_rel, W.voltage); ax[3].set_ylabel("電圧 V (panda)"); ax[3].set_xlabel("EPS の LKA_STATE が 5→9 になった時刻からの時間 [s]")
    for x_ in ax:
        x_.axvline(0, color="k", lw=0.6, ls=":")
    fig.suptitle(f"後付けの装置の停止の前後の panda の CAN の状態\n{seg}", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "panda_state.png", dpi=110)
    first = {}
    for k in range(3):
        e = W[W[f"c{k}_errorPassive"] == 1]
        first[f"canState{k}"] = dict(src=role[mp[k]], first_error_passive_t_rel=float(e.t_rel.iloc[0]) if len(e) else None,
                                     last_stored_error=str(e[f"c{k}_lastStoredError"].iloc[0]) if len(e) else None)
    json.dump(first, open(out / "summary.json", "w"), ensure_ascii=False, indent=1)
    print(mp, cs_rate); print(first)


if __name__ == "__main__":
    main()
