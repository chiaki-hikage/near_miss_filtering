#!/usr/bin/env python3
"""指定した本の pandaStates の健全性の時系列 (ハーネスの向き・安全モデル・faults・faultStatus・割り込みの負荷・heartbeatLost・
各 canState の最後のエラー・エラーパッシブ・バスオフ・受信の計数) と、canState と src の対応 (受信の率の比つき) を出す。

physics-reviewer の結果の確認 (2026-12-09) の勧め: canState の入れ替わりがハーネスの向きで説明できるか、panda の故障・割り込みの過負荷と
CAN のエラーを分けられるかを見る。
  uv run python scripts/electrical/panda_health_timeline.py --out out/electrical/<run> <seg> [<seg> ...]
出力: <番号>_timeline.csv、summary.csv
"""
from __future__ import annotations

import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from near_miss.io.rlog import load_schema, _decompress, complete_prefix, NS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("segs", nargs="+")
    a = ap.parse_args()
    out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    sch = load_schema(); summ = []
    for n, seg in enumerate(a.segs):
        raw = complete_prefix(_decompress(REPO / "raw_data/comma_car_segments/segments" / seg / "rlog.zst"))
        rows, srcn, tt = [], {}, []
        for m in sch.Event.read_multiple_bytes(raw):
            w = m.which(); t = m.logMonoTime * NS
            if w == "can":
                tt.append(t)
                for f in m.can:
                    srcn[f.src] = srcn.get(f.src, 0) + 1
            elif w == "pandaStates" and len(m.pandaStates):
                ps = m.pandaStates[0]
                r = dict(t=t, harness=str(ps.harnessStatus), safety_model=str(ps.safetyModel), fault_status=str(ps.faultStatus),
                         faults=";".join(str(x) for x in ps.faults), interrupt_load=ps.interruptLoad, heartbeat_lost=int(ps.heartbeatLost),
                         controls_allowed=int(ps.controlsAllowed), voltage=ps.voltage / 1000)
                for k in range(3):
                    c = getattr(ps, f"canState{k}")
                    r.update({f"c{k}_lastError": str(c.lastError), f"c{k}_lastStoredError": str(c.lastStoredError), f"c{k}_errorPassive": int(c.errorPassive),
                              f"c{k}_busOff": int(c.busOff), f"c{k}_busOffCnt": c.busOffCnt, f"c{k}_rxErr": c.receiveErrorCnt, f"c{k}_txErr": c.transmitErrorCnt,
                              f"c{k}_totalRx": c.totalRxCnt, f"c{k}_totalErr": c.totalErrorCnt})
                rows.append(r)
        P = pd.DataFrame(rows); P["t_rel"] = P.t - P.t.iloc[0]
        P.to_csv(out / f"{n}_timeline.csv", index=False)
        d = max(tt) - min(tt); dp = P.t.iloc[-1] - P.t.iloc[0]
        src_rate = {k: srcn.get(k, 0) / d for k in range(3)}
        cs_rate = {k: (P[f"c{k}_totalRx"].iloc[-1] - P[f"c{k}_totalRx"].iloc[0]) / dp for k in range(3)}
        mp = {k: min(src_rate, key=lambda j: abs(src_rate[j] - cs_rate[k])) for k in range(3)}
        hi, lo = max(src_rate[0], src_rate[2]), min(src_rate[0], src_rate[2])
        summ.append(dict(n=n, seg=seg, harness=";".join(P.harness.unique()), safety_model=";".join(P.safety_model.unique()),
                         fault_status=";".join(P.fault_status.unique()), faults=";".join(x for x in P.faults.unique() if x),
                         interrupt_load_max=float(P.interrupt_load.max()), heartbeat_lost_any=int(P.heartbeat_lost.max()),
                         map_c0=mp[0], map_c2=mp[2], src0_to_src2_ratio=float(hi / lo) if lo > 0 else np.inf,
                         **{f"c{k}_lastStoredErrors": ";".join(sorted(P[f"c{k}_lastStoredError"].unique())) for k in range(3)}))
    S = pd.DataFrame(summ); S.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(S.drop(columns=["seg"]).to_string())


if __name__ == "__main__":
    main()
