#!/usr/bin/env python3
"""CAN の通信の限界の調査: 観測したメッセージの組 (ID・周期・DLC) から、物理の区間ごとに最悪の応答時間を概算する
(Davis ら 2007 の十分条件の形。physics-reviewer A 2026-12-15 #6 の案)。負荷そのものによる締め切り越えが起こりうるかを見る。

  uv run python scripts/electrical/can_comm_rta.py --config configs/electrical/can_comm_survey.yaml --out out/electrical/<run>

前提 (概算): 送信のジッタ 0、送信の待ち行列は優先度順 (FIFO の優先の逆転は入れない)、
優先度は調停の順 (11 bit は ID、29 bit は上位 11 bit (base ID) で比べ、同じ base では 11 bit が勝ち、29 bit 同士は残りの 18 bit。2026-12-15 に直した。
直す前は 29 bit を最も低い優先度にしていて、VW の 29 bit の ID で R > T が出ていた)、
区間の一部でしか出ない ID (起動時の診断の問い合わせなど) は除く (カバー率 = 件数 × 周期 / 区間で最も長く続く ID の件数 × 周期 が cov_min 未満)、
フレームの長さは最悪のスタッフィング、周期は記録の間隔の中央値、締め切り = 周期。エラーによる送り直しは入れない。
区間 0 = src 0 + 128、区間 2 = src 2 + 130、バス 1 = src 1 + 129 (写しの重複は同じ ID を 1 回だけ数える: 同じ区間に同じ ID が 2 回出るのは転送と元)。
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, yaml

REPO = Path(__file__).resolve().parents[2]
SEGS = {"seg0": [0, 128], "bus1": [1, 129], "seg2": [2, 130]}


def frame_s(addr, dlc, br):
    e = addr > 0x7FF
    return ((np.where(e, 67, 47) + 8 * dlc) + (np.where(e, 54, 34) + 8 * dlc - 1) // 4) / br


def prio(addr):
    a = np.asarray(addr, dtype=np.int64); e = a > 0x7FF
    base = np.where(e, a >> 18, a)
    return base * 2 ** 20 + e * 2 ** 19 + np.where(e, a & 0x3FFFF, 0)


def rta(m, br, cap):
    m = m.assign(prio=prio(m.addr.astype(np.int64).to_numpy())).sort_values("prio"); Cs = m.C.to_numpy(); T = m.period.to_numpy(); B = Cs.max(); tau = 1 / br
    R = np.empty(len(m))
    for i in range(len(m)):
        hpC, hpT = Cs[:i], T[:i]; w = B
        for _ in range(200):
            wn = B + np.sum(np.ceil((w + tau) / hpT) * hpC)
            if wn == w or wn > cap:
                w = wn; break
            w = wn
        R[i] = w + Cs[i]
    return m.assign(R=R, R_over_T=R / T)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); C = cfg["screen"]; Q = cfg["rta"]
    out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    p59 = REPO / C["extract_dir"]; S = pd.read_csv(p59 / "segments.csv"); S = S[S.status.isin(["ok", "ok_prev"])]
    rows, worst = [], []
    for r in S.itertuples(index=False):
        z = np.load(p59 / r.file)
        I = pd.DataFrame(z["ids"].astype(float), columns=z["ids_cols"])
        I = I[np.isfinite(I.period) & (I.period > 0)]
        span = I.n * I.period; I = I.assign(cover=span / span.max())
        if Q.get("exclude_diag_range"):                                    # 11 bit の診断の要求・応答 (review.diag_range) を周期の ID から外す (2026-12-16)
            lo, hi = cfg["review"]["diag_range"]; I = I.assign(diag=(I.addr >= lo) & (I.addr <= hi))
        else:
            I = I.assign(diag=False)
        for variant, cond in [("periodic", (I.band >= C["gap"]["band_min"]) & (I["cover"] >= Q["cov_min"]) & ~I["diag"]), ("all", I.band.fillna(1) >= 0)]:
            J = I[cond]
            for name, ss in SEGS.items():
                m = J[J.src.isin(ss)].sort_values("src").drop_duplicates("addr").copy()      # 転送の写しと元は同じフレームを別の区間へ。同じ区間の中の重複は 1 回
                if len(m) < 2:
                    continue
                m["C"] = frame_s(m.addr.astype(int).to_numpy(), m.dlc.astype(int).to_numpy(), C["bitrate"])
                U = float((m.C / m.period).sum())
                x = rta(m, C["bitrate"], Q["cap_s"])
                i = int(x.R_over_T.to_numpy().argmax())
                rows.append(dict(seg=r.seg, make=r.make, key=r.key, variant=variant, bus=name, n_ids=len(m), U_worst=round(U, 4),
                                 max_R_over_T=round(float(x.R_over_T.iloc[i]), 4), addr_worst=int(x.addr.iloc[i]), period_worst=round(float(x.period.iloc[i]), 4),
                                 R_worst_ms=round(float(x.R.iloc[i]) * 1e3, 3), n_R_gt_T=int((x.R_over_T > 1).sum()), n_R_gt_half=int((x.R_over_T > 0.5).sum())))
                if variant == "periodic" and (x.R_over_T > Q["report_ratio"]).any():
                    worst.append(x[x.R_over_T > Q["report_ratio"]].assign(seg=r.seg, make=r.make, bus=name)[["seg", "make", "bus", "src", "addr", "period", "dlc", "R", "R_over_T"]])
    A = pd.DataFrame(rows); A.to_csv(out / "rta_by_segment.csv.gz", index=False)
    if worst:
        pd.concat(worst).to_csv(out / "rta_ids_over_ratio.csv", index=False)
    summ = {}
    for (mk, v, b), x in A.groupby(["make", "variant", "bus"]):
        summ[f"{mk}|{v}|{b}"] = dict(n=len(x), U_p50=round(float(x.U_worst.median()), 3), U_p99=round(float(x.U_worst.quantile(0.99)), 3), U_max=round(float(x.U_worst.max()), 3),
                                    RT_p50=round(float(x.max_R_over_T.median()), 3), RT_p99=round(float(x.max_R_over_T.quantile(0.99)), 3), RT_max=round(float(x.max_R_over_T.max()), 3),
                                    segs_R_gt_T=int((x.n_R_gt_T > 0).sum()))
    json.dump(summ, open(out / "summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
