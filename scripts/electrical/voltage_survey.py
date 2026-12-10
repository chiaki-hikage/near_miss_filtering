#!/usr/bin/env python3
"""12 V の電源電圧 (pandaStates.voltage) の車両ごとの分布を、標本の本で調べる (電気・電子系の候補 B2)。

車両 (dongle) ごとに最大 N 本を乱数で選んで読み、panda が tres の本について、走行中・停車中の電圧の統計を出す。
低い本・落ち込みのある本を拾い、同じ車両のほかの本と比べられるようにする。故障の判定はしない。

  uv run python scripts/electrical/voltage_survey.py --config configs/electrical/voltage_survey.yaml --out out/electrical/<run>
"""
from __future__ import annotations

import argparse, glob, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from near_miss.io.rlog import read_rlog_ext  # noqa: E402
from electrical.vw_scan import decode_src as decode_intel  # noqa: E402
from acc_handover.toyota_scan import decode_src as decode_motorola  # noqa: E402


def sample_segments(cfg: dict) -> pd.DataFrame:
    """(make, key, seg, path) の一覧。車両ごとに最大 N 本を乱数で選ぶ。VW は tres と分かっている本だけ。"""
    rng = np.random.default_rng(cfg["seed"])
    n = int(cfg["per_vehicle_max_segments"])
    rows = []
    vw = cfg["vw"]
    S = pd.concat([pd.read_csv(f) for pat in vw["segments_csv"] for f in sorted(glob.glob(str(REPO / pat)))])
    S = S[S.panda_type == "tres"].drop_duplicates("seg")
    for seg, fp in zip(S.seg, S.fingerprint):
        rows.append(("VW", fp, seg, REPO / vw["root"] / seg / "rlog.zst"))
    ty = cfg["toyota"]
    db = json.load(open(REPO / ty["database"]))
    for k in ty["keys"]:
        for s in db[k]:
            seg = s.replace("/s", "")
            rows.append(("TOYOTA", k, seg, REPO / ty["root"] / seg / "rlog.zst"))
    D = pd.DataFrame(rows, columns=["make", "key", "seg", "path"])
    D["dongle"] = D.seg.str.split("/").str[0]
    D = D[D.path.map(lambda p: Path(p).exists())]
    pick = []
    for _, g in D.groupby(["make", "dongle"]):
        idx = rng.permutation(len(g))[:n]
        pick.append(g.iloc[idx])
    return pd.concat(pick).reset_index(drop=True)


def seg_stats(path: Path, make: str, cfg: dict) -> dict:
    rx = read_rlog_ext(path, tolerant=True)
    pt, pv, ptype = rx.panda["t"], rx.panda["voltage_mv"] / 1000.0, rx.panda["panda_type"]
    out = {"panda_type": (pd.Series(ptype).mode().iloc[0] if ptype.size else ""), "n_panda": int(pt.size)}
    if out["panda_type"] != "tres" or pt.size == 0:
        return out
    spec = cfg["vw" if make == "VW" else "toyota"]["speed_kmh"]
    ts, v = (decode_intel if make == "VW" else decode_motorola)(rx.can, spec)
    if ts.size == 0:
        out["no_speed"] = True
        return out
    # 電圧の時刻に、直前の車速を当てる (0.5 s より古いものは使わない)
    j = np.searchsorted(ts, pt, side="right") - 1
    ok = (j >= 0)
    spd = np.full(pt.size, np.nan)
    spd[ok] = v[j[ok]]
    stale = np.full(pt.size, True)
    stale[ok] = (pt[ok] - ts[j[ok]]) > 0.5
    spd[stale] = np.nan
    mv = spd >= cfg["moving_kmh"]
    st = spd < 1.0
    out.update(n_moving=int(mv.sum()), n_stopped=int(st.sum()), v_all_med=float(np.median(pv)))
    if mv.sum() >= cfg["min_moving_samples"]:
        x = pv[mv]
        out.update(v_mov_med=float(np.median(x)), v_mov_p01=float(np.percentile(x, 1)), v_mov_min=float(x.min()),
                   v_mov_max=float(x.max()), frac_mov_below_dip=float((x < cfg["dip_moving_v"]).mean()),
                   t_mov_min=float(pt[mv][np.argmin(x)] - pt[0]), spd_at_min=float(spd[mv][np.argmin(x)]))
    if st.sum() >= 10:
        out.update(v_stop_med=float(np.median(pv[st])), v_stop_min=float(pv[st].min()))
    if make == "VW":
        te, e = decode_intel(rx.can, cfg["vw"]["engine_running"])
        if te.size:
            je = np.searchsorted(te, pt[mv], side="right") - 1
            okk = je >= 0
            out["engine_on_frac_mov"] = float(np.mean(e[je[okk]])) if okk.any() else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config))
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=False)
    P = sample_segments(cfg)
    print(f"標本 {len(P)} 本 (VW {int((P.make == 'VW').sum())}、トヨタ {int((P.make == 'TOYOTA').sum())})", flush=True)
    rows, t0 = [], time.time()
    for i, r in P.iterrows():
        try:
            s = seg_stats(Path(r.path), r.make, cfg)
        except Exception as e:  # 壊れた本は理由を残して飛ばす
            s = {"error": repr(e)[:200]}
        rows.append({"make": r.make, "key": r.key, "dongle": r.dongle, "seg": r.seg, **s})
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(P)} {time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(rows).to_csv(out / "segments_voltage.csv", index=False)
    R = pd.DataFrame(rows)
    R.to_csv(out / "segments_voltage.csv", index=False)
    print(f"終了 {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
