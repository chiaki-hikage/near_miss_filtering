#!/usr/bin/env python3
"""ACC の解除の直後に openpilot の送信 (src ≥ 128) が止まった場面を、トヨタの解除・比較の窓から拾い、rlog を読み直して確かめる。

拾う条件 (configs/electrical/tx_stop_check.yaml): 解除の前 pre_s に送信の ACC_CONTROL が pre_frac 以上あり、解除の後 post_s に post_frac 未満。
読み直して出すもの: 送信のすべてのアドレスの最後の時刻、記録 (全フレーム) の最大の間隔、セグメントの終わりまでの時間、
EPS の LKA_STATE の変化。セグメントの終わりで窓が欠けただけの場面は分ける。

  uv run python scripts/electrical/tx_stop_check.py --config configs/electrical/tx_stop_check.yaml --out out/electrical/<run>
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "acc_handover"))
from near_miss.io.rlog import read_rlog_ext  # noqa: E402
import handover_metrics as H  # noqa: E402
from toyota_scan import decode_src  # noqa: E402


def pick(cfg):
    meta, A = H.load([REPO / p for p in cfg["scan_dirs"]])
    hz, npre = cfg["grid_hz"], int(cfg["window_pre_s"] * cfg["grid_hz"])
    c = A["accel_cmd_tx"]
    a0, a1 = npre - int(cfg["pre_s"] * hz), npre
    b0, b1 = npre + int(cfg["post_s"][0] * hz), npre + int(cfg["post_s"][1] * hz)
    pre = np.isfinite(c[:, a0:a1]).mean(1); post = np.isfinite(c[:, b0:b1]).mean(1)
    m = (pre >= cfg["pre_frac"]) & (post < cfg["post_frac"])
    P = meta.loc[m].copy(); P["v0_kmh"] = A["speed_kmh"][m, npre]
    return P, int((pre >= cfg["pre_frac"]).sum())


def check(r, cfg):
    rx = read_rlog_ext(REPO / cfg["root"] / r.seg.replace("/s", "") / "rlog.zst", tolerant=True); c = rx.can; t0 = r.t0
    t = np.sort(c.t); w = (t > t0 - 3) & (t < t0 + 3); g = np.diff(t[w])
    tx = np.sort(c.t[c.src >= 128])
    lka_t, lka = decode_src(c, cfg["lka_state"])
    after = lka[(lka_t > t0) & (lka_t < t0 + 5)]
    pt = rx.panda["t"]; ca = rx.panda["controls_allowed"]
    return {"t_end_rel": float(c.t.max() - t0), "tx_last_rel": float(tx[-1] - t0) if tx.size else np.nan,
            "log_gap_max_s": float(g.max()) if g.size else np.nan, "log_gap_at_rel": float(t[w][np.argmax(g)] - t0) if g.size else np.nan,
            "lka_after": " ".join(str(int(x)) for x in pd.unique(after)),
            "controls_allowed_after": float(np.nanmean(ca[(pt > t0 + 0.5) & (pt < t0 + 3)])) if ((pt > t0 + 0.5) & (pt < t0 + 3)).any() else np.nan}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    P, n_pre = pick(cfg); rows = []
    for _, r in P.iterrows():
        rows.append({"key": r.key, "seg": r.seg, "event_type": r.event_type, "t0": r.t0, "v0_kmh": r.v0_kmh, **check(r, cfg)})
    R = pd.DataFrame(rows)
    seg_end = R.t_end_rel < cfg["post_s"][1] + 0.5
    all_stop = (~seg_end) & (R.tx_last_rel < cfg["post_s"][1])
    R["cls"] = np.where(seg_end, "セグメントの終わり (窓の欠け)", np.where(all_stop, "送信がすべて止まった", "ACC_CONTROL だけ止まった"))
    R.to_csv(out / "tx_stop.csv", index=False)
    s = {"windows_with_tx_before": n_pre, "picked": int(len(R)), "by_class": R.cls.value_counts().to_dict(),
         "all_stop_by_event_type": R[R.cls == "送信がすべて止まった"].event_type.value_counts().to_dict()}
    json.dump(s, open(out / "summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(s, ensure_ascii=False, indent=1)); print(R.drop(columns=["seg"]).round(2).to_string())


if __name__ == "__main__":
    main()
