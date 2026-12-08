"""VW MQB のアイドリングストップで、極端な発進の遅れと、再始動の電圧の低下に伴う制御の異常の印があるかを確かめる (項目 4 の終了の判断用)。

入力: scripts/electrical/vw_scan.py の launches.csv・flag_events.csv (複数の run)。
- 極端な遅れ: アクセルを踏んでから動き出すまで (gas_to_move_s) が slow_s を超えた割合を、アイドリングストップの有無で比べる
- 再始動の前後 flag_window_s に、セグメントの初めから立っていないフラグ (制御系) が立ったか。ルートの最初のセグメント (/0、キーでの始動を含む) とそれ以外に分ける
- フラグの有無で再始動の最低電圧を比べる

使い方: uv run python scripts/electrical/vw_start_stop_check.py --scan-dirs <run> <run> --out out/electrical/<run>
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import pandas as pd

FLAGS = ["tsk_fault", "eps_hca_fault", "eps_hca_rejected", "esp_systemstatus", "acc_fault_0", "airbag_sysfault", "bkv_warning", "epb_fault"]
SLOW_S = 2.5          # 暫定。全体の p99 (アイドリングストップの後 2.1 s、無し 1.85 s) を少し超える値
FLAG_WINDOW_S = 5.0


def load(dirs, name):
    return pd.concat([pd.read_csv(f) for d in dirs for f in sorted(glob.glob(f"{d}/part_*/{name}"))], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scan-dirs", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    L = load(a.scan_dirs, "launches.csv"); E = load(a.scan_dirs, "flag_events.csv")
    slow = {}
    for ss, g in L.groupby("start_stop"):
        x = g.gas_to_move_s.dropna(); slow[f"start_stop={bool(ss)}"] = {"slow": int((x > SLOW_S).sum()), "n": int(len(x))}
    L[(L.gas_to_move_s > SLOW_S)].to_csv(out / "slow_launches.csv", index=False)
    R = L[L.start_stop].dropna(subset=["t_restart"]).copy()
    R["route_first_segment"] = R.seg.str.endswith("/0")
    F = E[E.flag.isin(FLAGS) & (E.true_at_seg_start == False)]  # noqa: E712
    R["flag_set"] = [",".join(sorted(set(F[(F.seg == r.seg) & ((F.t - r.t_restart).abs() < FLAG_WINDOW_S)].flag))) for _, r in R.iterrows()]
    R["has_flag"] = R.flag_set != ""
    R.to_csv(out / "restarts_with_flags.csv", index=False)
    summ = {"slow_launch": slow, "slow_s": SLOW_S,
            "restarts": int(len(R)),
            "restarts_with_flag_by_first_segment": {str(k): {"with_flag": int(g.has_flag.sum()), "n": int(len(g))} for k, g in R.groupby("route_first_segment")},
            "flag_combinations": R[R.has_flag].flag_set.value_counts().to_dict(),
            "v_min_mv_median_with_flag": float(R[R.has_flag].v_min_mv.median()),
            "v_min_mv_median_without_flag": float(R[~R.has_flag].v_min_mv.median())}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
