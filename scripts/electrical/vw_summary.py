"""VW MQB の走査 (scripts/electrical/vw_scan.py) の結果を、複数の run をまとめて集計する。

- 発進: アイドリングストップの有無で、ブレーキを離してから動き出すまでの時間などを比べる (項目 4)
- 再始動の電圧の落ち込み (panda が tres のときだけ電圧が有効)
- 故障・誤作動のフラグ (項目 6): 立った回数だけでなく、セグメントの初めから立ったままか、走行中か、
  前後の減速を並べる。信号名だけで故障と判断しないための材料を出す
- ACC の解除の 1 s 後の状態

使い方:
  uv run python scripts/electrical/vw_summary.py --scan-dirs out/electrical/20261208_r4_vw_scan out/electrical/20261208_r5_vw_scan \
      --out out/electrical/<run>
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load(scan_dirs: list[str], name: str) -> pd.DataFrame:
    fs = [f for d in scan_dirs for f in sorted(glob.glob(f"{d}/part_*/{name}"))]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def q(x: pd.Series) -> dict:
    x = x.dropna()
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "median": float(x.median()), "p90": float(x.quantile(0.9)),
            "p99": float(x.quantile(0.99)), "max": float(x.max())}


def launch_summary(L: pd.DataFrame) -> dict:
    out = {}
    for ss, g in L.groupby("start_stop"):
        out[f"start_stop={bool(ss)}"] = {"n": int(len(g)), **{c: q(g[c]) for c in
            ["release_to_move_s", "gas_to_move_s", "release_to_restart_s", "restart_to_move_s", "v_dip_mv", "v_min_mv"]
            if c in g}}
    return out


def flag_summary(E: pd.DataFrame, n_seg: int) -> pd.DataFrame:
    g = E.groupby("flag")
    t = pd.DataFrame({
        "events": g.size(),
        "segments": g.seg.nunique(),
        "seg_share": g.seg.nunique() / n_seg,
        "share_true_at_seg_start": g.true_at_seg_start.mean(),
        "share_whole_segment": g.apply(lambda x: float((x.dur_s > 55).mean()), include_groups=False),
        "share_moving": g.apply(lambda x: float((x.v_kmh > 5).mean()), include_groups=False),
        "v_kmh_median": g.v_kmh.median(),
        "dur_s_median": g.dur_s.median(),
        "decel_max_post_median": g.decel_max_post.median(),
        "fingerprints": g.fingerprint.nunique(),
    })
    # 読み方の手がかり (判断ではない)
    def hint(r):
        if r.share_whole_segment > 0.8:
            return "セグメント全体で立ったまま (状態の値。意味を確かめるまで故障と判断しない)"
        if r.share_moving < 0.2:
            return "ほぼ停車中 (始動時の自己診断などの可能性)"
        if r.decel_max_post_median > 2.5 and r.dur_s_median < 1.0:
            return "走行中の短い作動で、後に減速 (制御の介入の可能性)"
        return "要確認"
    t["hint"] = t.apply(hint, axis=1)
    return t.sort_values("events", ascending=False)


def fig_launch(L: pd.DataFrame, path: Path) -> None:
    plt.rcParams["font.family"] = "YuGothic"
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    bins = np.arange(0, 6.01, 0.2)
    for ss, c, lab in [(False, "#1f3864", "アイドリングストップ無し"), (True, "#e07b39", "アイドリングストップの後")]:
        x = L.loc[L.start_stop == ss, "release_to_move_s"].dropna()
        ax[0].hist(x.clip(upper=6), bins=bins, density=True, alpha=0.6, color=c, label=f"{lab} (n={len(x)})")
    ax[0].set_xlabel("ブレーキを離してから動き出すまで [s] (6 で頭打ち)"); ax[0].set_ylabel("密度"); ax[0].legend(fontsize=8)
    x = L.loc[L.start_stop, "v_dip_mv"].dropna() / 1000
    ax[1].hist(x, bins=np.arange(-0.5, 5.01, 0.25), color="#2e75b6")
    ax[1].set_xlabel("再始動の電圧の落ち込み [V] (panda が tres のみ)"); ax[1].set_ylabel("回数")
    ax[1].set_title(f"n={len(x)}", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)

    S = load(a.scan_dirs, "segments.csv")
    n_dup = int(S.seg.duplicated().sum())
    L = load(a.scan_dirs, "launches.csv")
    E = load(a.scan_dirs, "flag_events.csv")
    A = load(a.scan_dirs, "acc_events.csv")

    summ = {"scan_dirs": a.scan_dirs, "segments": int(len(S)), "duplicated_segments": n_dup,
            "fingerprints": S.fingerprint.value_counts().to_dict(),
            "launches": int(len(L)), "launch": launch_summary(L),
            "launch_by_fingerprint": L.groupby(["fingerprint", "start_stop"]).release_to_move_s.median().unstack().to_dict(),
            "acc_events": int(len(A)),
            "acc_status_after_1s": A.status_after_1s.value_counts().sort_index().to_dict(),
            "acc_fault_after_1s_with_cancel_btn": int(((A.status_after_1s >= 6) & (A.cancel_btn > 0)).sum()),
            "acc_fault_after_1s_without_cancel_btn": int(((A.status_after_1s >= 6) & ~(A.cancel_btn > 0)).sum())}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str))

    flag_summary(E, len(S)).to_csv(out / "flags_summary.csv")
    A[A.status_after_1s >= 6].to_csv(out / "acc_fault_after_disengage.csv", index=False)
    # 発進の遅れの上位 (アイドリングストップの後)
    L[L.start_stop].nlargest(30, "release_to_move_s").to_csv(out / "launch_slowest_start_stop.csv", index=False)
    fig_launch(L, out / "launch_delay_and_voltage.png")
    print(json.dumps({k: summ[k] for k in ["segments", "duplicated_segments", "launches", "acc_events",
                                           "acc_status_after_1s", "acc_fault_after_1s_without_cancel_btn"]},
                     ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
