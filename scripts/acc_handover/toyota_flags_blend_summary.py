"""トヨタの走査 (scripts/acc_handover/toyota_scan.py) の故障・誤作動のフラグと、回生と摩擦の分担を、複数の run をまとめて集計する。

- フラグ (項目 6): 立った回数に加え、セグメントの初めから立ったままか、走行中か、後の減速を並べる。
  `hint` は読み方の手がかりで、故障の判断ではない (信号名だけで故障と判断しない)
- PCS (衝突被害軽減ブレーキ) の作動の一覧 (ヒヤリハットの候補)
- 回生と摩擦の分担 (項目 2): 摩擦の割合 = BRAKE_FORCE / (BRAKE_FORCE + FDRVREAL の負の側)。
  2 つの信号の単位が同じかは確かめていないので、相対の比較だけ

使い方:
  uv run python scripts/acc_handover/toyota_flags_blend_summary.py \
      --scan-dirs out/acc_handover/20261208_r2_toyota_scan out/acc_handover/20261208_r7_toyota_scan --out out/acc_handover/<run>
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load(scan_dirs: list[str], name: str) -> pd.DataFrame:
    fs = [f for d in scan_dirs for f in sorted(glob.glob(f"{d}/shard_*/{name}"))]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def flag_summary(E: pd.DataFrame, n_seg: int) -> pd.DataFrame:
    g = E.groupby("flag")
    t = pd.DataFrame({
        "events": g.size(), "segments": g.seg.nunique(), "seg_share": g.seg.nunique() / n_seg,
        "share_true_at_seg_start": g.true_at_seg_start.mean(),
        "share_whole_segment": g.apply(lambda x: float((x.dur_s > 55).mean()), include_groups=False),
        "share_moving": g.apply(lambda x: float((x.v_kmh > 5).mean()), include_groups=False),
        "v_kmh_median": g.v_kmh.median(), "dur_s_median": g.dur_s.median(),
        "decel_max_post_median": g.decel_max_post.median(), "keys": g.key.nunique(),
    })
    def hint(r):
        if r.share_whole_segment > 0.8:
            return "セグメント全体で立ったまま (状態の値。意味を確かめるまで故障と判断しない)"
        if r.share_moving < 0.2:
            return "ほぼ停車中 (始動時の自己診断などの可能性)"
        if r.decel_max_post_median > 2.5 and r.dur_s_median < 2.0:
            return "走行中の短い作動で、後に減速 (制御の介入の可能性)"
        return "要確認"
    t["hint"] = t.apply(hint, axis=1)
    return t.sort_values("events", ascending=False)


def fig_blend(B: pd.DataFrame, path: Path) -> None:
    plt.rcParams["font.family"] = "YuGothic"
    B = B.dropna(subset=["fric_share"]).copy()
    B["v_mid"] = (B.bin_lo + B.bin_hi) / 2
    keys = sorted(B.key.unique())
    fig, axs = plt.subplots(1, len(keys), figsize=(3.0 * len(keys), 3.6), sharey=True)
    cols = ["#9dc3e6", "#2e75b6", "#1f3864", "#e07b39"]
    edges = [0, 1, 2, 3, 10]
    for ax, k in zip(axs, keys):
        b = B[B.key == k]
        for (lo, hi), c in zip(zip(edges[:-1], edges[1:]), cols):
            m = b[(b.decel_mean > lo) & (b.decel_mean <= hi)].groupby("v_mid").fric_share.median()
            ax.plot(m.index, m.values, "o-", color=c, ms=3, label=f"減速 {lo}〜{hi} m/s²")
        ax.set_title(f"{k} (HV {b.hv.mean():.0%})", fontsize=9); ax.set_xlabel("車速 [km/h]"); ax.grid(alpha=0.3)
    axs[0].set_ylabel("摩擦の割合 (中央値、単位未確認の比)"); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    S = load(a.scan_dirs, "segments.csv")
    E = load(a.scan_dirs, "flag_events.csv")
    B = load(a.scan_dirs, "blend_bins.csv").merge(S[["seg", "hv"]].drop_duplicates("seg"), on="seg", how="left")

    flag_summary(E, len(S)).to_csv(out / "flags_summary.csv")
    pd.crosstab(E.flag, E.key).to_csv(out / "flags_by_key.csv")
    pcs = E[E.flag.str.startswith(("pcs_active", "pcs_alarm", "fcw"))].sort_values(["seg", "t"])
    pcs.to_csv(out / "pcs_events.csv", index=False)
    fig_blend(B, out / "blend_friction_share.png")
    blend = B.dropna(subset=["fric_share"]).groupby(["key", "bin_lo"]).fric_share.median().unstack().round(3)
    blend.to_csv(out / "blend_median_by_speed.csv")
    summ = {"scan_dirs": a.scan_dirs, "segments": int(len(S)), "duplicated_segments": int(S.seg.duplicated().sum()),
            "segments_by_key": S.key.value_counts().to_dict(), "flag_events": int(len(E)),
            "pcs_active_events": int(E.flag.str.startswith("pcs_active").sum()),
            "pcs_active_segments": int(E[E.flag.str.startswith("pcs_active")].seg.nunique()),
            "blend_episodes": int(B[["seg", "t_start"]].drop_duplicates().shape[0])}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
