"""P3: TTC の極端に短い場面の、レーダーの全トラック (距離・横の距離・相対速度) を rlog から読み、先行車の取り違え・追跡の切り替えを確かめる。

  uv run python scripts/electrical/additional_lead_lat.py --config configs/electrical/additional_survey.yaml --run out/electrical/<P3 run>
出力: <run>/lead_tracks_detail.csv (場面ごと、最小 TTC の前後の 0.1 s ごとの全トラック)、<run>/lead_tracks_summary.csv、figs/<scene>_tracks.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from electrical import additional_extract as AX  # noqa: E402
from acc_handover.toyota_scan import decode_src  # noqa: E402
from near_miss.io.rlog import load_schema  # noqa: E402

plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "sans-serif"]


def tracks(s, rc, tf):
    can = SimpleNamespace(address=s.addr, src=s.src, payload_u64=s.u64, t=s.t)
    rows = []
    for k in range(int(rc["track_count"])):
        base = {"can_id": int(rc["track_first_id"]) + k, "src": [int(rc["bus"])]}
        t, val = decode_src(can, {**base, **tf["valid"]})
        if not t.size:
            continue
        _, d = decode_src(can, {**base, **tf["long_dist"]}); _, la = decode_src(can, {**base, **tf["lat_dist"]}); _, rv = decode_src(can, {**base, **tf["rel_speed"]})
        rows.append(pd.DataFrame(dict(t=t, trk=k, valid=val, d=d, lat=la, vrel=rv)))
    return pd.concat(rows) if rows else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--run", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config)); run = REPO / a.run
    lc = cfg["p3"]["lead_check"]; lead_cfg = yaml.safe_load(open(REPO / cfg["lead_config"]))["lead"]
    survey = yaml.safe_load(open(REPO / cfg["survey_config"])); root = REPO / survey["sample"]["toyota_root"]
    sc = pd.read_csv(run / "scenes.csv")
    sel = sc[(sc.make == "TOYOTA") & ((sc.ttc_persist_min <= lc["detail_ttc_max"]) | (sc.ttc_min <= lc["detail_ttc_max"]))]
    schema = load_schema(); det, summ = [], []
    for r in sel.itertuples(index=False):
        s = AX.read(root / r.seg / "rlog.zst", schema)
        t0 = float(min(s.t[0], s.P[0, 0] if len(s.P) else s.t[0]))
        T = tracks(s, lead_cfg["radar"][r.key], lead_cfg["track_fields"])
        T["t"] = T.t - t0
        w = lc["detail_window_s"]; tk = r.t_ttc_min
        W = T[(T.t >= tk - w) & (T.t <= tk + w) & (T.valid > 0)].copy()
        W.insert(0, "scene_id", r.scene_id); det.append(W)
        near = W[(W.t >= tk - 0.15) & (W.t <= tk + 0.15)]
        # 最小 TTC の時刻の、近い (横 ≤ lane_half) トラックの一覧
        inl = near[np.abs(near.lat) <= lead_cfg["select_any"]["lane_half_width_m"]]
        best = inl.sort_values("d").head(1)
        # その トラックの、前後の連続性 (同じ trk の距離の初出・最後・横の距離の幅)
        if len(best):
            k = int(best.trk.iloc[0]); hist = W[W.trk == k]
            run_ = dict(trk=k, d=float(best.d.iloc[0]), lat=float(best.lat.iloc[0]), vrel=float(best.vrel.iloc[0]),
                        trk_first_t=float(hist.t.min() - tk), trk_last_t=float(hist.t.max() - tk),
                        trk_d_first=float(hist.d.iloc[0]), trk_lat_min=float(hist.lat.min()), trk_lat_max=float(hist.lat.max()))
        else:
            run_ = {}
        summ.append(dict(scene_id=r.scene_id, key=r.key, seg=r.seg, t_ttc_min=tk, ttc_min=r.ttc_min, ttc_persist_min=r.ttc_persist_min,
                         n_tracks_near_inlane=int(inl.trk.nunique()), **run_))
        fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        for k, g in W.groupby("trk"):
            ax[0].plot(g.t - tk, g.d, ".", ms=3, label=f"trk {k}"); ax[1].plot(g.t - tk, g.lat, ".", ms=3)
        ax[1].axhspan(-lead_cfg["select"]["lane_half_width_m"], lead_cfg["select"]["lane_half_width_m"], color="gray", alpha=0.15)
        ax[0].set_ylabel("距離 m"); ax[1].set_ylabel("横の距離 m"); ax[1].set_xlabel("最小 TTC の時刻からの秒")
        ax[0].set_ylim(0, 60); ax[0].legend(fontsize=6, ncol=4)
        for x in ax:
            x.axvline(0, color="r", lw=0.8)
        fig.suptitle(f"{r.scene_id} {r.key} {r.seg} t={tk:.2f}s  レーダーの全トラック (valid)", fontsize=8)
        fig.tight_layout(); fig.savefig(run / "figs" / f"{r.scene_id}_tracks.png", dpi=80); plt.close(fig)
    pd.concat(det).to_csv(run / "lead_tracks_detail.csv", index=False)
    S = pd.DataFrame(summ); S.to_csv(run / "lead_tracks_summary.csv", index=False)
    print(S.round(2).to_string())


if __name__ == "__main__":
    main()
