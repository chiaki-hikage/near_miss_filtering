#!/usr/bin/env python3
"""見逃しの確認 (miss_check.py) の詳細確認の図。評価の材料 (一次の判定・スコア) を伏せた一覧と、場面ごとの信号の図を作る。

  uv run python scripts/electrical/miss_check_figs.py --config configs/electrical/stage1.yaml --run out/electrical/<miss_check の run>

出力 (run の下): figs/M###.png、review_list.csv (評価者に渡す。場面の番号・車種・本・時刻・見る理由だけ)、scenes_key.csv (伏せた列を含む対応表)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from electrical.additional_screen import Seg, context_grid, hold  # noqa: E402
from electrical.stage1_screen import acc_grid  # noqa: E402

WHY = {"hard_decel": "自車の強い減速", "ttc_any": "止まった物を含む前方の物への接近", "ttc_trk": "先行車への接近",
       "a_req_loose": "先行車に対する必要減速度", "steer_dyn": "操舵の制御中の強い横の挙動", "fchg_resp": "運転者の操作で説明できない制御の機能の変化",
       "pcs": "PCS の作動", "abs_esp": "ABS・ESP の作動"}


def scenes(Q, gap_s):
    rows = []
    for seg, g in Q.sort_values("t").groupby("seg", sort=False):
        cur = None
        for r in g.itertuples(index=False):
            if cur is not None and r.t - cur["t1"] <= gap_s:
                cur["t1"] = max(cur["t1"], r.t_end); cur["kinds"].add(r.kind); continue
            if cur is not None:
                rows.append(cur)
            cur = dict(seg=seg, make=r.make, key=r.key, t0=r.t, t1=r.t_end, kinds={r.kind}, stratum_sampled=False)
        rows.append(cur)
    S = pd.DataFrame(rows).sort_values(["make", "seg", "t0"]).reset_index(drop=True)
    S.insert(0, "scene", [f"M{i + 1:03d}" for i in range(len(S))])
    S["kinds"] = [" ".join(sorted(k)) for k in S.kinds]
    return S


def plot(S, G, make, t0, t1, title, path, pre=8.0, post=8.0):
    g = G["g"]; m = (g >= t0 - pre) & (g <= t1 + post); t = g[m] - t0
    fig, ax = plt.subplots(5, 1, figsize=(9, 10), sharex=True)
    a = ax[0]; a.plot(t, G["spd"][m] * 3.6, color="k", label="自車速 km/h")
    a2 = a.twinx(); a2.plot(t, G["lead_d"][m], color="C0", label="先行車の距離 m (動く物)")
    if "lead_any_d_g" in G:
        a2.plot(t, G["lead_any_d_g"][m], color="C0", ls=":", label="前方の物の距離 m (止まった物も)")
    a.legend(loc="upper left", fontsize=7); a2.legend(loc="upper right", fontsize=7)
    a = ax[1]; a.plot(t, G["dec"][m], color="C3", label="自車の減速 m/s² (正 = 減速)")
    a.plot(t, -G["acc_cmd"][m], color="C1", label="ACC の減速の指令 m/s² (−指令)")
    a.plot(t, G["a_star"][m], color="C4", label="必要減速度 m/s²")
    a.axhline(3.5, color="gray", lw=0.6, ls="--"); a.legend(fontsize=7, loc="upper left"); a.set_ylim(-3, 9)
    a = ax[2]; a.plot(t, G["thw"][m], color="C2", label="車間時間 s"); a.set_ylim(0, 4); a.legend(fontsize=7, loc="upper left")
    a = ax[3]
    a.step(t, np.nan_to_num(G["brake"][m]) * 1.0 + 0.0, where="post", color="C3", label="ブレーキ")
    a.step(t, np.nan_to_num(G["gas_on"][m].astype(float)) * 0.8 + 1.2, where="post", color="C2", label="アクセル (上書きの状態)")
    a.step(t, np.nan_to_num(G["act"][m].astype(float)) * 0.8 + 2.4, where="post", color="C0", label="ACC の作動")
    a.step(t, np.nan_to_num(G["op"][m]) * 0.8 + 3.6, where="post", color="C1", label="openpilot の制御の許可")
    a.step(t, np.nan_to_num(G["req"][m]) * 0.8 + 4.8, where="post", color="C4", label="操舵の要求")
    a.set_yticks([]); a.legend(fontsize=6, loc="upper left", ncol=3); a.set_ylim(-0.2, 6.2)
    a = ax[4]; a.plot(t, G["cmd"][m], color="C1", label="操舵の指令 (生の値)"); a.plot(t, G["drv"][m], color="C3", label="運転者のトルク (生の値)")
    a3 = a.twinx(); a3.plot(t, G["ay_abs"][m], color="C2", lw=0.8, label="|横加速度| m/s²"); a3.set_ylim(0, 8)
    a.legend(fontsize=7, loc="upper left"); a3.legend(fontsize=7, loc="upper right")
    for a in ax:
        a.axvspan(0, t1 - t0, color="gold", alpha=0.25); a.grid(alpha=0.3)
    ax[-1].set_xlabel("場面の時刻からの秒")
    fig.suptitle(title, fontsize=9); fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--run", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); run = REPO / a.run
    plt.rcParams["font.family"] = "YuGothic"
    cfg["screen"] = yaml.safe_load(open(REPO / cfg["screen_config"])); hz = cfg["screen"]["p2"]["grid_hz"]
    P = REPO / cfg["p1_dirs"]["sample"]
    P1 = pd.read_csv(P / "segments.csv", low_memory=False).set_index("seg")
    Q = pd.read_csv(run / "review_queue.csv")
    Sc = scenes(Q, cfg["miss_check"]["cover_s"])
    Smp = pd.read_csv(run / "strata_sample.csv")
    det = Smp[Smp.auto == "要詳細"]
    Sc["stratum_sampled"] = [" ".join(sorted(set(det.stratum[(det.seg == r.seg) & ((det.unit == "seg") | ((det.t - r.t0).abs() <= 8 + (r.t1 - r.t0)))])))
                             for r in Sc.itertuples(index=False)]
    (run / "figs").mkdir(exist_ok=True)
    for r in Sc.itertuples(index=False):
        S = Seg(P / P1.loc[r.seg, "file"])
        G = context_grid(S, r.make, cfg["screen"]); acc_grid(S, G, r.make, cfg, hz)
        if "lead_any_d" in S.d:
            lt = float(S.d["lead_t0"]) + np.arange(S.d["lead_any_d"].size) * float(S.d["lead_dt"])
            G["lead_any_d_g"] = hold(lt, S.d["lead_any_d"].astype(float), G["g"], 0.1)
        why = "・".join(WHY[k] for k in r.kinds.split())
        plot(S, G, r.make, r.t0, r.t1, f"{r.scene}  {r.key}  {r.seg}  t = {r.t0:.1f} s  ({why})", run / "figs" / f"{r.scene}.png")
    Sc.to_csv(run / "scenes_key.csv", index=False)
    L = Sc[["scene", "make", "key", "seg", "t0", "t1"]].copy()
    L["why"] = ["・".join(WHY[k] for k in s.split()) for s in Sc.kinds]; L["fig"] = [f"figs/{s}.png" for s in Sc.scene]
    L.to_csv(run / "review_list.csv", index=False)
    print(len(Sc), "scenes")


if __name__ == "__main__":
    main()
