"""トヨタの PCS の作動 (PRE_COLLISION の作動の印。注記 "set 0.5s before any braking") の場面で、
作動の瞬間に先行物との TTC が短かったか (正当な作動と整合) / 先行物が無い・離れていく (誤作動の可能性) かを分ける。

入力: out/acc_handover/20261208_r9_flags_blend_summary/pcs_events.csv の pcs_active_* の行。セグメントを読み直し、
先行車は toyota_scan.py の lead_tracks (静止物を外す選び方 lead_stk と、外さない lead_any) で出す。

使い方: uv run python scripts/electrical/pcs_check.py --config configs/acc_handover/toyota_scan.yaml \
          --events out/acc_handover/20261208_r9_flags_blend_summary/pcs_events.csv --out out/electrical/<run>
閾値 (暫定): TTC_OK_S = 作動の −2〜+0.5 s の最小 TTC がこれ以下なら「正当と整合」
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "acc_handover"))
from near_miss.io.rlog import read_rlog_ext  # noqa: E402
from toyota_scan import grid_all, lead_tracks  # noqa: E402

TTC_OK_S = 3.0
PRE, POST = 6.0, 6.0
NAVY, BLUE, ORANGE, RED, GREEN, GRAY = "#1f3864", "#2e75b6", "#e07b39", "#c00000", "#548235", "#a6a6a6"


def ttc(d, vrel):
    out = np.full(d.shape, np.nan); ok = np.isfinite(d) & np.isfinite(vrel) & (vrel < -0.1)
    out[ok] = d[ok] / -vrel[ok]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--events", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(a.config)); out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    E = pd.read_csv(a.events); E = E[E.flag.str.startswith("pcs_active")].sort_values(["seg", "t"]).reset_index(drop=True)
    hz = cfg["grid_hz"]; rows = []; (out / "events").mkdir()
    for j, e in E.iterrows():
        rx = read_rlog_ext(REPO / cfg["dataset"]["root"] / e.seg.replace("/s", "") / "rlog.zst", tolerant=True)
        grid, c, _ = grid_all(rx, cfg)
        c.update(lead_tracks(rx, grid, c["speed_kmh"] / 3.6, e.key, cfg))
        i0 = int(np.argmin(np.abs(grid - e.t))); w = slice(max(i0 - int(PRE * hz), 0), min(i0 + int(POST * hz), grid.size - 1) + 1)
        t = grid[w] - grid[i0]
        sp = c["speed_kmh"][w]; acc = np.gradient(sp / 3.6, 1 / hz)
        brk = (np.nan_to_num(c["brake_pressed_550"][w]) > 0.5) | (np.nan_to_num(c["brake_pressed_548"][w]) > 0.5)
        res = {"j": j, "key": e.key, "seg": e.seg, "t": e.t, "v_kmh": float(c["speed_kmh"][i0]), "op_before": e.op_before, "cruise_before": e.cruise_before}
        near = (t >= -2.0) & (t <= 0.5)
        for p in ("stk", "any"):
            d, v = c[f"lead_{p}_d"][w], c[f"lead_{p}_v"][w]
            tt = ttc(d, v)
            res[f"{p}_present"] = bool(np.isfinite(d[near]).any())
            res[f"{p}_d_at"] = float(d[t.searchsorted(0)]) if np.isfinite(d[t.searchsorted(0)]) else np.nan
            res[f"{p}_ttc_min"] = float(np.nanmin(tt[near])) if np.isfinite(tt[near]).any() else np.nan
        bi = np.where(brk & (t >= -2))[0]
        res["brake_rel_s"] = float(t[bi[0]]) if bi.size else np.nan
        res["decel_max_post"] = float(np.nanmax(-acc[(t >= 0) & (t <= 3)]))
        res["gas_at"] = float(np.fmax(np.nan_to_num(c["gas_pedal_hyb"][i0]), np.nan_to_num(c["gas_pedal_ice"][i0])))
        res["yaw_absmax"] = float(np.nanmax(np.abs(c["yaw_kin"][w][near]))) if np.isfinite(c["yaw_kin"][w][near]).any() else np.nan
        tmin = np.nanmin([res["stk_ttc_min"], res["any_ttc_min"]])
        if np.isfinite(tmin) and tmin <= TTC_OK_S:
            cls = "先行物に TTC ≤ 3 s (正当な作動と整合)"
        elif res["stk_present"] or res["any_present"]:
            cls = "先行物はあるが TTC > 3 s または離れていく (要確認)"
        else:
            cls = "先行物が見えない (誤作動の可能性。レーダーの選び方で外れた物の可能性も)"
        res["cls"] = cls; rows.append(res)
        # 図
        plt.rcParams["font.family"] = "YuGothic"
        fig, ax = plt.subplots(4, 1, figsize=(8, 8), sharex=True)
        ax[0].plot(t, sp, color=NAVY, label="自車")
        for p, col in (("stk", ORANGE), ("any", GRAY)):
            ax[0].plot(t, sp + c[f"lead_{p}_v"][w] * 3.6, color=col, lw=1, label=f"先行物 ({'動く先行車' if p == 'stk' else '静止物を含む'})")
            ax[1].plot(t, c[f"lead_{p}_d"][w], color=col, label=f"距離 ({'動く先行車' if p == 'stk' else '静止物を含む'})")
        ax[0].set_ylabel("速度 [km/h]"); ax[0].legend(fontsize=7); ax[1].set_ylabel("距離 [m]"); ax[1].legend(fontsize=7)
        ax2 = ax[1].twinx(); ax2.plot(t, np.clip(ttc(c["lead_any_d"][w], c["lead_any_v"][w]), 0, 10), color=RED, lw=1); ax2.set_ylabel("TTC [s] (静止物を含む、10 で頭打ち)", color=RED, fontsize=8)
        ax[2].plot(t, -acc, color=NAVY); ax[2].set_ylabel("減速 [m/s²]")
        ax[3].fill_between(t, 0, brk * 0.8, step="post", color=RED, alpha=0.4, label="ブレーキ")
        ax[3].plot(t, np.fmax(np.nan_to_num(c["gas_pedal_hyb"][w]), np.nan_to_num(c["gas_pedal_ice"][w])), color=GREEN, label="アクセル")
        for nm, col, sc in (("pcs_state_cam", ORANGE, 0.3), ("pcs_state_bus0", BLUE, 0.3)):
            ax[3].step(t, np.nan_to_num(c[nm][w]) * sc, where="post", color=col, label=f"{nm} (×0.3)")
        ax[3].legend(fontsize=7, ncol=2); ax[3].set_xlabel("PCS の作動の印からの時間 [s]")
        for x in ax:
            x.axvline(0, color="k", ls=":", lw=1); x.grid(alpha=0.3)
        fig.suptitle(f"{e.key} PCS の作動 {res['v_kmh']:.0f} km/h  {cls}", fontsize=9)
        fig.tight_layout(); fig.savefig(out / "events" / f"{j:02d}_{e.key}.png", dpi=100); plt.close(fig)
    R = pd.DataFrame(rows); R.to_csv(out / "pcs_classified.csv", index=False)
    summ = {"events": int(len(R)), "by_class": R.cls.value_counts().to_dict(), "ttc_ok_s": TTC_OK_S,
            "brake_before_or_at": int((R.brake_rel_s <= 0.2).sum()), "openpilot_before": int(R.op_before.sum())}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1)); print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
