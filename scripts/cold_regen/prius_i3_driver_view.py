"""運転者目線の合成の映像 (CG): 暖かいときの「いつもの減速」と、低温で回生が弱いときの車間の詰まり方 (cold_regen)。

    uv run python scripts/cold_regen/prius_i3_driver_view.py --out out/cold_regen/<run>

r14 の仮想の場面 (prius_i3_virtual_scene.py) の動きを、運転者の目の位置から見た透視の絵にする。
先行車の位置・速度は Prius のレーダーの記録、自車は TUM の i3 1 台のモデルによる仮想の車。実際の映像ではない。
画面: 投影 sx = f·X/Z、sy = f·(Y − h)/Z (Z: 目からの前の距離、h: 目の高さ)。先行車の後面までの距離 Z = 車間 + front_offset_m。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from near_miss.config import REPO_ROOT, load_yaml

import prius_screen as PS
import prius_signal_check as PSC
import prius_i3_virtual_scene as V

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cold_regen" / "prius_i3_driver_view.yaml"
BANNER = ("合成の映像 (CG) で、実際の映像ではない。先行車の動きは Prius の記録、自車は TUM の BMW i3 1 台のモデルによる仮想の車。"
          "運転者の反応とブレーキは仮定。危険度の評価ではない")


def run_cases(cfg: dict) -> tuple[dict, int, list[dict], V.I3Model]:
    vcfg = load_yaml(REPO_ROOT / cfg["scene_config"])
    scfg, sig = PS.load_cfg(str(REPO_ROOT / vcfg["screen_config"]))
    m = V.I3Model(REPO_ROOT / vcfg["r6_dir"], vcfg["power_model_fit_speed_kmh"])
    signs = pd.read_csv(PSC.SIGN_CSV).set_index("dongle_id")
    names = {n.rsplit("/", 1)[0]: n for n in json.load(open(PSC.DB))["TOYOTA_PRIUS"]}
    E = pd.read_csv(REPO_ROOT / vcfg["pilot_run"] / "e1_events.csv.gz")
    S = V.load_scene(E[E.event == cfg["event"]].iloc[0], vcfg, scfg, sig, names, signs)
    ir, g_star = V.choose_release(S, m, vcfg)
    W = V.simulate(S, m, ir, None, None)
    g_plan = float(np.min(W["gap"][ir:]))
    cold = {"p_bat_w": cfg["cold"]["p_bat_kw"] * 1000, "aux_w": vcfg["cold"]["aux_kw"] * 1000, "k": vcfg["cold"]["k_factor"][cfg["cold"]["k"]] * m.k}
    out = []
    for p in cfg["panels"]:
        R = W if not p["cold"] else V.simulate(S, m, ir, cold, p["reaction_s"], cfg["brake_max_decel_mps2"], g_plan, cfg["brake_fallback_gap_m"])
        # 減速度 (実際の速度の変化) と、ブレーキ分 (惰行の減速を超える分)
        dvdt = np.gradient(R["v"], S["dt"])
        coast = np.array([m.accel(v, cold if p["cold"] else None) for v in R["v"]]) - S["gs"]
        brake = np.where(R["mode"] == "brake", np.clip(coast - dvdt, 0, None), 0.0)
        out.append({**p, "R": R, "decel": -dvdt, "brake": brake, "min_gap": float(np.min(R["gap"][ir:])),
                    "need_peak": float(np.nanmax(R["areq"])) if np.isfinite(R["areq"]).any() else 0.0,
                    "gap0": bool((R["mode"] == "gap0").any())})
    warm_decel = -(np.array([m.accel(v, None) for v in W["v"]]) - S["gs"])    # 暖かいときの「いつもの回生の減速」(その速度での)
    for o in out:
        o["usual_decel"] = -(np.array([m.accel(v, None) for v in o["R"]["v"]]) - S["gs"])
    return S, ir, out, m


def draw_panel(ax, S, i, o, cfg, odo, cap):
    from matplotlib.patches import Polygon, Rectangle
    c = cfg["camera"]
    f, h, lw = c["focal"], c["height_m"], c["lane_w_m"]
    ax.clear()
    ax.set_xlim(-1, 1); ax.set_ylim(-0.62, 0.42); ax.set_xticks([]); ax.set_yticks([])
    ax.add_patch(Rectangle((-1, 0), 2, 0.42, color="#cfe3f2", zorder=0))
    ax.add_patch(Rectangle((-1, -0.62), 2, 0.62, color="#6e6e6e", zorder=0))
    P = lambda X, Y, Z: (f * X / Z, f * (Y - h) / Z)
    for X in (-1.5 * lw, 1.5 * lw):                               # 道路の端 (実線)
        a, b = P(X, 0, 2.0), P(X, 0, 300.0)
        ax.plot([a[0], b[0]], [a[1], b[1]], color="w", lw=2, zorder=1)
    ph = odo % 10.0                                               # 自車線の境 (破線): 自車の走った距離で流し、速さが分かるようにする
    for k in range(0, 16):
        z0 = 10 * k - ph + 2.0
        if z0 < 2.0:
            continue
        for X in (-lw / 2, lw / 2):
            a, b = P(X, 0, z0), P(X, 0, z0 + 3)
            ax.plot([a[0], b[0]], [a[1], b[1]], color="w", lw=2, zorder=1)
    R = o["R"]
    gap = R["gap"][i]
    Z = max(gap, 0.05) + c["front_offset_m"]
    x0, y0 = P(-0.9, 0.25, Z); x1, y1 = P(0.9, 1.45, Z)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#3b3b44", zorder=3))
    wx0, wy0 = P(-0.7, 1.0, Z); wx1, wy1 = P(0.7, 1.38, Z)
    ax.add_patch(Rectangle((wx0, wy0), wx1 - wx0, wy1 - wy0, color="#8aa0b4", zorder=4))
    on = S["al"][i] < -cfg["lead_brake_light_decel_mps2"]
    for X in (-0.85, 0.6):
        lx0, ly0 = P(X, 0.78, Z); lx1, ly1 = P(X + 0.25, 0.92, Z)
        ax.add_patch(Rectangle((lx0, ly0), lx1 - lx0, ly1 - ly0, color="#ff2a2a" if on else "#7a1c1c", zorder=5))
    for X in (-0.85, 0.55):
        tx0, ty0 = P(X, 0.0, Z); tx1, ty1 = P(X + 0.3, 0.3, Z)
        ax.add_patch(Rectangle((tx0, ty0), tx1 - tx0, ty1 - ty0, color="#111", zorder=2))
    ax.add_patch(Polygon([[-1, -0.62], [1, -0.62], [0.75, -0.50], [-0.75, -0.50]], color="#1d2733", zorder=6))   # 自車のボンネット
    # 表示 (HUD)
    v = R["v"][i] * 3.6
    md = R["mode"][i]
    ttc = R["ttc"][i]
    ax.text(-0.97, 0.40, o["name"], fontsize=10, weight="bold", va="top", color="#0b2a4a" if not o["cold"] else "#8b1a1a", zorder=7)
    ax.text(-0.97, -0.60, f"{v:4.0f} km/h", fontsize=15, color="w", weight="bold", va="bottom", zorder=7)
    pedal = {"prius": "アクセル ON", "coast": "アクセル OFF (回生だけ)", "brake": "ブレーキ", "follow": "先行車に合わせる", "gap0": "—"}[md]
    ax.text(0.97, -0.60, pedal, fontsize=10, color="w", ha="right", va="bottom", zorder=7)
    gtxt = "車間 0 (仮定)" if md == "gap0" else f"車間 {gap:4.1f} m" + (f"   TTC {ttc:3.1f} s" if np.isfinite(ttc) and ttc <= 15 else "")
    ax.text(0.0, 0.34, gtxt, fontsize=12, ha="center", va="top", weight="bold", color="#111", zorder=7,
            bbox=dict(boxstyle="round", fc="w", ec="none", alpha=0.8))
    # 減速のメーター: いつもの回生の減速 (暖かいとき、同じ速度) と、いまの減速
    by = -0.47
    ud, d = float(o["usual_decel"][i]) if md in ("coast", "brake") else 0.0, float(o["decel"][i]) if md in ("coast", "brake") else 0.0
    sc = 0.45 / 4.0
    ax.add_patch(Rectangle((-0.95, by), ud * sc, 0.035, color="#9ec5ff", zorder=7))
    ax.add_patch(Rectangle((-0.95, by - 0.05), max(d, 0) * sc, 0.035, color="#ffd27a" if o["brake"][i] <= 0 else "#ff7a7a", zorder=7))
    ax.text(-0.95 + 0.47, by + 0.017, f"いつもの減速 {ud:3.1f}", fontsize=7, color="w", va="center", zorder=7)
    ax.text(-0.95 + 0.47, by - 0.033, f"いまの減速 {d:3.1f} m/s²", fontsize=7, color="w", va="center", zorder=7)
    msg = ""
    if o["cold"] and md == "coast" and o["usual_decel"][i] - o["decel"][i] > 0.3:
        msg = "減速が弱い…"
    if md == "brake":
        msg = "ブレーキ!" + (" ふつうのブレーキでは足りない" if np.isfinite(R["areq"][i]) and R["areq"][i] > cap else "")
    if md == "gap0":
        msg = "仮定のもとで車間 0"
    if msg:
        ax.text(0.0, 0.18, msg, fontsize=13, ha="center", color="#c0392b", weight="bold", zorder=8,
                bbox=dict(boxstyle="round", fc="w", ec="#c0392b", alpha=0.85))
    hot = (md == "gap0") or (md == "brake" and np.isfinite(R["areq"][i]) and R["areq"][i] > cap)
    for sp in ax.spines.values():
        sp.set_edgecolor("#e02020" if hot else "#333"); sp.set_linewidth(5 if hot else 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", required=True)
    a_ = ap.parse_args()
    out = Path(a_.out)
    if out.exists():
        raise SystemExit(f"{out} が既にある (上書きしない)")
    out.mkdir(parents=True)
    cfg = load_yaml(a_.config)
    S, ir, cases, m = run_cases(cfg)
    vcfg = load_yaml(REPO_ROOT / cfg["scene_config"])
    obs = vcfg["cold"]["observed_max_s"]
    cap = cfg["brake_max_decel_mps2"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
    t = S["t"] - S["t"][ir]
    lo = max(0, ir - int(cfg["t_before_s"] / S["dt"]))
    end = len(t)
    for o in cases:                                        # 車間 0 の後 1.5 s で終える
        if o["gap0"]:
            end = min(end, int(np.argmax(o["R"]["mode"] == "gap0")) + 15)
    idx = np.arange(lo, end)
    n = len(cases)
    fig = plt.figure(figsize=(6.2 * n, 6.6))
    gs = fig.add_gridspec(2, n, height_ratios=[3.4, 1], hspace=0.25, wspace=0.04, top=0.88, bottom=0.08, left=0.04, right=0.99)
    axs = [fig.add_subplot(gs[0, j]) for j in range(n)]
    axg = fig.add_subplot(gs[1, :])
    fig.text(0.5, 0.985, f"いつもの感覚でアクセルを離したら — 暖かいときと、低温で回生が弱いとき (電池の側の上限 {cfg['cold']['p_bat_kw']:g} kW、TUM i3 の電池 0〜2 °C の走行 相当)",
             ha="center", va="top", fontsize=12, weight="bold")
    fig.text(0.5, 0.945, BANNER, ha="center", va="top", fontsize=8, color="#a33")
    colors = ["#1f5fbf", "#e67e22", "#c0392b"]
    for o, col in zip(cases, colors):
        g = np.where(o["R"]["mode"] == "gap0", np.nan, o["R"]["gap"])
        axg.plot(t[idx], g[idx], color=col, label=f"{o['name']} (最小 {o['min_gap']:.1f} m)" + (" 車間 0 (仮定)" if o["gap0"] else ""))
    axg.axvspan(obs, t[idx][-1], color="#ddd", alpha=0.6, lw=0)
    axg.text(obs + 0.05, axg.get_ylim()[1] * 0.95, "i3 のモデルの観測の範囲の外 (外挿)", fontsize=7, va="top")
    axg.axhline(0, color="k", lw=0.5); axg.set_ylabel("車間 [m]"); axg.set_xlabel("アクセルを離してからの時間 [s]")
    axg.legend(fontsize=8, loc="upper right")
    cur = axg.axvline(t[idx][0], color="k", lw=1)
    clock = fig.text(0.5, 0.905, "", ha="center", fontsize=10)
    odo = {j: 0.0 for j in range(n)}

    def upd(k):
        i = idx[k]
        for j, (ax, o) in enumerate(zip(axs, cases)):
            odo[j] = o["R"]["x"][i]
            draw_panel(ax, S, i, o, cfg, odo[j], cap)
        cur.set_xdata([t[i], t[i]])
        clock.set_text(f"t = {t[i]:+.1f} s" + ("   [外挿: i3 のモデルの観測の範囲 (5 s) の外]" if t[i] > obs else ""))
        return []

    ani = animation.FuncAnimation(fig, upd, frames=len(idx), interval=1000 / cfg["fps"])
    ani.save(out / "driver_view.mp4", writer=animation.FFMpegWriter(fps=cfg["fps"], bitrate=3000))
    for s in (0.5, 2.5, 4.0):                              # 静止画 (説明用)
        k = int(np.argmin(np.abs(t[idx] - s)))
        upd(k)
        fig.savefig(out / f"driver_view_t{s:+.1f}s.png", dpi=90)
    plt.close(fig)
    summ = {"config": a_.config, "event": cfg["event"], "release_index": int(ir), "v_release_kmh": float(S["vp"][ir] * 3.6),
            "v_lead_at_release_kmh": float(S["vl"][ir] * 3.6), "gap_at_release_m": float(S["xl"][ir] - S["xp"][ir]),
            "cases": [{"name": o["name"], "reaction_s": o["reaction_s"], "min_gap_m": round(o["min_gap"], 2), "gap0": o["gap0"],
                       "brake_need_peak_mps2": round(o["need_peak"], 2),
                       "t_min_gap_s": float(t[ir + int(np.argmin(o["R"]["gap"][ir:]))])} for o in cases],
            "duration_s": float(len(idx) / cfg["fps"])}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
