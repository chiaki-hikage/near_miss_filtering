"""HV のエンジンの始動・停止 (動力源の切り替え) の前後で、意図しない駆動力・加速度の変動が出るかを調べる (電気・電子制御の候補)。

運転者の要求が一定 (アクセルがほぼ一定・ブレーキなし) の走行中に ENGINE_RUNNING が切り替わった時刻を事象とし、
同じ条件の切り替えの無い時刻 (比較) と、次の指標を比べる。
  - 加速度の高域成分の最大−最小 (a_hp_ptp): 一時的な揺れ (ショック)
  - 加速度の変化 (a_step = 評価の区間の平均 − 基準の区間の平均)
  - 駆動力の変化 (fdrv_step、N) と、それを質量で割った加速度の目安
  - 揺れの最大の躍度 (jerk_max)

使い方:
  走査 (車種キーごと): uv run python scripts/electrical/hv_engine_start.py scan --config configs/electrical/hv_engine_start.yaml --key <KEY> --out out/electrical/<run>/shard_<KEY>
  集計:               uv run python scripts/electrical/hv_engine_start.py summarize --config configs/electrical/hv_engine_start.yaml --run out/electrical/<run>
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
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
from toyota_scan import grid_all  # noqa: E402

NAVY, BLUE, LIGHT, ORANGE, RED, GREEN, GRAY = "#1f3864", "#2e75b6", "#9dc3e6", "#e07b39", "#c00000", "#548235", "#a6a6a6"
SIG = ["speed_kmh", "engine_running", "fdrvreal", "brake_force", "gas_pedal_hyb", "cruise_active"]


def movavg(x, n):
    if n <= 1:
        return x.copy()
    k = np.ones(n) / n; good = np.isfinite(x)
    num = np.convolve(np.where(good, x, 0.0), k, mode="same"); den = np.convolve(good.astype(float), k, mode="same")
    out = num / np.where(den > 0, den, np.nan); out[den < 0.99] = np.nan
    return out


def metrics(c, i, cfg):
    """時刻 i (格子の番号) の前後の指標。条件を満たさなければ None"""
    e = cfg["events"]; hz = cfg["grid_hz"]
    sl = lambda a, b: slice(i + int(a * hz), i + int(b * hz) + 1)
    ev, bs = sl(*e["eval_s"]), sl(*e["base_s"])
    w0, w1 = i + int(e["window_s"][0] * hz), i + int(e["window_s"][1] * hz)
    n = c["speed_kmh"].size
    if w0 < 0 or w1 >= n:
        return None
    sp = c["speed_kmh"]; gas = c["gas_pedal_hyb"]; bf = c["brake_force"]
    both = slice(bs.start, ev.stop)
    if not (np.isfinite(sp[both]).all() and np.isfinite(gas[both]).all() and np.isfinite(c["fdrvreal"][both]).all()):
        return None
    if sp[i] < e["min_speed_kmh"] or (np.nanmax(gas[both]) - np.nanmin(gas[both])) > e["gas_steady_range"]:
        return None
    if np.nanmax(np.nan_to_num(bf[both])) > e["no_brake_n"]:
        return None
    a = c["_a"]; ahp = c["_ahp"]; jerk = c["_jerk"]
    if not (np.isfinite(a[ev]).all() and np.isfinite(ahp[ev]).all()):
        return None
    fd = c["fdrvreal"]
    return {"v_kmh": float(sp[i]), "gas": float(np.nanmean(gas[both])), "cruise": float(np.nanmax(np.nan_to_num(c["cruise_active"][both]))),
            "a_hp_ptp": float(np.nanmax(ahp[ev]) - np.nanmin(ahp[ev])), "a_hp_absmax": float(np.nanmax(np.abs(ahp[ev]))),
            "a_step": float(np.nanmean(a[ev]) - np.nanmean(a[bs])), "jerk_max": float(np.nanmax(np.abs(jerk[ev]))),
            "fdrv_step_n": float(np.nanmean(fd[ev]) - np.nanmean(fd[bs])),
            "fdrv_ptp_n": float(np.nanmax(fd[ev]) - np.nanmin(fd[ev]))}


def scan(a):
    cfg = yaml.safe_load(open(a.config)); out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    hz = cfg["grid_hz"]; e = cfg["events"]
    S = pd.concat([pd.read_csv(f) for d in cfg["segments_from"] for f in glob.glob(str(REPO / d / f"shard_{a.key}" / "segments.csv"))])
    S = S[(S.hv == True) & S.error.isna()] if "error" in S else S[S.hv == True]  # noqa: E712
    S = S.sample(n=min(cfg["sample_per_key"], len(S)), random_state=cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    cfg_sig = {**cfg, "signals": {k: cfg["signals"][k] for k in SIG}}
    ev_rows, ctl_rows, W, segs = [], [], {k: [] for k in ["speed_kmh", "_a", "fdrvreal", "gas_pedal_hyb", "engine_running"]}, []
    t0 = time.time()
    for n_done, seg in enumerate(S.seg, 1):
        row = {"seg": seg}
        try:
            rx = read_rlog_ext(REPO / cfg["root"] / seg.replace("/s", "") / "rlog.zst", tolerant=True)   # toyota_scan.py と同じ組み立て
            grid, c, _ = grid_all(rx, cfg_sig)
            v = c["speed_kmh"] / 3.6
            c["_a"] = np.gradient(movavg(v, max(int(e["accel_smooth_s"] * hz), 1)), 1 / hz)
            c["_ahp"] = c["_a"] - movavg(c["_a"], int(e["hp_window_s"] * hz) + 1)
            c["_jerk"] = np.gradient(c["_a"], 1 / hz)
            eng = c["engine_running"]
            ok = np.isfinite(eng)
            sw = np.where(ok[1:] & ok[:-1] & (eng[1:] != eng[:-1]))[0] + 1
            row["n_switch"] = int(sw.size)
            for i in sw:
                m = metrics(c, i, cfg)
                if m is None:
                    continue
                ev_rows.append({"seg": seg, "key": a.key, "t": float(grid[i]), "kind": "始動" if eng[i] > 0.5 else "停止", "widx": len(W["speed_kmh"]), **m})
                w0, w1 = i + int(e["window_s"][0] * hz), i + int(e["window_s"][1] * hz)
                for k in W:
                    W[k].append(c[k][w0:w1 + 1].astype(np.float32))
            # 比較: 切り替えの前後 exclude_s を除いた時刻から、条件を満たすものを選ぶ
            far = np.ones(grid.size, bool)
            for i in sw:
                far[max(i - int(cfg["controls"]["exclude_s"] * hz), 0): i + int(cfg["controls"]["exclude_s"] * hz) + 1] = False
            cand = np.where(far)[0]; rng.shuffle(cand); got = 0
            for i in cand[:400]:
                m = metrics(c, i, cfg)
                if m is None:
                    continue
                ctl_rows.append({"seg": seg, "key": a.key, "t": float(grid[i]), "kind": "比較", "engine_on": float(c["engine_running"][i]), **m})
                got += 1
                if got >= cfg["controls"]["per_segment"]:
                    break
        except Exception as ex:  # 欠けは欠けとして残す
            row["error"] = f"{type(ex).__name__}: {ex}"
        segs.append(row)
        if n_done % 100 == 0:
            print(f"{a.key} {n_done}/{len(S)} {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(segs).to_csv(out / "segments.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(out / "events.csv", index=False)
    pd.DataFrame(ctl_rows).to_csv(out / "controls.csv", index=False)
    if W["speed_kmh"]:
        np.savez_compressed(out / "windows.npz", **{k: np.stack(v) for k, v in W.items()})
    print(f"{a.key} done {len(S)} 本、事象 {len(ev_rows)}、比較 {len(ctl_rows)} {(time.time() - t0) / 60:.1f} min", flush=True)


def summarize(a):
    cfg = yaml.safe_load(open(a.config)); run = Path(a.run); hz = cfg["grid_hz"]
    E = pd.concat([pd.read_csv(f).assign(shard=Path(f).parent.name) for f in sorted(glob.glob(str(run / "shard_*" / "events.csv")))], ignore_index=True)
    C = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(run / "shard_*" / "controls.csv")))], ignore_index=True)
    S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(run / "shard_*" / "segments.csv")))], ignore_index=True)
    q = cfg["candidate"]["control_quantile"]
    cols = ["a_hp_ptp", "jerk_max"]
    rows = []
    for key in sorted(E.key.unique()):
        e = E[E.key == key]; c = C[C.key == key]
        for kind in ["始動", "停止"]:
            ek = e[e.kind == kind]
            r = {"key": key, "kind": kind, "n_events": int(len(ek)), "n_controls": int(len(c))}
            for col in cols + ["a_step", "fdrv_step_n"]:
                r[f"{col}_ev_median"] = float(ek[col].median()) if len(ek) else np.nan
                r[f"{col}_ev_p90"] = float(ek[col].quantile(0.9)) if len(ek) else np.nan
                r[f"{col}_ctl_median"] = float(c[col].median()); r[f"{col}_ctl_p90"] = float(c[col].quantile(0.9))
            for col in cols:
                thr = float(c[col].quantile(q)); r[f"{col}_ctl_q"] = thr
                r[f"{col}_ev_over_q_share"] = float((ek[col] > thr).mean()) if len(ek) else np.nan
            rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(run / "summary_by_key.csv", index=False)
    # 候補: 比較の分位を加速度の揺れで超えた事象
    thr = C.groupby("key").a_hp_ptp.quantile(q)
    E["a_hp_ptp_ctl_q"] = E.key.map(thr); E["over"] = E.a_hp_ptp > E.a_hp_ptp_ctl_q
    E["pct_vs_ctl"] = [float((C[C.key == k].a_hp_ptp < v).mean()) for k, v in zip(E.key, E.a_hp_ptp)]
    E.to_csv(run / "events_all.csv", index=False)
    summ = {"segments": int(len(S)), "segments_error": int(S.error.notna().sum()) if "error" in S else 0,
            "switches_total": int(S.n_switch.sum()) if "n_switch" in S else None,
            "events_steady": int(len(E)), "events_by_kind": E.kind.value_counts().to_dict(), "controls": int(len(C)),
            "events_over_control_q": int(E.over.sum()), "control_quantile": q,
            "over_by_key_kind": {f"{k} / {d}": int(n) for (k, d), n in E[E.over].groupby(["key", "kind"]).size().items()}}
    (run / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    fig_dist(E, C, run / "dist_ahp_ptp.png", cfg)
    fd = run / "events"; fd.mkdir(exist_ok=True)
    top = E[E.over].nlargest(cfg["figures"]["top_n"], "a_hp_ptp")
    for j, r in top.iterrows():
        z = np.load(run / r.shard / "windows.npz")
        fig_event(z, int(r.widx), r, cfg, fd / f"{r.key}_{r.kind}_{j}.png")
    top.to_csv(fd / "index.csv")


def fig_dist(E, C, path, cfg):
    plt.rcParams["font.family"] = cfg["figures"]["font"]
    keys = sorted(E.key.unique())
    fig, axs = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.4), sharey=True)
    bins = np.linspace(0, 2.0, 41)
    for ax, k in zip(np.atleast_1d(axs), keys):
        ax.hist(C[C.key == k].a_hp_ptp.clip(upper=2), bins=bins, density=True, color=GRAY, alpha=0.6, label=f"比較 (n={int((C.key == k).sum())})")
        for kind, col in (("始動", RED), ("停止", BLUE)):
            x = E[(E.key == k) & (E.kind == kind)].a_hp_ptp.clip(upper=2)
            ax.hist(x, bins=bins, density=True, histtype="step", lw=1.6, color=col, label=f"{kind} (n={len(x)})")
        ax.set_title(k, fontsize=9); ax.set_xlabel("加速度の揺れ (最大−最小) [m/s²]"); ax.legend(fontsize=7)
    np.atleast_1d(axs)[0].set_ylabel("密度")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def fig_event(z, w, r, cfg, path):
    hz = cfg["grid_hz"]; e = cfg["events"]
    t = np.arange(z["speed_kmh"].shape[1]) / hz + e["window_s"][0]
    plt.rcParams["font.family"] = cfg["figures"]["font"]
    fig, ax = plt.subplots(4, 1, figsize=(8, 7.5), sharex=True)
    ax[0].plot(t, z["speed_kmh"][w], color=NAVY); ax[0].set_ylabel("車速 [km/h]")
    ax[1].plot(t, z["_a"][w], color=NAVY); ax[1].set_ylabel("加速度 [m/s²]\n(車速の微分)")
    ax[2].plot(t, z["fdrvreal"][w], color=ORANGE); ax[2].set_ylabel("駆動力 [N]\n(FDRVREAL)")
    ax[3].plot(t, z["gas_pedal_hyb"][w], color=GREEN, label="アクセル (0〜1)")
    ax[3].step(t, z["engine_running"][w], where="post", color=RED, label="エンジン作動"); ax[3].legend(fontsize=7); ax[3].set_xlabel("切り替えからの時間 [s]")
    for x in ax:
        x.axvline(0, color="k", ls=":", lw=1); x.axvspan(*e["eval_s"], color=LIGHT, alpha=0.25); x.grid(alpha=0.3)
    fig.suptitle(f"{r.key} エンジン{r.kind}  {r.v_kmh:.0f} km/h、加速度の揺れ {r.a_hp_ptp:.2f} m/s² (比較の {r.pct_vs_ctl:.1%} 分位)、"
                 f"駆動力の変化 {r.fdrv_step_n:+.0f} N", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan"); s.add_argument("--config", required=True); s.add_argument("--key", required=True); s.add_argument("--out", required=True)
    m = sub.add_parser("summarize"); m.add_argument("--config", required=True); m.add_argument("--run", required=True)
    a = ap.parse_args()
    scan(a) if a.cmd == "scan" else summarize(a)


if __name__ == "__main__":
    main()
