#!/usr/bin/env python3
"""ACC の解除の前後の窓 (toyota_scan.py の出力) から、余裕の指標・解除の原因・縦制御の主体を計算し、余裕が下がった場面を選んで図にする。

  uv run python scripts/acc_handover/handover_metrics.py --config configs/acc_handover/metrics.yaml --out out/acc_handover/<run>

指標 (src/near_miss/headway.py):
  先行車 = レーダーのトラック (動く先行車を、遅くなっても追い続ける lead_stk)。0x2E6 LEAD_INFO は距離が合わないので、ACC が先行車を捕まえているかの印にだけ使う
  a_req = 先行車の減速を入れた必要減速度、a_lim(v) = ACC の減速の上限の目安、a_act = −dv/dt、TTC = d/Δv
4 軸 (混ぜない): 異常度 = 比較の窓 (同じ速度の区分) での分位 / 原因の確信度 = 原因の種類と先行車の出どころ /
  危険度 = a_req − a_lim・最小 TTC・運転者の反応 / 証拠の質 = 先行車・信号の欠け
"""
from __future__ import annotations

import argparse, glob, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import near_miss.headway as H  # noqa: E402

NAVY, BLUE, SKY, GREY, RED, ORANGE = "#1F3864", "#2E75B6", "#9DC3E6", "#A6A6A6", "#C00000", "#ED7D31"


def load(scan_dirs: list[Path]):
    metas, arrs = [], {}
    for sh in sorted(x for d in scan_dirs for x in d.glob("shard_*")):
        m = pd.read_csv(sh / "windows_meta.csv")
        if m.empty:
            continue
        m["shard"] = str(sh.relative_to(REPO))
        chunks = {}
        for f in sorted(sh.glob("windows_*.npz")):
            chunks[int(f.stem.split("_")[1])] = np.load(f)
        m = m[m.chunk.isin(chunks)]
        metas.append(m)
        for k in chunks[next(iter(chunks))].files:
            arrs.setdefault(k, []).append(np.stack([chunks[c][k][i] for c, i in zip(m.chunk, m.idx)]))
    meta = pd.concat(metas, ignore_index=True)
    return meta, {k: np.concatenate(v) for k, v in arrs.items()}


def first_rise(x, i0, i1):
    """[i0, i1) で 0→1 になった最初の位置 (区間の初めから 1 なら i0)。無ければ -1"""
    seg = np.nan_to_num(x[i0:i1], nan=0) > 0.5
    if not seg.size:
        return -1
    if seg[0]:
        return i0
    r = np.where(seg[1:] & ~seg[:-1])[0]
    return i0 + int(r[0]) + 1 if r.size else -1


def lead_jumps(d, vr, hz, jc):
    """1 刻みでの距離・相対速度の物理的にありえない跳び (先行車の入れ替わり) と、その前後 hold_s の印"""
    dd = np.abs(np.diff(d)); dv = np.abs(np.diff(vr))
    j = np.zeros(d.shape, bool)
    j[1:] = (dd > jc["d_step_m"]) | (dv > jc["v_step_mps"])
    j[1:] |= np.isfinite(d[1:]) != np.isfinite(d[:-1])   # 先行車の現れ・消え
    n = int(round(jc["hold_s"] * hz))
    if n > 0 and j.any():
        j = np.convolve(j.astype(float), np.ones(2 * n + 1), mode="same") > 0
    return j


def row_metrics(A, k, r, cfg, d0):
    hz = cfg["grid_hz"]; c0 = int(cfg["pre_s"] * hz)
    ix = lambda s: c0 + int(round(s * hz))
    v = A["speed_kmh"][k].astype(float) / 3.6
    d, vr = A["lead_stk_d"][k].astype(float), A["lead_stk_v"][k].astype(float)
    n_s = int(round(cfg["smooth_s"] * hz))
    b = H.lead_decel(v, vr, hz, n_s)
    jump = lead_jumps(d, vr, hz, cfg["lead_jump"])
    b[jump] = np.nan            # 先行車の入れ替わり (割り込み・トラックの切替) の前後では微分を使わない (先行車を一定速とみなす)
    a_req, a_c, case = H.required_decel(v, vr, d, b, d0, cfg["g_min_m"])
    low = v < cfg["min_ego_speed_mps"]
    a_req[low] = np.nan; a_c[low] = np.nan
    ttc = H.ttc(d, vr); ttc[low] = np.nan
    a_act = -H.derivative(v, hz, n_s)
    lim = H.acc_limit(v, **cfg["acc_limit"])
    return dict(jump=jump, v=v, d=d, vr=vr, b=b, a_req=a_req, a_c=a_c, case=case, ttc=ttc, a_act=a_act, lim=lim, c0=c0, ix=ix)


def cmd_series(A, k, r):
    """縦制御の主体に合わせた ACC の指令 (正が加速)"""
    if r.controller == "openpilot":
        return A["accel_cmd_tx"][k].astype(float)
    if r.controller == "純正 ACC":
        x = A["accel_cmd_bus0"][k].astype(float)
        return x if np.isfinite(x).any() else A["accel_cmd_cam"][k].astype(float)
    return np.full(A["speed_kmh"].shape[1], np.nan)


def classify(meta, A, cfg):
    hz = cfg["grid_hz"]; cc = cfg["cause"]; rm = cfg["reduced_margin"]
    rows = []
    for k, r in meta.iterrows():
        M = row_metrics(A, k, r, cfg, cfg["d0_m"]); ix = M["ix"]; c0 = M["c0"]
        op_b = A["op_engaged"][k][max(c0 - 4, 0)]
        if r.op_long is True or str(r.op_long) == "True":
            ctrl = "openpilot" if op_b > 0.5 else "不明 (openpilot 未作動)"
        else:
            ctrl = "純正 ACC"
        r = r.copy(); r["controller"] = ctrl
        cmd = cmd_series(A, k, r)
        brk = np.fmax(np.nan_to_num(A["brake_pressed_550"][k], nan=0), np.nan_to_num(A["brake_pressed_548"][k], nan=0))
        gas = np.fmax(np.nan_to_num(A["gas_pedal_hyb"][k], nan=0), np.nan_to_num(A["gas_pedal_ice"][k], nan=0))
        sl = lambda w: slice(ix(w[0]), ix(w[1]) + 1)
        out = {"controller": ctrl}
        # 原因
        tb = first_rise(brk, ix(-10), ix(5))
        out["t_brake_rel"] = (tb - c0) / hz if tb >= 0 else np.nan
        brake_cause = np.nanmax(brk[sl(cc["brake_window_s"])]) > 0.5
        gas_on = np.nanmax(gas[sl(cc["pedal_window_s"])]) > cc["gas_threshold"] or np.nanmin(np.nan_to_num(A["gas_released"][k][sl(cc["pedal_window_s"])], nan=1)) < 0.5
        mo = A["main_on"][k]
        main_off = np.nanmax(np.nan_to_num(mo[sl([cc["main_window_s"][0], 0])], nan=0)) > 0.5 and np.nanmin(np.nan_to_num(mo[sl([0, cc["main_window_s"][1]])], nan=1)) < 0.5
        canc = max(np.nanmax(np.nan_to_num(A[c][k][sl(cc["cancel_window_s"])], nan=0)) for c in ("cancel_req_tx", "cancel_req_bus0", "cancel_req_cam"))
        canc_src = [c for c in ("cancel_req_tx", "cancel_req_bus0", "cancel_req_cam") if np.nanmax(np.nan_to_num(A[c][k][sl(cc["cancel_window_s"])], nan=0)) > 0.5]
        fault = any(np.nanmax(np.nan_to_num(A[c][k][sl(cc["fault_window_s"])], nan=0)) > 0.5 for c in ("acc_faulted", "temp_acc_faulted"))
        pcs = max(np.nanmax(np.nan_to_num(A[c][k][sl([-3, 3])], nan=0)) for c in ("pcs_state_bus0", "pcs_state_cam"))
        alt = str(r.alt_exp); gas_no_disengage = any((int(x) & 1) for x in alt.split(";") if x.strip().lstrip("-").isdigit())
        if r.win != "event":
            cause = ""
        elif brake_cause:
            cause = "運転者: ブレーキ"
        elif main_off:
            cause = "運転者: メインスイッチ"
        elif gas_on and ctrl == "openpilot" and not gas_no_disengage:
            cause = "運転者: アクセル"
        elif canc > 0.5:
            cause = "システム: 解除の要求"
        elif fault:
            cause = "システム: 故障の印"
        else:
            cause = "分からない (レバー・その他)"
        out.update(cause=cause, gas_concurrent=bool(gas_on), cancel_src=";".join(canc_src), fault_flag=bool(fault), pcs_state_max=float(pcs))
        # 余裕の指標
        ew = sl(cfg["eval_window"]); pw = sl(cfg["pre_window"]); qw = sl(cfg["post_window"])
        over = M["a_req"] - M["lim"]
        out["lead_cov_eval"] = float(np.isfinite(M["d"][ew]).mean())
        out["lead_sticky_used"] = bool(np.nansum(A["lead_stk_flag"][k][ew]) > 0)
        out["lead_jump_in_eval"] = bool(M["jump"][ew].any())
        out["acc_lead_info"] = bool(np.nanmin(np.nan_to_num(A["lead_info_d_bus0"][k][pw], nan=999)) < 400 or np.nanmin(np.nan_to_num(A["lead_info_d_cam"][k][pw], nan=999)) < 400)
        out["v0_kmh"] = float(M["v"][c0] * 3.6) if np.isfinite(M["v"][c0]) else np.nan
        for nm, w in (("pre", pw), ("post", qw), ("eval", ew)):
            out[f"a_req_max_{nm}"] = float(np.nanmax(M["a_req"][w])) if np.isfinite(M["a_req"][w]).any() else np.nan
            out[f"over_max_{nm}"] = float(np.nanmax(over[w])) if np.isfinite(over[w]).any() else np.nan
            out[f"ttc_min_{nm}"] = float(np.nanmin(M["ttc"][w])) if np.isfinite(M["ttc"][w]).any() else np.nan
        out["a_req_const_max_eval"] = float(np.nanmax(M["a_c"][ew])) if np.isfinite(M["a_c"][ew]).any() else np.nan
        out["lead_decel_max_eval"] = float(np.nanmax(M["b"][ew])) if np.isfinite(M["b"][ew]).any() else np.nan
        out["a_act_max_post"] = float(np.nanmax(M["a_act"][qw])) if np.isfinite(M["a_act"][qw]).any() else np.nan
        out["deficit_max_eval"] = float(np.nanmax((M["a_req"] - M["a_act"])[ew])) if np.isfinite((M["a_req"] - M["a_act"])[ew]).any() else np.nan
        out["cmd_min_pre2"] = float(np.nanmin(cmd[sl([-2, 0])])) if np.isfinite(cmd[sl([-2, 0])]).any() else np.nan
        # 解除の直後の減速の抜け: 直前 1 s の ACC の減速の指令 − 直後 1 s の実際の減速 (勾配を含む)
        pre_cmd = -np.nanmean(cmd[sl([-1, 0])]) if np.isfinite(cmd[sl([-1, 0])]).any() else np.nan
        post_act = np.nanmean(M["a_act"][sl([0, 1])]) if np.isfinite(M["a_act"][sl([0, 1])]).any() else np.nan
        out["decel_gap_after"] = float(pre_cmd - post_act) if np.isfinite(pre_cmd) and np.isfinite(post_act) else np.nan
        # 余裕が下がった区間 (a_req > a_lim が min_duration 以上続く) と、その始まり (危険の始まり)
        on = np.nan_to_num(over, nan=-9) > rm["a_req_over_limit"]
        need = int(round(rm["min_duration_s"] * hz))
        rs = sl(cfg["risk_onset_search"]); onset = -1
        idx = np.arange(on.size)[rs]
        for i in idx:
            if on[i:i + need].all():
                onset = i; break
        out["t_risk_onset_rel"] = (onset - c0) / hz if onset >= 0 else np.nan
        dur_e = 0
        for i in np.arange(on.size)[ew]:
            if on[i]:
                dur_e += 1
        out["over_dur_eval_s"] = dur_e / hz
        out["reaction_from_onset_s"] = out["t_brake_rel"] - out["t_risk_onset_rel"] if np.isfinite(out["t_brake_rel"]) and np.isfinite(out["t_risk_onset_rel"]) else np.nan
        out["reduced_margin"] = bool(dur_e >= need)
        out["ttc_critical"] = bool(np.isfinite(out["ttc_min_eval"]) and out["ttc_min_eval"] <= rm["ttc_critical_s"])
        # ブレーキでの解除の分け方 (指摘 #8)
        if cause == "運転者: ブレーキ":
            bw = sl(cc["brake_split_window_s"])
            floor = np.nanmin(cmd[bw]) <= -(np.nanmax(M["lim"][bw]) - cc["cmd_floor_margin"]) if np.isfinite(cmd[bw]).any() and np.isfinite(M["lim"][bw]).any() else False
            closing = np.isfinite(M["vr"][bw]).any() and np.nanmin(M["vr"][bw]) < 0
            if (np.nan_to_num(over[bw], nan=-9) > 0).any() or floor:
                out["brake_kind"] = "反応 (ACC の上限を超える)"
            elif closing:
                out["brake_kind"] = "余裕の中の介入"
            else:
                out["brake_kind"] = "意図 (先行車なし・離れる)"
        else:
            out["brake_kind"] = ""
        # 感度: d0
        for d0 in cfg["d0_sensitivity"]:
            Ms = row_metrics(A, k, r, cfg, d0)
            o = (Ms["a_req"] - Ms["lim"])[ew]
            out[f"over_max_eval_d0_{d0:g}"] = float(np.nanmax(o)) if np.isfinite(o).any() else np.nan
        rows.append({**r.to_dict(), **out})
    return pd.DataFrame(rows)


def anomaly(df, cfg):
    """比較の窓 (同じ速度の区分、先行車のある窓) の over_max_eval の分布での分位 (異常度)"""
    bins = cfg["strata"]["speed_bins_kmh"]
    df["v_bin"] = pd.cut(df.v0_kmh, bins, right=False).astype(str)
    ctl = df[(df.win == "control") & df.over_max_eval.notna()]
    q = np.full(len(df), np.nan)
    for i, r in enumerate(df.itertuples()):
        if not np.isfinite(r.over_max_eval):
            continue
        ref = ctl.over_max_eval[(ctl.v_bin == r.v_bin) & (ctl.key == r.key)]
        if len(ref) >= 30:
            q[i] = float((ref < r.over_max_eval).mean())
    df["anomaly_pct_vs_control"] = q
    return df


def fig_event(A, k, r, cfg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = [cfg["figures"]["font"], "Hiragino Sans", "DejaVu Sans"]
    hz = cfg["grid_hz"]; M = row_metrics(A, k, r, cfg, cfg["d0_m"]); c0 = M["c0"]
    t = (np.arange(A["speed_kmh"].shape[1]) - c0) / hz
    w = (t >= -10) & (t <= 10)
    cmd = cmd_series(A, k, r)
    brk = np.fmax(np.nan_to_num(A["brake_pressed_550"][k], nan=0), np.nan_to_num(A["brake_pressed_548"][k], nan=0))
    gas = np.fmax(np.nan_to_num(A["gas_pedal_hyb"][k], nan=0), np.nan_to_num(A["gas_pedal_ice"][k], nan=0))
    fig, ax = plt.subplots(4, 1, figsize=(9, 9.2), sharex=True, gridspec_kw={"height_ratios": [1.1, 1.1, 1.4, 0.8]})
    ca = np.nan_to_num(A["cruise_active"][k], nan=0) > 0.5
    for a in ax:
        a.fill_between(t[w], 0, 1, where=ca[w], color=SKY, alpha=0.25, transform=a.get_xaxis_transform(), lw=0)
        a.axvline(0, color=NAVY, lw=1.2, ls="--")
        a.grid(alpha=0.25)
    ax[0].plot(t[w], M["v"][w] * 3.6, color=NAVY, lw=2, label="自車")
    ax[0].plot(t[w], (M["v"] + M["vr"])[w] * 3.6, color=ORANGE, lw=1.6, label="先行車")
    ax[0].set_ylabel("速度 [km/h]"); ax[0].legend(loc="upper right", fontsize=8, ncol=2)
    ax[1].plot(t[w], M["d"][w], color=NAVY, lw=2, label="車間距離 [m]")
    ax[1].set_ylabel("車間距離 [m]")
    a2 = ax[1].twinx(); tt = np.clip(M["ttc"], 0, 10)
    a2.plot(t[w], tt[w], color=RED, lw=1.4, label="TTC [s]"); a2.axhline(cfg["reduced_margin"]["ttc_critical_s"], color=RED, ls=":", lw=1)
    a2.set_ylim(0, 10); a2.set_ylabel("TTC [s] (10 で頭打ち)", color=RED)
    ax[2].plot(t[w], M["a_req"][w], color=RED, lw=2.2, label="必要な減速 (先行車の減速を入れた a_req)")
    ax[2].plot(t[w], M["lim"][w], color=GREY, lw=1.5, ls="--", label="ACC の減速の上限の目安")
    ax[2].plot(t[w], M["a_act"][w], color=NAVY, lw=1.8, label="実際の減速 (車速の微分)")
    ax[2].plot(t[w], -cmd[w], color=BLUE, lw=1.3, ls="-.", label="ACC の減速の指令")
    ax[2].fill_between(t[w], M["lim"][w], M["a_req"][w], where=(M["a_req"] > M["lim"])[w], color=RED, alpha=0.18, lw=0)
    ax[2].set_ylabel("減速 [m/s²]"); ax[2].legend(loc="upper left", fontsize=7.5, ncol=2)
    top = np.nanmax(np.r_[M["a_req"][w], M["a_act"][w], 4.0]); ax[2].set_ylim(-2, min(max(top * 1.1, 5), 12))
    ax[3].fill_between(t[w], 0, brk[w], step="mid", color=RED, alpha=0.5, label="ブレーキ")
    ax[3].plot(t[w], gas[w], color="#548235", lw=1.6, label="アクセル (0〜1)")
    op = np.nan_to_num(A["op_engaged"][k], nan=0)
    ax[3].plot(t[w], op[w] * 0.5 + 1.1, color=BLUE, lw=1.2, label="openpilot 作動")
    ax[3].set_ylim(-0.05, 1.7); ax[3].set_yticks([]); ax[3].legend(loc="upper left", fontsize=7.5, ncol=3)
    ax[3].set_xlabel("ACC の解除からの時間 [s] (水色 = ACC 作動中)")
    if np.isfinite(r.t_risk_onset_rel):
        for a in ax[2:]:
            a.axvline(r.t_risk_onset_rel, color=RED, lw=1, ls=":")
    title = f"{r.key}  {r.controller}  /  解除の原因: {r.cause}" + (f" ({r.brake_kind})" if r.brake_kind else "")
    sub = (f"解除時 {r.v0_kmh:.0f} km/h、必要な減速の最大 {r.a_req_max_eval:.1f} m/s² (上限の目安を {r.over_max_eval:+.1f})、"
           f"最小 TTC {r.ttc_min_eval:.1f} s、ブレーキ開始 {r.t_brake_rel:+.1f} s" if np.isfinite(r.a_req_max_eval) else f"解除時 {r.v0_kmh:.0f} km/h、先行車の値なし")
    fig.suptitle(title + "\n" + sub, fontsize=10, color=NAVY, x=0.02, ha="left")
    fig.text(0.02, 0.005, "先行車はレーダーのトラック (遅くなった先行車も追う)。必要な減速は運動学の近似 (先行車の減速は相対速度の微分から)。"
             "上限の目安は ISO 15622 の値とされるもの (原典未確認)。映像なし", fontsize=7, color=GREY)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93)); fig.savefig(path, dpi=130); plt.close(fig)


def fig_overview(df, cfg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = [cfg["figures"]["font"], "Hiragino Sans", "DejaVu Sans"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    ctl = df[df.win == "control"]
    for ax, ctrl in zip(axs, ["純正 ACC", "openpilot"]):
        ax.scatter(np.clip(ctl[ctl.controller == ctrl].ttc_min_eval, 0, 15), ctl[ctl.controller == ctrl].over_max_eval, s=3, color=GREY, alpha=0.25, label="比較 (ACC 作動中のランダムな時刻)")
        ev = df[(df.win == "event") & (df.controller == ctrl)]
        for cause, col in [("運転者: ブレーキ", RED), ("運転者: メインスイッチ", ORANGE), ("運転者: アクセル", "#548235"),
                           ("システム: 解除の要求", BLUE), ("システム: 故障の印", "#7030A0"), ("分からない (レバー・その他)", NAVY)]:
            e = ev[ev.cause == cause]
            if len(e):
                ax.scatter(np.clip(e.ttc_min_eval, 0, 15), e.over_max_eval, s=10, color=col, alpha=0.7, label=f"{cause} ({len(e)})")
        ax.axhline(0, color=RED, ls="--", lw=1); ax.axvline(cfg["reduced_margin"]["ttc_critical_s"], color=RED, ls=":", lw=1)
        ax.set_title(f"{ctrl}: 解除 {len(ev)} 回", color=NAVY); ax.set_xlabel("最小 TTC [s] (15 で頭打ち)"); ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="upper right")
    axs[0].set_ylabel("必要な減速 − ACC の上限の目安 の最大 [m/s²]\n(0 より上 = ACC だけでは足りない)")
    axs[0].set_ylim(-6, 8)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def scenes(df, gap_s):
    """同じセグメントで t0 の差が gap_s 以内の解除を 1 つの場面にまとめる (openpilot の解除の直後に純正のクルーズも切れる例)。
    場面の代表は最初の解除 (引き継ぎの起点)。"""
    df = df.copy(); df["scene_id"] = -1; df["scene_primary"] = False
    ev = df[df.win == "event"].sort_values(["seg", "t0"])
    sid = -1; last_seg = None; last_t = -1e18
    for i, r in ev.iterrows():
        if r.seg != last_seg or r.t0 - last_t > gap_s:
            sid += 1; df.at[i, "scene_primary"] = True
        df.at[i, "scene_id"] = sid; last_seg = r.seg; last_t = r.t0
    return df


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--no-figs", action="store_true"); a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    scan_dirs = [REPO / d for d in (cfg["scan_dirs"] if "scan_dirs" in cfg else [cfg["scan_dir"]])]
    meta, A = load(scan_dirs)
    df = classify(meta, A, cfg)
    df = anomaly(df, cfg)
    df = scenes(df, cfg["scene_gap_s"])
    df.drop(columns=["chunk", "idx"]).to_csv(out / "windows_metrics.csv", index=False)
    ev = df[df.win == "event"]
    # 場面ごとの候補 (余裕が下がった、または TTC が短い)。代表の行の制御の主体・原因で数える
    g = ev.groupby("scene_id")
    flag = (g.reduced_margin.transform("any") | g.ttc_critical.transform("any"))
    prim = ev[ev.scene_primary & flag].copy()
    prim["scene_over_max_eval"] = g.over_max_eval.transform("max")[prim.index]
    prim["scene_ttc_min_eval"] = g.ttc_min_eval.transform("min")[prim.index]
    prim["scene_reduced_margin"] = g.reduced_margin.transform("any")[prim.index]
    prim["scene_ttc_critical"] = g.ttc_critical.transform("any")[prim.index]
    prim["scene_n_events"] = g.size()[prim.scene_id].values
    prim.drop(columns=["chunk", "idx"]).sort_values("scene_over_max_eval", ascending=False).to_csv(out / "candidate_scenes.csv")
    sc_flag = prim.groupby(["controller", "cause"]).size().to_dict()
    summ = {"n_segments_scanned": {str(sh.relative_to(REPO)): int(len(pd.read_csv(sh / "segments.csv"))) for d in scan_dirs for sh in sorted(d.glob("shard_*"))},
            "n_windows": df.win.value_counts().to_dict(),
            "events_by_controller_cause": ev.groupby(["controller", "cause"]).size().to_dict(),
            "events_reduced_margin": ev.groupby(["controller", "cause"]).reduced_margin.sum().to_dict(),
            "events_ttc_critical": ev.groupby("controller").ttc_critical.sum().to_dict(),
            "brake_kind": ev[ev.brake_kind != ""].groupby(["controller", "brake_kind"]).size().to_dict(),
            "acc_limit_windows": df[df.win == "acc_limit"].groupby("controller").size().to_dict(),
            "control_reduced_margin_rate": df[df.win == "control"].groupby("controller").reduced_margin.mean().to_dict(),
            "event_reduced_margin_rate": ev.groupby("controller").reduced_margin.mean().to_dict(),
            "scenes": int(ev.scene_primary.sum()),
            "scenes_by_controller_cause": ev[ev.scene_primary].groupby(["controller", "cause"]).size().to_dict(),
            "scenes_reduced_margin": int(ev.groupby("scene_id").reduced_margin.any().sum()),
            "scenes_ttc_critical": int(ev.groupby("scene_id").ttc_critical.any().sum()),
            "scenes_flagged_by_primary_controller": sc_flag,
            "config": cfg}
    summ = {k: ({" / ".join(map(str, kk)) if isinstance(kk, tuple) else str(kk): vv for kk, vv in v.items()} if isinstance(v, dict) and k != "config" else v)
            for k, v in summ.items()}
    json.dump(summ, open(out / "summary.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: v for k, v in summ.items() if k != "config"}, ensure_ascii=False, indent=1, default=str))
    if a.no_figs:
        return
    fig_overview(df, cfg, out / "overview_ttc_vs_margin.png")
    fd = out / "events"; fd.mkdir()
    sel = prim.sort_values("scene_over_max_eval", ascending=False)
    picked = []
    for (ctrl, cause), g in sel.groupby(["controller", "cause"]):
        picked += list(g.index[: cfg["figures"]["top_n_per_class"]])
    for i in picked:
        r = df.loc[i]
        name = f"{r.controller}_{r.cause}_{r.key}_{i}".replace(" ", "").replace(":", "").replace("/", "").replace("(", "").replace(")", "")
        fig_event(A, i, r, cfg, fd / f"{name}.png")
    df.loc[picked, ["key", "seg", "t0", "controller", "cause", "brake_kind", "v0_kmh", "a_req_max_eval", "over_max_eval", "ttc_min_eval",
                    "t_brake_rel", "reaction_from_onset_s", "lead_sticky_used", "lead_jump_in_eval", "anomaly_pct_vs_control"]].to_csv(fd / "index.csv")


if __name__ == "__main__":
    main()
