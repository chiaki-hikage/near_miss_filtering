#!/usr/bin/env python3
"""Octavia の事象の時系列の図 (報告用): src 2 の区間のエラー・受信の数・ACC のメッセージの到着・ACC の状態・車速・前後加速度を
同じ時間軸に縦に並べ、エラーの急増・ACC_06 の途絶・ACC の故障の区間を色分けして長さを書く。左に全体、右に拡大。

  uv run python scripts/electrical/can_comm_octavia_fig.py --config configs/electrical/can_comm_survey.yaml --out out/electrical/<run>

新しい判定はしない。区間の端は次の値から求める (手で書かない):
- エラーの急増: canState (err_canstate) の totalErrorCnt の増分が最大の pandaStates の間 (約 0.1 s ごと。増分はその間の合計)
- エラーのあった間: 最大の間を含み、増分 > 0 が続く pandaStates の間
- 途絶: gap_id (src err_src) の gap_search_s の中の最大の到着の間隔 (最後の受信 → 受信の再開)
- 故障: status_sig が fault_value の間 (最初に fault_value になった記録 → 戻った記録)
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from electrical.can_comm_octavia import read  # noqa: E402
from near_miss.io.rlog import load_schema  # noqa: E402

C_BLUE, C_SKY, C_NAVY, C_MUTED = "#2F6FB0", "#3E9BD6", "#1F2A44", "#6B7280"
C_ERR, C_GAP, C_FAULT = "#C0392B", "#E67E22", "#F2C94C"


def spans(P, B, arr, sig, F):
    k = F["err_canstate"]
    t = P.t.to_numpy(); dE = P[f"c{k}_totalErrorCnt"].diff().to_numpy()
    i = int(np.nanargmax(dE)); j0 = i; j1 = i
    while j0 - 1 >= 1 and dE[j0 - 1] > 0:
        j0 -= 1
    while j1 + 1 < len(dE) and dE[j1 + 1] > 0:
        j1 += 1
    g0, g1 = F["gap_search_s"]; ta = arr[F["gap_id"]]; ta = ta[(ta >= g0) & (ta <= g1)]
    ig = int(np.argmax(np.diff(ta)))
    st = sig; on = np.where(st.v.to_numpy() == F["fault_value"])[0]
    f0 = st.t.iloc[on[0]]; after = st[(st.t > f0) & (st.v != F["fault_value"])]
    return dict(err_peak=[float(t[i - 1]), float(t[i])], err_peak_n=int(dE[i]),
                err_all=[float(t[j0 - 1]), float(t[j1])], err_all_n=int(np.nansum(dE[j0:j1 + 1])),
                gap=[float(ta[ig]), float(ta[ig + 1])], fault=[float(f0), float(after.t.iloc[0])])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); F = cfg["octavia_fig"]; O = cfg["octavia"]
    out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    r66 = REPO / F["r66_dir"]
    P = pd.read_csv(r66 / "panda_states.csv"); B = pd.read_csv(r66 / "batches.csv.gz")
    sig = {n: pd.read_csv(r66 / f"sig_{n}.csv.gz") for n in [F["status_sig"], "speed_kmh", "ax"]}
    fr, _, _, _ = read(REPO / O["rlog"], load_schema()); fr["t"] -= fr.t.min()   # r66 と同じ時刻の原点
    s = F["err_src"]; arr = {int(i): fr[(fr.src == s) & (fr.addr == int(i))].t.to_numpy() for i, _ in F["acc_ids"]}
    S = spans(P, B, arr, sig[F["status_sig"]], F)
    k = F["err_canstate"]; dE = P[f"c{k}_totalErrorCnt"].diff(); rec = P[f"c{k}_receiveErrorCnt"]
    out.mkdir(parents=True)

    plt.rcParams["font.family"] = "YuGothic"; plt.rcParams["axes.unicode_minus"] = False
    hr = [0.95, 1.2, 0.85, 1.0, 0.8, 0.7, 0.7]
    fig, AX = plt.subplots(len(hr), 2, figsize=(13, 10.4), sharex="col",
                           gridspec_kw=dict(height_ratios=hr, width_ratios=[1.6, 1], hspace=0.13, wspace=0.05))
    dur = lambda x: x[1] - x[0]
    G = [("err_peak", C_ERR, "① 通信エラーの急増", f"{dur(S['err_peak']):.2f} s ({S['err_peak_n']:,} 回)"),
         ("gap", C_GAP, "② ACC_06 の途絶", f"{dur(S['gap']):.2f} s"),
         ("fault", C_FAULT, "③ ACC の一時故障", f"{dur(S['fault']):.2f} s")]
    tt = P.t.to_numpy()
    for c, (x0, x1) in enumerate([F["full_s"], F["zoom_s"]]):
        ax = AX[:, c]
        for a_ in ax[1:]:
            for key, col, _, _ in G[::-1]:
                a_.axvspan(*S[key], color=col, alpha=0.16 if key == "fault" else 0.22, lw=0, zorder=0)
        for a_ in ax:
            a_.grid(axis="x", color="#DDDDDD", lw=0.5); a_.spines[["top", "right"]].set_visible(False); a_.set_xlim(x0, x1)
        # 0. 区間の帯
        for r, (key, col, lab, d) in enumerate(G):
            x = S[key]; ax[0].barh(r, dur(x), left=x[0], height=0.62, color=col, edgecolor="none")
            xr = min(x[1], x1)
            ax[0].text(xr + 0.006 * (x1 - x0), r, f"{d}" + (f"  {x[0]:.2f}–{x[1]:.2f} s" if c == 0 else ""), va="center", fontsize=8.5,
                       color=C_NAVY, fontweight="bold", clip_on=False) if x[1] < x1 else \
                ax[0].text(x[0] + 0.01 * (x1 - x0), r, f"{d} →", va="center", fontsize=8.5, color=C_NAVY, fontweight="bold")
        ax[0].set_ylim(len(G) - 0.4, -0.6); ax[0].set_yticks(range(len(G)))
        ax[0].set_yticklabels([g[2] for g in G] if c == 0 else [], fontsize=9); ax[0].tick_params(axis="y", length=0)
        ax[0].spines[["left"]].set_visible(False)
        # 1. エラー (pandaStates の間ごとの増分を、その間の幅の棒で)
        for i in np.where((dE > 0).to_numpy())[0]:
            peak = (tt[i - 1], tt[i]) == tuple(S["err_peak"])
            ax[1].bar(tt[i - 1], dE.iloc[i], width=tt[i] - tt[i - 1], align="edge", color=C_ERR if peak else C_SKY, edgecolor="white", lw=0.5)
            if x0 <= tt[i] <= x1 and (c == 1 or peak):
                ax[1].text((tt[i - 1] + tt[i]) / 2, dE.iloc[i] * 1.3, f"{int(dE.iloc[i]):,}", ha="center", va="bottom", fontsize=8,
                           color=C_ERR if peak else C_NAVY, fontweight="bold" if peak else "normal")
        ax[1].set_yscale("log"); ax[1].set_ylim(5, 4e4)
        # 2. src 2 の区間からの受信 (記録のまとまりごと)
        ax[2].step(B.t, B[f"n{s}"], where="post", color=C_BLUE, lw=0.8); ax[2].set_ylim(0, 9)
        # 3. ACC のメッセージの到着
        for r, (i, nm) in enumerate(F["acc_ids"]):
            t = arr[int(i)]; t = t[(t >= x0) & (t <= x1)]
            ax[3].vlines(t, r - 0.33, r + 0.33, color=C_BLUE, lw=1.0 if c == 1 else 0.55)
        ax[3].set_ylim(len(F["acc_ids"]) - 0.4, -0.9); ax[3].set_yticks(range(len(F["acc_ids"])))
        ax[3].set_yticklabels([nm for _, nm in F["acc_ids"]] if c == 0 else [], fontsize=8.5)
        # 4. ACC の状態
        st = sig[F["status_sig"]]; st = st[(st.t >= x0 - 1) & (st.t <= x1 + 1)]
        ax[4].step(st.t, st.v, where="post", color=C_NAVY, lw=1.5)
        vals = sorted(int(v) for v in F["status_labels"]); ax[4].set_yticks(vals); ax[4].set_ylim(vals[0] - 1.3, vals[-1] + 1.3)
        ax[4].set_yticklabels([F["status_labels"][v] for v in vals] if c == 0 else [], fontsize=8.5)
        # 5・6. 車速・前後加速度
        for r, n in [(5, "speed_kmh"), (6, "ax")]:
            d = sig[n]; d = d[(d.t >= x0) & (d.t <= x1)]; ax[r].plot(d.t, d.v, color=C_BLUE, lw=0.9)
        ax[6].axhline(0, color=C_MUTED, lw=0.5); ax[5].set_ylim(30, 45); ax[6].set_ylim(-1.5, 1.0)
        if c == 1:
            for r in (1, 2, 5, 6):
                ax[r].tick_params(labelleft=False)
        ax[-1].set_xlabel("本の始めからの時刻 [s]")
    # 途絶の両端 (拡大の ACC の段)
    Z = AX[:, 1]
    for x, lab, ha in [(S["gap"][0], f"最後の受信\n{S['gap'][0]:.2f} s", "right"), (S["gap"][1], f"受信の再開\n{S['gap'][1]:.2f} s", "left")]:
        Z[3].text(x + (-0.006 if ha == "right" else 0.006), -0.62, lab, ha=ha, va="center", fontsize=7.5, color="#B35C00")
    L = AX[:, 0]
    for a_, t in zip(L, ["区間", "通信エラー\n[回 / 約 0.1 s]", f"src {s} の区間\nからの受信\n[フレーム / 10 ms]",
                         f"ACC の\nメッセージの\n到着 (src {s})", "ACC の状態\n(ACC_06)", "車速\n[km/h]", "前後加速度\n[m/s²]"]):
        a_.set_ylabel(t, fontsize=9, rotation=0, ha="right", va="center", labelpad=8)
    L[0].set_ylabel("")
    AX[0, 0].set_title("全体", fontsize=10, loc="left"); AX[0, 1].set_title("拡大 (エラーの急増と途絶の付近)", fontsize=10, loc="left")
    fig.suptitle("Octavia の通信障害: 通信エラーの急増 → ACC のメッセージの途絶 → ACC の一時故障 (実測)", fontsize=12.5, x=0.5, y=0.99)
    fig.text(0.01, 0.006,
             "通信エラー: パンダの canState0 (= src 2 の区間) の totalErrorCnt の増分。エラーの割り込みの回数で、pandaStates の約 0.1 s ごとの合計 (棒の幅がその間)。"
             "そのため、エラーと途絶の始まりの前後は 0.1 s より細かくは分からない。\n"
             "到着: 記録の時刻 (約 10 ms のまとまり)。ACC の状態: ACC_06 の ACC_Status_ACC (2 = 待機、6 = 可逆の故障)。ACC は待機中で制御しておらず、車速・前後加速度に目立つ変化は無い。"
             f"データ: comma CAN の Octavia の 1 本 (r66 の出力と rlog)",
             fontsize=7.2, color=C_MUTED, va="bottom")
    fig.subplots_adjust(left=0.125, right=0.985, top=0.945, bottom=0.075)
    fig.savefig(out / "octavia_timeline_story.png", dpi=170); fig.savefig(out / "octavia_timeline_story.svg")
    json.dump({k: v for k, v in S.items()} | {"durations_s": {k: round(dur(S[k]), 3) for k in ["err_peak", "err_all", "gap", "fault"]},
              "rec_max": int(rec.max())}, open(out / "spans.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
