#!/usr/bin/env python3
"""ZOD の雨の高速のシーケンスで、操舵の応答の異常・横滑り・修正操舵を、同じ車の高速のシーケンス全体と比べ、図にする。

  uv run --extra viz --with "zod==0.8.0" --with "dataclass-wizard==0.39.1" python scripts/hydroplaning/zod_rain_review.py \\
      --config configs/hydroplaning/zod_rain_review.yaml --out out/hydroplaning/<run>

指標 (OXTS の 50 s のうち、車速 ≥ 50 km/h の区間):
  yaw_res_p99   |ヨーの実測 − 舵角からの予測| の 99% 点 [deg/s]。予測は δsw = a·r/v + b·v·r + c (横風の解析と同じ形。
                a・b は車ごとの高速のシーケンスの中央値、c はそのシーケンスの値。docs/crosswind_civic_feasibility.md (4.1))
  beta_abs_max  |横滑り角| (OXTS の slipAngle) の最大 [deg]
  reversal_rate 修正操舵: 振れ幅 1 deg 以上の舵角の切り返しの回数 / 分
  torque_std    操舵トルクの標準偏差 [N·m]
原因は確定しない。雨の中の値が普段の分布の外にあるかを見るだけ。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "zod"))
import signal_survey as S  # noqa: E402
import drive_validation as D  # noqa: E402
plt.rcParams["font.family"] = ["Hiragino Sans", "YuGothic", "DejaVu Sans"]


def seq_arrays(root: Path, sid: str, cfg):
    ox = S.load_oxts(root / sid / "oxts.hdf5"); vd = S.load_vehicle(root / sid / "vehicle_data.hdf5")
    c = vd[S.CTRL]; t = ox.t.to_numpy()
    n = max(1, int(cfg["smooth_s"] * 100))
    steer = np.degrees(np.interp(t - cfg["steer_delay_s"], c.t, S.moving(c[S.K_STEER].to_numpy(float), n)))
    torque = np.interp(t, c.t, c["steer_wheel_torque/torque/newton_meters/value"].to_numpy(float))
    v = S.moving(ox.speed.to_numpy(), 20)
    r = np.radians(-S.moving(ox.angularRateZ.to_numpy(), n))   # 左回りが正 (drive_validation と同じ)
    beta = ox.slipAngle.to_numpy(float)
    return t, steer, torque, v, r, beta


def metrics(t, steer, torque, v, r, beta, a, b, c_deg, cfg):
    m = v * 3.6 >= cfg["min_speed_kmh"]
    if m.sum() < 500:
        return None, None
    with np.errstate(all="ignore"):
        rss = v * np.radians(steer - c_deg) / (a + b * v ** 2)   # δsw [rad] = a·r/v + b·v·r + c を r について解く
    rp = D.first_order(np.nan_to_num(rss), cfg["yaw_tau_s"], 0.01)
    res = np.degrees(r - rp)
    st = steer[m]; d = np.sign(np.diff(st)); idx = np.flatnonzero(d[1:] * d[:-1] < 0) + 1
    ext = st[idx]; rev = int((np.abs(np.diff(ext)) >= cfg["reversal_min_deg"]).sum()) if len(ext) > 1 else 0
    return dict(yaw_res_p99=float(np.nanpercentile(np.abs(res[m]), 99)), beta_abs_max=float(np.nanmax(np.abs(beta[m]))),
                reversal_rate=rev / (m.sum() / 100 / 60), torque_std=float(np.nanstd(torque[m])), v_kmh=float(np.median(v[m]) * 3.6)), res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); a_ = ap.parse_args()
    out = Path(a_.out)
    if out.exists(): raise SystemExit(f"{out} が既にある")
    (out / "plots").mkdir(parents=True)
    cfg = yaml.safe_load(open(a_.config)); root = Path(cfg["seq_root"])
    inv = pd.read_csv(cfg["inventory"], dtype={"id": str})
    hi = inv[(inv.oxts_speed_kmh_p50 >= cfg["high_speed_kmh"]) & inv.excited.astype(bool) & (inv.yaw_fit_R2 > 0.9)]
    coef = hi.groupby("car")[["model_a", "model_b"]].median()
    vis = pd.read_csv(cfg["visual"], dtype={"id": str}); wet = set(vis[vis.ai_visual == "wet_visible"].id)
    base = inv[inv.oxts_speed_kmh_p50 >= cfg["high_speed_kmh"]]
    rows = []
    for _, s in base.iterrows():
        if s.car not in coef.index: continue
        try:
            arr = seq_arrays(root, s.id, cfg)
        except Exception as e:
            rows.append(dict(id=s.id, car=s.car, error=repr(e)[:80])); continue
        mt, _ = metrics(*arr, coef.loc[s.car, "model_a"], coef.loc[s.car, "model_b"], s.model_c_deg if np.isfinite(s.model_c_deg) else 0.0, cfg)
        if mt: rows.append(dict(id=s.id, car=s.car, wet=s.id in wet, **mt))
    M = pd.DataFrame(rows); M.to_csv(out / "metrics_all_high_speed.csv", index=False)
    q = cfg["flag_quantile"]; keys = ["yaw_res_p99", "beta_abs_max", "reversal_rate", "torque_std"]
    ref = M[~M.wet].groupby("car")[keys].quantile(q / 100)
    W = M[M.wet].copy()
    for k in keys:
        W[f"{k}_ref_p{q}"] = W.car.map(ref[k]); W[f"{k}_flag"] = W[k] > W[f"{k}_ref_p{q}"]
        W[f"{k}_pct"] = [float((M[(~M.wet) & (M.car == c)][k] < v).mean() * 100) for c, v in zip(W.car, W[k])]
    W.to_csv(out / "rain_17.csv", index=False)
    # 図: 17 本それぞれ
    for _, w in W.iterrows():
        s = inv[inv.id == w.id].iloc[0]
        t, steer, torque, v, r, beta = seq_arrays(root, w.id, cfg)
        _, res = metrics(t, steer, torque, v, r, beta, coef.loc[s.car, "model_a"], coef.loc[s.car, "model_b"], s.model_c_deg, cfg)
        ts = t - t[0]; cam0 = pd.Timestamp(s.cam_start_utc).timestamp() - t[0]
        fig = plt.figure(figsize=(13, 8.5))
        axs = [fig.add_axes([0.06, 0.70 - i * 0.135, 0.9, 0.12]) for i in range(5)]
        for ax_, (y, lab) in zip(axs, [(v * 3.6, "車速 [km/h]"), (steer, "舵角 [deg]"), (res, "ヨーの残差 [deg/s]"), (beta, "横滑り角 [deg]"), (torque, "操舵トルク [N·m]")]):
            ax_.plot(ts, y, lw=0.8, color="#2F6FB0"); ax_.set_ylabel(lab, fontsize=8); ax_.axvspan(cam0, cam0 + 20, color="#E08A2E", alpha=0.12)
            ax_.tick_params(labelsize=7)
        axs[2].axhline(w.yaw_res_p99_ref_p99, color="#C0392B", lw=0.7, ls="--"); axs[2].axhline(-w.yaw_res_p99_ref_p99, color="#C0392B", lw=0.7, ls="--")
        axs[-1].set_xlabel("OXTS の区間の時刻 [s] (橙: カメラの 20 s)", fontsize=8)
        fs = sorted(next(Path(rt) / w.id / "camera_front_blur" for rt in cfg["img_roots"] if (Path(rt) / w.id / "camera_front_blur").exists()).glob("*.jpg"))
        for j, k in enumerate(np.linspace(0, len(fs) - 1, cfg["frames"]).astype(int)):
            im = Image.open(fs[k]); im.thumbnail((420, 240))
            ax_ = fig.add_axes([0.06 + j * 0.152, 0.80, 0.145, 0.17]); ax_.imshow(im); ax_.axis("off"); ax_.set_title(f"{k / max(len(fs) - 1, 1) * 20:.0f} s", fontsize=7)
        fig.suptitle(f"ZOD {w.id} ({s.car}, {s.country}, {s.cam_start_utc[:16]}Z)  車速 {w.v_kmh:.0f} km/h  "
                     f"ヨーの残差 p99 {w.yaw_res_p99:.2f} (基準 p99 {w.yaw_res_p99_ref_p99:.2f})  |β|max {w.beta_abs_max:.2f} deg  修正操舵 {w.reversal_rate:.0f}/分",
                     fontsize=9, x=0.06, ha="left", y=0.995)
        fig.savefig(out / "plots" / f"{w.id}.png", dpi=110); plt.close(fig)
    summ = dict(n_high_speed=len(M), n_wet=int(M.wet.sum()), ref="同じ車の乾いた (映像で濡れていない) 高速のシーケンスの p99",
                flags={k: int(W[f"{k}_flag"].sum()) for k in keys}, cars=W.car.value_counts().to_dict())
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1)); print(json.dumps(summ, ensure_ascii=False, indent=1))
    print(W[["id", "car", "v_kmh"] + keys + [f"{k}_pct" for k in keys]].round(2).to_string())


if __name__ == "__main__":
    main()
