#!/usr/bin/env python3
"""ZOD: 水の区間で 4 つの量 (ヨーの残差・横滑り角の変化・舵角の変化・横加速度の残差) が「同時に」高いことが、
基準 (同じ車の濡れていない高速のシーケンス) の同じ長さの区間でどれだけ起きるかを数える (事後の確認。000773 の水の帯を見て足した)。

  uv run --extra viz --with "zod==0.8.0" --with "dataclass-wizard==0.39.1" python scripts/hydroplaning/zod_water_joint.py \\
      --config configs/hydroplaning/zod_water_entry.yaml --entry out/hydroplaning/20261203_r15_zod_water_entry --width 1.0

各区間で、4 つの量の分位 (基準の区間の最大の分布に対して) の最小 = 「4 つとも少なくともこの分位」。候補の値以上の基準の区間の割合を p とする。
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))
import zod_water_entry as WE  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--entry", required=True); ap.add_argument("--width", type=float, default=1.0)
ap.add_argument("--metrics", nargs="+", default=list(WE.NAMES), help="同時の高さを見る量 (舵角の変化 dsteer は操作なので、応答だけなら除く)")
a = ap.parse_args(); cfg = yaml.safe_load(open(a.config)); bc = yaml.safe_load(open(cfg["base_config"])); root = Path(bc["seq_root"]); w = a.width
inv = pd.read_csv(bc["inventory"], dtype={"id": str})
hi = inv[(inv.oxts_speed_kmh_p50 >= bc["high_speed_kmh"]) & inv.excited.astype(bool) & (inv.yaw_fit_R2 > 0.9)]
coef = hi.groupby("car")[["model_a", "model_b"]].median()
vis = pd.read_csv(bc["visual"], dtype={"id": str}); wet = set(vis[vis.ai_visual == "wet_visible"].id)
base = inv[(inv.oxts_speed_kmh_p50 >= bc["high_speed_kmh"]) & inv.car.isin(coef.index)].set_index("id", drop=False)
keys = [f"{n}_{w}" for n in a.metrics]
kinds = {e_["id"]: e_["kind"] for e_ in cfg["events"]}   # 区間の種類は設定の最新の値 (訂正を反映)
ref = {}
for _, s in base[~base.id.isin(wet)].iterrows():
    try: ref[s.id] = (s.car, WE.series(root, s, coef, bc, [w])[1])
    except Exception: continue
R = pd.read_csv(Path(a.entry) / "water_entry_vs_ref.csv", dtype={"id": str}); R = R[R["mode"] == "event"]
rows = []
for _, e in R.iterrows():
    car = base.loc[e.id, "car"]; tc, X, _ = WE.series(root, base.loc[e.id], coef, bc, [w]); L = int(((tc >= e.t0) & (tc <= e.t1)).sum())
    M = []   # 基準の区間ごとの 4 つの量の最大
    for c_, rx in ref.values():
        if c_ != car: continue
        cols = [WE.chunk_max_keep(rx[k], L) for k in keys]
        M.append(np.column_stack(cols))
    M = np.vstack(M); M = M[np.isfinite(M).all(1)]
    pct = lambda col, val: (M[:, col] < val).mean() * 100
    cand = [pct(j, e[k]) for j, k in enumerate(keys)]
    ranks = np.column_stack([(M[:, j][:, None] > M[:, j][None, :]).mean(1) * 100 for j in range(len(keys))])   # 基準の区間どうしの分位
    joint = ranks.min(1); k_ = int((joint >= min(cand)).sum()); p = (k_ + 1) / (len(joint) + 1)
    from scipy.stats import beta as B_
    ci = [float(B_.ppf(0.025, k_, len(joint) - k_ + 1)) if k_ > 0 else 0.0, float(B_.ppf(0.975, k_ + 1, len(joint) - k_))]
    n_cmp = len(R) * 4   # 区間 × 幅 (0.2・0.4・0.6・1.0) の通り数。事後に選んだので Bonferroni で補正する (physics-reviewer B #7)
    rows.append(dict(id=e.id, kind=kinds.get(e.id, e.kind), metrics=a.metrics, n_ge=k_, frac_ci95=[round(c, 5) for c in ci],
                     p_bonferroni=round(min(1.0, p * n_cmp), 4), n_comparisons=n_cmp, t0=e.t0, t1=e.t1, width_s=w, pct=[round(c, 1) for c in cand], min_pct=round(min(cand), 1), n_ref_chunks=len(joint), p_joint=round(p, 4)))
print(json.dumps(rows, ensure_ascii=False, indent=1))
(Path(a.entry) / f"joint_{'resp' if 'dsteer' not in a.metrics else 'all'}{len(a.metrics)}_w{w}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
