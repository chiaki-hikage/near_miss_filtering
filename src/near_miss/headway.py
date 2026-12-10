"""先行車に対する余裕の運動学の量 (TTC・必要減速度・先行車の減速)。

必要減速度 a_req: 自車が一定の減速で、先行車に対して余白 d0 を残して衝突を避けるのに要る減速 [m/s²、正が減速]。
先行車の減速 b_L を入れる (入れないと、先行車の急制動の場面で a_req がほぼ 0 になる。physics-reviewer 2026-12-08 の指摘 #1)。
  g = d − d0、v_e = 自車の速さ、v_L = 先行車の速さ、Δv = v_e − v_L (近づく向きが正)
  先行車が止まる前に速さがそろう場合: a1 = b_L + Δv²/(2g)   (Δv > 0)
  先行車が先に止まる場合:             a2 = v_e² / (2 (g + v_L²/(2 b_L)))
  どちらを使うかは、そろうまでの時間 2g/Δv と、先行車が止まるまでの時間 v_L/b_L で決める。
出典: 運動学からの導出 (主会話と physics-reviewer で検算)。CAMP の FCW の要件 (Kiefer ら 1999) も同じ考え方とされる (本文は未確認)。
"""

from __future__ import annotations

import numpy as np


def moving_center(x: np.ndarray, n: int) -> np.ndarray:
    """中心の移動平均 (欠測を含む窓は NaN)。n は奇数に丸める。"""
    n = max(1, int(n) | 1)
    if n == 1:
        return x.astype(float)
    k = np.ones(n) / n
    y = np.convolve(np.nan_to_num(x, nan=0.0), k, mode="same")
    bad = np.convolve(~np.isfinite(x), np.ones(n), mode="same") > 0
    y[bad] = np.nan
    return y


def derivative(x: np.ndarray, hz: float, smooth_n: int) -> np.ndarray:
    """中心の移動平均をかけてから中心差分で微分する。"""
    return np.gradient(moving_center(x, smooth_n), 1.0 / hz)


def lead_decel(v_ego: np.ndarray, v_rel: np.ndarray, hz: float, smooth_n: int) -> np.ndarray:
    """先行車の減速 b_L (>= 0) = −(a_ego + d v_rel/dt)。v_rel = v_L − v_e。"""
    a_lead = derivative(v_ego, hz, smooth_n) + derivative(v_rel, hz, smooth_n)
    return np.clip(-a_lead, 0.0, None)


def ttc(d: np.ndarray, v_rel: np.ndarray) -> np.ndarray:
    """TTC = d / Δv (近づいているときだけ。離れていくときは NaN)。"""
    dv = -v_rel
    out = np.full(np.shape(d), np.nan)
    ok = np.isfinite(d) & np.isfinite(dv) & (dv > 1e-3)
    out[ok] = d[ok] / dv[ok]
    return out


def required_decel(v_ego: np.ndarray, v_rel: np.ndarray, d: np.ndarray, b_lead: np.ndarray,
                   d0: float, g_min: float, b_eps: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """先行車の減速を入れた必要減速度と、先行車を一定速とみなした必要減速度、場合分けの印を返す。

    戻り値: (a_req, a_req_const, case)。case: 0 値なし、1 そろう前に間に合う (a1)、2 先行車が先に止まる (a2)、3 離れていて先行車も減速していない (0)。
    g = d − d0 が g_min 以下のときは値を出さない (止まる直前で発散するため)。
    """
    v_e = np.asarray(v_ego, float); v_L = v_e + np.asarray(v_rel, float); dv = v_e - v_L
    g = np.asarray(d, float) - d0
    b = np.nan_to_num(np.asarray(b_lead, float), nan=0.0)
    n = v_e.shape
    a = np.full(n, np.nan); a_c = np.full(n, np.nan); case = np.zeros(n, dtype=int)
    ok = np.isfinite(v_e) & np.isfinite(v_L) & np.isfinite(g) & (g > g_min)
    # 先行車を一定速とみなした値
    a_c[ok] = np.where(dv[ok] > 0, dv[ok] ** 2 / (2 * g[ok]), 0.0)
    vL = np.clip(v_L, 0.0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        a2 = v_e ** 2 / (2 * (g + vL ** 2 / (2 * np.where(b > b_eps, b, np.nan))))
        a1 = b + np.where(dv > 0, dv ** 2 / (2 * g), 0.0)
        t_match = np.where(dv > 0, 2 * g / dv, np.inf)
        t_stop = np.where(b > b_eps, vL / b, np.inf)
    decel = ok & (b > b_eps)
    use1 = decel & (dv > 0) & (t_match <= t_stop)
    use2 = decel & ~use1
    a[use1] = a1[use1]; case[use1] = 1
    a[use2] = a2[use2]; case[use2] = 2
    flat = ok & ~decel
    a[flat] = a_c[flat]; case[flat] = np.where(dv[flat] > 0, 1, 3)
    return a, a_c, case


def acc_limit(v_ego: np.ndarray, lo_v: float, lo_a: float, hi_v: float, hi_a: float) -> np.ndarray:
    """車速に応じた ACC の減速の上限の目安 (lo_v 以下で lo_a、hi_v 以上で hi_a、間は直線)。値は設定で与える。"""
    return np.interp(np.asarray(v_ego, float), [lo_v, hi_v], [lo_a, hi_a])
