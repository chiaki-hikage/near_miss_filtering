"""クラスター (走行など) を単位にした簡単な統計。データセットにも現象にもよらない。

行の単位 (10 Hz など) は自己相関が強いので、区間や検定はクラスターを単位にする。
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats as sps


def cluster_bootstrap(df: pd.DataFrame, cluster: str, stat: Callable[[pd.DataFrame], float],
                      n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """クラスターを復元抽出して stat の分布を作る。percentile の区間 (クラスターが少ないと狭く出る: 目安)。"""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster)}
    keys = np.array(list(groups))
    est = float(stat(df))
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(keys, size=keys.size, replace=True)
        sample = pd.concat([groups[k] for k in pick], ignore_index=True)
        v = stat(sample)
        if np.isfinite(v):
            vals.append(v)
    vals = np.asarray(vals)
    a = (1 - level) / 2
    return {"estimate": est, "lo": float(np.quantile(vals, a)) if vals.size else np.nan,
            "hi": float(np.quantile(vals, 1 - a)) if vals.size else np.nan,
            "n_clusters": int(keys.size), "n_boot_valid": int(vals.size)}


def spearman_permutation(x: np.ndarray, y: np.ndarray, n_perm: int = 5000, seed: int = 0) -> dict:
    """1 クラスター 1 点の (x, y) の Spearman の順位相関と、y を並べ替えた両側の p 値。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 4:
        return {"rho": np.nan, "p_perm": np.nan, "n": int(x.size)}
    rho = float(sps.spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    null = np.array([sps.spearmanr(x, rng.permutation(y)).statistic for _ in range(n_perm)])
    p = float((np.sum(np.abs(null) >= abs(rho)) + 1) / (n_perm + 1))
    return {"rho": rho, "p_perm": p, "n": int(x.size)}
