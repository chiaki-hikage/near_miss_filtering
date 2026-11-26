"""リスク指標の成分の正規化と合成 (`scripts/brake/fade_risk_index.py` と同じ決まりを、他の現象でも使えるようにしたもの)。

- 成分は 0 と 1 の点 (lo・hi) で 0〜1 にそろえる。点の根拠は設定のコメントに書く (暫定は暫定と書く)
- そのデータセットで測れない成分は、最初から `components` に入れない (残りの重みで平均する)
- 時刻によって成分が欠けるとき、スコアは NaN にする (重みを配り直すと、スコアが不連続に飛ぶため)
- スコアは確率ではない。**現象の違うスコアを、そのまま比べない** (異常度・確信度・危険度・証拠の質は別に持つ)
"""

from __future__ import annotations

from typing import Mapping

import numpy as np


def scale(x, lo: float, hi: float) -> np.ndarray:
    """lo → 0、hi → 1 の線形で、0〜1 に切る。lo > hi なら、小さいほど 1 (向きを逆にする)。NaN は NaN のまま。"""
    if lo == hi:
        raise ValueError("lo と hi が同じ")
    x = np.asarray(x, float)
    return np.where(np.isfinite(x), np.clip((x - lo) / (hi - lo), 0.0, 1.0), np.nan)


def combine(components: Mapping[str, np.ndarray], weights: Mapping[str, float], scale_to: float = 100.0) -> np.ndarray:
    """0〜1 の成分の重みつきの平均 × scale_to。どれか 1 つでも NaN の時刻は NaN。"""
    names = list(components)
    if not names:
        raise ValueError("成分が空")
    missing = [n for n in names if n not in weights]
    if missing:
        raise KeyError(f"重みが無い成分: {missing}")
    M = np.column_stack([np.asarray(components[n], float) for n in names])
    w = np.array([float(weights[n]) for n in names])
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("重みは 0 以上で、和が正")
    complete = np.isfinite(M).all(axis=1)
    out = np.full(len(M), np.nan)
    out[complete] = scale_to * (M[complete] @ w) / w.sum()
    return out


def rank(score, high: float, medium: float, labels=("High", "Medium", "Low"), missing: str = "") -> np.ndarray:
    """score ≥ high → High、≥ medium → Medium、それ以外 → Low。NaN は missing。"""
    s = np.asarray(score, float)
    r = np.where(s >= high, labels[0], np.where(s >= medium, labels[1], labels[2])).astype(object)
    r[~np.isfinite(s)] = missing
    return r
