"""rlog の生 CAN から、設定の辞書 (start_bit・length・signed・factor・offset・bus) で信号を復号し、一様な格子にそろえる。

車種の設定 (configs/vehicles/*.yaml) の仕組みとは別の、軽い読み出し。検証や現象ごとの解析で、
既存の車種の設定を変えずに別の信号を試すときに使う。補完はしない: 格子の時刻に一番近い過去の値を使い (保持)、
直前の値が max_hold_s より古ければ NaN にする。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .can_decode import extract_bits, frame_mask
from .canonical import RawCanFrames


@dataclass
class Decoded:
    t: np.ndarray
    v: np.ndarray


def decode(can: RawCanFrames, spec: dict) -> Decoded:
    m = frame_mask(can.address, can.src, int(spec["can_id"]), spec.get("bus"))
    if not m.any():
        return Decoded(np.empty(0), np.empty(0))
    raw = extract_bits(can.payload_u64[m], int(spec["start_bit"]), int(spec["length"]), bool(spec.get("signed", False)))
    return Decoded(can.t[m], raw * float(spec.get("factor", 1.0)) + float(spec.get("offset", 0.0)))


def to_grid(d: Decoded, grid: np.ndarray, max_hold_s: float) -> np.ndarray:
    if d.t.size == 0:
        return np.full(grid.size, np.nan)
    order = np.argsort(d.t, kind="stable")
    t, v = d.t[order], d.v[order]
    i = np.searchsorted(t, grid, side="right") - 1
    out = np.where(i >= 0, v[np.clip(i, 0, None)], np.nan)
    age = grid - t[np.clip(i, 0, None)]
    return np.where((i >= 0) & (age <= max_hold_s), out, np.nan)


def decode_frame(can: RawCanFrames, specs: dict[str, dict], hz: float = 10.0, max_hold_s: float = 1.5) -> pd.DataFrame:
    """specs の各信号を、受信のある範囲の hz の格子にそろえた表にする (列 t は rlog の時刻 [s])。"""
    t0, t1 = float(np.nanmin(can.t)), float(np.nanmax(can.t))
    grid = np.arange(t0, t1, 1.0 / hz)
    cols = {"t": grid}
    for name, spec in specs.items():
        cols[name] = to_grid(decode(can, spec), grid, max_hold_s)
    return pd.DataFrame(cols)


def radar_tracks(can: RawCanFrames, rc: dict) -> pd.DataFrame:
    """Toyota のレーダーのトラック (1 トラック 1 アドレス) を、長い形の表にする。VALID の行だけ。"""
    rows = []
    for k in range(int(rc["track_count"])):
        cid = int(rc["track_first_id"]) + k
        base = {"can_id": cid, "bus": rc["bus"]}
        dd = {f: decode(can, {**base, **rc[f]}) for f in ("long_dist", "lat_dist", "rel_speed", "valid")}
        if dd["valid"].t.size == 0:
            continue
        df = pd.DataFrame({"t": dd["valid"].t, "track": k, "valid": dd["valid"].v, "long_m": dd["long_dist"].v,
                           "lat_m": dd["lat_dist"].v, "rel_speed_mps": dd["rel_speed"].v})
        rows.append(df[df.valid > 0])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["t", "track", "valid", "long_m", "lat_m", "rel_speed_mps"])
