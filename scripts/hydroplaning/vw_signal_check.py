#!/usr/bin/env python3
"""commaCarSegments VW MQB 系の試験取得 (200 セグメント) で、ハイドロプレーニングに要る信号が流れているかと、
雨 (ワイパー)・高速・気温の条件の割合を確かめる (skill signal-verify の最初の段)。

  uv run python scripts/hydroplaning/vw_signal_check.py --out out/hydroplaning/<run>

出力: segments.csv (セグメントごとの周期・バス・条件の割合)、summary.json、README は主会話が書く。
復号は Intel 表記 (configs/hydroplaning/vw_signals.yaml)。意味・符号は DBC の名前からで、確かめは別に行う。
"""
from __future__ import annotations
import argparse, collections, json
from pathlib import Path
import numpy as np, pandas as pd, yaml
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import near_miss.io.rlog as RL  # noqa: E402
from near_miss.io.rlog import read_rlog  # noqa: E402

TRUNCATED = {}


def _complete_prefix(raw: bytes) -> bytes:
    """capnp の連続したメッセージ (セグメント数・大きさの表・本体) をたどり、最後の完全なメッセージまでを返す。
    VW の rlog の約 4 割は最後のメッセージが途中で切れている (2026-12-02 の確認)。切れた分は捨て、補わない。"""
    import struct
    off, n = 0, len(raw)
    while off + 4 <= n:
        nseg = struct.unpack_from("<I", raw, off)[0] + 1
        hdr = 4 + 4 * nseg
        hdr += (8 - hdr % 8) % 8
        if off + hdr > n:
            break
        size = sum(struct.unpack_from(f"<{nseg}I", raw, off + 4)) * 8
        if off + hdr + size > n:
            break
        off += hdr + size
    return raw[:off]


_orig_decompress = RL._decompress


def _decompress_tolerant(path):
    raw = _orig_decompress(path)
    cut = _complete_prefix(raw)
    TRUNCATED[str(path)] = len(raw) - len(cut)
    return cut


RL._decompress = _decompress_tolerant

SEG = Path("data/comma_car_segments_vw/segments")


def le_bits(payload_be: np.ndarray, start: int, length: int) -> np.ndarray:
    le = payload_be.byteswap()   # read_rlog の payload_u64 は big-endian で組み立てた値。Intel の位置はバイトを逆にして数える
    return ((le >> np.uint64(start)) & np.uint64((1 << length) - 1)).astype(np.int64)


def decode(can, spec, bus):
    m = (can.address == spec["can_id"]) & ((can.src & 0x80) == 0) & ((can.src & 0x7F) == bus)
    if not m.any():
        return np.empty(0), np.empty(0)
    p = can.payload_u64[m]
    v = le_bits(p, spec["start_bit"], spec["length"]) * float(spec.get("factor", 1.0)) + float(spec.get("offset", 0.0))
    if "sign_bit" in spec:
        v = np.where(le_bits(p, spec["sign_bit"], 1) == 1, -v, v)
    return can.t[m], v


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/hydroplaning/vw_signals.yaml"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out)
    if out.exists(): raise SystemExit(f"{out} が既にある (上書きしない)")
    out.mkdir(parents=True)
    cfg = yaml.safe_load(open(a.config)); sig = cfg["signals"]; ck = cfg["check"]
    sel = pd.read_csv("data/comma_car_segments_vw/selection.csv")
    plat = {s.rsplit("/", 1)[0]: p for p, s in zip(sel.platform, sel.segment)}
    ids = sorted({v["can_id"] for v in sig.values()})
    rows = []
    for f in sorted(SEG.glob("*/*/*/rlog.zst")):
        name = "/".join(f.parts[-4:-1])
        try:
            r = read_rlog(f); can = r.can
        except Exception as ex:   # 末尾が途切れた rlog など。補わずに記録して飛ばす
            rows.append(dict(segment=name, platform=plat.get(name, "?"), read_error=repr(ex)[:120])); continue
        dur = float(can.t.max() - can.t.min())
        row_trunc = TRUNCATED.get(str(f), 0)
        rx = (can.src & 0x80) == 0
        row = dict(segment=name, platform=plat.get(name, "?"), dur_s=round(dur, 1),
                   fingerprint=str(r.car_params.get("carFingerprint", "")) if r.car_params else "", truncated_bytes=row_trunc)
        bus_of = {}
        for cid in ids:
            c = collections.Counter((can.src[(can.address == cid) & rx] & 0x7F).tolist())
            if c:
                b, n = c.most_common(1)[0]; bus_of[cid] = b; row[f"hz_{cid}"] = round(n / dur, 1); row[f"bus_{cid}"] = b
            else:
                row[f"hz_{cid}"] = 0.0
        dec = {k: decode(can, s, bus_of[s["can_id"]]) if s["can_id"] in bus_of else (np.empty(0), np.empty(0)) for k, s in sig.items()}
        t_ws, vl = dec["WS_VL"]; _, vr = dec["WS_VR"]; _, hl = dec["WS_HL"]; _, hr = dec["WS_HR"]
        if len(vl):
            vf = (vl + vr) / 2; vrr = (hl + hr) / 2
            row.update(v_mean_kmh=round(float(vf.mean()), 1), v_max_kmh=round(float(vf.max()), 1),
                       hi_frac=round(float((vf >= ck["hi_speed_kmh"]).mean()), 3),
                       ws_dt_ms=round(float(np.median(np.diff(t_ws)) * 1000), 1),
                       front_rear_ratio_med=round(float(np.median((vf / vrr)[vrr > 30])), 4) if (vrr > 30).any() else np.nan,
                       ws_step_kmh=round(float(np.min(np.diff(np.unique(vl))[:200])) if len(np.unique(vl)) > 1 else np.nan, 4))
        for k in ["WIPER_FRONT", "WASHER_FRONT", "WIPER_ALT", "ABS_ACTIVE", "ASR_REQ", "ESP_ACTIVE", "DRIVER_BRAKE", "QUATTRO",
                  "ESP_EINGR_HL", "ESP_EINGR_HR", "ESP_EINGR_VL", "ESP_EINGR_VR"]:
            t, v = dec[k]; row[f"{k}_frac"] = round(float((v > 0).mean()), 3) if len(v) else np.nan
        for k in ["T_OUT_BCM", "T_OUT_KBI"]:
            t, v = dec[k]; row[f"{k}_med"] = round(float(np.median(v)), 1) if len(v) else np.nan
        for k in ["AX", "AY", "YAW", "STEER", "EPS_TORQUE", "ENG_TORQUE", "ACCEL_PEDAL", "BRAKE_P"]:
            t, v = dec[k]; row[f"{k}_p50"] = round(float(np.median(v)), 3) if len(v) else np.nan
            row[f"{k}_p99abs"] = round(float(np.percentile(np.abs(v), 99)), 3) if len(v) else np.nan
        rows.append(row)
    d = pd.DataFrame(rows); d.to_csv(out / "segments.csv", index=False)
    n_err = int(d.read_error.notna().sum()) if "read_error" in d else 0
    d = d[d.read_error.isna()] if "read_error" in d else d
    wet = d.WIPER_FRONT_frac >= ck["wiper_on_frac"]
    hi = d.hi_frac >= 0.5
    rate_cols = {f"hz_{c}": c for c in ids}
    summ = dict(n=len(d), read_errors=n_err, truncated_tail_segments=int((d.truncated_bytes > 0).sum()), present_frac={str(c): round(float((d[k] > 0).mean()), 3) for k, c in rate_cols.items()},
                rate_hz_median={str(c): float(d.loc[d[k] > 0, k].median()) if (d[k] > 0).any() else 0 for k, c in rate_cols.items()},
                wiper_segments=int(wet.sum()), hi_speed_segments=int(hi.sum()), wiper_and_hi=int((wet & hi).sum()),
                wiper_by_platform=d[wet].groupby("platform").size().to_dict(), washer_any=int((d.WASHER_FRONT_frac > 0).sum()),
                t_out_kbi_quantiles=d.T_OUT_KBI_med.quantile([0, .1, .5, .9, 1]).round(1).tolist(),
                quattro_segments=int((d.QUATTRO_frac > 0.5).sum()), abs_segments=int((d.ABS_ACTIVE_frac > 0).sum()),
                esp_segments=int((d.ESP_ACTIVE_frac > 0).sum()), asr_segments=int((d.ASR_REQ_frac > 0).sum()))
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
