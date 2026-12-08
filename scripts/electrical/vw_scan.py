#!/usr/bin/env python3
"""VW MQB 系 (commaCarSegments) の rlog を 1 回ずつ読み、次を書き出す。

  1. スタートストップの再始動: ブレーキを離してから再始動・動き出しまでの時間、再始動の前後の 12 V の落ち込み。
     比較に、スタートストップなしの発進 (停止中もエンジンが回っていた) も同じ指標で数える
  2. 故障・誤作動の印の数え上げと、立ち上がりの前後の状況 (名前で故障と決めない)
  3. ACC の解除 (ACC_Status_ACC が作動から外れた時刻) の原因の内訳 (キャンセルのボタン・ブレーキ・メインスイッチ・システムの状態)

  uv run python scripts/electrical/vw_scan.py --config configs/electrical/vw_scan.yaml --out out/electrical/<run>/part_0 --part 0 --nparts 2
途中で止めたときは、書き出し済み (segments.csv にある本) まで有効。続きは --skip-done <前回の part> で新しい出力に書く
"""
from __future__ import annotations

import argparse, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from near_miss.io.rlog import read_rlog_ext  # noqa: E402
from near_miss.io.rlog_signals import Decoded, to_grid  # noqa: E402


def le_bits(payload_be: np.ndarray, start: int, length: int) -> np.ndarray:
    """Intel 表記 (@1)。payload_u64 は先頭バイトを上位に組んだ値なので、バイトを逆にしてから LSB の位置で取る。"""
    le = payload_be.byteswap()
    return ((le >> np.uint64(start)) & np.uint64((1 << length) - 1)).astype(np.int64)


def decode_src(can, spec):
    m = (can.address == int(spec["can_id"])) & np.isin(can.src, spec["src"])
    if not m.any():
        return np.empty(0), np.empty(0)
    return can.t[m], le_bits(can.payload_u64[m], int(spec["start_bit"]), int(spec["length"])) * float(spec.get("factor", 1.0)) + float(spec.get("offset", 0.0))


def window(x, i, npre, npost):
    out = np.full(npre + npost + 1, np.nan)
    lo, hi = i - npre, i + npost + 1
    a, b = max(lo, 0), min(hi, x.size)
    out[a - lo:b - lo] = x[a:b]
    return out


def first_after(mask, i0, i1):
    idx = np.where(mask[i0:i1])[0]
    return i0 + int(idx[0]) if idx.size else -1


def launches(grid, c, cfg, hz):
    """停止 (速さ 0.5 km/h 未満が stop_min_s 以上) の後の発進ごとに、再始動の有無と時間を測る。"""
    rc = cfg["restart"]
    v = c["speed_kmh"]; brk = np.nan_to_num(c["brake_driver"], nan=0) > 0.5; run = c["engine_running"]
    gas = np.nan_to_num(c["gas_pct"], nan=0); volt = c["voltage_mv"]
    stopped = np.nan_to_num(v, nan=99) < 0.5
    rows, wins = [], []
    i, n = 0, v.size
    while i < n:
        if not stopped[i]:
            i += 1; continue
        j = i
        while j + 1 < n and stopped[j + 1]:
            j += 1
        if (j - i + 1) / hz >= rc["stop_min_s"] and j + 1 < n:
            seg_run = run[i:j + 1]
            off = np.isfinite(seg_run) & (seg_run < 0.5)
            k_rel = -1
            # 停止の終わりの手前で、ブレーキを離した最後の時刻
            lb = max(i, j - int(rc["release_lookback_s"] * hz))
            rel = np.where(brk[lb:j + 2][:-1] & ~brk[lb:j + 2][1:])[0]
            if rel.size:
                k_rel = lb + int(rel[-1]) + 1
            k_move = first_after(np.nan_to_num(v, nan=0) > rc["move_kmh"], j, min(n, j + int(rc["move_search_s"] * hz)))
            k_restart = -1
            if off.any():
                rs = np.where((np.nan_to_num(run[i:min(n, j + int(rc["move_search_s"] * hz))], nan=0) > 0.5))[0]
                rs = rs[rs > np.where(off)[0][-1]] if rs.size else rs
                k_restart = i + int(rs[0]) if rs.size else -1
            k_gas = first_after(gas > rc["gas_on_pct"], max(k_rel, i) if k_rel >= 0 else j, min(n, j + int(rc["move_search_s"] * hz)))
            r = {"t_stop_start": float(grid[i]), "stop_s": (j - i + 1) / hz, "engine_off_frac": float(off.mean()),
                 "start_stop": bool(off.any()), "t_release": float(grid[k_rel]) if k_rel >= 0 else np.nan,
                 "t_restart": float(grid[k_restart]) if k_restart >= 0 else np.nan, "t_move": float(grid[k_move]) if k_move >= 0 else np.nan,
                 "t_gas": float(grid[k_gas]) if k_gas >= 0 else np.nan,
                 "gear_at_move": float(c["gear"][k_move]) if k_move >= 0 else np.nan,
                 "autohold_in_stop": float(np.nanmax(c["autohold"][i:j + 1])) if np.isfinite(c["autohold"][i:j + 1]).any() else np.nan}
            r["release_to_restart_s"] = r["t_restart"] - r["t_release"]
            r["release_to_move_s"] = r["t_move"] - r["t_release"]
            r["restart_to_move_s"] = r["t_move"] - r["t_restart"]
            r["gas_to_move_s"] = r["t_move"] - r["t_gas"]
            if k_restart >= 0 and np.isfinite(volt).any():
                a0, a1 = k_restart + int(rc["v_pre_s"][0] * hz), k_restart + int(rc["v_pre_s"][1] * hz)
                b0, b1 = k_restart + int(rc["v_dip_s"][0] * hz), k_restart + int(rc["v_dip_s"][1] * hz)
                pre = volt[max(a0, 0):max(a1, 0)]; dip = volt[max(b0, 0):min(b1, n)]
                if np.isfinite(pre).any() and np.isfinite(dip).any():
                    r["v_pre_mv"] = float(np.nanmedian(pre)); r["v_min_mv"] = float(np.nanmin(dip)); r["v_dip_mv"] = r["v_pre_mv"] - r["v_min_mv"]
            rows.append(r)
            anchor = k_restart if k_restart >= 0 else (k_rel if k_rel >= 0 else j)
            wins.append(anchor)
        i = j + 1
    return rows, wins


def flag_scan(rx, grid, c, cfg, hz):
    summ, evs = {}, []
    sp = c["speed_kmh"]; ctx = int(cfg["flag_context_s"] * hz)
    brk = np.nan_to_num(c["brake_driver"], nan=0)
    for name, spec in cfg["flags"].items():
        t, v = decode_src(rx.can, spec)
        if t.size == 0:
            summ[f"{name}__n"] = 0; continue
        cond = np.isin(v, spec["values"]) if "values" in spec else ~np.isin(v, spec["not_values"])
        rise = np.where(cond[1:] & ~cond[:-1])[0] + 1
        if cond[0]:
            rise = np.r_[0, rise]
        summ[f"{name}__n"] = int(t.size); summ[f"{name}__true"] = int(cond.sum()); summ[f"{name}__rise"] = int(rise.size)
        for r in rise[: cfg["flag_max_events_per_segment"]]:
            tr = t[r]; i = int(np.clip(np.searchsorted(grid, tr), 0, grid.size - 1))
            w = window(sp, i, ctx, ctx); a = -np.gradient(w / 3.6, 1.0 / hz)
            nxt = np.where(~cond[r:])[0]
            evs.append({"flag": name, "value": float(v[r]), "t": float(tr), "t_from_seg_start": float(tr - t[0]),
                        "dur_s": float(t[r + nxt[0]] - tr) if nxt.size else float(t[-1] - tr), "true_at_seg_start": bool(r == 0),
                        "v_kmh": float(sp[i]) if np.isfinite(sp[i]) else np.nan,
                        "decel_max_post": float(np.nanmax(a[ctx:])) if np.isfinite(a[ctx:]).any() else np.nan,
                        "decel_max_pre": float(np.nanmax(a[:ctx])) if np.isfinite(a[:ctx]).any() else np.nan,
                        "brake_pm": float(np.nanmax(window(brk, i, ctx, ctx))),
                        "engine_running": float(c["engine_running"][i]), "op_before": float(c["op_engaged"][max(i - 2, 0)])})
    return summ, evs


def acc_events(grid, c, cfg, hz):
    ac = cfg["acc"]; rows = []
    for src in ("0", "2"):
        st = c[f"acc_status_{src}"]
        if not np.isfinite(st).any():
            continue
        act = np.isin(np.nan_to_num(st, nan=-1), ac["active_values"])
        for i in np.where(act[:-1] & ~act[1:] & np.isfinite(st[1:]))[0] + 1:
            w0, w1 = i + int(ac["cause_window_s"][0] * hz), i + int(ac["cause_window_s"][1] * hz) + 1
            sl = slice(max(w0, 0), min(w1, st.size))
            rows.append({"src": int(src), "t": float(grid[i]), "v_kmh": float(c["speed_kmh"][i]), "status_after": float(st[i]),
                         "status_after_1s": float(st[min(i + int(hz), st.size - 1)]),
                         "cancel_btn": float(np.nanmax(c["gra_cancel"][sl])) if np.isfinite(c["gra_cancel"][sl]).any() else np.nan,
                         "brake": float(np.nanmax(c["brake_driver"][sl])) if np.isfinite(c["brake_driver"][sl]).any() else np.nan,
                         "main_after": float(c["gra_main"][min(i + int(hz), st.size - 1)]),
                         "gas_max": float(np.nanmax(c["gas_pct"][sl])) if np.isfinite(c["gas_pct"][sl]).any() else np.nan,
                         "op_before": float(c["op_engaged"][max(i - 2, 0)]),
                         "cmd_before": float(np.nanmin(c[f"acc_cmd_{src}"][max(i - int(hz), 0):i])) if np.isfinite(c[f"acc_cmd_{src}"][max(i - int(hz), 0):i]).any() else np.nan})
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-done", nargs="*", default=[], help="前回の出力のフォルダ (segments.csv にある本を飛ばす)")
    a = ap.parse_args(); cfg = yaml.safe_load(open(a.config)); out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    files = sorted((REPO / cfg["root"]).glob("*/*/*/rlog.zst"))[a.part::a.nparts]
    done = set()
    for d in a.skip_done:
        done |= set(pd.read_csv(Path(d) / "segments.csv").seg.astype(str))
    files = [f for f in files if str(f.relative_to(REPO / cfg["root"]).parent) not in done]
    print(f"前回までに読んだ {len(done)} 本を飛ばし、{len(files)} 本を読む", flush=True)
    if a.limit:
        files = files[: a.limit]
    hz = cfg["grid_hz"]; rc = cfg["restart"]; npre, npost = int(rc["window_pre_s"] * hz), int(rc["window_post_s"] * hz)
    seg_rows, launch_rows, flag_rows, flag_evs, acc_rows = [], [], [], [], []
    WN = ["speed_kmh", "brake_driver", "brake_bar", "engine_running", "rpm", "gas_pct", "ax_esp", "voltage_mv", "gear", "autohold"]
    W = {k: [] for k in WN}; t0 = time.time()
    for n_done, p in enumerate(files, 1):
        seg = str(p.relative_to(REPO / cfg["root"]).parent)
        row = {"seg": seg}
        try:
            rx = read_rlog_ext(p, tolerant=True)
            g0, g1 = float(rx.can.t.min()), float(rx.can.t.max()); grid = np.arange(g0, g1, 1.0 / hz)
            c = {}
            for name, spec in cfg["signals"].items():
                t, v = (rx.panda["t"], rx.panda[spec["panda"]]) if "panda" in spec else decode_src(rx.can, spec)
                c[name] = to_grid(Decoded(t, v), grid, max(cfg["max_hold_s"], 0.25))
            if "panda" in cfg["signals"]["voltage_mv"]:
                pt = rx.panda["panda_type"]
                row["panda_type"] = pt[0] if pt.size else ""
                if row["panda_type"] != "tres":   # dos では電圧として使えない (out/electrical/20261208_r1)
                    c["voltage_mv"][:] = np.nan
            row.update({"fingerprint": rx.car_params.get("carFingerprint", ""), "op_long": rx.car_params.get("openpilotLongitudinalControl"),
                        "dur_s": float(grid[-1] - grid[0]), "truncated_bytes": rx.truncated_bytes,
                        "engine_off_frac": float(np.nanmean(c["engine_running"] < 0.5)) if np.isfinite(c["engine_running"]).any() else np.nan})
            lr, lw = launches(grid, c, cfg, hz)
            for r, k in zip(lr, lw):
                launch_rows.append({"seg": seg, "fingerprint": row["fingerprint"], "panda_type": row.get("panda_type", ""), **r, "widx": len(W["speed_kmh"])})
                for nm in WN:
                    W[nm].append(window(c[nm], k, npre, npost))
            fs, fe = flag_scan(rx, grid, c, cfg, hz)
            flag_rows.append({"seg": seg, "fingerprint": row["fingerprint"], **fs})
            flag_evs += [{"seg": seg, "fingerprint": row["fingerprint"], **e} for e in fe]
            acc_rows += [{"seg": seg, "fingerprint": row["fingerprint"], "op_long": row["op_long"], **e} for e in acc_events(grid, c, cfg, hz)]
        except Exception as e:  # 欠けは欠けとして残す
            row["error"] = f"{type(e).__name__}: {e}"
        seg_rows.append(row)
        if n_done % 500 == 0 or n_done == len(files):
            pd.DataFrame(seg_rows).to_csv(out / "segments.csv", index=False)
            pd.DataFrame(launch_rows).to_csv(out / "launches.csv", index=False)
            pd.DataFrame(flag_rows).to_csv(out / "flags_segments.csv", index=False)
            pd.DataFrame(flag_evs).to_csv(out / "flag_events.csv", index=False)
            pd.DataFrame(acc_rows).to_csv(out / "acc_events.csv", index=False)
            # 発進の窓も区切りごとに保存する (途中で止めても残るように)。launches.csv の widx は全体の通し番号
            if W["speed_kmh"]:
                np.savez_compressed(out / "launch_windows.npz", **{k: np.stack(v).astype(np.float32) for k, v in W.items()})
            print(f"{n_done}/{len(files)} {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
