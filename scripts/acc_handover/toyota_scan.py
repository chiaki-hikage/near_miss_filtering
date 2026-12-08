#!/usr/bin/env python3
"""commaCarSegments のトヨタの rlog を 1 回ずつ読み、次の 3 つをまとめて書き出す (指標は別のスクリプトで計算する)。

  1. ACC の解除の前後の時系列の窓 (acc_handover)。比較用に、ACC の作動中のランダムな時刻の窓も 1 本 1 つ
  2. 故障・誤作動の印の全量の数え上げと、立ち上がりの前後の状況 (electrical の 6 番)
  3. HV の制動の掛け替え: ブレーキで止まるまでの区間の、速度ごとの摩擦の割合と減速 (electrical の 2 番)

  uv run python scripts/acc_handover/toyota_scan.py --config configs/acc_handover/toyota_scan.yaml \
      --key TOYOTA_PRIUS --out out/acc_handover/<run>/shard_TOYOTA_PRIUS [--limit N]

途中で止めたときは、書き出し済み (segments.csv にある本) まで有効。続きは --skip-done <前回の shard> で新しい出力に書く。
Sandbox では ProcessPoolExecutor が使えないので、車種キーごとに別のプロセスで並べて流す。
出力 (shard ごと): segments.csv、windows_meta.csv、windows_<k>.npz (1,000 本ごと)、flags_segments.csv、flag_events.csv、
blend_bins.csv、blend_windows_<k>.npz。補完はしない (格子に移すとき max_hold_s を超えたら欠測)。
"""
from __future__ import annotations

import argparse, hashlib, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from near_miss.io.can_decode import extract_bits  # noqa: E402
from near_miss.io.rlog import read_rlog_ext  # noqa: E402
from near_miss.io.rlog_signals import Decoded, to_grid  # noqa: E402
from near_miss.features import lead_from_tracks  # noqa: E402
import near_miss.headway as H  # noqa: E402


def decode_src(can, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """src (受信のバス、または 128 + バスの送信) を指定して 1 信号を復号する (Motorola)。"""
    m = (can.address == int(spec["can_id"])) & np.isin(can.src, spec["src"])
    if not m.any():
        return np.empty(0), np.empty(0)
    raw = extract_bits(can.payload_u64[m], int(spec["start_bit"]), int(spec["length"]), bool(spec.get("signed", False)))
    return can.t[m], raw * float(spec.get("factor", 1.0)) + float(spec.get("offset", 0.0))


def grid_all(rx, cfg) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, int]]:
    can = rx.can
    hz, hold = float(cfg["grid_hz"]), float(cfg["max_hold_s"])
    t0, t1 = float(can.t.min()), float(can.t.max())
    grid = np.arange(t0, t1, 1.0 / hz)
    cols, nframes = {}, {}
    for name, spec in cfg["signals"].items():
        if "panda" in spec:
            t, v = rx.panda["t"], rx.panda[spec["panda"]]
        else:
            t, v = decode_src(can, spec)
        nframes[name] = int(t.size)
        cols[name] = to_grid(Decoded(t, v), grid, max(hold, 0.25 if "panda" in spec else hold))
    return grid, cols, nframes


def lead_tracks(rx, grid, speed_mps, key, cfg) -> dict[str, np.ndarray]:
    rc = cfg["lead"]["radar"][key]; tf = cfg["lead"]["track_fields"]
    T, D, L, V, I = [], [], [], [], []
    for k in range(int(rc["track_count"])):
        base = {"can_id": int(rc["track_first_id"]) + k, "src": [int(rc["bus"])]}
        tv, val = decode_src(rx.can, {**base, **tf["valid"]})
        if tv.size == 0:
            continue
        _, d = decode_src(rx.can, {**base, **tf["long_dist"]})
        _, la = decode_src(rx.can, {**base, **tf["lat_dist"]})
        _, rv = decode_src(rx.can, {**base, **tf["rel_speed"]})
        ok = val > 0
        T.append(tv[ok]); D.append(d[ok]); L.append(la[ok]); V.append(rv[ok]); I.append(np.full(ok.sum(), k))
    out = {}
    if not T:
        for p in ("trk", "any"):
            for c in ("d", "v", "id"):
                out[f"lead_{p}_{c}"] = np.full(grid.size, np.nan)
        for c in ("d", "v", "flag"):
            out[f"lead_stk_{c}"] = np.full(grid.size, np.nan)
        return out
    T, D, L, V, I = (np.concatenate(x) for x in (T, D, L, V, I))
    for p, sel in (("trk", cfg["lead"]["select"]), ("any", cfg["lead"]["select_any"])):
        d, v, _, tid = lead_from_tracks(grid, T, D, L, V, sel, ego_v=speed_mps, ego_yaw_dps=None, track_id=I)
        out[f"lead_{p}_d"], out[f"lead_{p}_v"], out[f"lead_{p}_id"] = d, v, tid
    out.update(sticky_lead(grid, T, D, L, V, I, out["lead_trk_d"], out["lead_trk_v"], out["lead_trk_id"], cfg))
    return out


def sticky_lead(grid, T, D, L, V, I, d_trk, v_trk, id_trk, cfg) -> dict[str, np.ndarray]:
    """動く先行車として min_moving_s 以上選ばれていたトラックは、遅くなって lead_from_tracks の足切りで外れても追い続ける。

    lead_from_tracks は先行車の絶対速度が max(2 m/s, 0.2 v_ego) 未満だと外すので、急制動で止まりかけた先行車を、
    危険が最も大きい時点で落とす (physics-reviewer 2026-12-08 の指摘 #3)。初めから止まっている物は追わない (別に lead_any で見る)。
    """
    sc = cfg["lead"]["sticky"]; hz = cfg["grid_hz"]; step = 1.0 / hz
    n = grid.size
    bins = np.floor((T - grid[0]) / step).astype(np.int64)
    ok = (bins >= 0) & (bins < n) & (np.abs(L) <= sc["max_lat_m"])
    per = {}
    for k in np.unique(I[ok]):
        m = ok & (I == k)
        dd = np.full(n, np.nan); vv = np.full(n, np.nan)
        dd[bins[m]] = D[m]; vv[bins[m]] = V[m]
        per[int(k)] = (dd, vv)
    hold = int(round(sc["hold_s"] * hz))
    d_out, v_out, flag = d_trk.copy(), v_trk.copy(), np.zeros(n)
    cur, run, last_seen = None, 0.0, -10**9
    for i in range(n):
        if np.isfinite(id_trk[i]):
            k = int(id_trk[i])
            run = run + step if k == cur else step
            cur = k
            continue
        if cur is None or run < sc["min_moving_s"] or cur not in per:
            cur, run = None, 0.0
            continue
        dd, vv = per[cur]
        if np.isfinite(dd[i]):
            last_seen = i
            d_out[i], v_out[i], flag[i] = dd[i], vv[i], 1.0
        elif i - last_seen <= hold and last_seen >= 0 and np.isfinite(d_out[i - 1]):
            d_out[i], v_out[i], flag[i] = d_out[i - 1], v_out[i - 1], 1.0
        else:
            cur, run = None, 0.0
    return {"lead_stk_d": d_out, "lead_stk_v": v_out, "lead_stk_flag": flag}


def acc_limit_starts(cols, cfg) -> list[int]:
    """ACC の作動中に a_req (先行車の減速を入れたもの、先行車は lead_stk) が上限の目安を min_dur_s 以上超えた区間の始まり"""
    mc = cfg["metrics"]; hz = cfg["grid_hz"]; n_s = int(round(mc["smooth_s"] * hz))
    v = cols["speed_kmh"] / 3.6; d = cols["lead_stk_d"]; vr = cols["lead_stk_v"]
    b = H.lead_decel(v, vr, hz, n_s)
    a, _, _ = H.required_decel(v, vr, d, b, mc["d0_m"], mc["g_min_m"])
    lim = H.acc_limit(v, **mc["acc_limit"])
    on = (np.nan_to_num(cols["cruise_active"], nan=0) > 0.5) & np.isfinite(a) & (a > lim)
    out, i, n = [], 0, on.size
    need = int(round(cfg["acc_limit_windows"]["min_dur_s"] * hz))
    while i < n:
        if on[i]:
            j = i
            while j + 1 < n and on[j + 1]:
                j += 1
            if j - i + 1 >= need:
                out.append(i)
            i = j + 1
        else:
            i += 1
    return out


def falls(x: np.ndarray) -> np.ndarray:
    """1→0 の格子の位置 (両側が有限のときだけ)"""
    a, b = x[:-1], x[1:]
    return np.where(np.isfinite(a) & np.isfinite(b) & (a > 0.5) & (b < 0.5))[0] + 1


def find_events(grid, cols, cfg) -> list[tuple[int, str]]:
    ca, op = cols["cruise_active"], cols["op_engaged"]
    fc, fo = falls(ca), falls(op)
    tol = int(round(1.0 * cfg["grid_hz"]))
    ev = []
    for i in fc:
        both = fo.size and np.min(np.abs(fo - i)) <= tol
        ev.append((int(i), "cruise_and_op" if both else "cruise_only"))
    for j in fo:
        if not (fc.size and np.min(np.abs(fc - j)) <= tol):
            ev.append((int(j), "op_only"))
    return sorted(ev)


def window(x: np.ndarray, i: int, npre: int, npost: int) -> np.ndarray:
    out = np.full(npre + npost + 1, np.nan)
    lo, hi = i - npre, i + npost + 1
    a, b = max(lo, 0), min(hi, x.size)
    out[a - lo:b - lo] = x[a:b]
    return out


def flag_scan(rx, grid, cols, cfg) -> tuple[dict, list[dict]]:
    summ, evs = {}, []
    sp = cols["speed_kmh"]; ca = cols["cruise_active"]; op = cols["op_engaged"]
    brk = np.fmax(np.nan_to_num(cols["brake_pressed_550"], nan=0), np.nan_to_num(cols["brake_pressed_548"], nan=0))
    hz = cfg["grid_hz"]; ctx = int(cfg["flag_context_s"] * hz)
    for name, spec in cfg["flags"].items():
        t, v = decode_src(rx.can, spec)
        if t.size == 0:
            summ[f"{name}__n"] = 0
            continue
        cond = np.isin(v, spec["values"]) if "values" in spec else ~np.isin(v, spec["not_values"])
        rise = np.where(cond[1:] & ~cond[:-1])[0] + 1
        if cond[0]:
            rise = np.r_[0, rise]
        summ[f"{name}__n"] = int(t.size); summ[f"{name}__true"] = int(cond.sum()); summ[f"{name}__rise"] = int(rise.size)
        for r in rise[: cfg["flag_max_events_per_segment"]]:
            tr = t[r]; i = int(np.clip(np.searchsorted(grid, tr), 0, grid.size - 1))
            seg_sp = window(sp, i, ctx, ctx)
            a = -np.gradient(seg_sp / 3.6, 1.0 / hz)
            # 立っていた長さ
            nxt = np.where(~cond[r:])[0]
            dur = float(t[r + nxt[0]] - tr) if nxt.size else float(t[-1] - tr)
            evs.append({"flag": name, "value": float(v[r]), "t": float(tr), "t_from_seg_start": float(tr - t[0]), "dur_s": dur,
                        "true_at_seg_start": bool(r == 0 and cond[0]), "v_kmh": float(sp[i]) if np.isfinite(sp[i]) else np.nan,
                        "decel_max_post": float(np.nanmax(a[ctx:])) if np.isfinite(a[ctx:]).any() else np.nan,
                        "decel_max_pre": float(np.nanmax(a[:ctx])) if np.isfinite(a[:ctx]).any() else np.nan,
                        "brake_pm": float(np.nanmax(window(brk, i, ctx, ctx))),
                        "cruise_before": float(ca[max(i - 2, 0)]), "cruise_after": float(window(ca, i, 0, ctx)[-1]),
                        "op_before": float(op[max(i - 2, 0)]),
                        "steer_drv_absmax": float(np.nanmax(np.abs(window(cols["steer_torque_drv"], i, ctx, ctx)))) if np.isfinite(window(cols["steer_torque_drv"], i, ctx, ctx)).any() else np.nan})
    return summ, evs


def blend_scan(grid, cols, cfg) -> tuple[list[dict], list[dict]]:
    """ブレーキで止まるまでの区間。摩擦の割合 = BRAKE_FORCE / (BRAKE_FORCE + 回生の大きさ)。回生 = FDRVREAL の負の側"""
    bc = cfg["blend"]; hz = cfg["grid_hz"]
    sp, bf, fd = cols["speed_kmh"], cols["brake_force"], cols["fdrvreal"]
    if not (np.isfinite(bf).any() and np.isfinite(fd).any()):
        return [], []
    brk = np.nan_to_num(cols["brake_pressed_550"], nan=0) > 0.5
    a = -np.gradient(sp / 3.6, 1.0 / hz)
    rows, wins = [], []
    i, n = 0, sp.size
    while i < n:
        if brk[i]:
            j = i
            while j + 1 < n and brk[j + 1]:
                j += 1
            s = sp[i:j + 1]
            if np.isfinite(s).all() and s[0] >= bc["min_start_kmh"] and s.min() <= bc["stop_kmh"]:
                k_stop = i + int(np.argmax(s <= bc["stop_kmh"]))
                regen = np.clip(-fd[i:k_stop + 1], 0, None); fric = bf[i:k_stop + 1]
                share = fric / (fric + regen)
                ss = sp[i:k_stop + 1]; aa = a[i:k_stop + 1]; pos = cols["brake_pos_550"][i:k_stop + 1]
                ep = {"t_start": float(grid[i]), "t_stop": float(grid[k_stop]), "v_start": float(s[0])}
                edges = bc["speed_bins_kmh"]
                for lo, hi in zip(edges[:-1], edges[1:]):
                    m = (ss >= lo) & (ss < hi)
                    rows.append({**ep, "bin_lo": lo, "bin_hi": hi, "n": int(m.sum()),
                                 "fric_share": float(np.nanmean(share[m])) if m.any() else np.nan,
                                 "decel_mean": float(np.nanmean(aa[m])) if m.any() else np.nan,
                                 "decel_min": float(np.nanmin(aa[m])) if m.any() else np.nan,
                                 "decel_max": float(np.nanmax(aa[m])) if m.any() else np.nan,
                                 "pos_range": float(np.nanmax(pos[m]) - np.nanmin(pos[m])) if m.any() and np.isfinite(pos[m]).any() else np.nan})
                wins.append((k_stop, ep))
            i = j + 1
        else:
            i += 1
    return rows, wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--key", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--skip-done", nargs="*", default=[], help="前回の出力のフォルダ (segments.csv にある本を飛ばして続きから読む)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    db = json.load(open(REPO / cfg["dataset"]["database"]))
    done = set()
    for d in a.skip_done:
        done |= set(pd.read_csv(Path(d) / "segments.csv").seg)
    segs = [x for x in db[a.key] if x not in done]
    segs = segs[: a.limit] if a.limit else segs
    print(f"{a.key}: 前回までに読んだ {len(done)} 本を飛ばし、{len(segs)} 本を読む", flush=True)
    root = REPO / cfg["dataset"]["root"]
    hz = cfg["grid_hz"]; npre, npost = int(cfg["window"]["pre_s"] * hz), int(cfg["window"]["post_s"] * hz)
    wnames = list(cfg["signals"]) + [f"lead_{p}_{c}" for p in ("trk", "any") for c in ("d", "v", "id")] + ["lead_stk_d", "lead_stk_v", "lead_stk_flag"]
    seg_rows, meta_rows, flag_rows, flag_evs, blend_rows, blend_meta = [], [], [], [], [], []
    W = {k: [] for k in wnames}; BW = {k: [] for k in ("speed_kmh", "brake_force", "fdrvreal", "brake_pos_550")}
    chunk_id, t_start = 0, time.time()

    def flush(final=False):
        nonlocal W, BW, chunk_id
        if W["speed_kmh"]:
            np.savez_compressed(out / f"windows_{chunk_id:03d}.npz", **{k: np.stack(v).astype(np.float32) for k, v in W.items()})
        if BW["speed_kmh"]:
            np.savez_compressed(out / f"blend_windows_{chunk_id:03d}.npz", **{k: np.stack(v).astype(np.float32) for k, v in BW.items()})
        W = {k: [] for k in wnames}; BW = {k: [] for k in BW}
        chunk_id += 1
        pd.DataFrame(seg_rows).to_csv(out / "segments.csv", index=False)
        pd.DataFrame(meta_rows).to_csv(out / "windows_meta.csv", index=False)
        pd.DataFrame(flag_rows).to_csv(out / "flags_segments.csv", index=False)
        pd.DataFrame(flag_evs).to_csv(out / "flag_events.csv", index=False)
        pd.DataFrame(blend_rows).to_csv(out / "blend_bins.csv", index=False)
        pd.DataFrame(blend_meta).to_csv(out / "blend_windows_meta.csv", index=False)

    for n_done, s in enumerate(segs, 1):
        p = root / s.replace("/s", "") / "rlog.zst"
        row = {"key": a.key, "seg": s}
        try:
            if not p.exists():
                raise FileNotFoundError("rlog なし")
            rx = read_rlog_ext(p)
            grid, cols, nfr = grid_all(rx, cfg)
            cols.update(lead_tracks(rx, grid, cols["speed_kmh"] / 3.6, a.key, cfg))
            cp = rx.car_params
            pt = rx.panda["panda_type"]
            row.update({"dur_s": float(grid[-1] - grid[0]) if grid.size else 0.0, "op_long": cp.get("openpilotLongitudinalControl"),
                        "pcm_cruise": cp.get("pcmCruise"), "hv": nfr["fdrvreal"] > 0, "panda_type": pt[0] if pt.size else "",
                        "alt_exp": ";".join(str(int(x)) for x in np.unique(rx.panda["alternative_experience"])),
                        "cruise_frac": float(np.nanmean(cols["cruise_active"])) if np.isfinite(cols["cruise_active"]).any() else np.nan,
                        "op_frac": float(np.nanmean(cols["op_engaged"])) if np.isfinite(cols["op_engaged"]).any() else np.nan,
                        "lead_info_frames_bus0": nfr["lead_info_d_bus0"], "lead_info_frames_cam": nfr["lead_info_d_cam"],
                        "accel_cmd_frames_tx": nfr["accel_cmd_tx"], "accel_cmd_frames_bus0": nfr["accel_cmd_bus0"],
                        "accel_cmd_frames_cam": nfr["accel_cmd_cam"]})
            evs = find_events(grid, cols, cfg)
            row["n_events"] = len(evs)
            for k, (i, kind) in enumerate(evs):
                meta_rows.append({**{c: row[c] for c in ("key", "seg", "op_long", "pcm_cruise", "hv", "panda_type", "alt_exp")},
                                  "win": "event", "event_type": kind, "t0": float(grid[i]), "t0_from_seg_start": float(grid[i] - grid[0]),
                                  "t0_to_seg_end": float(grid[-1] - grid[i]), "chunk": chunk_id, "idx": len(W["speed_kmh"])})
                for c in wnames:
                    W[c].append(window(cols[c], i, npre, npost))
            # ACC の作動中に、必要減速度が ACC の上限の目安を超え続けた区間 (解除の有無に依らない。指摘 #10)
            for i in acc_limit_starts(cols, cfg)[: int(cfg["acc_limit_windows"]["max_per_segment"])]:
                meta_rows.append({**{c: row[c] for c in ("key", "seg", "op_long", "pcm_cruise", "hv", "panda_type", "alt_exp")},
                                  "win": "acc_limit", "event_type": "", "t0": float(grid[i]), "t0_from_seg_start": float(grid[i] - grid[0]),
                                  "t0_to_seg_end": float(grid[-1] - grid[i]), "chunk": chunk_id, "idx": len(W["speed_kmh"])})
                for c in wnames:
                    W[c].append(window(cols[c], int(i), npre, npost))
            # 比較の窓: ACC の作動中で、前後の窓に解除が無い時刻
            ca = np.nan_to_num(cols["cruise_active"], nan=0) > 0.5
            ok = ca.copy()
            for i, _ in evs:
                ok[max(0, i - npre):i + npost + 1] = False
            ok[:npre // 3] = False; ok[-(npost // 3):] = False
            if ok.any():
                rng = np.random.default_rng(int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) ^ int(cfg["window"]["control_seed"]))
                for i in rng.choice(np.where(ok)[0], size=min(int(cfg["window"]["control_per_segment"]), int(ok.sum())), replace=False):
                    meta_rows.append({**{c: row[c] for c in ("key", "seg", "op_long", "pcm_cruise", "hv", "panda_type", "alt_exp")},
                                      "win": "control", "event_type": "", "t0": float(grid[i]), "t0_from_seg_start": float(grid[i] - grid[0]),
                                      "t0_to_seg_end": float(grid[-1] - grid[i]), "chunk": chunk_id, "idx": len(W["speed_kmh"])})
                    for c in wnames:
                        W[c].append(window(cols[c], int(i), npre, npost))
            fs, fe = flag_scan(rx, grid, cols, cfg)
            flag_rows.append({"key": a.key, "seg": s, **fs})
            flag_evs += [{"key": a.key, "seg": s, "op_long": row["op_long"], "hv": row["hv"], **e} for e in fe]
            if row["hv"]:
                br, bw = blend_scan(grid, cols, cfg)
                blend_rows += [{"key": a.key, "seg": s, **r} for r in br]
                for k_stop, ep in bw[:2]:
                    blend_meta.append({"key": a.key, "seg": s, **ep, "chunk": chunk_id, "idx": len(BW["speed_kmh"])})
                    for c in BW:
                        BW[c].append(window(cols[c], k_stop, int(12 * hz), int(3 * hz)))
        except Exception as e:  # 欠けは欠けとして残す
            row["error"] = f"{type(e).__name__}: {e}"
        seg_rows.append(row)
        if n_done % a.chunk == 0:
            flush()
            el = time.time() - t_start
            print(f"{a.key} {n_done}/{len(segs)} {el/60:.1f} min ({el/n_done:.2f} s/本)", flush=True)
    flush(final=True)
    print(f"{a.key} done {len(segs)} {(time.time()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
