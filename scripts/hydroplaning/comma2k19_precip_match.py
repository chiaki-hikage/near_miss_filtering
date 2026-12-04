#!/usr/bin/env python3
"""comma2k19 の全セグメントを、近くの観測所の METAR の降水と照合する。

  uv run python scripts/hydroplaning/comma2k19_precip_match.py \
      --config configs/hydroplaning/comma2k19_precip.yaml --out out/hydroplaning/<run>

降水の印: p01i > 0 か T (痕跡)、または wxcodes に RA・DZ・SH・TS・UP を含む。
セグメントごとに、距離の上限内の観測所で、セグメントの時刻の ±30 分に降水の印があれば「降水中」、
降水の印の最後から wet_after_h 時間以内なら「降水の後」とする。路面の水は映像で確かめる (ここでは候補を選ぶだけ)。
"""
import argparse, json, re
from pathlib import Path
import numpy as np, pandas as pd, yaml

WX = re.compile(r"(RA|DZ|SH|TS|UP)")


def haversine_km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def precip_obs(metar_csv):
    m = pd.read_csv(metar_csv, dtype=str)
    m["t"] = pd.to_datetime(m.valid, utc=True)
    p = pd.to_numeric(m.p01i, errors="coerce")
    m["p01i_in"] = p
    m["is_trace"] = m.p01i.eq("T")
    m["wx_precip"] = m.wxcodes.fillna("").str.contains(WX)
    m["precip"] = (p > 0) | m.is_trace | m.wx_precip
    m["lat"], m["lon"] = m.lat.astype(float), m.lon.astype(float)
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(a.config)); mc = cfg["match"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    m = precip_obs(Path(cfg["fetch"]["out_dir"]) / "metar.csv")
    st = m.groupby("station")[["lat", "lon"]].first()
    pr = {s: g.loc[g.precip, "t"].sort_values().values for s, g in m.groupby("station")}
    amt = {s: g.set_index("t")["p01i_in"] for s, g in m.groupby("station")}

    seg = pd.read_csv(mc["segments"])
    seg["t"] = pd.to_datetime(seg.t0, unit="s", utc=True)
    rows = []
    win = np.timedelta64(30, "m"); after = np.timedelta64(int(mc["wet_after_h"] * 60), "m")
    for r in seg.itertuples():
        d = haversine_km(r.lat0, r.lon0, st.lat.values, st.lon.values)
        near = [s for s, km in sorted(zip(st.index, d), key=lambda x: x[1]) if km <= mc["max_station_km"]]
        t = np.datetime64(r.t.tz_convert(None))
        state, since_h, used, p_in = "dry", np.nan, "", np.nan
        for s in near:
            ts = pr[s]
            if len(ts) == 0:
                continue
            during = ts[(ts >= t - win) & (ts <= t + win)]
            before = ts[ts <= t]
            if len(during):
                state, used, since_h = "rain", s, 0.0
                a_ = amt[s]; sel = a_[(a_.index >= r.t - pd.Timedelta(hours=1)) & (a_.index <= r.t + pd.Timedelta(hours=1))]
                p_in = float(sel.max()) if sel.notna().any() else np.nan
                break
            if len(before) and t - before[-1] <= after:
                h = (t - before[-1]) / np.timedelta64(1, "h")
                if state != "after" or h < since_h:
                    state, since_h, used = "after", float(h), s
        rows.append({"chunk": r.chunk, "drive": r.drive, "seg": r.seg, "t0": r.t0, "local": r.local, "lat": r.lat0, "lon": r.lon0,
                     "state": state, "hours_since_precip": since_h, "station": used, "p01i_in_max_pm1h": p_in,
                     "stations_in_range": "|".join(near)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "segments_precip.csv", index=False)
    wet = df[df.state != "dry"]
    by = wet.groupby(["drive", "state"]).agg(n_seg=("seg", "size"), chunk=("chunk", "first"), local=("local", "first"),
                                              station=("station", "first"), h_min=("hours_since_precip", "min"),
                                              p_max=("p01i_in_max_pm1h", "max")).reset_index().sort_values("local")
    by.to_csv(out / "drives_wet.csv", index=False)
    # 観測所ごとの降水の日 (全体の雨季の分布を見るため)
    days = m[m.precip].assign(day=m.t.dt.tz_convert("America/Los_Angeles").dt.date).groupby("day").station.apply(
        lambda s: "|".join(sorted(set(s))))
    days.to_csv(out / "precip_days_local.csv")
    summ = {"n_segments": int(len(df)), "by_state": df.state.value_counts().to_dict(),
            "by_state_chunk": {str(k): v for k, v in df.groupby("chunk").state.value_counts().unstack(fill_value=0).to_dict("index").items()},
            "n_drives_rain": int(df[df.state == "rain"].drive.nunique()), "n_drives_after": int(df[df.state == "after"].drive.nunique()),
            "n_precip_days_any_station": int(len(days)), "config": mc}
    json.dump(summ, open(out / "summary.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=str)); print(by.to_string(index=False))
    print(days.to_string())


if __name__ == "__main__":
    main()
