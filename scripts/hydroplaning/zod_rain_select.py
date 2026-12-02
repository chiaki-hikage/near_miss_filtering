#!/usr/bin/env python3
"""ZOD Sequences の高速のシーケンスを、近くの観測所の降水量 (SMHI 1 時間値・DWD 10 分値) と照らし、雨の中の走行を選ぶ。

  uv run python scripts/hydroplaning/zod_rain_select.py --config configs/hydroplaning/zod_rain.yaml --out out/hydroplaning/<run>

取得 (SMHI・DWD の公開の観測だけ) は data/zod_weather_rain/ に置き、同じ所の fetch_log.csv に記録する (既存の weather_common の仕組み)。
降水は道路の水の真値ではない。選んだものは映像で確かめる (種類 B・C の入口)。
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "zod"))
import weather_common as W  # noqa: E402

# data/zod_weather/ は保護されている (書き込み禁止) ので、この解析の取得は別の置き場に記録とともに置く
W.DATA = Path("data/zod_weather_rain")
W.LOG = W.DATA / "fetch_log.csv"


def _curl_fetch(url: str, dest: Path, source: str, license_: str, max_mb: float = 30.0, timeout: int = 180):
    """W.fetch と同じ約束 (既にあれば取らない・上限・記録) で、curl で取る (Python の読み込みが途中で切れるため)。"""
    import hashlib, subprocess
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    r = subprocess.run(["curl", "-sS", "--fail", "--retry", "2", "-A", W.UA, "--max-time", str(timeout),
                        "--max-filesize", str(int(max_mb * 1e6)), "-o", str(tmp), url], capture_output=True, text=True)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        W.log_fetch(url, dest, 0, "", f"failed: curl {r.returncode} {r.stderr.strip()[:120]}", source, license_)
        print(f"取得できなかった: {url} (curl {r.returncode})")
        return None
    tmp.rename(dest)
    data = dest.read_bytes()
    W.log_fetch(url, dest, len(data), hashlib.sha256(data).hexdigest(), "ok (curl)", source, license_)
    return dest


W.fetch = _curl_fetch


def smhi_station_list(c):
    f = W.fetch(f"{c['base']}/parameter/{c['param']}.json", W.DATA / "smhi" / f"parameter_{c['param']}.json", "SMHI", c["license"], 10)
    j = json.loads(f.read_text(encoding="utf-8"))
    return pd.DataFrame([dict(source="SMHI", station_id=str(s["key"]), name=s["name"], lat=s["latitude"], lon=s["longitude"],
                              t0=pd.Timestamp(s["from"], unit="ms", tz="UTC"), t1=pd.Timestamp(s["to"], unit="ms", tz="UTC"))
                         for s in j["station"]])


def dwd_station_list(c):
    f = W.fetch(f"{c['base']}/{c['folder']}/{c['station_list']}", W.DATA / "dwd" / c["station_list"], "DWD", c["license"], 10)
    rows = []
    for line in f.read_bytes().decode("latin-1").splitlines()[2:]:
        m = re.match(r"\s*(\d+)\s+(\d{8})\s+(\d{8})\s+(-?\d+)\s+([\d.]+)\s+([\d.]+)\s+(.*)$", line)
        if m:
            rows.append(dict(source="DWD", station_id=m.group(1).zfill(5), name=re.split(r"\s{2,}", m.group(7).strip())[0],
                             lat=float(m.group(5)), lon=float(m.group(6)),
                             t0=pd.Timestamp(m.group(2), tz="UTC"), t1=pd.Timestamp(m.group(3), tz="UTC")))
    return pd.DataFrame(rows)


def smhi_series(c, sid, max_mb):
    f = W.fetch(f"{c['base']}/parameter/{c['param']}/station/{sid}/period/corrected-archive/data.csv",
                W.DATA / "smhi" / f"p{c['param']}_s{sid}_corrected.csv", "SMHI", c["license"], max_mb)
    if f is None:
        return None
    lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
    i = next((k for k, l in enumerate(lines) if l.startswith("Datum;Tid")), None)
    if i is None:
        return None
    rows = []
    for l in lines[i + 1:]:
        p = l.split(";")
        if len(p) >= 3 and re.match(r"\d{4}-\d\d-\d\d", p[0]) and p[2] != "":
            rows.append((pd.Timestamp(f"{p[0]} {p[1]}", tz="UTC"), float(p[2])))
    s = pd.Series(dict(rows)).sort_index()
    return s  # 時刻 = その 1 時間の終わり (毎正時の 1 時間の和)


_dwd_index = {}


def dwd_series(c, sid, max_mb):
    url = f"{c['base']}/{c['folder']}/"
    if not _dwd_index:
        cache = W.DATA / "dwd" / f"index_{c['folder'].replace('/', '_')}.txt"
        if cache.exists():
            names = cache.read_text().split()
        else:
            for k in range(3):   # 一覧 (HTML) の読み込みが途中で切れることがあるので 3 回まで
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": W.UA})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        names = re.findall(r'href="([^"]+\.zip)"', r.read().decode("latin-1"))
                    break
                except Exception as ex:
                    print("一覧の取得に失敗、やり直す:", type(ex).__name__)
            else:
                raise RuntimeError("DWD の一覧を取れなかった")
            cache.write_text("\n".join(names))
            W.log_fetch(url, cache, 0, "", "ok", "DWD", c["license"], "directory listing (file names only)")
        _dwd_index["names"] = names
    parts = []
    for n in _dwd_index["names"]:
        m = re.search(rf"_{sid}_(\d{{8}})_(\d{{8}})_hist\.zip$", n)
        if m and m.group(1) <= "20221231" and m.group(2) >= "20220101":
            f = W.fetch(url + n, W.DATA / "dwd" / n, "DWD", c["license"], max_mb, 180)
            if f is None:
                continue
            z = zipfile.ZipFile(f)
            name = next(x for x in z.namelist() if x.startswith("produkt"))
            d = pd.read_csv(io.BytesIO(z.read(name)), sep=";", skipinitialspace=True)
            d.columns = [x.strip() for x in d.columns]
            t = pd.to_datetime(d["MESS_DATUM"].astype(str), format="%Y%m%d%H%M").dt.tz_localize("UTC")
            v = d["RWS_10"].astype(float).where(lambda x: x >= 0)
            parts.append(pd.Series(v.values, index=t))
    if not parts:
        return None
    return pd.concat(parts).sort_index()  # 時刻 = その 10 分の終わり


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(cfg["inventory"], dtype={"id": str})
    s["t"] = pd.to_datetime(s.cam_start_utc, utc=True)
    s["archive"] = ""
    for ar in cfg["image_archives"]:
        m = s.id.astype(int).between(ar["from"], ar["to"])
        s.loc[m, "archive"] = ar["name"]; s.loc[m, "archive_local"] = ar["local"]
    hi = s[(s.oxts_speed_kmh_p50 >= cfg["high_speed_kmh"]) & s.country.isin(cfg["countries"])].copy()
    st = pd.concat([smhi_station_list(cfg["smhi"]), dwd_station_list(cfg["dwd"])], ignore_index=True)
    pairs = []
    for _, r in hi.iterrows():
        src = "SMHI" if r.country == "SE" else "DWD"
        c = st[(st.source == src) & (st.t0 <= r.t) & (st.t1 >= r.t)].copy()
        c["d_km"] = W.dist_km(r.lat, r.lon, c.lat.values, c.lon.values)
        c = c[c.d_km <= cfg["radius_km"]].nsmallest(cfg["max_stations_per_seq"], "d_km")
        for _, x in c.iterrows():
            pairs.append(dict(id=r.id, source=src, station_id=x.station_id, station=x["name"], d_km=round(x.d_km, 1)))
    pairs = pd.DataFrame(pairs)
    print(f"高速のシーケンス (SE・DE) {len(hi)}、観測所 {pairs.station_id.nunique() if len(pairs) else 0}")
    series = {}
    for (src, sid), _ in pairs.groupby(["source", "station_id"]):
        series[(src, sid)] = (smhi_series(cfg["smhi"], sid, cfg["fetch_max_mb_per_file"]) if src == "SMHI"
                              else dwd_series(cfg["dwd"], sid, cfg["fetch_max_mb_per_file"]))
    rc = cfg["rain"]
    rows = []
    for _, p in pairs.iterrows():
        x = series.get((p.source, p.station_id))
        t = hi.loc[hi.id == p.id, "t"].iloc[0]
        if x is None or len(x) == 0:
            rows.append({**p, "now_mm_h": np.nan, "prior_mm": np.nan}); continue
        now = x[(x.index > t - pd.Timedelta(hours=1)) & (x.index <= t + pd.Timedelta(hours=1))]
        prior = x[(x.index > t - pd.Timedelta(hours=rc["wet_prior_h"])) & (x.index <= t + pd.Timedelta(hours=1))]
        # SMHI は 1 時間値。DWD は 10 分値を 1 時間あたりに直す (前後 1 時間の和 / 2)
        now_h = now.max() if p.source == "SMHI" else now.sum() / 2.0
        rows.append({**p, "now_mm_h": round(float(now_h), 2) if len(now) else np.nan,
                     "prior_mm": round(float(prior.sum()), 2) if len(prior) else np.nan, "n_obs": len(prior)})
    m = pd.DataFrame(rows)
    m.to_csv(out / "seq_station_precip.csv", index=False)
    agg = m.groupby("id").agg(n_station=("station_id", "nunique"), now_mm_h_max=("now_mm_h", "max"),
                              prior_mm_max=("prior_mm", "max"), nearest_km=("d_km", "min")).reset_index()
    res = hi[["id", "country", "car", "cam_start_utc", "local_time", "lat", "lon", "oxts_speed_kmh_p50", "oxts_speed_kmh_max",
              "archive", "archive_local"]].merge(agg, on="id", how="left")
    res["raining"] = res.now_mm_h_max >= rc["rain_now_mm_h"]
    res["wet_likely"] = res.raining | (res.prior_mm_max >= rc["wet_mm_3h"])
    res = res.sort_values(["raining", "now_mm_h_max", "prior_mm_max"], ascending=False)
    res.to_csv(out / "rain_candidates.csv", index=False)
    summ = dict(high_speed_SE_DE=int(len(hi)), with_obs=int(res.n_station.notna().sum()),
                raining=int(res.raining.sum()), wet_likely=int(res.wet_likely.sum()),
                raining_local_images=int((res.raining & res.archive_local.astype(bool)).sum()),
                wet_likely_local_images=int((res.wet_likely & res.archive_local.astype(bool)).sum()),
                by_archive=res[res.wet_likely].groupby("archive").size().to_dict(), config=a.config)
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
