#!/usr/bin/env python3
"""IEM (Iowa Environmental Mesonet) の ASOS/METAR を観測所・期間・変数を指定して取る。

  uv run python scripts/fetch/fetch_iem_metar.py --config configs/hydroplaning/comma2k19_precip.yaml

送るのは観測所・期間・変数だけ (解析の結果は送らない)。保存先に metar.csv と _fetch_log.csv (sha256・取得元・日時・利用条件) を置く。
既にファイルがあれば止める (上書きしない)。
"""
import argparse, csv, datetime as dt, hashlib, urllib.parse, urllib.request
from pathlib import Path
import yaml

UA = "near-miss-research-script/0.1"
TERMS = "IEM の ASOS/METAR (NWS・FAA の観測の再配布)。IEM は自由に使えるとしている (公開の気象観測)。横風の検討と同じ配布元"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
    c = yaml.safe_load(open(a.config))["fetch"]
    out = Path(c["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    dst = out / "metar.csv"
    if dst.exists():
        raise SystemExit(f"既にある: {dst}")
    s, e = dt.date.fromisoformat(str(c["start"])), dt.date.fromisoformat(str(c["end"]))
    q = [("station", st) for st in c["stations"]] + [("data", v) for v in c["vars"]] + [
        ("year1", s.year), ("month1", s.month), ("day1", s.day), ("year2", e.year), ("month2", e.month), ("day2", e.day),
        ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "yes"), ("missing", "M"), ("trace", "T"), ("direct", "no")]
    url = c["url"] + "?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    body = urllib.request.urlopen(req, timeout=300).read()
    dst.write_bytes(body)
    sha = hashlib.sha256(body).hexdigest()
    with open(out / "_fetch_log.csv", "a", newline="") as fh:
        w = csv.writer(fh)
        if fh.tell() == 0:
            w.writerow(["file", "sha256", "bytes", "source_url", "fetched_at_utc", "terms"])
        w.writerow([dst.name, sha, len(body), url, dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), TERMS])
    print(dst, len(body), sha)


if __name__ == "__main__":
    main()
