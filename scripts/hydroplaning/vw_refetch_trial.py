#!/usr/bin/env python3
"""試験取得 (2026-12-02、urllib・サイズの照合なし) の 200 件を、配布元の大きさ (HEAD の content-length) と照らし、
違うものを curl で取り直して data/comma_car_segments_vw_refetch/ に置く (元の置き場は保護されているので上書きしない)。

  uv run python scripts/hydroplaning/vw_refetch_trial.py
"""
import csv, hashlib, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd, zstandard
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from near_miss.common.fetchlog import USER_AGENT, append_log, sha256_file  # noqa: E402
from near_miss.io.comma_car_segments import BASE_URL  # noqa: E402

SRC = Path("data/comma_car_segments_vw/segments"); DST = Path("data/comma_car_segments_vw_refetch")
sel = pd.read_csv("data/comma_car_segments_vw/selection.csv")
rows = []
for s in sel.segment.str.rsplit("/", n=1).str[0]:
    url = f"{BASE_URL}/segments/{s}/rlog.zst"
    h = subprocess.run(["curl", "-sIL", "-A", USER_AGENT, url], capture_output=True, text=True).stdout.lower()
    n = [int(l.split(":")[1]) for l in h.splitlines() if l.startswith("content-length")]
    remote = n[-1] if n else -1
    local = (SRC / s / "rlog.zst").stat().st_size
    row = dict(segment=s, local=local, remote=remote, match=local == remote)
    if local != remote:
        out = DST / "segments" / s / "rlog.zst"; out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name("rlog.zst.part")
        r = subprocess.run(["curl", "-sSL", "--fail", "--retry", "3", "-A", USER_AGENT, "-o", str(tmp), url], capture_output=True, text=True)
        ok = r.returncode == 0 and tmp.stat().st_size == remote
        if ok:
            with open(tmp, "rb") as fh:
                rd = zstandard.ZstdDecompressor().stream_reader(fh, read_across_frames=True)
                while rd.read(1 << 22): pass
            tmp.rename(out)
            append_log(DST / "_fetch_log.csv", {"fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "url": url,
                       "path": str(out), "bytes": out.stat().st_size, "sha256": sha256_file(out), "license": "MIT (Hugging Face のデータセットの表記)",
                       "terms_checked": "企業内の研究で利用可 (カタログ commaCarSegments)", "note": "試験取得の途中で切れたファイルの取り直し"})
        row["refetched"] = ok
    rows.append(row)
d = pd.DataFrame(rows); d.to_csv(DST / "trial_size_check.csv", index=False)
print(len(d), "mismatch", int((~d.match).sum()), "refetched", int(d.get("refetched", pd.Series(dtype=bool)).fillna(False).sum()))
