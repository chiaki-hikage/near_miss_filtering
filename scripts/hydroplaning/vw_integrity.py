#!/usr/bin/env python3
"""VW の取得の検査: 全 rlog.zst を最後まで展開し、capnp のメッセージの区切りをたどって末尾の欠けを数える。

  uv run python scripts/hydroplaning/vw_integrity.py --out out/hydroplaning/<run>

出力: files.csv (ファイルごとの大きさ・展開後の大きさ・完全なメッセージの数・末尾で捨てる byte・展開の失敗)、summary.json。
収録時間 (メッセージの時刻) は capnp を読む候補の抽出の工程で数える (ここでは数えない)。
"""
from __future__ import annotations
import argparse, json, struct, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, zstandard

SEG = Path("data/comma_car_segments_vw/segments")


def walk(raw: bytes):
    off, n, k = 0, len(raw), 0
    while off + 4 <= n:
        nseg = struct.unpack_from("<I", raw, off)[0] + 1
        hdr = 4 + 4 * nseg; hdr += (8 - hdr % 8) % 8
        if off + hdr > n: break
        size = sum(struct.unpack_from(f"<{nseg}I", raw, off + 4)) * 8
        if off + hdr + size > n: break
        off += hdr + size; k += 1
    return k, n - off


def check(f: Path):
    row = dict(segment="/".join(f.parts[-4:-1]), zst_bytes=f.stat().st_size)
    try:
        with open(f, "rb") as fh:
            raw = zstandard.ZstdDecompressor().stream_reader(fh, read_across_frames=True).read()
        k, tail = walk(raw)
        row.update(raw_bytes=len(raw), messages=k, tail_dropped_bytes=tail)
    except Exception as e:
        row["error"] = repr(e)[:120]
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out)
    if out.exists(): raise SystemExit(f"{out} が既にある")
    out.mkdir(parents=True)
    files = sorted(SEG.glob("*/*/*/rlog.zst"))
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(check, files))
    d = pd.DataFrame(rows)
    sel = pd.read_csv("data/comma_car_segments_vw/selection_full.csv")
    d = d.merge(sel.assign(segment=sel.segment.str.rsplit("/", n=1).str[0]), on="segment", how="left")
    d.to_csv(out / "files.csv", index=False)
    ok = d[d.get("error").isna()] if "error" in d else d
    summ = dict(files=len(d), expected=len(sel), errors=int(d["error"].notna().sum()) if "error" in d else 0,
                zst_gb=round(d.zst_bytes.sum() / 1e9, 2), raw_gb=round(ok.raw_bytes.sum() / 1e9, 2),
                tail_truncated=int((ok.tail_dropped_bytes > 0).sum()),
                tail_dropped_frac_of_raw=dict(median=float((ok.tail_dropped_bytes / ok.raw_bytes)[ok.tail_dropped_bytes > 0].median()),
                                              max=float((ok.tail_dropped_bytes / ok.raw_bytes).max())),
                by_platform=d.groupby("platform").size().to_dict())
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
