#!/usr/bin/env python3
"""commaCarSegments の VW MQB 系の試験取得 (ハイドロプレーニング)。

  uv run python scripts/hydroplaning/fetch_vw_segments.py --config configs/hydroplaning/vw_trial.yaml [--dry-run]

database.json (手元) から車種キーごとに、1 台 1 セグメントを乱数で選び、rlog.zst を取る。
取得の記録は <dest>/_fetch_log.csv (fetchlog の列)、選んだ一覧は <dest>/selection.csv。既にあるファイルは取らない。
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import random
import shutil
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml
import zstandard

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from near_miss.common.fetchlog import USER_AGENT, append_log, sha256_file  # noqa: E402
from near_miss.io.comma_car_segments import BASE_URL, DEFAULT_CACHE, SegmentName, load_database  # noqa: E402


def select(db: dict, platforms: dict, seed: int, one_per_dongle: bool, take_all: bool = False) -> list[tuple[str, str]]:
    """車種キーごとに n 件。one_per_dongle なら、車両 (dongle) を巡回して 1 周ごとに 1 件ずつ、別のルートから選ぶ。"""
    rng = random.Random(seed)
    out = []
    for plat, n in platforms.items():
        names = sorted(db[plat])
        if take_all:
            out += [(plat, s) for s in names]
            continue
        if not one_per_dongle:
            rng.shuffle(names)
            out += [(plat, s) for s in names[:n]]
            continue
        routes: dict[str, dict[str, list[str]]] = {}
        for s in names:
            sn = SegmentName.parse(s)
            routes.setdefault(sn.dongle_id, {}).setdefault(sn.route_id, []).append(s)
        queues = {}
        for d, rs in sorted(routes.items()):
            rids = sorted(rs)
            rng.shuffle(rids)
            queues[d] = [rng.choice(rs[r]) for r in rids]   # 1 ルート 1 セグメント
        dongles = sorted(queues)
        rng.shuffle(dongles)
        picked = []
        while len(picked) < n and any(queues[d] for d in dongles):
            for d in dongles:
                if queues[d] and len(picked) < n:
                    picked.append(queues[d].pop(0))
        out += [(plat, s) for s in picked]
    return out


def download(url: str, dest: Path, log: Path, lic: str, terms: str, note: str) -> int:  # 試験取得 (2026-12-02) で使った逐次の版。全量では main の job を使う
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.rename(dest)
    append_log(log, {"fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "url": url,
                     "path": str(dest), "bytes": dest.stat().st_size, "sha256": sha256_file(dest),
                     "license": lic, "terms_checked": terms, "note": note})
    return dest.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    db = load_database(DEFAULT_CACHE)
    sel = select(db, cfg["platforms"], cfg["seed"], cfg["one_per_dongle"], cfg.get("take_all", False))
    dest = Path(cfg["dest"])
    print(f"選んだセグメント {len(sel)}")
    if a.dry_run:
        return
    dest.mkdir(parents=True, exist_ok=True)
    sel_name = "selection.csv" if not cfg.get("take_all") else "selection_full.csv"
    with open(dest / sel_name, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["platform", "segment"]); w.writerows(sel)
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    lock = threading.Lock()
    todo = []
    for plat, s in sel:
        rel = SegmentName.parse(s).rel_path
        out = dest / "segments" / rel
        if not out.exists():
            todo.append((plat, s, rel, out))
    print(f"取る {len(todo)} (既にある {len(sel) - len(todo)})", flush=True)

    def job(item):
        plat, s, rel, out = item
        url = f"{BASE_URL}/segments/{rel.as_posix()}"
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".part")
        # urllib の読み込みはプロキシの下で途中で切れる (2026-12-02 の全量の取得で約 1/4)。curl で取り、zstd を最後まで展開して確かめる
        r = subprocess.run(["curl", "-sSL", "--fail", "--retry", "3", "--max-time", "300", "-A", USER_AGENT, "-o", str(tmp), url],
                           capture_output=True, text=True)
        if r.returncode != 0:
            tmp.unlink(missing_ok=True); raise IOError(f"curl {r.returncode} {r.stderr.strip()[:100]}")
        try:
            with open(tmp, "rb") as fh:
                rd = zstandard.ZstdDecompressor().stream_reader(fh, read_across_frames=True)
                while rd.read(1 << 22):
                    pass
        except Exception as e:
            tmp.unlink(); raise IOError(f"zstd {e!r}"[:120])
        tmp.rename(out)
        with lock:
            append_log(dest / "_fetch_log.csv", {"fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "url": url,
                       "path": str(out), "bytes": out.stat().st_size, "sha256": sha256_file(out),
                       "license": cfg["license"], "terms_checked": cfg["terms_checked"], "note": plat})
        return out.stat().st_size

    total, fail, done = 0, [], 0
    with ThreadPoolExecutor(max_workers=cfg.get("workers", 1)) as ex:
        futs = {ex.submit(job, it): it for it in todo}
        for fu in as_completed(futs):
            plat, s = futs[fu][:2]
            try:
                total += fu.result()
            except Exception as e:  # 取れなかったものは記録して続ける
                fail.append((plat, s, repr(e)[:200]))
            done += 1
            if done % 200 == 0:
                print(f"  {done}/{len(todo)}  {total / 1e9:.2f} GB  失敗 {len(fail)}", flush=True)
    if fail:
        with open(dest / "_fetch_failed.csv", "w", newline="") as f:
            csv.writer(f).writerows([("platform", "segment", "error")] + fail)
    print(f"取得 {total / 1e9:.2f} GB、失敗 {len(fail)}")


if __name__ == "__main__":
    main()
