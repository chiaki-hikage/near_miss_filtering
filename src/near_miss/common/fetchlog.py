"""公開データの取得と、取得の記録 (`_fetch_log.csv`)。

    from near_miss.common.fetchlog import fetch
    fetch("https://zenodo.org/.../file.csv", "data/brake/ncst_hdv_brake/file.csv",
          license="CC0-1.0", terms_checked="企業内の研究で利用可 (CC0)。2026-11-18 に配布元で確認")

- 取得の前に、配布元と利用条件を確かめる (CLAUDE.md)。`license` と `terms_checked` は必須
- UA は汎用の `near-miss-research-script/0.1`。ユーザーを特定できる情報は送らない
- 認証が要るもの・トレント・Dropbox はこの関数で取らない (ユーザーが別のターミナルで取る)
- 取得した後は、保護の一覧に足す (`docs/claude_code_settings.md` §4.1)
"""

from __future__ import annotations

import csv
import hashlib
import shutil
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

USER_AGENT = "near-miss-research-script/0.1"
LOG_NAME = "_fetch_log.csv"
LOG_COLS = ["fetched_at_utc", "url", "path", "bytes", "sha256", "license", "terms_checked", "note"]
REFUSED_HOSTS = ("dropbox.com", "dropboxusercontent.com")


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def append_log(log_path: str | Path, row: dict) -> None:
    log_path = Path(log_path)
    new = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_COLS})


def fetch(url: str, dest: str | Path, license: str, terms_checked: str, note: str = "", timeout: float = 120) -> dict:
    """url を dest に保存し、同じフォルダの `_fetch_log.csv` に 1 行足す。dest が既にあれば取らずにエラー。"""
    if not license or not terms_checked:
        raise ValueError("license と terms_checked (利用条件を確かめた記録) は必須")
    host = urllib.request.urlparse(url).hostname or ""
    if any(host == h or host.endswith("." + h) for h in REFUSED_HOSTS):
        raise ValueError(f"この取得元はユーザーが別のターミナルで扱う: {host}")
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.rename(dest)
    row = {"fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "url": url, "path": str(dest),
           "bytes": dest.stat().st_size, "sha256": sha256_file(dest), "license": license,
           "terms_checked": terms_checked, "note": note}
    append_log(dest.parent / LOG_NAME, row)
    return row
