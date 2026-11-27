"""既存の機能が劣化していないかの確認 (回帰の確認)。代表の固定データで出力を作り直し、基準と比べる。

    uv run python scripts/validate/regression_check.py                 # 全部 (数分)
    uv run python scripts/validate/regression_check.py --only crosswind fade
    uv run python scripts/validate/regression_check.py --update-snapshot can_slip   # 基準を作り直す (意図した変更のときだけ)

確認するもの (基準は、既存の out/ の結果か、tests/data/regression/ の要約):
- can_l3:    CAN パイプラインの急挙動 (L3)。comma2k19 Chunk_1 の先頭 40 セグメントで検出し、候補・イベントの表を tests/data/regression/ の要約と比べる
- slip:      スリップ (横滑り角の 2 段の枝)。commaCarSegments RAV4 TSS2 の先頭 40 走行を逐次で流し、候補の要約を比べる (約 20 s)
- crosswind: 横風の候補の順位づけ (scripts/crosswind/xwind_search/rank.py)。入力を写した一時フォルダで流し、out/crosswind/xwind_search/ と比べる
- vibration: 異常振動の候補の評価 (scripts/vibration/rank_near_miss_vibration.py、画像なし)。out/vibration/near_miss/ と比べる
- fade:      フェードのリスク指標 (scripts/brake/fade_risk_index.py)。out/brake_fade/20261119_r31_fade_risk_index/ と比べる
あわせて、基準のコミット (--ref、既定は改善前の a7c023c) から、既存のコード・設定が変わっていないか (追加だけか) を git で確かめる。

既存の pytest と合わせて使う: `uv run --extra dev pytest -q` (test_near_miss_canonical.py が統一形式の再出力を基準の ID と比べる)。
元データ・out/ は読むだけ。出力は一時フォルダに書く。入力が無い環境では、その確認を skip にする。
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SNAP = ROOT / "tests/data/regression"
PY = sys.executable
CODE = ROOT   # 実行するコードの置き場所 (--code-root で、改善前のコードの写しなどに替える。基準と入力は ROOT から読む)


def run(cmd: list[str], cwd: Path | None = None, timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd or CODE, capture_output=True, text=True, timeout=timeout)


def compare_files(new: Path, base: Path) -> dict:
    if not base.exists():
        return {"file": base.name, "status": "skip", "reason": "基準が無い"}
    if not new.exists():
        return {"file": base.name, "status": "fail", "reason": "出力が無い"}
    same = filecmp.cmp(new, base, shallow=False)
    return {"file": base.name, "status": "pass" if same else "fail", "reason": "" if same else "内容が違う"}


def check_slip(tmp: Path, update: bool) -> dict:
    code = r"""
import json, sys, hashlib
sys.path.insert(0, "src"); sys.path.insert(0, "tests")
from test_portability import _cached_drives
from near_miss.config import DEFAULT_DETECTION, DEFAULT_VEHICLE_DIR, find_vehicle_config_for_platform, load_vehicle_configs, load_yaml
from near_miss.parallel import DATASET_CAR_SEGMENTS, map_drives
tasks = _cached_drives(40)
if not tasks:
    print(json.dumps({"skip": "commaCarSegments のキャッシュが無い"})); raise SystemExit
cfg = load_yaml(DEFAULT_DETECTION)
veh = find_vehicle_config_for_platform("TOYOTA_RAV4_TSS2", load_vehicle_configs(DEFAULT_VEHICLE_DIR))
out = list(map_drives(tasks, cfg, veh, DATASET_CAR_SEGMENTS, workers=1))
cands = [repr(c) for o in out for b in o.blocks for c in b.candidates]
print(json.dumps({"drives": [o.drive_id for o in out], "counts": [o.counts for o in out],
                  "n_candidates": len(cands), "candidates_sha256": hashlib.sha256("\n".join(cands).encode()).hexdigest()}, default=str))
"""
    r = run([PY, "-c", code])
    if r.returncode != 0:
        return {"status": "fail", "reason": r.stderr[-400:]}
    got = json.loads(r.stdout.strip().splitlines()[-1])
    if "skip" in got:
        return {"status": "skip", "reason": got["skip"]}
    snap = SNAP / "slip_ccs40.json"
    if update or not snap.exists():
        SNAP.mkdir(parents=True, exist_ok=True)
        snap.write_text(json.dumps(got, ensure_ascii=False, indent=1) + "\n")
        return {"status": "snapshot_written", "n_candidates": got["n_candidates"]}
    base = json.loads(snap.read_text())
    same = base == got
    return {"status": "pass" if same else "fail", "n_candidates": got["n_candidates"],
            "reason": "" if same else f"基準 {base['n_candidates']} 件 / 今回 {got['n_candidates']} 件、要約のハッシュが違う"}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_can_l3(tmp: Path, update: bool) -> dict:
    root = ROOT / "raw_data/Chunk_1"
    if not root.exists():
        return {"status": "skip", "reason": "comma2k19 Chunk_1 が無い"}
    o = tmp / "l3"
    r = run([PY, "scripts/detect/run_detection.py", str(root), "--limit-segments", "40", "--out", str(o), "--top", "0"])
    if r.returncode != 0:
        return {"status": "fail", "reason": r.stderr[-400:]}
    meta = json.loads((o / "run_meta.json").read_text())
    got = {"candidates_sha256": sha256(o / "candidates.csv"), "events_sha256": sha256(o / "events.csv"),
           "n_candidates": sum(1 for _ in open(o / "candidates.csv")) - 1, "n_events": sum(1 for _ in open(o / "events.csv")) - 1,
           "config_hash": meta.get("config_hash")}
    snap = SNAP / "can_l3_chunk1_40seg.json"
    if update or not snap.exists():
        SNAP.mkdir(parents=True, exist_ok=True)
        snap.write_text(json.dumps(got, ensure_ascii=False, indent=1) + "\n")
        return {"status": "snapshot_written", **got}
    base = json.loads(snap.read_text())
    same = base == got
    return {"status": "pass" if same else "fail", "n_candidates": got["n_candidates"], "n_events": got["n_events"],
            "reason": "" if same else f"基準 {base} / 今回 {got}"}


def check_crosswind(tmp: Path, update: bool) -> dict:
    src = ROOT / "out/crosswind/xwind_search"
    need = ["feat_rav4.csv.gz", "feat_civic.csv.gz", "cands_rav4.csv", "cands_civic.csv"]
    if not all((src / n).exists() for n in need):
        return {"status": "skip", "reason": "入力が無い"}
    w = tmp / "xwind"
    w.mkdir()
    for n in need:
        shutil.copy2(src / n, w / n)
    r = run([PY, "scripts/crosswind/xwind_search/rank.py", str(w)])
    if r.returncode != 0:
        return {"status": "fail", "reason": r.stderr[-400:]}
    files = [compare_files(w / n, src / n) for n in ("cands_ranked.csv", "rates.csv")]
    return {"status": "fail" if any(f["status"] == "fail" for f in files) else "pass", "files": files}


def check_vibration(tmp: Path, update: bool) -> dict:
    base = ROOT / "out/vibration/near_miss"
    roots = [ROOT / "raw_data/Chunk_1", ROOT / "raw_data/Chunk_2"]
    if not base.exists() or not all(p.exists() for p in roots):
        return {"status": "skip", "reason": "入力か基準が無い"}
    o = tmp / "vib"
    r = run([PY, "scripts/vibration/rank_near_miss_vibration.py", *map(str, roots), "--out", str(o)])
    if r.returncode != 0:
        return {"status": "fail", "reason": r.stderr[-400:]}
    files = [compare_files(o / n, base / n) for n in ("near_miss_vibration_events.csv", "near_miss_vibration_sites.csv",
                                                      "near_miss_vibration_top20.csv")]
    return {"status": "fail" if any(f["status"] == "fail" for f in files) else "pass", "files": files}


def check_fade(tmp: Path, update: bool) -> dict:
    base = ROOT / "out/brake_fade/20261119_r31_fade_risk_index"
    if not base.exists():
        return {"status": "skip", "reason": "基準が無い"}
    code = f"""
import sys; from pathlib import Path
sys.path.insert(0, "scripts/brake"); sys.path.insert(0, "scripts")
import fade_risk_index as f
f.OUT = Path({str(tmp)!r})
sys.argv = ["fade_risk_index.py", "--run-id", "fade"]
raise SystemExit(f.main())
"""
    r = run([PY, "-c", code])
    if r.returncode != 0:
        return {"status": "fail", "reason": r.stderr[-400:]}
    files = [compare_files(tmp / "fade" / n, base / n) for n in ("ncst_fwy_score.csv", "udacity_hmb2_score.csv",
                                                                 "comma2k19_rav4_event_score.csv", "top_scenes.csv")]
    return {"status": "fail" if any(f["status"] == "fail" for f in files) else "pass", "files": files}


def changed_existing_code(ref: str) -> dict:
    """ref から、既存のファイル (src・scripts・configs) が変わったか。追加 (A) は除き、変更 (M)・削除 (D)・移動 (R) を出す。"""
    r = run(["git", "diff", "--name-status", ref, "--", "src", "scripts", "configs"], cwd=ROOT)
    if r.returncode != 0:
        return {"status": "skip", "reason": r.stderr.strip()[-200:]}
    rows = [ln.split("\t") for ln in r.stdout.splitlines() if ln]
    changed = [row for row in rows if not row[0].startswith("A")]
    return {"status": "pass" if not changed else "review", "ref": ref, "added": sum(row[0].startswith("A") for row in rows),
            "changed": ["\t".join(row) for row in changed]}


CHECKS = {"can_l3": check_can_l3, "slip": check_slip, "crosswind": check_crosswind, "vibration": check_vibration, "fade": check_fade}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(CHECKS))
    ap.add_argument("--update-snapshot", nargs="*", choices=list(CHECKS), default=[])
    ap.add_argument("--ref", default="a7c023c", help="既存のコードが変わっていないかを比べる基準のコミット")
    ap.add_argument("--out", type=Path, help="結果の JSON (無ければ標準出力)")
    ap.add_argument("--code-root", type=Path, help="この木のコードで流す (raw_data・data・out へのリンクを置いておく)。基準は書き換えない")
    a = ap.parse_args()
    global CODE
    if a.code_root:
        CODE = a.code_root.resolve()
        if a.update_snapshot:
            raise SystemExit("--code-root と --update-snapshot は一緒に使わない")
    res = {"code_vs_ref": changed_existing_code(a.ref)}
    with tempfile.TemporaryDirectory() as td:
        for name in a.only or CHECKS:
            sub = Path(td) / name
            sub.mkdir()
            try:
                res[name] = CHECKS[name](sub, name in a.update_snapshot)
            except subprocess.TimeoutExpired:
                res[name] = {"status": "fail", "reason": "時間切れ"}
    res["failed"] = [k for k, v in res.items() if isinstance(v, dict) and v.get("status") == "fail"]
    txt = json.dumps(res, ensure_ascii=False, indent=1)
    if a.out:
        if a.out.exists():
            print(f"既にあります (上書きしません): {a.out}", file=sys.stderr)
            return 1
        a.out.write_text(txt + "\n")
    print(txt)
    return 1 if res["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
