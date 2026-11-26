"""src/near_miss/common/ (runlog・risk・fetchlog・media) の試験。"""

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

from near_miss.common import fetchlog, risk, runlog  # noqa: E402


# --- runlog ---
def test_new_run_dir_numbers_and_refuses_overwrite(tmp_path):
    (tmp_path / "20261101_r3_old").mkdir()
    (tmp_path / "notes").mkdir()
    p = runlog.new_run_dir(tmp_path, "probe", date="20261126")
    assert p.name == "20261126_r4_probe"
    with pytest.raises(FileExistsError):
        runlog.new_run_dir(tmp_path, "probe", run_id="20261126_r4_probe")
    with pytest.raises(ValueError):
        runlog.new_run_dir(tmp_path, "bad name")


def test_write_summary_records_conditions_and_refuses_overwrite(tmp_path):
    s = runlog.write_summary(tmp_path, {"n": 3}, config={"thr": 1.5}, inputs=["a.csv"])
    d = json.loads(s.read_text())
    assert d["results"] == {"n": 3} and d["config"] == {"thr": 1.5} and d["inputs"] == ["a.csv"]
    assert len(d["config_hash"]) == 10
    with pytest.raises(FileExistsError):
        runlog.write_summary(tmp_path, {"n": 4})


# --- risk ---
def test_scale_clips_and_keeps_nan():
    assert np.allclose(risk.scale([-1, 0, 5, 10, 20], 0, 10), [0, 0, 0.5, 1, 1])
    assert np.allclose(risk.scale([0, 5, 10], 10, 0), [1, 0.5, 0])   # 小さいほど 1
    assert np.isnan(risk.scale([np.nan], 0, 1)[0])


def test_combine_refuses_partial_components():
    s = risk.combine({"a": [1.0, 0.5, np.nan], "b": [0.0, 0.5, 1.0]}, {"a": 0.75, "b": 0.25})
    assert np.allclose(s[:2], [75, 50]) and np.isnan(s[2])
    assert list(risk.rank(s, 60, 30)) == ["High", "Medium", ""]


def test_matches_existing_fade_risk_index():
    """既存の scripts/brake/fade_risk_index.py の score と同じ値になること (NCST の 3 成分)。"""
    sys.path.insert(0, str(ROOT / "scripts" / "brake"))
    sys.path.insert(0, str(ROOT / "scripts"))
    fri = pytest.importorskip("fade_risk_index")
    cfg = yaml.safe_load((ROOT / "configs/brake/fade_risk_index.yaml").read_text())
    rng = np.random.default_rng(0)
    D = pd.DataFrame({c: rng.uniform(0, 1, 50) for c in fri.COMP})
    D.loc[3, "downhill"] = np.nan
    avail = cfg["available"]["ncst"]
    old = fri.score(D, cfg, avail)
    C = cfg["components"]
    new = risk.combine({c: D[c].to_numpy() for c in avail}, {c: C[c]["weight"] for c in avail})
    assert np.allclose(old.score.to_numpy(), new, equal_nan=True)
    ok = np.isfinite(new)
    assert list(old["rank"][ok]) == list(risk.rank(new, cfg["rank"]["high"], cfg["rank"]["medium"])[ok])


# --- fetchlog ---
def test_fetch_local_file_records_log(tmp_path):
    src = tmp_path / "src.txt"
    src.write_text("hello")
    dest = tmp_path / "data" / "x.txt"
    row = fetchlog.fetch(src.as_uri(), dest, license="CC0-1.0", terms_checked="試験")
    assert dest.read_text() == "hello" and row["sha256"] == fetchlog.sha256_file(src)
    rows = list(csv.DictReader(open(dest.parent / fetchlog.LOG_NAME, encoding="utf-8")))
    assert rows[0]["license"] == "CC0-1.0" and rows[0]["bytes"] == "5"
    with pytest.raises(FileExistsError):
        fetchlog.fetch(src.as_uri(), dest, license="CC0-1.0", terms_checked="試験")


def test_fetch_refuses_without_terms_or_dropbox(tmp_path):
    with pytest.raises(ValueError):
        fetchlog.fetch("https://example.org/a", tmp_path / "a", license="", terms_checked="")
    with pytest.raises(ValueError):
        fetchlog.fetch("https://www.dropbox.com/s/xxx", tmp_path / "b", license="?", terms_checked="?")


# --- media ---
@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg が無い")
def test_figure_video_and_encode_to_size(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from near_miss.common import media

    fig, ax = plt.subplots(figsize=(3.2, 2.4), dpi=100)
    line, = ax.plot([0, 1], [0, 0])
    with media.FigureVideoWriter(fig, tmp_path / "v.mp4", fps=10) as w:
        for k in range(20):
            line.set_ydata([0, k / 20]); w.add()
    plt.close(fig)
    assert w.n == 20 and abs(media.duration_s(tmp_path / "v.mp4") - 2.0) < 0.2
    cmds = media.encode_to_size(tmp_path / "v.mp4", tmp_path / "small.mp4", target_bytes=30_000, preset="fast")
    assert (tmp_path / "small.mp4").stat().st_size < 30_000 * 1.3 and len(cmds) == 2
