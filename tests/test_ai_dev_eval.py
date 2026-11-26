"""AI 駆動開発の評価の設定 (scripts/report/ai_dev_eval_settings.py) と採点 (ai_dev_eval_score_t3.py) の試験。"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "report"))

import ai_dev_eval_score_t3 as score_t3  # noqa: E402
import ai_dev_eval_settings as evs  # noqa: E402


def test_all_conditions_hide_answers_and_labels():
    for c in "NAO":
        s = evs.build(c, ROOT, None)
        deny = s["permissions"]["deny"]
        for p in (".eval_sealed", "reports/ca/ai_dev_structure/README.md", "out/chunk2_final", "out/l1_l3/c2k19"):
            assert f"Read(/{ROOT / p}/**)" in deny and str(ROOT / p) in s["sandbox"]["filesystem"]["denyRead"], (c, p)
        assert "Read(~/.claude/projects/**/*.jsonl)" in deny


def test_condition_A_disables_only_new_agents_and_skills():
    deny = evs.build("A", ROOT, None)["permissions"]["deny"]
    assert {f"Agent({a})" for a in evs.NEW_AGENTS} <= set(deny)
    assert {f"Skill(skill:{k})" for k in evs.NEW_SKILLS} <= set(deny)
    assert "Skill(skill:weekly-slides)" not in deny


def test_condition_O_carries_improved_protection_as_absolute_paths():
    s = evs.build("O", ROOT, None)
    assert str(ROOT / "raw_data") in s["sandbox"]["filesystem"]["denyWrite"]
    assert f"Edit(/{ROOT}/raw_data/**)" in s["permissions"]["deny"]
    assert s["sandbox"]["allowUnsandboxedCommands"] is False and s["sandbox"]["credentials"]["files"]
    assert not [r for r in s["permissions"]["deny"] if r.startswith(("Read(/", "Edit(/")) and not r.startswith(("Read(//", "Edit(//"))]


def test_t3_sheet_has_no_human_verdicts():
    sheet = pd.read_csv(ROOT / "reports/ca/ai_dev_structure/eval/t3_sheet.csv")
    assert len(sheet) == 15 and not {"verdict", "risky", "note", "stratum"} & set(sheet.columns)


def test_t3_scoring():
    K = pd.DataFrame({"case_id": ["a", "b", "c", "d", "e"], "stratum": ["positive", "positive", "normal", "normal", "boundary"]})
    J = pd.DataFrame({"case_id": list("abcde"), "phenomenon": ["あり"] * 5,
                      "near_miss": ["あり", "判断できない", "あり", "なし", "なし"], "alt_cause": [""] * 5, "note": [""] * 5})
    r = score_t3.score(J, K)
    assert r["confusion_positive_normal"] == {"tp": 1, "fp": 1, "fn": 0, "tn": 1}
    assert r["precision"] == 0.5 and r["recall"] == 1.0 and r["undecided_rate"] == 0.2


def test_settings_output_refused_inside_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--condition", "N", "--out", str(ROOT / "eval_N.json")])
    with pytest.raises(SystemExit):
        evs.main()
    assert not (ROOT / "eval_N.json").exists()
