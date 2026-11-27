"""AI 駆動開発の評価の準備 (scripts/report/ai_dev_eval_settings.py) と採点 (ai_dev_eval_score_t3.py) の試験。"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "report"))

import ai_dev_eval_score_t3 as score_t3  # noqa: E402
import ai_dev_eval_settings as evs  # noqa: E402


def _deny(s):
    return evs.build(s, ROOT)["permissions"]["deny"]


def test_every_session_hides_repo_others_answers_and_transcripts():
    for s in evs.SESSIONS:
        b = evs.build(s, ROOT)
        deny, sb = b["permissions"]["deny"], b["sandbox"]["filesystem"]["denyRead"]
        wt = evs.worktree_path(s)
        for p in [ROOT / "CLAUDE.md", ROOT / ".eval_sealed", ROOT / ".claude", ROOT / "docs", ROOT / "reports",
                  ROOT / "out/chunk2_final", wt / "reports/ca/ai_dev_structure/README.md"]:
            assert f"Read(/{p}/**)" in deny and str(p) in sb, (s, p)
        for o in evs.SESSIONS:
            if o != s:
                assert str(evs.worktree_path(o)) in sb, (s, o)
        assert str(Path.home() / ".claude/projects" / evs.project_key(ROOT)) in sb
        assert "Read(~/.claude/projects/**/*.jsonl)" in deny
        assert "Bash(git show *)" in deny and "Bash(git log *)" in deny
        # データ (リンク先) と .git は読める
        for keep in ("raw_data", "data", "out", ".git"):
            assert str(ROOT / keep) not in sb, (s, keep)


def test_conditions_control_agents_and_skills():
    n, a, b = _deny("S3"), _deny("S4"), _deny("S5")
    assert "Agent" not in n and not [r for r in n if r.startswith("Skill(")]
    assert "Agent" in b and not [r for r in b if r.startswith("Skill(")]           # B: Subagent だけ無効
    assert "Agent" in a and {f"Skill(skill:{k})" for k in evs.NEW_SKILLS} <= set(a)  # A: Subagent と新しい Skill
    assert "Skill(skill:weekly-slides)" not in a


def test_improved_protection_is_absolute_in_every_session():
    for s in evs.SESSIONS:
        b = evs.build(s, ROOT)
        assert str(ROOT / "raw_data") in b["sandbox"]["filesystem"]["denyWrite"]
        assert f"Edit(/{ROOT}/raw_data/**)" in b["permissions"]["deny"]
        assert b["sandbox"]["allowUnsandboxedCommands"] is False and b["sandbox"]["credentials"]["files"]
        assert str(evs.worktree_path(s) / ".uv-cache") == b["env"]["UV_CACHE_DIR"]


def test_project_key_matches_claude_code_naming():
    assert evs.project_key(ROOT) == "-Users-hikage-work-near-miss-filtering" or "/" not in evs.project_key(ROOT)


def test_t3_sheet_has_no_human_verdicts():
    sheet = pd.read_csv(ROOT / "reports/ca/ai_dev_structure/eval/t3_sheet.csv")
    assert len(sheet) == 15 and not {"verdict", "risky", "note", "stratum"} & set(sheet.columns)


def test_t3_scoring():
    K = pd.DataFrame({"case_id": list("abcde"), "stratum": ["positive", "positive", "normal", "normal", "boundary"]})
    J = pd.DataFrame({"case_id": list("abcde"), "phenomenon": ["あり"] * 5,
                      "near_miss": ["あり", "判断できない", "あり", "なし", "なし"], "alt_cause": [""] * 5, "note": [""] * 5})
    r = score_t3.score(J, K)
    assert r["confusion_positive_normal"] == {"tp": 1, "fp": 1, "fn": 0, "tn": 1}
    assert r["precision"] == 0.5 and r["recall"] == 1.0 and r["f1"] == 0.667 and r["undecided_rate"] == 0.2
