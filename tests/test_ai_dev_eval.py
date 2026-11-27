"""AI 駆動開発の評価の準備 (scripts/report/ai_dev_eval_settings.py) と採点 (ai_dev_eval_score_t3.py) の試験。"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "report"))

import ai_dev_eval_score_t3 as score_t3  # noqa: E402
import ai_dev_eval_trace as trace  # noqa: E402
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


def _a(t, mid, usage, tools=(), model="claude-opus-5-5"):
    content = [{"type": "tool_use", "id": f"{mid}{i}", "name": n, "input": inp} for i, (n, inp) in enumerate(tools)]
    return {"type": "assistant", "timestamp": t, "message": {"id": mid, "model": model, "usage": usage, "content": content}}


def test_trace_splits_tasks_dedups_usage_and_prices(tmp_path):
    import json
    u = {"input_tokens": 10, "cache_read_input_tokens": 1_000_000, "output_tokens": 1000,
         "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0}}
    rows = [
        {"type": "user", "timestamp": "2026-01-01T00:00:00Z", "message": {"content": "最初の依頼"}},
        _a("2026-01-01T00:00:10Z", "m1", u, [("Read", {"file_path": str(tmp_path / "docs/phenomena/README.md")})]),
        _a("2026-01-01T00:00:11Z", "m1", u),   # 同じ応答の 2 行目 (数えない)
        {"type": "user", "timestamp": "2026-01-01T00:01:00Z",
         "message": {"content": [{"type": "text", "text": "<pasted_content id=\"x\">次の依頼</pasted_content id=\"x\">"}]}},
        _a("2026-01-01T00:02:00Z", "m2", u, [("Bash", {"command": "cat configs/datasets/catalog.yaml"})]),
    ]
    f = tmp_path / "s.jsonl"
    f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    prices = {"claude-opus-5-5": {"input": 4, "cache_write_5m": 5, "cache_write_1h": 8, "cache_read": 0.2, "output": 20}}
    res = trace.trace(f, tmp_path, prices)
    t1, t2 = res["tasks"]
    assert t2["task"] == "次の依頼"                       # 貼り付けた依頼も区切りになる
    assert t1["main"]["api_responses"] == 1 and t1["main"]["tokens"]["cache_read"] == 1_000_000
    assert abs(t1["main"]["cost_usd_estimate"] - (10 * 4 + 1e6 * 0.2 + 1000 * 20) / 1e6) < 1e-4   # 4 桁に丸めて出す
    assert "索引 (docs/phenomena/README.md)" in t1["main"]["structure_refs"]
    assert "カタログ (configs/datasets/catalog.yaml)" in t2["main"]["structure_refs"]
    assert t1["work_minutes"] == 0.2


def test_memory_is_per_worktree_and_mode_is_fixed():
    for s in evs.SESSIONS:
        b = evs.build(s, ROOT)
        wt = evs.worktree_path(s)
        assert b["autoMemoryDirectory"] == str(Path.home() / ".claude/projects" / evs.project_key(wt) / "memory")
        assert evs.project_key(ROOT) not in b["autoMemoryDirectory"]      # 元のリポジトリの memory を共有しない
        assert b["permissions"]["defaultMode"] == "default" and b["permissions"]["disableAutoMode"] == "disable"


def test_collect_copies_no_condition_fields():
    m = {"session": "S2", "condition": "O", "ref": "a7c023c", "commit": "x", "worktree": "/w", "created_at": "t",
         "settings_sha256": "h", "memory_dir": "/m", "memory_copied": ["a.md"], "model": "claude-opus-5-5",
         "claude_version": "2.1", "materials_sha256": {"tasks.md": "h"}, "permission_mode": "default"}
    pub = evs.public_manifest(m)
    assert set(pub) == {"model", "claude_version", "materials_sha256", "permission_mode"}
