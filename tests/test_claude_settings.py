"""Claude Code の共有設定 (.claude/settings.json) と保護対象の一覧 (configs/claude_protection.yaml) の食い違いを調べる。"""

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "report"))

import ai_dev_metrics  # noqa: E402


def _settings() -> dict:
    return json.loads((ROOT / ".claude/settings.json").read_text())


def test_protection_list_matches_settings():
    cfg = yaml.safe_load((ROOT / "configs/claude_protection.yaml").read_text())
    assert ai_dev_metrics.settings_consistency(cfg) == []


def test_sandbox_core_flags():
    sb = _settings()["sandbox"]
    assert sb["enabled"] is True
    assert sb["autoAllowBashIfSandboxed"] is True
    assert sb["allowUnsandboxedCommands"] is False
    assert sb["failIfUnavailable"] is True


def test_no_misanchored_permission_paths():
    """`//~/` は絶対パスとして読まれて効かない (変更前にあった誤り)。`./` はカレントディレクトリ基準になる。"""
    p = _settings()["permissions"]
    for rule in p.get("deny", []) + p.get("ask", []) + p.get("allow", []):
        if rule.startswith(("Read(", "Edit(")):
            assert "//~" not in rule, rule
            assert not rule.split("(", 1)[1].startswith("./"), rule


def test_no_webfetch_allow_rules():
    """WebFetch(domain:...) の許可は Sandbox の通信の許可にも足されるので、共有設定には置かない。"""
    allow = _settings()["permissions"].get("allow", [])
    assert not [r for r in allow if r.startswith("WebFetch(domain:")]


def test_protected_and_writable_do_not_overlap():
    cfg = yaml.safe_load((ROOT / "configs/claude_protection.yaml").read_text())
    prot, writ = set(cfg["protected_write"]), set(cfg["writable_by_design"])
    for w in writ:
        assert not any(w == p or w.startswith(p + "/") for p in prot), w


def test_unused_mcp_servers_are_denied():
    """このプロジェクトでは使わない MCP (2026-11-26 にユーザーが決めた)。"""
    deny = set(_settings()["permissions"]["deny"])
    assert {"mcp__claude_ai_Claude_Docs__*", "mcp__easel__*"} <= deny


def _frontmatter(p: Path) -> dict:
    t = p.read_text(encoding="utf-8")
    assert t.startswith("---\n"), p
    return yaml.safe_load(t.split("---\n", 2)[1])


def test_review_agents_are_read_only():
    """3 つの Subagent には、当初 Bash と編集の道具を渡さない (2026-11-26 のユーザーの方針)。"""
    agents = sorted((ROOT / ".claude/agents").glob("*.md"))
    assert {p.stem for p in agents} >= {"dataset-scout", "physics-reviewer", "evidence-reviewer"}
    for p in agents:
        fm = _frontmatter(p)
        assert fm["name"] == p.stem and fm.get("description")
        tools = {t.strip() for t in str(fm.get("tools", "")).split(",")}
        assert tools and tools.isdisjoint({"Bash", "Edit", "Write", "NotebookEdit", "Agent"}), (p.name, tools)


def test_skills_have_frontmatter():
    for p in (ROOT / ".claude/skills").glob("*/SKILL.md"):
        fm = _frontmatter(p)
        assert fm["name"] == p.parent.name and fm.get("description"), p
