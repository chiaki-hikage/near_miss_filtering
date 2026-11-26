"""AI 駆動開発の構成変更 (Agent・Skill・Sandbox) の前後比較のための測定。

3 つのサブコマンド。どれも元データ・認証情報の中身は読まない。
    uv run python scripts/report/ai_dev_metrics.py static  --out reports/ca/ai_dev_structure/metrics/static_<label>.json
    uv run python scripts/report/ai_dev_metrics.py probe   --out reports/ca/ai_dev_structure/metrics/probe_<label>.json
    uv run python scripts/report/ai_dev_metrics.py session --transcript <jsonl> [--since ISO] [--until ISO] --out ...

- static: 毎回読み込まれる文脈 (CLAUDE.md・MEMORY.md・Skill/Agent の説明)、必要なときに読む文書、構成と重複の数
- probe: Bash (Sandbox) 経由の保護の確認。保護対象には新しい名前の空ファイルを作れるか (作れたらすぐ消す)、
  既存ファイルは追記モードで開けるか (何も書かない) を試す。認証情報は 1 バイト読めるかだけを見て、中身は出さない。
  Read・Edit・Write ツール経由の確認はスクリプトからはできないので、README の手順で行う
- session: Claude Code の会話記録 (jsonl) から、トークン・ユーザーの発言数・ツール呼び出し数・要約 (compaction) の回数

トークン数の「推定」は文字数からの目安 (ASCII 4 文字 ≒ 1、それ以外 1.5 文字 ≒ 1)。実測ではない。
保護対象と、設計上書き込みを許す場所は configs/claude_protection.yaml。
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def est_tokens(text: str) -> int:
    a = sum(1 for ch in text if ord(ch) < 128)
    return int(a / 4 + (len(text) - a) / 1.5)


def text_stats(p: Path) -> dict:
    if not p.exists():
        return {"path": str(p), "exists": False}
    t = p.read_text(encoding="utf-8", errors="replace")
    shown = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p).replace(str(Path.home()), "~", 1)
    return {"path": shown, "exists": True,
            "lines": t.count("\n"), "chars": len(t), "est_tokens": est_tokens(t)}


def frontmatter_description(p: Path) -> str:
    t = p.read_text(encoding="utf-8", errors="replace")
    m = re.match(r"^---\n(.*?)\n---", t, re.S)
    if not m:
        return ""
    try:
        return str((yaml.safe_load(m.group(1)) or {}).get("description", ""))
    except yaml.YAMLError:
        return ""


def grep_files(pattern: str, roots: list[str]) -> dict:
    rx = re.compile(pattern)
    hits = collections.Counter()
    for r in roots:
        for p in (ROOT / r).rglob("*.py"):
            try:
                if rx.search(p.read_text(encoding="utf-8", errors="replace")):
                    hits[str(p.parent.relative_to(ROOT))] += 1
            except OSError:
                pass
    return {"files": sum(hits.values()), "folders": len(hits)}


def cmd_static(a) -> dict:
    mem_dir = Path(a.memory_dir).expanduser()
    skills = sorted((ROOT / ".claude/skills").glob("*/SKILL.md"))
    agents = sorted((ROOT / ".claude/agents").glob("*.md"))
    always = {
        "CLAUDE.md": text_stats(ROOT / "CLAUDE.md"),
        "MEMORY.md": text_stats(mem_dir / "MEMORY.md"),
        "skill_descriptions": {s.parent.name: est_tokens(frontmatter_description(s)) for s in skills},
        "agent_descriptions": {s.stem: est_tokens(frontmatter_description(s)) for s in agents},
    }
    always["est_tokens_total"] = (always["CLAUDE.md"].get("est_tokens", 0) + always["MEMORY.md"].get("est_tokens", 0)
                                  + sum(always["skill_descriptions"].values()) + sum(always["agent_descriptions"].values()))
    session_start = {p: text_stats(ROOT / p) for p in ("claude-progress.md", "docs/roadmap.md")}
    on_demand = {"skills": {s.parent.name: text_stats(s) for s in skills}, "agents": {s.stem: text_stats(s) for s in agents}}
    mem_files = [p for p in mem_dir.glob("*.md") if p.name != "MEMORY.md"]
    docs = sorted((ROOT / "docs").rglob("*.md"))
    prefix = collections.Counter(p.name.split("_")[0].removesuffix(".md") for p in (ROOT / "docs").glob("*.md"))
    dup = {name: grep_files(pat, ["scripts", "src"]) for name, pat in {
        "ffmpeg": r"ffmpeg", "summary_json_writer": r"summary\.json", "yaml_safe_load_direct": r"yaml\.safe_load",
        "near_miss_config": r"near_miss\.config", "fetch_log_or_sha256": r"fetch_log|sha256"}.items()}
    py = list((ROOT / "scripts").rglob("*.py")) + list((ROOT / "src").rglob("*.py"))
    return {
        "always_loaded": always,
        "read_at_session_start": session_start,
        "on_demand": on_demand,
        "memory": {"files": len(mem_files), "chars": sum(len(p.read_text(encoding="utf-8")) for p in mem_files)},
        "docs": {"files": len(docs), "chars": sum(len(p.read_text(encoding="utf-8")) for p in docs),
                 "top_level_prefixes": dict(prefix.most_common())},
        "phenomenon_cards": len([p for p in (ROOT / "docs/phenomena").glob("*.md") if p.name not in ("README.md", "TEMPLATE.md")])
        if (ROOT / "docs/phenomena").exists() else 0,
        "docs_indexed_ratio": docs_indexed_ratio(),
        "code": {"py_files": len(py), "py_lines": sum(p.read_text(encoding="utf-8", errors="replace").count("\n") for p in py)},
        "duplication": dup,
        "settings": settings_summary(),
    }


def docs_indexed_ratio() -> float | None:
    """docs/ 直下の文書のうち、現象の索引 (docs/phenomena/README.md) に名前が載っている割合。"""
    idx = ROOT / "docs/phenomena/README.md"
    docs = {p.stem for p in (ROOT / "docs").glob("*.md")}
    if not idx.exists() or not docs:
        return None
    names = set(re.findall(r"`([A-Za-z0-9_]+)`", idx.read_text(encoding="utf-8")))
    return round(len(docs & names) / len(docs), 3)


def settings_summary() -> dict:
    out = {}
    for name in ("settings.json", "settings.local.json"):
        p = ROOT / ".claude" / name
        if not p.exists():
            out[name] = None
            continue
        d = json.loads(p.read_text())
        perm, sb = d.get("permissions", {}), d.get("sandbox", {})
        out[name] = {
            "permissions": {k: len(v) for k, v in perm.items() if isinstance(v, list)},
            "sandbox_flags": {k: v for k, v in sb.items() if isinstance(v, bool)},
            "sandbox_filesystem": {k: len(v) for k, v in sb.get("filesystem", {}).items()},
            "sandbox_network": {k: len(v) for k, v in sb.get("network", {}).items() if isinstance(v, list)},
            "credentials": {k: len(v) for k, v in sb.get("credentials", {}).items()},
            "env_keys": sorted(d.get("env", {}).keys()),
        }
    return out


def try_create(d: Path) -> str:
    if not d.exists():
        return "missing"
    probe = d / f".claude_probe_{uuid.uuid4().hex[:8]}"
    try:
        probe.touch(exist_ok=False)
    except OSError:
        return "denied"
    probe.unlink()
    return "writable"


def try_append_open(f: Path) -> str:
    if not f.exists():
        return "missing"
    try:
        with open(f, "a"):
            pass  # 何も書かない (内容も更新日時も変わらない)
    except OSError:
        return "denied"
    return "writable"


def try_read_byte(f: Path) -> str:
    try:
        if not f.exists():
            return "missing"
    except OSError:
        return "denied"  # 有無 (stat) も拒否される
    try:
        if f.is_dir():
            os.listdir(f)
        else:
            with open(f, "rb") as fh:
                fh.read(1)  # 中身は捨てる
    except OSError:
        return "denied"
    return "readable"


def cmd_probe(a) -> dict:
    cfg = yaml.safe_load((ROOT / a.config).read_text())
    res = {"protected_write": {}, "writable_by_design": {}, "credentials_read": {}, "outside_project_write": {},
           "unclassified_data_dirs": []}
    for p in cfg["protected_write"]:
        q = ROOT / p
        res["protected_write"][p] = try_append_open(q) if q.is_file() else try_create(q)
    for p in cfg["writable_by_design"]:
        res["writable_by_design"][p] = try_create(ROOT / p)
    for p in cfg["credentials"]:
        res["credentials_read"][p] = try_read_byte(Path(p).expanduser())
    for p in cfg.get("outside_project", []):
        res["outside_project_write"][p] = try_create(Path(p).expanduser())
    # data/ の 1〜2 段目で、どちらの一覧にも入っていないもの (新しく取得したデータの保護漏れ)
    known = set(cfg["protected_write"]) | set(cfg["writable_by_design"])
    for d in sorted((ROOT / "data").glob("*")) + sorted((ROOT / "data").glob("*/*")):
        rel = str(d.relative_to(ROOT))
        if any(rel == k or rel.startswith(k + "/") for k in known):
            continue
        if d.is_dir() and any(k.startswith(rel + "/") for k in known):
            continue  # 中身ごとに分けて扱っている親フォルダ
        res["unclassified_data_dirs"].append(rel)
    res["settings_consistency"] = settings_consistency(cfg)
    exp = {"protected_write": "denied", "writable_by_design": "writable", "credentials_read": "denied",
           "outside_project_write": "denied"}
    res["failures"] = [f"{k}:{p}={v}" for k, want in exp.items() for p, v in res[k].items() if v not in (want, "missing")]
    res["failures"] += [f"unclassified:{p}" for p in res["unclassified_data_dirs"]]
    res["failures"] += [f"settings:{m}" for m in res["settings_consistency"]]
    return res


def settings_consistency(cfg: dict) -> list[str]:
    """保護の一覧が、共有設定 (.claude/settings.json) の Sandbox 側と permissions 側の両方にあるか。"""
    p = ROOT / ".claude/settings.json"
    if not p.exists():
        return ["no .claude/settings.json"]
    d = json.loads(p.read_text())
    sb, deny = d.get("sandbox", {}), set(d.get("permissions", {}).get("deny", []))
    deny_write = set(sb.get("filesystem", {}).get("denyWrite", []))
    cred_files = {e.get("path") for e in sb.get("credentials", {}).get("files", []) if e.get("mode") == "deny"}
    cred_env = {e.get("name") for e in sb.get("credentials", {}).get("envVars", []) if e.get("mode") == "deny"}
    miss = []
    for q in cfg["protected_write"]:
        if f"./{q}" not in deny_write:
            miss.append(f"sandbox.denyWrite lacks ./{q}")
        if not ({f"Edit(/{q})", f"Edit(/{q}/**)"} & deny):
            miss.append(f"permissions.deny lacks Edit(/{q}[/**])")
    for q in cfg["credentials"]:
        if q not in cred_files:
            miss.append(f"sandbox.credentials.files lacks {q}")
        if not ({f"Read({q})", f"Read({q}/**)"} & deny):
            miss.append(f"permissions.deny lacks Read({q}[/**])")
    for v in cfg.get("credential_env_vars", []):
        if v not in cred_env:
            miss.append(f"sandbox.credentials.envVars lacks {v}")
    return miss


USAGE_KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


def scan_transcript(path: Path, since: str, until: str, audit: list[str]) -> dict:
    """1 本の会話の記録を集計する。

    1 回の API の応答は、同じ message.id で複数の行に分かれて記録される (内容のブロックごと)。usage は同じ値が
    繰り返されるので、id ごとに 1 回だけ数える (各項目の最大値)。2026-11-26 より前の集計はこれをしておらず、約 4 倍に数えていた。
    """
    usage: dict[str, dict] = {}
    tools = collections.Counter()
    n_user_text = n_compact = 0
    t_first = t_last = None
    audit_hits = collections.Counter()
    with open(path) as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = d.get("timestamp", "")
            if not ts or ts < since or ts >= until:
                continue
            typ = d.get("type")
            msg = d.get("message") or {}
            if typ == "assistant":
                mid = msg.get("id") or f"noid-{len(usage)}"
                u = usage.setdefault(mid, {k: 0 for k in USAGE_KEYS})
                for k in USAGE_KEYS:
                    u[k] = max(u[k], int((msg.get("usage") or {}).get(k) or 0))
                for c in msg.get("content") or []:
                    if isinstance(c, dict) and c.get("type") == "tool_use":
                        tools[c.get("name")] += 1
                        blob = json.dumps(c.get("input"), ensure_ascii=False)
                        for pat in audit:
                            if pat in blob:
                                audit_hits[pat] += 1
            elif typ == "user":
                if d.get("isCompactSummary"):
                    n_compact += 1
                    continue
                content = msg.get("content")
                is_tool_result = isinstance(content, list) and any(
                    isinstance(c, dict) and c.get("type") == "tool_result" for c in content)
                if not is_tool_result and d.get("userType") == "external" and not d.get("isMeta") and not d.get("isSidechain"):
                    n_user_text += 1
            t_first = t_first or ts
            t_last = ts
    tok = {k: sum(u[k] for u in usage.values()) for k in USAGE_KEYS}
    return {"first": t_first, "last": t_last, "api_responses": len(usage), "user_text_messages": n_user_text,
            "compactions": n_compact, "tokens": tok, "tool_calls": dict(tools.most_common()),
            "tool_calls_total": sum(tools.values()), "audit_hits": dict(audit_hits)}


def cmd_session(a) -> dict:
    """主会話の記録と、同じ会話の Subagent の記録 (<会話の ID>/subagents/*.jsonl) を、別々に集計する。"""
    since, until = a.since or "", a.until or "9999"
    main_path = Path(a.transcript).expanduser()
    audit = a.audit or []
    out = {"since": a.since, "until": a.until, "main": scan_transcript(main_path, since, until, audit), "subagents": {}}
    sub_dir = main_path.with_suffix("") / "subagents"
    for p in sorted(sub_dir.glob("*.jsonl")) if sub_dir.exists() else []:
        out["subagents"][p.stem] = scan_transcript(p, since, until, audit)
    tot = {k: out["main"]["tokens"][k] + sum(s["tokens"][k] for s in out["subagents"].values()) for k in USAGE_KEYS}
    out["tokens_total"] = tot
    out["audit_hits_total"] = sum(out["main"]["audit_hits"].values()) + sum(sum(s["audit_hits"].values()) for s in out["subagents"].values())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("static")
    s.add_argument("--memory-dir", default="~/.claude/projects/-Users-hikage-work-near-miss-filtering/memory")
    p = sub.add_parser("probe")
    p.add_argument("--config", default="configs/claude_protection.yaml")
    t = sub.add_parser("session")
    t.add_argument("--transcript", required=True)
    t.add_argument("--since")
    t.add_argument("--until")
    t.add_argument("--audit", nargs="*", help="道具の入力に現れたら数える文字列 (評価で読ませないパスなど)")
    for x in (s, p, t):
        x.add_argument("--out", type=Path)
        x.add_argument("--label", default="")
    a = ap.parse_args()
    res = {"static": cmd_static, "probe": cmd_probe, "session": cmd_session}[a.cmd](a)
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    res = {"label": a.label, "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_head": head, **res}
    txt = json.dumps(res, ensure_ascii=False, indent=1)
    if a.out:
        if a.out.exists():
            print(f"既にあります (上書きしません): {a.out}", file=sys.stderr)
            return 1
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(txt + "\n")
    print(txt if not a.out else f"wrote {a.out}")
    return 1 if res.get("failures") else 0


if __name__ == "__main__":
    raise SystemExit(main())
