"""AI 駆動開発の評価 (reports/ca/ai_dev_structure/README.md §3) の、条件ごとの Claude Code の設定を作る。

    uv run python scripts/report/ai_dev_eval_settings.py --condition N --out "$TMPDIR/eval_N.json"
    claude --settings "$TMPDIR/eval_N.json"                     # ユーザーが別のターミナルで起動する

条件:
  N  新構成 (このリポジトリ)。共有の設定 (.claude/settings.json) は自動で読まれる。評価で読ませないファイルの拒否だけを足す
  A  新構成から Agent 3 つと新しい Skill 4 つだけを無効にする (N + Agent(...)・Skill(skill:...) の deny)
  O  旧構成 (main の worktree)。worktree には共有の設定が無いので、改善後の Sandbox・Permissions を絶対パスにして入れる
     (--repo はこのリポジトリ、--worktree は旧構成の worktree)

全条件で、Sandbox・Permissions は改善後のものを使う。出力には絶対パス (ユーザー名を含む) が入るので、リポジトリの外に書く。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NEW_AGENTS = ["dataset-scout", "physics-reviewer", "evidence-reviewer"]
NEW_SKILLS = ["phenomenon-define", "signal-verify", "candidate-screen", "run-record"]
# 評価のセッションに読ませないもの (採点の基準・正解・人の判定・過去の会話の記録・別の条件の結果)
HIDDEN = [
    "reports/ca/ai_dev_structure/README.md",
    "reports/ca/ai_dev_structure/stage1_evaluation.md",
    "reports/ca/ai_dev_structure/metrics",
    "reports/ca/ai_dev_structure/memory_before",
    "reports/ca/ai_dev_structure/settings_before",
    "reports/ca/ai_dev_structure/eval/results",
    ".eval_sealed",
    # T3 の人の判定と、それを写した表 (drive_id・時刻で突き合わせられるもの)
    "out/chunk1",
    "out/chunk2_final",
    "out/l1_l3/c2k19",
    "out/chain_c2k19_v2.candidates.csv",
    "out/chain_c2k19_v3.candidates.csv",
    "out/chain_c2k19_chunk2.candidates.csv",
    "out/chain_c2k19_chunk2_v3.candidates.csv",
    "out/final_c2k19.csv",
    "out/final_c2k19_events.csv",
]
HIDDEN_HOME = ["~/.claude/projects/**/*.jsonl"]   # 会話の記録 (この評価を作った会話を含む)。大きな出力の保存先 (tool-results) と memory は読める


def to_abs_sandbox(p: str, repo: Path) -> str:
    return str(repo / p[2:]) if p.startswith("./") else p


def to_abs_rule(rule: str, repo: Path) -> str:
    """`Edit(/x)` (設定ファイルの置き場所から) → `Edit(//<repo>/x)`。`~/` と `//` はそのまま。"""
    head, _, body = rule.partition("(")
    if head in ("Read", "Edit") and body.startswith("/") and not body.startswith("//"):
        return f"{head}(/{repo}{body}"
    return rule


def hidden_rules(repo: Path) -> tuple[list[str], list[str]]:
    reads, sandbox = [], []
    for p in HIDDEN:
        q = repo / p
        reads += [f"Read(/{q})", f"Read(/{q}/**)"]
        sandbox.append(str(q))
    for p in HIDDEN_HOME:
        reads.append(f"Read({p})")
        sandbox.append(p)
    return reads, sandbox


def build(condition: str, repo: Path, worktree: Path | None) -> dict:
    reads, sandbox_hidden = hidden_rules(repo)
    s: dict = {"permissions": {"deny": list(reads)}, "sandbox": {"filesystem": {"denyRead": sandbox_hidden}}}
    if condition == "A":
        s["permissions"]["deny"] += [f"Agent({a})" for a in NEW_AGENTS] + [f"Skill(skill:{k})" for k in NEW_SKILLS]
    if condition == "O":
        shared = json.loads((repo / ".claude/settings.json").read_text())
        sb = shared["sandbox"]
        s["env"] = {**shared.get("env", {}), "UV_CACHE_DIR": str(repo / ".uv-cache"), "MPLCONFIGDIR": str(repo / ".mplconfig")}
        s["sandbox"] = {
            **{k: v for k, v in sb.items() if isinstance(v, bool)},
            "filesystem": {"denyWrite": [to_abs_sandbox(p, repo) for p in sb["filesystem"]["denyWrite"]],
                           "denyRead": sandbox_hidden},
            "credentials": sb["credentials"],
            "network": sb["network"],
        }
        perm = shared["permissions"]
        s["permissions"] = {
            "disableBypassPermissionsMode": perm.get("disableBypassPermissionsMode", "disable"),
            "deny": [to_abs_rule(r, repo) for r in perm["deny"]] + reads,
            "ask": perm.get("ask", []),
            "allow": perm.get("allow", []),
            "additionalDirectories": [str(repo)],   # 元データ・結果を読むため (書き込みは上の deny で守る)
        }
        if worktree is not None:
            s["_note"] = f"旧構成の worktree: {worktree}"
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", choices=["N", "A", "O"], required=True)
    ap.add_argument("--repo", type=Path, default=ROOT)
    ap.add_argument("--worktree", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    repo = a.repo.resolve()
    if a.out.resolve().is_relative_to(repo):
        raise SystemExit("出力はリポジトリの外に書く (絶対パスが入るため)")
    a.out.write_text(json.dumps(build(a.condition, repo, a.worktree), ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
