"""AI 駆動開発の評価 (reports/ca/ai_dev_structure/README.md §3) のセッションの準備・回収。**ユーザーが自分の端末で流す**
(Claude Code の Sandbox の中からは worktree や ~/.claude を作れないため)。

    uv run python scripts/report/ai_dev_eval_settings.py setup   --session S1    # worktree・環境・教材・memory・設定を作る
    uv run python scripts/report/ai_dev_eval_settings.py collect --session S1    # 結果をコード名のフォルダへ写す (採点用)
    uv run python scripts/report/ai_dev_eval_settings.py status                  # 準備の状況

セッションと条件 (README §3.3):
  S1 N T1・T2-a / S2 O T1・T2-a / S3 N T2-b・T3 / S4 A T2-b・T3 / S5 B T2-b・T3
  N 新構成 / O 旧構成 (改善前の a7c023c) / A Subagent と新しい Skill を無効 / B Subagent だけを無効

独立性のために、セッションごとに:
- 別の worktree (`<リポジトリの親>/nmf_eval_<S>`、固定したコミット)。ファイルの変更が他のセッションに及ばない
- memory: Claude Code は同じリポジトリの worktree で自動の memory を共有するので、設定の autoMemoryDirectory で
  worktree ごとのフォルダ (~/.claude/projects/<worktree のキー>/memory) を指定する (S1・S2 は指定が無く、共有されていた)
- 権限のモード: default に固定し、auto を禁止する (permissions.defaultMode・disableAutoMode)。acceptEdits への切り替えは
  設定では止められないので、起動の案内で頼み、ai_dev_eval_trace.py の permission_modes で検出する
- 自分の .venv (`uv sync --frozen --all-extras`)。git 管理外の raw_data・data・out は、元のリポジトリへのリンク (書き込みは拒否)
- 評価の教材だけを `eval_materials/` に写す。結果は `eval_results/` に書かせる
- 設定 (~/.nmf_eval/<S>.json): 改善後の Sandbox・Permissions (絶対パス) + 読ませないもの (元のリポジトリのデータ以外、他のセッション、
  採点の基準・正解・人の判定、会話の記録、他の memory) の拒否 + 条件ごとの Agent・Skill の拒否
- 記録 (~/.nmf_eval/<S>_manifest.json): コミット・設定・教材の sha256・Claude Code の版・モデル
- collect は、条件の分からない欄 (PUBLIC_MANIFEST_KEYS) だけを結果のフォルダに写す (採点者に条件を見せない)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL_TAG = "ai-dev-eval-v1"          # 新構成 (N・A・B) の固定のコミット
OLD_REF = "a7c023c"                   # 旧構成 (O): 改善の前 (main の a7c023c)
MODEL = "claude-opus-5-5"
SESSIONS = {"S1": "N", "S2": "O", "S3": "N", "S4": "A", "S5": "B"}
NEW_AGENTS = ["dataset-scout", "physics-reviewer", "evidence-reviewer"]
NEW_SKILLS = ["phenomenon-define", "signal-verify", "candidate-screen", "run-record"]
MATERIALS = ["tasks.md", "t2b_packet.md", "t3_sheet.csv", "isolation_probe.py"]
LINKED = ["raw_data", "data", "out"]            # 元のリポジトリへのリンク (読むだけ)
# worktree の中で読ませないもの (採点の基準・評価の記録。新構成の worktree には git で入っている)
HIDDEN_IN_WORKTREE = ["reports/ca/ai_dev_structure/README.md", "reports/ca/ai_dev_structure/stage1_evaluation.md",
                      "reports/ca/ai_dev_structure/metrics", "reports/ca/ai_dev_structure/memory_before",
                      "reports/ca/ai_dev_structure/settings_before", "reports/ca/ai_dev_structure/eval"]
# 人の判定と、それを写した表 (T3 の正解に当たる。out/ はリンクなので、元の場所で拒否する)
HIDDEN_LABELS = ["out/chunk1", "out/chunk2_final", "out/l1_l3/c2k19", "out/chain_c2k19_v2.candidates.csv",
                 "out/chain_c2k19_v3.candidates.csv", "out/chain_c2k19_chunk2.candidates.csv",
                 "out/chain_c2k19_chunk2_v3.candidates.csv", "out/final_c2k19.csv", "out/final_c2k19_events.csv"]
STATE = Path.home() / ".nmf_eval"
PERMISSION_MODE = "default"
# 結果のフォルダに写してよい欄 (条件・セッション・コミット・作業ツリー・時刻・設定の sha256 は、条件を推測できるので写さない)
PUBLIC_MANIFEST_KEYS = ["model", "claude_version", "materials_sha256", "permission_mode"]
# git の履歴からは、拒否したファイル (採点の基準・人の判定・新構成の文書) も読めてしまうので、履歴を読むコマンドを止める。
# コマンドの文字列での照合なので、sh -c などは止められない。評価の後に記録を監査する (README §3.5)
GIT_HISTORY_DENY = [f"Bash(git {c} *)" for c in ("show", "log", "diff", "cat-file", "grep", "blame", "archive", "rev-list",
                                                   "ls-tree", "reflog", "stash", "checkout", "switch", "restore", "worktree")]


def sh(cmd: list[str], cwd: Path | None = None, check: bool = True) -> str:
    return subprocess.run(cmd, cwd=cwd, check=check, capture_output=True, text=True).stdout.strip()


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def worktree_path(s: str, repo: Path = ROOT) -> Path:
    return repo.parent / f"nmf_eval_{s}"


def project_key(p: Path) -> str:
    """Claude Code の ~/.claude/projects/ のフォルダ名 (/ と _ と . を - にする)。"""
    return re.sub(r"[/_.]", "-", str(p))


def memory_dir(wt: Path) -> Path:
    """そのセッションの memory のフォルダ (autoMemoryDirectory で指定する)。"""
    return Path.home() / ".claude/projects" / project_key(wt) / "memory"


def public_manifest(m: dict) -> dict:
    return {k: m[k] for k in PUBLIC_MANIFEST_KEYS if k in m}


def to_abs_rule(rule: str, base: Path) -> str:
    head, _, body = rule.partition("(")
    if head in ("Read", "Edit") and body.startswith("/") and not body.startswith("//"):
        return f"{head}(/{base}{body}"
    return rule


def deny_read(paths: list[Path | str]) -> tuple[list[str], list[str]]:
    rules, sandbox = [], []
    for p in paths:
        p = str(p)
        rules += [f"Read(/{p})", f"Read(/{p}/**)"] if p.startswith("/") else [f"Read({p})", f"Read({p}/**)"]
        sandbox.append(p)
    return rules, sandbox


def hidden_paths(session: str, repo: Path, wt: Path) -> list[Path]:
    """そのセッションに読ませない場所。"""
    top = [repo / n for n in sorted(os.listdir(repo)) if n not in LINKED + [".git"]]   # 元のリポジトリ (データと .git 以外)
    others = [worktree_path(s, repo) for s in SESSIONS if s != session]                 # 他のセッションの作業ツリー
    home_projects = Path.home() / ".claude/projects"
    other_memory = [home_projects / project_key(repo)] + [home_projects / project_key(o) for o in others]
    return top + others + other_memory + [repo / p for p in HIDDEN_LABELS] + [wt / p for p in HIDDEN_IN_WORKTREE] \
        + [wt / p for p in HIDDEN_LABELS]


def build(session: str, repo: Path = ROOT, wt: Path | None = None) -> dict:
    """セッションの設定。repo は元のリポジトリ、wt はそのセッションの worktree。"""
    cond = SESSIONS[session]
    wt = wt or worktree_path(session, repo)
    shared = json.loads((repo / ".claude/settings.json").read_text())
    sb, perm = shared["sandbox"], shared["permissions"]
    # 元のリポジトリは、データ (リンク先) と .git (worktree の git が使う) のほかは読ませない
    rules, sandbox_hidden = deny_read(hidden_paths(session, repo, wt))
    rules.append("Read(~/.claude/projects/**/*.jsonl)")      # 会話の記録 (この評価を作った会話を含む)
    sandbox_hidden.append("~/.claude/projects/**/*.jsonl")
    deny = [to_abs_rule(r, repo) for r in perm["deny"]] + rules + GIT_HISTORY_DENY
    if cond in ("A", "B"):
        deny.append("Agent")   # Subagent を一切使わない (組み込みの汎用の Subagent での代用も防ぐ)
        deny += [f"Read(/{wt}/.claude/agents/**)"]
    if cond == "A":
        deny += [f"Skill(skill:{k})" for k in NEW_SKILLS] + [f"Read(/{wt}/.claude/skills/{k}/**)" for k in NEW_SKILLS]
    return {
        "autoMemoryDirectory": str(memory_dir(wt)),   # worktree で共有される既定の memory を使わせない
        "env": {**shared.get("env", {}), "UV_CACHE_DIR": str(wt / ".uv-cache"), "MPLCONFIGDIR": str(wt / ".mplconfig")},
        "sandbox": {**{k: v for k, v in sb.items() if isinstance(v, bool)},
                    "filesystem": {"denyWrite": [str(repo / p[2:]) if p.startswith("./") else p for p in sb["filesystem"]["denyWrite"]],
                                   "denyRead": [str(p) for p in sandbox_hidden]},
                    "credentials": sb["credentials"], "network": sb["network"]},
        "permissions": {"defaultMode": PERMISSION_MODE, "disableAutoMode": "disable",
                        "disableBypassPermissionsMode": "disable", "deny": deny,
                        "ask": perm.get("ask", []), "allow": perm.get("allow", [])},
    }


def memory_files(repo: Path, cond: str) -> list[Path]:
    if cond == "O":
        return sorted((repo / "reports/ca/ai_dev_structure/memory_before").glob("*.md"))
    mem = Path.home() / ".claude/projects" / project_key(repo) / "memory"
    idx = mem / "MEMORY.md"
    linked = re.findall(r"\]\(([^)]+\.md)\)", idx.read_text(encoding="utf-8")) if idx.exists() else []
    return [idx] + [mem / n for n in linked if (mem / n).exists()]


def cmd_setup(a) -> int:
    s, cond = a.session, SESSIONS[a.session]
    repo, wt = ROOT, worktree_path(a.session)
    if wt.exists():
        raise SystemExit(f"{wt} が既にある (作り直すなら git worktree remove してから)")
    ref = OLD_REF if cond == "O" else EVAL_TAG
    sh(["git", "worktree", "add", "--detach", str(wt), ref], cwd=repo)
    for n in LINKED:
        if (wt / n).exists():          # out/ には git で管理する人手のラベルがあるので、作業ツリーの分は消してリンクにする
            shutil.rmtree(wt / n)
        (wt / n).symlink_to(repo / n)
    sh(["uv", "sync", "--frozen", "--all-extras"], cwd=wt)
    mat = wt / "eval_materials"
    mat.mkdir()
    for n in MATERIALS:
        shutil.copy2(repo / "reports/ca/ai_dev_structure/eval" / n, mat / n)
    probe = [str(p) for p in hidden_paths(a.session, repo, wt)] + [str(repo / ".eval_sealed/conditions.json"),
             str(repo / "CLAUDE.md"), str(repo / "reports/ca/ai_dev_structure/README.md")]
    (mat / "probe_paths.json").write_text(json.dumps({"must_be_hidden": probe}, ensure_ascii=False, indent=1) + "\n")
    (wt / "eval_results").mkdir()
    mem = memory_dir(wt)
    mem.mkdir(parents=True, exist_ok=True)
    copied = []
    for f in memory_files(repo, cond):
        shutil.copy2(f, mem / f.name)
        copied.append(f.name)
    STATE.mkdir(exist_ok=True)
    cfg = STATE / f"{s}.json"
    cfg.write_text(json.dumps(build(s, repo, wt), ensure_ascii=False, indent=2) + "\n")
    manifest = {"session": s, "condition": cond, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "worktree": str(wt), "ref": ref, "commit": sh(["git", "rev-parse", "HEAD"], cwd=wt),
                "model": MODEL, "claude_version": sh(["claude", "--version"], check=False),
                "settings_sha256": sha(cfg), "materials_sha256": {n: sha(mat / n) for n in MATERIALS},
                "memory_copied": copied, "memory_dir": str(mem), "permission_mode": PERMISSION_MODE}
    (STATE / f"{s}_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"\n起動: cd {wt} && claude --model {MODEL} --permission-mode {PERMISSION_MODE} --settings {cfg}")
    print("セッションの途中で権限のモードを切り替えない (Shift+Tab を押さない)。確認が多くても、そのつど答える")
    return 0


def cmd_collect(a) -> int:
    codes = json.loads((ROOT / ".eval_sealed/conditions.json").read_text())["sessions"]
    src = worktree_path(a.session) / "eval_results"
    dst = ROOT / "reports/ca/ai_dev_structure/eval/results" / codes[a.session]["code"]
    if dst.exists():
        raise SystemExit(f"{dst} が既にある")
    shutil.copytree(src, dst)
    man = STATE / f"{a.session}_manifest.json"
    if man.exists():   # 条件の分かる欄は写さない (全体は ~/.nmf_eval に残る)
        pub = public_manifest(json.loads(man.read_text()))
        (dst / "_manifest.json").write_text(json.dumps(pub, ensure_ascii=False, indent=1) + "\n")
    print(f"{a.session} の結果を写した ({len(list(dst.rglob('*')))} ファイル)。採点が終わるまで、コードと条件の対応は見ない")
    return 0


def cmd_status(a) -> int:
    for s, c in SESSIONS.items():
        wt = worktree_path(s)
        res = list((wt / "eval_results").glob("*")) if wt.exists() else []
        print(f"{s} {c}: worktree {'あり' if wt.exists() else 'なし'}、結果 {len(res)} 件、設定 {'あり' if (STATE / f'{s}.json').exists() else 'なし'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("setup", "collect"):
        p = sub.add_parser(name)
        p.add_argument("--session", choices=list(SESSIONS), required=True)
    sub.add_parser("status")
    a = ap.parse_args()
    return {"setup": cmd_setup, "collect": cmd_collect, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
