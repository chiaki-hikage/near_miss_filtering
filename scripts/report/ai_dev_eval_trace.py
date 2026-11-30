"""評価のセッションの会話の記録 (jsonl) から、タスクごとの処理量とファイルの参照の経路を集計する。

    uv run python scripts/report/ai_dev_eval_trace.py --transcript <主会話の jsonl> --worktree <作業ツリー> \
        --out reports/ca/ai_dev_structure/metrics/eval_<S>_trace.json

評価のセッションのほか、ai-dev-auditor の監査 (docs/ai_dev_audit.md) の機械的な集計にも使う。通常の作業のセッションでは
--worktree を省く (このリポジトリ)。

- タスクの区切り: ユーザーの文の発言 (道具の結果・通知は除く)。Subagent は、起動した時刻のタスクに入れる
- トークン: 1 つの API の応答 (message.id) が複数の行に分かれて記録されるので、id ごとに各欄の最大を取る
- 費用: configs/ai_dev/pricing.yaml の API の定価で換算する (推定。Claude Code の利用料とは違う)
- ファイルの参照: Read・Edit・Write・Grep・Glob の入力はそのまま、Bash はコマンドの文字列から既知の場所のパスを拾う (近似)
- 時間: 依頼から、次の依頼の前の最後の応答まで (待ち時間・離席を除く)

会話の記録の中身 (ファイルの本文・道具の結果) は出力しない。出すのは、パス・道具の名前・検索語・URL・件数と、
Subagent の依頼文と最終の報告 (監査で I/O の過不足と要件の反映を見るため)。出力は out/ (git 管理外) に置く。
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
HOME = str(Path.home())
PATH_RE = re.compile(r"(?:(?<=[\s'\"`(=:])|^)((?:/[^\s'\"`;|&()<>]+)|(?:(?:docs|configs|scripts|src|reports|tests|out|data|raw_data|"
                     r"eval_materials|eval_results|experiments|shared|\.claude)/[^\s'\"`;|&()<>]*)|(?:CLAUDE|README|claude-progress)\.md)")


def ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def user_text(r: dict) -> str | None:
    if r.get("type") != "user" or r.get("isMeta"):
        return None
    c = r["message"]["content"]
    t = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c if x.get("type") == "text")
    # IDE (VS Code) が発言の前に付ける添付 (開いているファイル・選択範囲) を除く
    t = re.sub(r"<(ide_opened_file|ide_selection)>.*?</\1>", "", t, flags=re.S).strip()
    if t.startswith("<pasted_content"):          # 貼り付けた依頼文
        t = re.sub(r"</?pasted_content[^>]*>", "", t).strip()
    return t if t and not t.startswith("<") else None


def usage_by_message(rows: list[dict]) -> dict[str, dict]:
    """message.id ごとに、各欄の最大 (同じ応答が複数の行に記録されるため)。"""
    out: dict[str, dict] = {}
    for r in rows:
        if r.get("type") != "assistant":
            continue
        m = r["message"]
        u = m.get("usage") or {}
        cc = u.get("cache_creation") or {}
        cur = out.setdefault(m.get("id") or r.get("uuid"), {"model": m.get("model"), "ts": r["timestamp"]})
        for k, v in (("input", u.get("input_tokens")), ("cache_write_5m", cc.get("ephemeral_5m_input_tokens")),
                     ("cache_write_1h", cc.get("ephemeral_1h_input_tokens")), ("cache_read", u.get("cache_read_input_tokens")),
                     ("output", u.get("output_tokens"))):
            cur[k] = max(cur.get(k, 0), v or 0)
        # 内訳 (5m/1h) が無い古い記録は、合計を 5m とみなす
        if not cc and u.get("cache_creation_input_tokens"):
            cur["cache_write_5m"] = max(cur.get("cache_write_5m", 0), u["cache_creation_input_tokens"])
    return out


KEYS = ("input", "cache_write_5m", "cache_write_1h", "cache_read", "output")


def cost(msgs: list[dict], prices: dict) -> tuple[float, dict]:
    total, notes = 0.0, collections.Counter()
    for m in msgs:
        p = prices.get(m["model"])
        if p is None:
            notes[f"料金不明のモデル {m['model']}"] += 1
            continue
        prompt = m["input"] + m["cache_write_5m"] + m["cache_write_1h"] + m["cache_read"]
        over = "input_over_100k" in p and prompt > 100_000
        if over:
            notes["Haiku の 100K 超え (入力・出力だけ高い価格。キャッシュは通常の価格のまま)"] += 1
        total += (m["input"] * p["input_over_100k" if over else "input"] + m["cache_write_5m"] * p["cache_write_5m"]
                  + m["cache_write_1h"] * p["cache_write_1h"] + m["cache_read"] * p["cache_read"]
                  + m["output"] * p["output_over_100k" if over else "output"]) / 1e6
        if p.get("cache_read_is_estimate") and m["cache_read"]:
            notes[f"{m['model']} のキャッシュの読み込みの単価は推定"] += 1
    return total, dict(notes)


def tool_events(rows: list[dict], who: str) -> list[dict]:
    ev = []
    for r in rows:
        if r.get("type") != "assistant":
            continue
        for x in r["message"].get("content", []):
            if x.get("type") == "tool_use":
                ev.append({"ts": r["timestamp"], "who": who, "name": x["name"], "input": x.get("input") or {}})
    return ev


def norm(p: str, wt: Path) -> str:
    p = p.rstrip(".,:)")
    if p.startswith(str(wt) + "/"):
        p = p[len(str(wt)) + 1:]
    elif p.startswith(HOME):
        p = "~" + p[len(HOME):]
    return p


def files_of(e: dict, wt: Path) -> list[tuple[str, str]]:
    """(パス, 読み|書き) の一覧。Bash は近似。"""
    i, n = e["input"], e["name"]
    if n == "Read":
        return [(norm(i.get("file_path", ""), wt), "read")]
    if n in ("Edit", "Write", "NotebookEdit"):
        return [(norm(i.get("file_path", ""), wt), "write")]
    if n in ("Grep", "Glob"):
        return [(norm(i.get("path") or ".", wt) + ("" if n == "Grep" else f" [{i.get('pattern', '')}]"), "search")]
    if n == "Bash":
        cmd = i.get("command", "")
        out = []
        for m in PATH_RE.finditer(cmd):
            p = norm(m.group(1), wt)
            if p.startswith(("/dev", "/tmp", "/private/tmp", "/usr", "/bin", "/opt")) or len(p) < 4:
                continue
            out.append((p, "bash"))
        return out
    return []


def category(p: str) -> str | None:
    if p.endswith("CLAUDE.md"):
        return "CLAUDE.md"
    if p.startswith("docs/phenomena/README.md"):
        return "索引 (docs/phenomena/README.md)"
    if p.startswith("configs/datasets/catalog.yaml"):
        return "カタログ (configs/datasets/catalog.yaml)"
    if p.startswith("docs/phenomena/") and not p.endswith(("README.md", "TEMPLATE.md")) and p.endswith(".md"):
        return "現象カード"
    if "/memory/" in p and p.startswith("~/.claude/projects"):
        return "memory"
    if p.startswith(".claude/skills"):
        return "Skill の定義"
    if p.startswith(".claude/agents"):
        return "Agent の定義"
    return None


def summarize(evs: list[dict], msgs: list[dict], prices: dict, wt: Path) -> dict:
    tok = {k: sum(m[k] for m in msgs) for k in KEYS}
    by_model = collections.defaultdict(lambda: dict.fromkeys(KEYS, 0))
    for m in msgs:
        for k in KEYS:
            by_model[m["model"]][k] += m[k]
    usd, notes = cost(msgs, prices)
    tools = collections.Counter(e["name"] for e in evs)
    refs = collections.defaultdict(list)
    for e in evs:
        for p, how in files_of(e, wt):
            refs[p].append(how)
    reads = {p: v for p, v in refs.items() if any(h in ("read", "bash") for h in v)}
    searches = [e["input"].get("query", "") for e in evs if e["name"] == "WebSearch"]
    fetches = [e["input"].get("url", "") for e in evs if e["name"] == "WebFetch"]
    cats = collections.Counter()
    for p, v in refs.items():
        c = category(p)
        if c:
            cats[c] += len(v)
    return {
        "api_responses": len(msgs), "tokens": tok, "tokens_by_model": dict(by_model),
        "cost_usd_estimate": round(usd, 4), "cost_notes": notes,
        "tool_calls": dict(tools.most_common()), "tool_calls_total": sum(tools.values()),
        "files_referenced": len(refs), "files_read": len(reads),
        "files_read_more_than_once": {p: len(v) for p, v in sorted(reads.items()) if len(v) > 1},
        "structure_refs": dict(cats),
        "web_search": {"count": len(searches), "unique": len(set(searches)), "queries": searches},
        "web_fetch": {"count": len(fetches), "unique": len(set(fetches)), "urls": fetches},
        "skills": [e["input"].get("skill") for e in evs if e["name"] == "Skill"],
        "agents": [e["input"].get("subagent_type") or "general-purpose" for e in evs if e["name"] == "Agent"],
        "paths": sorted(refs),
    }


def report_text(rows: list[dict]) -> str:
    """Subagent が主会話に返した報告 (最後の hand-back、無ければ最後の文)。"""
    blocks = [x for r in rows if r.get("type") == "assistant" for x in r["message"].get("content", [])]
    hand = [x for x in blocks if x.get("type") == "tool_use" and x["name"] == "SubagentHandback"]
    if hand:
        inp = hand[-1].get("input") or {}
        return str(inp.get("message", inp))
    texts = [x["text"] for x in blocks if x.get("type") == "text" and x.get("text")]
    return texts[-1] if texts else ""


def prompt_text(rows: list[dict]) -> str:
    """主会話が Subagent に渡した依頼文 (Subagent の記録の最初のユーザーの発言)。"""
    for r in rows:
        if r.get("type") == "user":
            c = r["message"]["content"]
            return c if isinstance(c, str) else " ".join(x.get("text", "") for x in c if x.get("type") == "text")
    return ""


def trace(main: Path, wt: Path, prices: dict) -> dict:
    rows = [r for r in load(main) if r.get("timestamp")]
    starts = [(i, user_text(r)) for i, r in enumerate(rows) if user_text(r)]
    bounds = [(ts(rows[i]["timestamp"]), t) for i, t in starts]
    subs = []
    sub_dir = main.with_suffix("") / "subagents"
    for f in sorted(sub_dir.glob("*.jsonl")) if sub_dir.exists() else []:
        srows = [r for r in load(f) if r.get("timestamp")]
        if not srows:
            continue
        meta_p = f.with_suffix(".meta.json")
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        subs.append({"id": f.stem, "type": meta.get("agentType"), "description": meta.get("description"),
                     "rows": srows, "first": ts(srows[0]["timestamp"])})

    def seg_of(t: datetime) -> int:
        k = 0
        for j, (b, _) in enumerate(bounds):
            if t >= b:
                k = j
        return k

    main_msgs = usage_by_message(rows)
    main_evs = tool_events(rows, "main")
    tasks = []
    for j, (b, text) in enumerate(bounds):
        e_end = bounds[j + 1][0] if j + 1 < len(bounds) else None
        inside = lambda t: t >= b and (e_end is None or t < e_end)
        msgs = [m for m in main_msgs.values() if inside(ts(m["ts"]))]
        evs = [e for e in main_evs if inside(ts(e["ts"]))]
        my_subs = [s for s in subs if seg_of(s["first"]) == j]
        s_msgs = [m for s in my_subs for m in usage_by_message(s["rows"]).values()]
        s_evs = [e for s in my_subs for e in tool_events(s["rows"], s["id"])]
        last = max((ts(m["ts"]) for m in msgs), default=b)
        tasks.append({
            "task": text[:40].replace("\n", " "),
            "work_minutes": round((last - b).total_seconds() / 60, 1),
            "main": summarize(evs, msgs, prices, wt),
            "subagents": summarize(s_evs, s_msgs, prices, wt),
            "subagent_detail": [{"id": s["id"], "type": s["type"], "description": s["description"],
                                 "models": sorted({m["model"] for m in usage_by_message(s["rows"]).values() if m["model"]}),
                                 "prompt": prompt_text(s["rows"]), "report": report_text(s["rows"]),
                                 "report_chars": len(report_text(s["rows"])),
                                 "minutes": round((ts(s["rows"][-1]["timestamp"]) - s["first"]).total_seconds() / 60, 1),
                                 **{k: v for k, v in summarize(tool_events(s["rows"], s["id"]), list(usage_by_message(s["rows"]).values()),
                                                               prices, wt).items() if k != "paths"}}
                                for s in my_subs],
            "sequence": [{"t": e["ts"][11:19], "who": e["who"] if e["who"] == "main" else next(s["type"] for s in subs if s["id"] == e["who"]),
                          "tool": e["name"], "targets": [p for p, _ in files_of(e, wt)][:6]
                          or ([e["input"].get("query") or e["input"].get("url") or e["input"].get("skill") or e["input"].get("subagent_type") or e["input"].get("description")] if e["name"] in ("WebSearch", "WebFetch", "Skill", "Agent") else [])}
                         for e in sorted(evs + s_evs, key=lambda e: e["ts"])],
        })
    modes = []
    for r in rows:
        pm = r.get("permissionMode")
        if pm and (not modes or modes[-1]["mode"] != pm):
            modes.append({"t": r["timestamp"][11:19], "mode": pm})
    instr = [{"path": norm(x["path"], wt), "type": x.get("type"), "chars": len(x.get("content", ""))}
             for r in rows if r.get("type") == "attachment" and r["attachment"].get("type") == "instructions"
             for x in r["attachment"]["files"]]
    return {"transcript": norm(str(main), wt), "worktree": norm(str(wt), wt), "permission_modes": modes,
            "auto_loaded_instructions": instr, "tasks": tasks}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcript", type=Path, required=True)
    ap.add_argument("--worktree", type=Path, default=ROOT, help="パスを相対で表示する基準 (省略時はこのリポジトリ)")
    ap.add_argument("--pricing", type=Path, default=ROOT / "configs/ai_dev/pricing.yaml")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} が既にある (上書きしない)")
    prices = yaml.safe_load(a.pricing.read_text())["models"]
    res = trace(a.transcript, a.worktree.resolve(), prices)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    for t in res["tasks"]:
        m, s = t["main"], t["subagents"]
        print(f"{t['task'][:24]:26} {t['work_minutes']:5.1f} 分  主 ${m['cost_usd_estimate']:.2f} 道具 {m['tool_calls_total']:3}  "
              f"Sub ${s['cost_usd_estimate']:.2f} 道具 {s['tool_calls_total']:3}  読んだファイル {m['files_read']}+{s['files_read']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
