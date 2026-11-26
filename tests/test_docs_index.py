"""docs/ の文書が、現象の索引 (docs/phenomena/README.md) から漏れていないか。"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "docs/phenomena/README.md"
CARD_SECTIONS = ["## 1. 定義", "## 2. 物理の機構", "## 3. 観測量と信号", "## 4. 原因の識別",
                 "## 5. 評価の 4 軸", "## 6. データセット", "## 7. 検証の記録", "## 8. 既知の落とし穴", "## 9. 参照先"]


def indexed_names() -> set[str]:
    return set(re.findall(r"`([A-Za-z0-9_]+)`", INDEX.read_text(encoding="utf-8")))


def test_every_doc_is_indexed():
    docs = {p.stem for p in (ROOT / "docs").glob("*.md")}
    missing = sorted(docs - indexed_names())
    assert missing == [], f"索引に載っていない文書: {missing}"


def test_indexed_docs_exist():
    docs = {p.stem for p in (ROOT / "docs").glob("*.md")}
    names = {n for n in indexed_names() if "_" in n or n in docs}
    unknown = sorted(n for n in names if n not in docs)
    assert unknown == [], f"索引にあるが存在しない文書: {unknown}"


def test_cards_follow_template():
    for p in (ROOT / "docs/phenomena").glob("*.md"):
        if p.name in ("README.md", "TEMPLATE.md"):
            continue
        t = p.read_text(encoding="utf-8")
        missing = [s for s in CARD_SECTIONS if s not in t]
        assert missing == [], f"{p.name} に無い項目: {missing}"
