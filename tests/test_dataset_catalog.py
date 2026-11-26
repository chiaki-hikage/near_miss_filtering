"""データセットのカタログ (configs/datasets/catalog.yaml) の形と、保護の一覧・文書との食い違い。"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CAT = yaml.safe_load((ROOT / "configs/datasets/catalog.yaml").read_text(encoding="utf-8"))
PROT = yaml.safe_load((ROOT / "configs/claude_protection.yaml").read_text(encoding="utf-8"))
REQUIRED = {"source", "license", "internal_use", "access", "local", "scope", "signals", "note", "docs", "phenomena"}


def test_entries_have_required_fields_and_valid_symbols():
    vocab = set(CAT["signals_vocab"])
    for name, d in CAT["datasets"].items():
        assert REQUIRED <= set(d), (name, REQUIRED - set(d))
        assert d["internal_use"] in {"ok", "conditional", "ask", "no"}, name
        assert d["access"] in {"public", "user_terminal", "none"}, name
        assert set(d["signals"]) <= vocab, (name, set(d["signals"]) - vocab)
        assert set(d["signals"].values()) <= {"o", "d", "x", "?"}, name


def test_unknown_license_is_not_marked_usable():
    for name, d in CAT["datasets"].items():
        if d["license"] in ("?", "", None):
            assert d["internal_use"] == "ask", name


def test_local_copies_are_protected():
    """手元にある元データは、保護の一覧 (書き込み禁止) に入っていること。"""
    prot = PROT["protected_write"]
    for name, d in CAT["datasets"].items():
        for p in d["local"]:
            inside = any(p == q or p.startswith(q + "/") for q in prot)
            split = any(q.startswith(p + "/") for q in prot)   # 中身ごとに分けて保護している親 (TD2 など)
            covered = inside or split
            assert covered, (name, p)


def test_docs_and_phenomena_exist():
    cards = {p.stem for p in (ROOT / "docs/phenomena").glob("*.md")}
    for name, d in CAT["datasets"].items():
        for doc in d["docs"]:
            assert (ROOT / "docs" / f"{doc}.md").exists(), (name, doc)
        assert set(d["phenomena"]) <= cards, (name, set(d["phenomena"]) - cards)
