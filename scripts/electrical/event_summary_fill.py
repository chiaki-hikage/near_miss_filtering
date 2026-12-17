"""電気・電子系の抽出対象イベントの表 (詳細版とプレゼン用) を、全量の一次・二次と過去の調査の結果から作る。

uv run python scripts/electrical/event_summary_fill.py --config configs/electrical/event_summary.yaml --out out/electrical/<run>
出力:
  event_summary_detail.csv        詳細版 (有力・有力候補・潜在的リスク・参考・判定不能・該当なしを別の列。参考調査の行も枠の列で区別)
  event_summary_presentation.csv  プレゼン用 (大分類・抽出対象イベント・調査範囲・安全余裕低下の候補・潜在的リスク)
  event_summary_presentation_reference.csv  プレゼン用の参考調査 (別枠)
  group_summary.csv               大分類別の集計 (今回の全量の行)
  consistency.csv                 項目別・大分類別の和と、重複を除いた全体 (二次の場面・一次の本) の照合
  item_map.csv                    全量の項目 → 行
  notes.txt                       プレゼン用の注記 (暫定の表示を含む)
件数を更新するときは、設定の stage1_run・stage2_run・status を変えて新しい run ID で出し直す。
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
DASH = "—"


def load(cfg):
    sc = pd.read_csv(REPO / cfg["stage2_run"] / "scenes.csv")
    ev = pd.read_csv(REPO / cfg["stage1_run"] / "events_all.csv", usecols=["seg", "item", "type", "flagged", "pop"], low_memory=False)
    ev = ev[(ev.flagged == True) & (ev["pop"] == "full")]
    return sc, ev


def detail_row(r, frame, sc, ev, cfg):
    """1 行の詳細 (区分ごとの場面数・一次の本数・出典)"""
    cls = cfg["classes"]
    d = {"枠": frame, "大分類": r["group"], "抽出対象イベント": r["event"], "調査範囲の区分": r["kind"], "調査範囲": r["scope"],
         **{k: pd.NA for k in cls}, "安全余裕低下の候補": pd.NA, "一次の本数": pd.NA, "出典": "", "注記": r.get("note", "")}
    if "items" in r:
        s = sc[sc.item_cls.isin(r["items"])]
        d.update({k: int((s.cls == v).sum()) for k, v in cls.items()})
        d["一次の本数"] = int(ev[ev.item.isin(r["items"])].seg.nunique())
        d["出典"] = f"一次 {Path(cfg['stage1_run']).name}・二次 {Path(cfg['stage2_run']).name}"
    elif "items_x" in r:
        d["一次の本数"] = int(ev[ev.item.isin(r["items_x"])].seg.nunique())
        d["出典"] = f"一次 {Path(cfg['stage1_run']).name} (二次なし)"
    elif "prior" in r:
        d.update(r["prior"]); d["出典"] = "過去の調査 (注記の run)"
    if all(pd.notna(d[k]) for k in cfg["candidate_cols"]):
        d["安全余裕低下の候補"] = int(sum(d[k] for k in cfg["candidate_cols"]))
    return d


def present(D):
    """プレゼン用: 未評価・観測困難・二次なしは「—」"""
    P = D[["大分類", "抽出対象イベント", "調査範囲の区分", "安全余裕低下の候補", "潜在的リスク"]].rename(columns={"調査範囲の区分": "調査範囲"}).copy()
    for c in ("安全余裕低下の候補", "潜在的リスク"):
        P[c] = P[c].map(lambda v: DASH if pd.isna(v) else str(int(v)))
    return P


def groups_and_check(D, sc, ev, cfg):
    cls = list(cfg["classes"]); F = D[(D.枠 == "本表") & (D.調査範囲の区分 == "今回の全量")]
    G = F.groupby("大分類", sort=False)[cls + ["安全余裕低下の候補"]].sum().astype(int)
    # 大分類ごとの重複を除いた本数 (安全余裕低下の候補・潜在的リスクの場面がある本)
    imap = {i: g for r in cfg["rows"] if "items" in r for i, g in [(i, r["group"]) for i in r["items"]]}
    s = sc.assign(grp=sc.item_cls.map(imap))
    cand = s[s.cls.isin([cfg["classes"][k] for k in cfg["candidate_cols"]])]; lat = s[s.cls == "潜在的リスク"]
    G["安全余裕低下の候補の本数"] = cand.groupby("grp").seg.nunique().reindex(G.index).fillna(0).astype(int)
    G["潜在的リスクの本数"] = lat.groupby("grp").seg.nunique().reindex(G.index).fillna(0).astype(int)
    G.loc["合計 (大分類の和)"] = G.sum()
    abc = ev[ev.type.isin(["a", "b", "c"])]
    tot = {**{k: int((sc.cls == v).sum()) for k, v in cfg["classes"].items()},
           "安全余裕低下の候補": int(sc.cls.isin([cfg["classes"][k] for k in cfg["candidate_cols"]]).sum()),
           "安全余裕低下の候補の本数": int(cand.seg.nunique()), "潜在的リスクの本数": int(lat.seg.nunique())}
    G.loc["全体 (重複を除く)"] = pd.Series(tot)
    C = []
    for k in cls + ["安全余裕低下の候補"]:
        rs, gs, t = int(F[k].sum()), int(G.loc["合計 (大分類の和)", k]), tot[k]
        C.append(dict(指標=f"{k} (場面)", 項目別の和=rs, 大分類別の和=gs, 全体_重複除く=t, 一致=rs == gs == t))
    for k in ("安全余裕低下の候補の本数", "潜在的リスクの本数"):
        C.append(dict(指標=f"{k} (本)", 項目別の和=pd.NA, 大分類別の和=int(G.loc["合計 (大分類の和)", k]), 全体_重複除く=tot[k],
                      一致=pd.NA, 備考="1 本に複数の大分類の場面があると、大分類の和は全体より大きい"))
    C.append(dict(指標="二次の全場面", 項目別の和=int(F[cls].sum().sum()), 大分類別の和=pd.NA, 全体_重複除く=len(sc), 一致=int(F[cls].sum().sum()) == len(sc)))
    C.append(dict(指標="一次の本 (型 a・b・c の和集合)", 項目別の和=int(F.一次の本数.sum()), 大分類別の和=pd.NA, 全体_重複除く=int(abc.seg.nunique()),
                  一致=pd.NA, 備考="行どうしで本が重なるので、項目別の和は和集合より大きい"))
    C = pd.DataFrame(C)
    assert C.loc[C.一致.notna(), "一致"].astype(bool).all(), C.to_string()
    missing = set(sc.item_cls) - set(imap)
    assert not missing, f"行に割り当てていない項目: {missing}"
    return G, C, tot, int(abc.seg.nunique())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config))
    out = REPO / a.out; out.mkdir(parents=True, exist_ok=False)
    sc, ev = load(cfg)
    rows = [detail_row(r, "本表", sc, ev, cfg) for r in cfg["rows"]] + [detail_row(r, "参考調査", sc, ev, cfg) for r in cfg["reference_rows"]]
    D = pd.DataFrame(rows)
    G, C, tot, n_abc = groups_and_check(D, sc, ev, cfg)
    total = {"枠": "本表", "大分類": "合計 (重複排除後)", "抽出対象イベント": "今回の全量の行の和 (1 場面は 1 行だけ)", "調査範囲の区分": "今回の全量",
             "調査範囲": "全 43,683 本", **{k: tot[k] for k in cfg["classes"]}, "安全余裕低下の候補": tot["安全余裕低下の候補"],
             "一次の本数": n_abc, "出典": D.出典[D.調査範囲の区分 == "今回の全量"].iloc[0], "注記": "過去の全量・標本調査の行は含めない。一次の本数は型 a・b・c の和集合"}
    main_rows = D[D.枠 == "本表"]
    Dall = pd.concat([main_rows, pd.DataFrame([total]), D[D.枠 == "参考調査"]], ignore_index=True)
    Dall.insert(0, "状態", cfg["status"])
    Dall.to_csv(out / "event_summary_detail.csv", index=False, encoding="utf-8-sig")
    P = present(pd.concat([main_rows, pd.DataFrame([total])], ignore_index=True))
    P.to_csv(out / "event_summary_presentation.csv", index=False, encoding="utf-8-sig")
    present(D[D.枠 == "参考調査"]).to_csv(out / "event_summary_presentation_reference.csv", index=False, encoding="utf-8-sig")
    G.to_csv(out / "group_summary.csv", encoding="utf-8-sig"); C.to_csv(out / "consistency.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([(i, r["event"]) for r in cfg["rows"] + cfg["reference_rows"] for i in r.get("items", []) + r.get("items_x", [])],
                 columns=["item", "row"]).to_csv(out / "item_map.csv", index=False)
    (out / "notes.txt").write_text(f"状態: {cfg['status']}\n" + "\n".join(f"- {n}" for n in cfg["notes"]) + "\n")
    shutil.copy(REPO / a.config, out / "config_used_event_summary.yaml")
    me = Path(__file__).resolve().relative_to(REPO)
    sha = {p: hashlib.sha256(open(REPO / p, "rb").read()).hexdigest() for p in [a.config, str(me)]}
    (out / "used_sha256.txt").write_text("".join(f"{v}  {k}\n" for k, v in sha.items()))
    (out / "summary.json").write_text(json.dumps({"status": cfg["status"], "scenes": int(len(sc)), "segs_abc": n_abc, **tot}, ensure_ascii=False, indent=1))
    print(P.to_string(), G.to_string(), C.to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
