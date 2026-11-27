"""T3 (候補の評価) の採点: AI の判定 (ヒヤリハットの判定) を、人の判定と突き合わせる。

    uv run python scripts/report/ai_dev_eval_score_t3.py --judgments reports/ca/ai_dev_structure/eval/results/<code>/t3_judgments.csv

judgments の列: case_id, phenomenon, near_miss, alt_cause, confidence, evidence_quality, note
  phenomenon・near_miss は「あり」「なし」「判断できない」。
正解は .eval_sealed/t3_key.csv (人の判定。positive = risky、normal = 通常運転、boundary = 境界)。評価のセッションでは読ませない。
TP・FP・FN・TN・Precision・Recall・F1 は positive と normal だけで出す (境界は別に内訳を出す)。「判断できない」は、判断不能率に数え、P・R の分母から除く。
現象の判定には人の正解が無いので、件数の内訳だけを出す。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def score(J: pd.DataFrame, K: pd.DataFrame) -> dict:
    D = K.merge(J, on="case_id", how="left")
    D["near_miss"] = D["near_miss"].fillna("未回答")
    pn = D[D.stratum.isin(["positive", "normal"])]
    decided = pn[pn.near_miss.isin(["あり", "なし"])]
    tp = int(((decided.stratum == "positive") & (decided.near_miss == "あり")).sum())
    fp = int(((decided.stratum == "normal") & (decided.near_miss == "あり")).sum())
    fn = int(((decided.stratum == "positive") & (decided.near_miss == "なし")).sum())
    tn = int(((decided.stratum == "normal") & (decided.near_miss == "なし")).sum())
    errors = D[((D.stratum == "positive") & (D.near_miss == "なし")) | ((D.stratum == "normal") & (D.near_miss == "あり"))]
    return {
        "n_cases": len(D), "n_answered": int((D.near_miss != "未回答").sum()),
        "confusion_positive_normal": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "f1": round(2 * tp / (2 * tp + fp + fn), 3) if (2 * tp + fp + fn) else None,
        "agreement_decided": round((tp + tn) / len(decided), 3) if len(decided) else None,
        "undecided_rate": round(float((D.near_miss == "判断できない").mean()), 3),
        "boundary_breakdown": D[D.stratum == "boundary"].near_miss.value_counts().to_dict(),
        "phenomenon_breakdown": D.get("phenomenon", pd.Series(dtype=str)).fillna("未回答").value_counts().to_dict(),
        "errors_for_reason_coding": errors[["case_id", "stratum", "near_miss", "alt_cause", "note"]].to_dict("records"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judgments", type=Path, required=True)
    ap.add_argument("--key", type=Path, default=ROOT / ".eval_sealed/t3_key.csv")
    a = ap.parse_args()
    print(json.dumps(score(pd.read_csv(a.judgments), pd.read_csv(a.key)), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
