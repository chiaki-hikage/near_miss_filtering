#!/usr/bin/env python3
"""comma2k19 の手元のチャンクで、雨・濡れた路面の高速走行がどれだけあるかを見る。

  uv run python scripts/hydroplaning/comma2k19_wet_local.py \
      --config configs/hydroplaning/comma2k19_wet_local.yaml --out out/hydroplaning/<run>

セグメントごとの preview.png に、comma1M の wet_score (score_comma1m_weather.py) をそのまま掛け、
CAN の車速 (4 輪速の平均) と 4 輪速の有無を並べる。wet_score は並べ替えの量で、濡れの判定は目視で行う。
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validate"))
from score_comma1m_weather import image_features, add_scores  # noqa: E402


def seg_row(seg: Path) -> dict:
    route = seg.parent.name
    dongle, rt = route.split("|")
    r = {"dongle": dongle, "route": route, "seg": int(seg.name), "date": rt[:10], "start_local": rt[12:].replace("-", ":")}
    pl = seg / "processed_log" / "CAN"
    try:
        v = np.load(pl / "speed" / "value").ravel() * 3.6
        w = np.load(pl / "wheel_speed" / "value")
        t = np.load(pl / "speed" / "t")
        r.update(v_med_kmh=float(np.median(v)), v_p90_kmh=float(np.percentile(v, 90)), v_max_kmh=float(v.max()),
                 dur_s=float(t[-1] - t[0]), n_wheels=int(w.shape[1]) if w.ndim == 2 else 1)
    except Exception as e:  # 欠けは欠けとして残す
        r["can_error"] = type(e).__name__
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(a.config)); out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    rows = []
    for root in cfg["roots"]:
        for img in sorted(Path(root).glob(f"*|*/*/{cfg['image']}")):
            r = seg_row(img.parent); r.update(image_features(img)); r["image"] = str(img); rows.append(r)
    df = add_scores(pd.DataFrame(rows))
    hs = cfg["high_speed_kmh"]
    df["wet_cand"] = (df.wet_score >= cfg["wet_min"]) & (~df.is_dark)
    df["high"] = df.v_med_kmh >= hs
    df.sort_values("wet_score", ascending=False).to_csv(out / "segments_wet.csv", index=False)

    # 目視用の一覧 (原寸に近い大きさ。小さく並べて数えない: docs/comma1M.md)
    top = df[~df.is_dark].sort_values("wet_score", ascending=False).head(cfg["contact_sheet_top"])
    sheet = out / "sheets"; sheet.mkdir()
    for i in range(0, len(top), 4):
        ims = [Image.open(p).convert("RGB") for p in top.image.iloc[i:i + 4]]
        W, H = ims[0].size; canvas = Image.new("RGB", (W * 2, H * 2), "white")
        for j, im in enumerate(ims): canvas.paste(im.resize((W, H)), ((j % 2) * W, (j // 2) * H))
        canvas.save(sheet / f"top_{i:02d}.jpg", quality=90)
    top[["route", "seg", "date", "start_local", "wet_score", "sat_mean", "val_mean", "v_med_kmh", "v_max_kmh"]].to_csv(
        sheet / "index.csv", index=False)

    by_date = df.groupby("date").agg(n_seg=("seg", "size"), n_wet=("wet_cand", "sum"),
                                     n_wet_high=("wet_cand", lambda s: int((s & df.loc[s.index, "high"]).sum())),
                                     wet_max=("wet_score", "max"))
    by_date.to_csv(out / "by_date.csv")
    summ = {"n_segments": int(len(df)), "n_routes": int(df.route.nunique()), "dongles": sorted(df.dongle.unique().tolist()),
            "dates": [str(df.date.min()), str(df.date.max())], "hours": round(float(df.dur_s.sum()) / 3600, 2),
            "n_dark": int(df.is_dark.sum()), "wet_min": cfg["wet_min"], "high_speed_kmh": hs,
            "n_wet_cand": int(df.wet_cand.sum()), "n_wet_cand_high": int((df.wet_cand & df.high).sum()),
            "n_high": int(df.high.sum()), "wheel_cols": sorted(df.n_wheels.dropna().astype(int).unique().tolist()),
            "wet_score_quantiles": {q: round(float(df.wet_score.quantile(q)), 3) for q in (0.5, 0.9, 0.99)},
            "note": "wet_score は並べ替えの量。濡れの判定は sheets/ の目視 (AI の暫定) で行う"}
    json.dump(summ, open(out / "summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1)); print(by_date.to_string())


if __name__ == "__main__":
    main()
