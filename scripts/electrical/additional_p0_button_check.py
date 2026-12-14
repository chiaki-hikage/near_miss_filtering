"""追加調査の P0: スイッチの操作そのものが記録に出るかを数える (docs/electrical_additional_plan.md §3.2 P0 (c))。

トヨタ: DSU_CRUISE (869) のボタンの印と ADAS_TOGGLE_STATE (1779) の印が、本の中で変わるかを記録のバス (src) ごとに数える。
VW: GRA_ACC_01 (299) のボタンの印の押下 (0→1) を数える。
    uv run python scripts/electrical/additional_p0_button_check.py --config configs/electrical/additional_p0_probe.yaml --out out/electrical/<run>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from near_miss.io.rlog import load_schema, _decompress, complete_prefix  # noqa: E402


def frames(path: Path, schema, ids: set[int]):
    """指定の ID の受信フレーム (src < 128) を (src, addr, bytes) で返す。"""
    raw = complete_prefix(_decompress(path))
    out = []
    for m in schema.Event.read_multiple_bytes(raw):
        if m.which() != "can":
            continue
        for f in m.can:
            if f.src < 128 and f.address in ids:
                out.append((f.src, f.address, bytes(f.dat)))
    return out


def toyota_bits(fr, bits):
    """印ごと・src ごとに、フレームの数・1 の数・変わり目の数・長さ (バイト) を返す。"""
    rows = []
    for cid, by, bi, name in bits:
        for src in sorted({s for s, a, _ in fr if a == cid}):
            d = [x for s, a, x in fr if a == cid and s == src]
            v = np.array([(x[by] >> bi) & 1 if len(x) > by else -1 for x in d])
            rows.append(dict(name=name, can_id=cid, src=src, n=len(v), dlc=int(np.median([len(x) for x in d])),
                             n_on=int((v == 1).sum()), n_trans=int(np.abs(np.diff(v[v >= 0])).sum()) if len(v) > 1 else 0))
    return rows


def vw_presses(fr, bits):
    a = np.array([int.from_bytes(x[:4], "little") for s, _, x in fr if s == 0])
    rows = []
    for name, b in bits.items():
        x = (a >> b) & 1 if len(a) else np.zeros(1, int)
        rows.append(dict(name=name, src=0, n=len(a), n_on=int(x.sum()), n_press=int((np.diff(x) == 1).sum()) if len(x) > 1 else 0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / a.config))
    bc = cfg["button_check"]
    sv = yaml.safe_load(open(REPO / cfg["survey_config"]))
    segs = pd.read_csv(REPO / cfg["segments_csv"], low_memory=False)
    schema = load_schema()
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t = segs[segs.make == "TOYOTA"].sample(bc["toyota_n"], random_state=cfg["seed"])
    ids = {b[0] for b in bc["toyota_bits"]}
    for _, r in t.iterrows():
        fr = frames(REPO / sv["sample"]["toyota_root"] / r.seg / "rlog.zst", schema, ids)
        rows += [dict(seg=r.seg, make="TOYOTA", key=r.key, **x) for x in toyota_bits(fr, bc["toyota_bits"])]
    v = segs[segs.make == "VW"].sample(bc["vw_n"], random_state=cfg["seed"])
    for _, r in v.iterrows():
        fr = frames(REPO / sv["sample"]["vw_root"] / r.seg / "rlog.zst", schema, {bc["vw_id"]})
        rows += [dict(seg=r.seg, make="VW", key=r.key, can_id=bc["vw_id"], **x) for x in vw_presses(fr, bc["vw_bits"])]
    df = pd.DataFrame(rows)
    df.to_csv(out / "button_check.csv", index=False)
    ty = df[df.make == "TOYOTA"].groupby(["name", "src", "dlc"]).agg(
        segs=("seg", "nunique"), segs_on=("n_on", lambda x: int((x > 0).sum())), segs_trans=("n_trans", lambda x: int((x > 0).sum())),
        trans_med=("n_trans", "median")).reset_index()
    vw = df[df.make == "VW"].groupby("name").agg(segs=("seg", "nunique"), segs_press=("n_press", lambda x: int((x > 0).sum())),
                                                  presses=("n_press", "sum"), max_per_seg=("n_press", "max")).reset_index()
    ty.to_csv(out / "button_check_toyota_summary.csv", index=False)
    vw.to_csv(out / "button_check_vw_summary.csv", index=False)
    print(ty.to_string()); print(vw.to_string())


if __name__ == "__main__":
    main()
