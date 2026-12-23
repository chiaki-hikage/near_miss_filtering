"""1 本の rlog の CAN の ID の一覧 (受信と panda の送信の写しを分ける) と、複数の src に出る ID の先後。

時刻は記録のまとまり (can のイベントの logMonoTime、約 10 ms) だけで、フレームごとの受信時刻は無い (CanData.busTime は廃止)。
先後はまとまりの時刻だけで比べる (分解能 約 10 ms)。同じまとまりの中の並び順は、panda の転送 (受信 → 送信の写し) で
写しが元より先に並ぶ例が多く (2026-12-22 の試し)、受信の順を表さないので、判定に使わない (列は参考に残す)。
この確かめの数は summary.json の order_check_forward に残す。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "electrical"))
from near_miss.io.rlog import load_schema, _decompress, complete_prefix, NS  # noqa: E402
from can_comm_octavia import dbc_names  # noqa: E402


def read_frames(path, schema):
    raw = complete_prefix(_decompress(path))
    T, A, S, D = [], [], [], []
    for msg in schema.Event.read_multiple_bytes(raw):
        if msg.which() == "can":
            t = msg.logMonoTime * NS
            for f in msg.can:
                T.append(t); A.append(f.address); S.append(f.src); D.append(bytes(f.dat).hex())
    fr = pd.DataFrame(dict(t=T, addr=np.asarray(A, np.int64), src=np.asarray(S, np.int64), dat=D))
    fr["seq"] = np.arange(len(fr))          # 記録の中の並び順 (まとまりの中の順を含む)
    fr["t"] -= fr.t.min()
    return fr


def id_table(fr, names):
    rows = []
    for (s, a), g in fr.groupby(["src", "addr"]):
        x = g.t.to_numpy(); nm, snd = names.get(a, ("", ""))
        rows.append(dict(src=int(s), addr_hex=f"0x{a:x}", addr=int(a), id_bits=29 if a > 0x7FF else 11, name=nm, sender=snd,
                         period_ms=round(float(np.median(np.diff(x))) * 1000, 1) if len(x) > 2 else np.nan,
                         n=len(x), first_t_s=round(float(x[0]), 3), last_t_s=round(float(x[-1]), 3)))
    return pd.DataFrame(rows)


def match_pair(ga, gb, max_lag):
    """ga の各フレームに、gb の同じ中身で時刻の最も近いフレームを対応づける (max_lag 以内)。"""
    out = []
    gb = gb.sort_values("seq")
    for key, ha in ga.groupby("dat"):
        hb = gb[gb.dat == key]
        if hb.empty:
            continue
        tb = hb.t.to_numpy(); sb = hb.seq.to_numpy()
        for t, s in zip(ha.t.to_numpy(), ha.seq.to_numpy()):
            i = np.searchsorted(tb, t)
            cand = [j for j in (i - 1, i) if 0 <= j < len(tb)]
            j = min(cand, key=lambda j: (abs(tb[j] - t), abs(sb[j] - s)))
            if abs(tb[j] - t) <= max_lag:
                out.append((t, s, tb[j], sb[j]))
    return np.array(out).reshape(-1, 4)


def order_pairs(fr, srcs, max_lag, min_share, names):
    rows = []
    sub = fr[fr.src.isin(srcs)]
    multi = sub.groupby("addr").src.nunique()
    for a in multi[multi > 1].index:
        ss = sorted(sub[sub.addr == a].src.unique())
        for i, sa in enumerate(ss):
            for sb in ss[i + 1:]:
                ga = fr[(fr.addr == a) & (fr.src == sa)]; gb = fr[(fr.addr == a) & (fr.src == sb)]
                m = match_pair(ga, gb, max_lag)
                n = len(m)
                if n == 0:
                    rows.append(dict(addr_hex=f"0x{a:x}", name=names.get(a, ("", ""))[0], src_a=sa, src_b=sb, n_a=len(ga), n_b=len(gb), n_matched=0, first="中身が一致しない (写しではない)"))
                    continue
                dt = m[:, 2] - m[:, 0]; same = dt == 0; ds = m[:, 3] - m[:, 1]
                r = dict(addr_hex=f"0x{a:x}", name=names.get(a, ("", ""))[0], src_a=sa, src_b=sb, n_a=len(ga), n_b=len(gb), n_matched=n,
                         n_a_first_batch=int((dt > 0).sum()), n_b_first_batch=int((dt < 0).sum()), n_same_batch=int(same.sum()),
                         n_same_batch_a_listed_first=int((same & (ds > 0)).sum()), n_same_batch_b_listed_first=int((same & (ds < 0)).sum()),
                         lag_b_minus_a_ms_median=round(float(np.median(dt)) * 1000, 1), lag_b_minus_a_ms_max=round(float(np.max(np.abs(dt))) * 1000, 1))
                r["first"] = (f"src {sa}" if r["n_a_first_batch"] >= min_share * n else f"src {sb}" if r["n_b_first_batch"] >= min_share * n
                              else "同時 (同じまとまり)" if r["n_same_batch"] >= min_share * n else "決まらない")
                rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(REPO / a.config)); out = REPO / a.out
    if out.exists():
        raise SystemExit(f"{out} が既にある")
    T = cfg["target"]; M = cfg["match"]; rx = cfg["rx_src"]; txmin = cfg["tx_src_min"]
    fr = read_frames(REPO / T["rlog"], load_schema()); names = dbc_names(REPO / T["dbc"])
    ids = id_table(fr, names)
    # 受信の src どうしの先後
    pr = order_pairs(fr, rx, M["max_lag_s"], M["min_share"], names)
    # 送信の写しと、その元の受信 (同じ ID・同じ中身) の対応
    tx_srcs = sorted(s for s in fr.src.unique() if s >= txmin)
    pt = order_pairs(fr, list(rx) + tx_srcs, M["max_lag_s"], M["min_share"], names)
    pt = pt[(pt.src_b >= txmin) & (pt.src_a < txmin)] if not pt.empty else pt
    fw = {int(k): int(v) for k, v in cfg["forward"].items()}
    if not pt.empty:
        pt["forward_path"] = [fw.get(int(r.src_b)) == int(r.src_a) for r in pt.itertuples()]
    rxt = ids[ids.src.isin(rx)].copy(); txt = ids[ids.src >= txmin].copy()
    def others(r, pool):
        o = sorted(set(pool[pool.addr == r.addr].src) - {r.src}); return " ".join(map(str, o))
    rxt["also_rx_src"] = [others(r, rxt) for r in rxt.itertuples()]
    rxt["also_tx_src"] = [others(r, txt) for r in rxt.itertuples()]
    fmap = {}
    for r in pr.itertuples():
        for s in (r.src_a, r.src_b):
            v = r.first if isinstance(r.first, str) else "対応なし"
            if v.startswith("src"):
                v += f" (約 {abs(r.lag_b_minus_a_ms_median):g} ms)"
            fmap.setdefault((r.addr_hex, s), []).append(f"{r.src_a}-{r.src_b}: {v}")
    rxt["first_received"] = ["; ".join(fmap.get((r.addr_hex, r.src), [])) for r in rxt.itertuples()]
    src_of = {}
    for r in pt.itertuples():
        if r.n_matched > 0 and r.forward_path:
            src_of.setdefault((r.addr_hex, r.src_b), []).append(f"src {r.src_a} ({r.n_matched}/{r.n_b} 対応, 遅れの中央値 {r.lag_b_minus_a_ms_median} ms)")
    txt["matched_rx_src"] = ["; ".join(src_of.get((r.addr_hex, r.src), [])) or "転送の元の受信が無い (panda からの送信)" for r in txt.itertuples()]
    key = ["src", "addr"]
    out.mkdir(parents=True)
    rxt.sort_values(key).to_csv(out / "can_ids_rx.csv", index=False)
    txt.sort_values(key).to_csv(out / "can_ids_tx.csv", index=False)
    pr.to_csv(out / "multi_src_order_rx.csv", index=False)
    pt.to_csv(out / "tx_vs_rx_order.csv", index=False)
    # 並び順の確かめ: 送信の写し (b) は元の受信 (a) より前には無いはず。同じまとまりで a が先に並ぶ割合
    chk = {}
    if not pt.empty:
        s = pt[(pt.n_matched > 0) & pt.forward_path]
        chk = dict(pairs="転送の経路 (config の forward) だけ", n_matched=int(s.n_matched.sum()), tx_in_earlier_batch=int(s.n_b_first_batch.sum()), same_batch=int(s.n_same_batch.sum()),
                   same_batch_rx_listed_first=int(s.n_same_batch_a_listed_first.sum()), same_batch_tx_listed_first=int(s.n_same_batch_b_listed_first.sum()))
    summ = dict(target=T["label"], duration_s=round(float(fr.t.max()), 2), frames_by_src={str(k): int(v) for k, v in fr.src.value_counts().sort_index().items()},
                ids_by_src={str(k): int(v) for k, v in ids.groupby("src").size().items()}, order_check_forward=chk, config=cfg)
    json.dump(summ, open(out / "summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "config"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
