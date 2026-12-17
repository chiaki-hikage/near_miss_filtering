#!/bin/bash
# 全量の特徴量の抽出 (P1 → 通信) を 8 個の独立したプロセスで流す (ProcessPool は使わない)。止まっても同じコマンドで続きから流せる。
#   bash scripts/electrical/run_full_extract.sh out/electrical/<P1 の run> out/electrical/<通信の run> [nparts]
set -u
P1=$1; CC=$2; N=${3:-8}
FULL=out/electrical/20261216_r72_full_segment_list/segments_full.csv
mkdir -p "$P1" "$CC"
date +"start p1 %F %T" >> "$P1/run.log"
for p in $(seq 0 $((N-1))); do
  uv run python -W ignore scripts/electrical/additional_extract.py --config configs/electrical/full_extract.yaml --out "$P1" --part $p --nparts $N 2>>"$P1/stderr_part$p.txt" &
done
wait
date +"end p1 %F %T" >> "$P1/run.log"
date +"start comm %F %T" >> "$CC/run.log"
for p in $(seq 0 $((N-1))); do
  uv run python -W ignore scripts/electrical/can_comm_extract.py --config configs/electrical/can_comm_full.yaml --segments $FULL --out "$CC" --part $p --nparts $N 2>>"$CC/stderr_part$p.txt" &
done
wait
date +"end comm %F %T" >> "$CC/run.log"
