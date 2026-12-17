#!/usr/bin/env bash
# 電気・電子系の全量 (43,684 本) の抽出 (r77 P1・r78 通信) の後段。各段は新しい run に出し、既にあれば止まる (途中から流し直すときは、済んだ段を飛ばす引数 FROM を使う)。
#   bash scripts/electrical/run_full_post.sh [FROM] [TO]   FROM・TO = merge | p2 | comm | stage1 | stage2 | oos  (既定 merge から oos まで)
# 計画: docs/electrical_full_plan.md §7。並列は使わない (各段は 1 プロセス)
set -euo pipefail
cd "$(dirname "$0")/../.."
P1=out/electrical/20261216_r77_full_p1_extract
CM=out/electrical/20261216_r78_full_comm_extract
P2=out/electrical/20261216_r79_full_p2_screen
CS=out/electrical/20261216_r80_full_comm_screen
CR=out/electrical/20261216_r81_full_comm_review
S1=out/electrical/20261216_r82_full_stage1
S2=out/electrical/20261216_r83_full_stage2
OOS=out/electrical/20261216_r84_full_miss_check_oos
SEGS=out/electrical/20261216_r72_full_segment_list/segments_full.csv
FROM=${1:-merge}; TO=${2:-oos}
order=(merge p2 comm stage1 stage2 oos); go=0
log() { echo "$(date '+%F %T') $*" | tee -a out/electrical/full_post_run.log; }
for st in "${order[@]}"; do
  [[ $st == "$FROM" ]] && go=1
  [[ $go == 0 ]] && continue
  t0=$(date +%s); log "start $st"
  case $st in
    merge)
      uv run python scripts/electrical/merge_parts.py --run $P1 --segments $SEGS
      uv run python scripts/electrical/merge_parts.py --run $CM --segments $SEGS ;;
    p2)
      uv run python -W ignore scripts/electrical/additional_screen.py --config configs/electrical/additional_survey.yaml --p1 $P1 --out $P2
      uv run python -W ignore scripts/electrical/additional_screen_summary.py --config configs/electrical/additional_survey.yaml --p2 $P2 ;;
    comm)
      uv run python -W ignore scripts/electrical/can_comm_screen.py --config configs/electrical/can_comm_full.yaml --out $CS
      uv run python -W ignore scripts/electrical/can_comm_review.py --config configs/electrical/can_comm_full.yaml --out $CR ;;
    stage1)
      uv run python -W ignore scripts/electrical/stage1_screen.py --config configs/electrical/stage1_v2.yaml --out $S1 \
        --p1 $P1 --p2 $P2 --can-review $CR/episodes_review.csv --pop full ;;
    stage2)
      uv run python -W ignore scripts/electrical/stage2_classify.py --config configs/electrical/stage2.yaml --stage1 $S1 --p1 $P1 --out $S2 --pop full ;;
    oos)
      [[ -f $OOS/thresholds.json ]] || uv run python -W ignore scripts/electrical/miss_check_oos.py calibrate --config configs/electrical/stage1_v2.yaml --out $OOS   # 閾値は先に固定してよい (標本の本だけ)
      uv run python -W ignore scripts/electrical/miss_check_oos.py apply --config configs/electrical/stage1_v2.yaml --out $OOS --stage1 $S1 --stage2 $S2 ;;
  esac
  log "done $st $(( $(date +%s) - t0 )) s"
  [[ $st == "$TO" ]] && break
done
