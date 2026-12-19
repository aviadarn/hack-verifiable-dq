#!/bin/zsh
# The 8-arm desync sweep. Arms are ordered so that an interruption still leaves a usable
# experiment: the whole seed-1 rate ladder and a clean arm finish before any seed-2 replicate
# starts. clean_s1000 is the headroom gate's own run, reused, so only 7 trainings are needed.
set -u
ROOT=$HOME/hvdq-p8
NEP=500
STEPS=20000
for spec in \
  "clean_s1000 0    0 0 1000" \
  "r10_s1      0.1  5 1 1000" \
  "r25_s1      0.25 5 1 1000" \
  "r50_s1      0.5  5 1 1000" \
  "clean_s1001 0    0 0 1001" \
  "r10_s2      0.1  5 2 1001" \
  "r25_s2      0.25 5 2 1001" \
  "r50_s2      0.5  5 2 1001" \
; do
  set -- ${=spec}
  echo "=== ARM START $1 $(date '+%H:%M:%S')"
  $ROOT/tools/run_arm.sh "$1" "$2" "$3" "$4" "$5" $STEPS $NEP || { echo "ARM FAILED $1"; exit 1; }
done
echo "SWEEP COMPLETE $(date '+%H:%M:%S')"
