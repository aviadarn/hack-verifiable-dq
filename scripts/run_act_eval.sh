#!/bin/zsh
# Rollout eval of one ACT checkpoint on the so101-cook harness, in 3 parallel lanes.
# Usage: run_eval.sh <checkpoint-step> <episodes>
set -u
STEP=${1:-080000}
EPS=${2:-50}
CK=$HOME/so101run-mac1/act/out/act_mac1/checkpoints/$STEP/pretrained_model
PY=$HOME/so101run-mac1/eval/.venv/bin/python
EV=$HOME/so101run-mac1/act/eval_act.py
OUT=$HOME/so101run-mac1/eval/results/$STEP
mkdir -p "$OUT"
cd $HOME/Documents/so101-cook || exit 1

lane() {  # lane <name> <tests>
  "$PY" "$EV" --policy "$CK" --episodes "$EPS" --tests "$2" \
    --gif-dir "$OUT/gifs" --json "$OUT/$1.json" > "$OUT/$1.log" 2>&1 &
  echo "lane $1 pid $! : $2"
}

lane recipe "recipe"
lane steps_a "place_cucumber,place_tomato,place_onion,pour_parsley"
lane steps_b "pour_olive_oil,pour_lemon_juice,add_salt,stir"
wait
echo "ALL LANES DONE $STEP"
