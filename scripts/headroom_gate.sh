#!/bin/zsh
# Headroom gate: train ACT on the CLEAN corpus and evaluate several checkpoints.
#
# The point is not just "is the clean baseline high enough to measure a defect against"
# but, if it is not, WHY: a flat curve across checkpoints means the policy is wrong for
# this corpus, a still-rising one means the step budget is too small. Phase 7 could not
# tell those apart, which is what made its negative result expensive.
set -u
ROOT=$HOME/hvdq-p8
PY=$ROOT/.venv/bin
SRC=/Users/aviad/.cache/huggingface/lerobot/hub/datasets--lerobot--pusht/snapshots/b1c3ecbae7f244acc039a3dbc255a00dad1372b9
STEPS=${1:-20000}
SAVE=${2:-5000}
NEP=${3:-50}
mkdir -p $ROOT/results

TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 \
$PY/lerobot-train --policy.type=act --policy.device=mps --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/pusht --dataset.root="$SRC" \
  --output_dir="$ROOT/out/gate_clean" --job_name=gate_clean --batch_size=64 \
  --steps=$STEPS --save_freq=$SAVE --log_freq=500 --num_workers=1 --env_eval_freq=0 \
  --seed=1000 --trackio.enable=false > $ROOT/results/gate_clean.train.log 2>&1 || exit 1
echo "TRAIN DONE"

for CK in $ROOT/out/gate_clean/checkpoints/[0-9]*(N); do
  S=$(basename $CK)
  TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 \
  $PY/lerobot-eval --policy.path="$CK/pretrained_model" --policy.device=mps \
    --env.type=pusht --eval.n_episodes=$NEP --eval.batch_size=10 \
    --output_dir="$ROOT/out/gate_eval_$S" --seed=7000 \
    > $ROOT/results/gate_eval_$S.log 2>&1 || exit 1
  echo "EVAL DONE $S"
done
echo "GATE COMPLETE"
