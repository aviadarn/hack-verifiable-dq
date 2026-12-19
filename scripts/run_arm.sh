#!/bin/zsh
# One arm of the desync sweep: inject, train, evaluate, record.
# Usage: run_arm.sh <name> <rate> <shift_frames> <inject_seed> <train_seed> <steps> <eval_episodes>
#
# Eval settings are the ones the clean headroom gate established, not lerobot's defaults:
#   n_action_steps=20   ACT's default 100 executes a third of a PushT episode open-loop and
#                       scores 0/200; 20 scores 20/200 on the same weights. Selected on
#                       seed 7000 by avg_max_reward, confirmed on seed 8000 (200 episodes).
#   use_async_envs=false the env worker process dies importing numpy on this machine, and the
#                       main-process path is also 23x faster (0.34 s/episode vs 17.5).
#   seed 9000           held out from both the selection seed (7000) and the confirmation
#                       seed (8000). Every arm shares it, so the matched comparison is paired.
# Primary endpoint is avg_max_reward (graded coverage), not pc_success: the clean baseline is
# 10% success, which floors out under any real defect, exactly as Phase 7 did.
set -u
NAME=$1; RATE=$2; SHIFT=$3; ISEED=$4; TSEED=$5; STEPS=$6; NEP=$7
ROOT=$HOME/hvdq-p8
SRC=/Users/aviad/.cache/huggingface/lerobot/hub/datasets--lerobot--pusht/snapshots/b1c3ecbae7f244acc039a3dbc255a00dad1372b9
DS=$ROOT/corpora/$NAME
OUT=$ROOT/out/$NAME
PY=$ROOT/.venv/bin
NACT=20
ESEED=9000
mkdir -p $ROOT/results $ROOT/corpora

if [ "$RATE" = "0" ]; then
  DSROOT=$SRC                      # the clean corpus, untouched
else
  [ -d "$DS" ] || $PY/python $ROOT/tools/inject_desync.py "$SRC" "$DS" \
      --rate $RATE --shift $SHIFT --seed $ISEED >> $ROOT/results/$NAME.inject.log 2>&1 || exit 1
  DSROOT=$DS
fi

if [ ! -d "$OUT/checkpoints/last" ]; then
TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 \
$PY/lerobot-train --policy.type=act --policy.device=mps --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/pusht --dataset.root="$DSROOT" \
  --output_dir="$OUT" --job_name="$NAME" --batch_size=64 --steps=$STEPS \
  --save_freq=$STEPS --log_freq=500 --num_workers=1 --env_eval_freq=0 \
  --seed=$TSEED --trackio.enable=false > $ROOT/results/$NAME.train.log 2>&1 || exit 1
fi

TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 \
$PY/lerobot-eval --policy.path="$OUT/checkpoints/last/pretrained_model" --policy.device=mps \
  --policy.n_action_steps=$NACT --env.type=pusht --eval.n_episodes=$NEP --eval.batch_size=20 \
  --eval.use_async_envs=false \
  --output_dir="$ROOT/out/eval_$NAME" --seed=$ESEED > $ROOT/results/$NAME.eval.log 2>&1 || exit 1

$PY/python - "$NAME" "$RATE" "$SHIFT" "$ISEED" "$TSEED" "$STEPS" "$NACT" "$ESEED" <<'PYEOF'
import json, sys, os, statistics, math
name, rate, shift, iseed, tseed, steps, nact, eseed = sys.argv[1:9]
root = os.path.expanduser("~/hvdq-p8")
d = json.load(open(f"{root}/out/eval_{name}/eval_info.json"))
o = d["overall"]; mx = d["per_task"][0]["metrics"]["max_rewards"]
truth = f"{root}/corpora/{name}/truth.json"
rec = {
    "arm": name, "requested_rate": float(rate), "shift_frames": int(shift),
    "inject_seed": int(iseed), "train_seed": int(tseed), "steps": int(steps),
    "n_action_steps": int(nact), "eval_seed": int(eseed),
    "n_episodes": o["n_episodes"], "n_success": o["n_success"],
    "pc_success": o["pc_success"], "pc_success_ci95": o["pc_success_ci95"],
    "avg_max_reward": o["avg_max_reward"],
    "max_reward_sem": statistics.stdev(mx) / math.sqrt(len(mx)),
    "median_max_reward": statistics.median(mx),
    "n_above_0.8": sum(1 for r in mx if r >= 0.8),
    "max_rewards": mx,
    "truth": json.load(open(truth)) if os.path.exists(truth) else None,
}
json.dump(rec, open(f"{root}/results/arm_{name}.json", "w"), indent=1)
print(f"{name}: avg_max_reward={o['avg_max_reward']:.3f} "
      f"success={o['n_success']}/{o['n_episodes']}")
PYEOF

echo "ARM DONE $NAME rate=$RATE shift=$SHIFT iseed=$ISEED tseed=$TSEED"
