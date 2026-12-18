"""Rollout eval for an ACT checkpoint, on the same harness that produced so101-cook/reports/eval.json.

ACT has no text input: the step reaches the model as a one-hot `observation.environment_state`
(cook.steps.STEP_CODE, N=8), exactly as make_act_dataset.py wrote it into the training data.
The eval loop itself (layouts, success monitors, frame budget) is so101-cook's, imported
unmodified, so the number is comparable to the SmolVLA 3/450.

Usage:
    eval_act.py --policy out/act_mac1/checkpoints/080000/pretrained_model --episodes 50
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

COOK = Path.home() / "Documents" / "so101-cook"
sys.path.insert(0, str(COOK))

KEY = "observation.environment_state"
N = 8
ROBOT_TYPE = "so101_follower"


def text_to_code() -> dict[str, int]:
    """Exact inverse of the instruction text -> step code. Verified collision-free (72 texts)."""
    from cook.steps import PARAPHRASES, RECIPE_TEXTS, STEP_CODE

    out: dict[str, int] = {}
    for src in (PARAPHRASES, RECIPE_TEXTS):
        for step_id, texts in src.items():
            for t in texts:
                prev = out.get(t)
                if prev is not None and prev != STEP_CODE[step_id]:
                    raise AssertionError(f"instruction {t!r} maps to two steps: {prev} and {STEP_CODE[step_id]}")
                out[t] = STEP_CODE[step_id]
    return out


def act_policy_act_fn(policy, pre, post, env, device: str, codes: dict[str, int]):
    """so101-cook's policy_act_fn with the text input replaced by the one-hot step id."""
    import torch
    from lerobot.policies.utils import prepare_observation_for_inference
    from so101_nexus.lerobot_dataset import dataset_row_to_sim_qpos, sim_qpos_to_dataset_row

    grip = env.gripper_limits
    eye = np.eye(N, dtype=np.float32)

    def act(obs, text, new_step):
        if new_step:  # drop the queued action chunk so the new step takes effect now
            policy.reset(); pre.reset(); post.reset()
        frame = {
            "observation.state": sim_qpos_to_dataset_row(obs["state"].astype(np.float64),
                                                         gripper_limits_rad=grip).astype(np.float32),
            "observation.images.wrist": obs["wrist_camera"],
            "observation.images.overhead": obs["overhead_camera"],
            KEY: eye[codes[text]],
        }
        with torch.inference_mode():
            batch = pre(prepare_observation_for_inference(frame, torch.device(device), "", ROBOT_TYPE))
            action = post(policy.select_action(batch))
        row = action.squeeze(0).cpu().numpy().astype(np.float64)
        return dataset_row_to_sim_qpos(row, gripper_limits_rad=grip)

    return act


def check_policy(policy_path: str) -> None:
    """Fail loudly rather than silently evaluating a policy that cannot see the step."""
    cfg = json.loads((Path(policy_path) / "config.json").read_text())
    if cfg.get("type") != "act":
        raise SystemExit(f"{policy_path} is policy type {cfg.get('type')!r}, not act")
    features = cfg.get("input_features", {})
    if KEY not in features:
        raise SystemExit(f"{policy_path} has no {KEY} input; it cannot know which step to do")
    shape = tuple(features[KEY].get("shape", ()))
    if shape != (N,):
        raise SystemExit(f"{KEY} has shape {shape}, expected ({N},)")


def evaluate(policy_path: str, tests: tuple[str, ...], episodes: int, device: str,
             gif_dir: Path | None, gifs_per_test: int = 3) -> dict[str, dict]:
    from cook.env import make_salad_env
    from cook.recipe import eval_spec
    from scripts.eval_policy import load_policy, run_policy_episode

    codes = text_to_code()
    env = make_salad_env()
    policy, pre, post = load_policy(policy_path, device)
    act = act_policy_act_fn(policy, pre, post, env, device, codes)
    out: dict[str, dict] = {}
    for test in tests:
        ok = 0
        for i in range(episodes):
            spec = eval_spec(test, i)
            frames = [] if gif_dir is not None and i < gifs_per_test else None
            success, steps_done, n = run_policy_episode(env, spec, act, frames_out=frames)
            ok += int(success)
            print(f"{test} #{i} seed {spec.seed} {'OK' if success else 'FAIL'} "
                  f"steps {steps_done}/{len(spec.steps)} frames {n}", flush=True)
            if frames:
                from PIL import Image

                gif_dir.mkdir(parents=True, exist_ok=True)
                ims = [Image.fromarray(f) for f in frames]
                ims[0].save(gif_dir / f"{test}_{i:02d}_{'ok' if success else 'fail'}.gif",
                            save_all=True, append_images=ims[1:], duration=60, loop=0)
        out[test] = {"successes": ok, "episodes": episodes}
        print(f"== {test}: {ok}/{episodes}", flush=True)
    env.close()
    return out


def main() -> int:
    import torch

    from cook.recipe import EVAL_TESTS

    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--tests", default=",".join(EVAL_TESTS))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--gif-dir", default="")
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    check_policy(args.policy)
    t0 = time.time()
    res = evaluate(args.policy, tuple(args.tests.split(",")), args.episodes, args.device,
                   Path(args.gif_dir) if args.gif_dir else None)
    total = sum(r["successes"] for r in res.values()), sum(r["episodes"] for r in res.values())
    payload = {"policy": args.policy, "device": args.device, "seconds": round(time.time() - t0),
               "tests": res, "total_successes": total[0], "total_episodes": total[1]}
    Path(args.json).write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps(payload, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
