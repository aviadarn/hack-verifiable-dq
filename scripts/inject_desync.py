"""Plant action/observation time desync into a LeRobot v3 dataset, and write a truth file.

The defect: within a chosen episode, the action column is shifted by k frames against the
observations, so state and action stop corresponding. Observations are untouched, so the
videos are reused as-is and nothing about the images reveals the defect. This is the
per-frame analogue of hack-verifiable-dq's `global_time_offset`, and it sits in the band
Phase 2b showed is invisible to every cheap annotation check.

Episodes are chosen by a seeded PCG64 draw, exactly as hvdq.defects.base does, so an arm is
reproducible from (seed, rate) alone.

Usage: inject_desync.py SRC DST --rate 0.25 --shift 5 --seed 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ACTION = "action"
EPISODE = "episode_index"


def choose_episodes(episodes: list[int], rate: float, seed: int) -> list[int]:
    """Seeded draw of the victims. Count space, not rate space (hvdq Truth.rate_is_honoured)."""
    target = rate * len(episodes)
    count = math.floor(target + 0.5)
    rng = np.random.Generator(np.random.PCG64(seed))
    picked = rng.choice(np.asarray(sorted(episodes)), size=count, replace=False)
    return sorted(int(e) for e in picked)


def shift_actions(actions: np.ndarray, k: int) -> np.ndarray:
    """Slide the action track k frames later against its observations, holding the edge value.

    Edge-holding rather than wrapping: a wrap would put the end of the episode at its start,
    which is a different (and much louder) defect than a desync.
    """
    if k == 0:
        return actions.copy()
    out = np.empty_like(actions)
    if k > 0:
        out[:k] = actions[0]
        out[k:] = actions[:-k]
    else:
        out[k:] = actions[-1]
        out[:k] = actions[-k:]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--shift", type=int, required=True, help="frames to slide actions by")
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()

    src, dst = Path(a.src).resolve(), Path(a.dst)
    if dst.exists():
        raise SystemExit(f"{dst} exists; refusing to overwrite")
    dst.mkdir(parents=True)
    shutil.copytree(src/"meta", dst/"meta")
    if (src/"videos").exists():
        (dst/"videos").symlink_to(src/"videos")   # observations are untouched

    files = sorted((src/"data").rglob("*.parquet"))
    all_eps: set[int] = set()
    for f in files:
        all_eps.update(int(v) for v in pq.read_table(f, columns=[EPISODE])[EPISODE].to_pylist())
    victims = set(choose_episodes(sorted(all_eps), a.rate, a.seed))

    planted, changed_rows, total_rows = [], 0, 0
    for f in files:
        t = pq.read_table(f)
        ep = np.asarray(t[EPISODE].to_pylist())
        act = np.asarray([np.ravel(v) for v in t[ACTION].to_pylist()], dtype=np.float32)
        total_rows += len(ep)
        new = act.copy()
        for e in sorted(victims):
            m = ep == e
            if not m.any():
                continue
            new[m] = shift_actions(act[m], a.shift)
            n = int((new[m] != act[m]).any(axis=1).sum())
            changed_rows += n
            planted.append({"episode_index": e, "frames": int(m.sum()), "rows_changed": n})
        width = new.shape[1]
        col = pa.FixedSizeListArray.from_arrays(pa.array(new.ravel().astype(np.float32)), width)
        t = t.drop_columns([ACTION]).append_column(ACTION, col).replace_schema_metadata(None)
        out = dst/f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, out)

    truth = {
        "defect_type": "action_time_desync",
        "shift_frames": a.shift,
        "requested_rate": a.rate,
        "seed": a.seed,
        "corpus_episodes": len(all_eps),
        "corpus_fingerprint": hashlib.sha256(
            json.dumps(sorted(all_eps)).encode()).hexdigest()[:16],
        "affected_episodes": len(victims),
        "achieved_rate": round(len(victims)/len(all_eps), 6),
        "rows_changed": changed_rows,
        "total_rows": total_rows,
        "planted": planted,
    }
    (dst/"truth.json").write_text(json.dumps(truth, indent=1) + "\n")
    print(f"wrote {dst}: {len(victims)}/{len(all_eps)} episodes "
          f"({truth['achieved_rate']:.3f}), shift {a.shift}, {changed_rows}/{total_rows} rows changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
