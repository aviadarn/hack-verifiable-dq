"""Oracle check for a planted desync corpus.

Compares a corrupted corpus against its source and its own truth.json, and reports
`missing` (claimed changed, actually unchanged) and `unexpected` (changed, never claimed)
separately. A grader is never scored until this prints 0 of each: a detector measured on a
corpus whose own ground truth is wrong cannot be interpreted at all.

Usage: verify_desync.py <source_root> <corrupted_root>
Exit 0 only if every check passes.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_frames(root: Path) -> pd.DataFrame:
    """Concatenate every data shard in episode/frame order."""
    files = sorted(root.glob("data/chunk-*/file-*.parquet"))
    if not files:
        raise SystemExit(f"no parquet shards under {root}/data")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)


def columns_equal(a: pd.Series, b: pd.Series) -> bool:
    """True if two columns are bit-identical, whether their cells are scalars or arrays."""
    try:
        return np.array_equal(np.stack(a.to_numpy()), np.stack(b.to_numpy()))
    except (ValueError, TypeError):
        return a.equals(b)


def expected_shift(actions: np.ndarray, k: int) -> np.ndarray:
    """The action track slid k frames later, holding the edge value. Mirrors the injector."""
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
    src_root, bad_root = Path(sys.argv[1]), Path(sys.argv[2])
    truth = json.loads((bad_root / "truth.json").read_text())
    k = truth["shift_frames"]
    claimed = {p["episode_index"] for p in truth["planted"]}

    src, bad = load_frames(src_root), load_frames(bad_root)
    if len(src) != len(bad):
        print(f"FAIL row count {len(src)} -> {len(bad)}")
        return 1
    if set(src.columns) != set(bad.columns):
        print(f"FAIL columns differ: {set(src.columns) ^ set(bad.columns)}")
        return 1
    bad = bad[list(src.columns)]  # shard writers may reorder columns; compare by name

    # Every column except `action` must be bit-identical: the observations, the timestamps and
    # the episode bookkeeping are what a time desync leaves untouched, and a check that found
    # the defect by noticing a changed observation would be reading an artifact of injection.
    untouched_ok = True
    for col in src.columns:
        if col == "action":
            continue
        if not columns_equal(src[col], bad[col]):
            print(f"FAIL column `{col}` changed; a desync must touch only `action`")
            untouched_ok = False

    missing, unexpected, wrong_shift = [], [], []
    for ep, g_src in src.groupby("episode_index"):
        g_bad = bad[bad["episode_index"] == ep]
        a_src = np.stack(g_src["action"].to_numpy())
        a_bad = np.stack(g_bad["action"].to_numpy())
        changed = not np.array_equal(a_src, a_bad)
        if ep in claimed and not changed:
            missing.append(int(ep))
        elif ep not in claimed and changed:
            unexpected.append(int(ep))
        elif ep in claimed:
            if not np.array_equal(a_bad, expected_shift(a_src, k)):
                wrong_shift.append(int(ep))

    rows_changed = int(
        (~np.all(np.stack(src["action"].to_numpy()) == np.stack(bad["action"].to_numpy()), axis=1)).sum()
    )

    print(f"corpus            {bad_root.name}")
    print(f"claimed episodes  {len(claimed)}")
    print(f"missing           {len(missing)} {missing if missing else ''}")
    print(f"unexpected        {len(unexpected)} {unexpected if unexpected else ''}")
    print(f"wrong shift       {len(wrong_shift)} {wrong_shift if wrong_shift else ''}")
    print(f"rows changed      {rows_changed} (truth claims {truth['rows_changed']})")
    print(f"non-action cols   {'identical' if untouched_ok else 'CHANGED'}")

    ok = (
        not missing
        and not unexpected
        and not wrong_shift
        and untouched_ok
        and rows_changed == truth["rows_changed"]
    )
    print("VERDICT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
