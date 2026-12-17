"""Load the Omnivore 1-second features the CaptainCook4D release ships.

One 1024-dimensional embedding per second of video, for all 384 recordings,
1.39 GB extracted. They describe the video and nothing else, so an annotation
defect leaves them untouched -- which is what makes them usable as the
independent reference an annotation can be checked against.

The release's own annotation README never mentions them; they come from the
feature_extractors repository's Box share.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hvdq.sources.captaincook4d import DEFAULT_ROOT

_FEATURE_DIR = "features/omnivore"
_SUFFIX = "_360p.mp4_1s_1s.npz"
_KEY = "arr_0"


def feature_path(recording_id: str, root: Path = DEFAULT_ROOT) -> Path:
    return Path(root) / _FEATURE_DIR / f"{recording_id}{_SUFFIX}"


def load_one(recording_id: str, root: Path = DEFAULT_ROOT) -> np.ndarray | None:
    """One recording's feature track, or None when it was never downloaded."""
    path = feature_path(recording_id, root)
    if not path.is_file():
        return None
    with np.load(path) as handle:
        return handle[_KEY].astype(np.float32)


def load_features(root: Path = DEFAULT_ROOT) -> dict[str, np.ndarray]:
    """Every feature track on disk, keyed by recording id.

    Around 1.4 GB in memory for the full release. Callers that need only part
    of the corpus should use load_one.
    """
    directory = Path(root) / _FEATURE_DIR
    if not directory.is_dir():
        raise FileNotFoundError(f"Omnivore feature directory missing: {directory}")

    tracks: dict[str, np.ndarray] = {}
    for path in sorted(directory.glob(f"*{_SUFFIX}")):
        recording_id = path.name[: -len(_SUFFIX)]
        with np.load(path) as handle:
            tracks[recording_id] = handle[_KEY].astype(np.float32)
    return tracks
