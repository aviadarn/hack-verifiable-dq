"""Load the CaptainCook4D release into the neutral episode model.

Written against the shipped files, not against the release's own
ANNOTATIONS.md, which misdescribes complete_step_annotations.json: that file is
a dict keyed by recording id, its field is person_id rather than person, it has
no is_error field, and its step list carries neither errors nor
modified_description. Error detail lives only in error_annotations.json.

The loader normalises two things and deliberately repairs nothing else:

  Timestamps are coerced to float. 502 of the 11,400 bounds ship as bare ints,
  so type is not a validity signal on this release.

  person_id is taken from complete_step_annotations.json, which disagrees with
  metadata/video_information.csv on 19 recordings. The release's own person
  split is disjoint under the JSON values and not under the CSV ones, which
  settles which is authoritative.

Everything else is passed through as shipped. The release contains 484
overlapping adjacent step pairs and 83 pairs out of chronological order, and
those are the false-positive baseline every grader is measured against. A
loader that tidied them would quietly inflate every precision figure in the
project.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from hvdq.schema import Episode, Step

#: Where the release sits on this machine. Override with HVDQ_CC4D_ROOT.
DEFAULT_ROOT = Path.home() / "Documents/cook-assist/data"

_ERRORS = "annotations/annotation_json/error_annotations.json"
_COMPLETE = "annotations/annotation_json/complete_step_annotations.json"
_METADATA = "annotations/metadata/video_information.csv"
_VIDEO_DIR = "video"
_VIDEO_SUFFIX = "_360p.mp4"


def video_durations(root: Path = DEFAULT_ROOT) -> dict[str, float]:
    """Recording length in seconds, from the release's own metadata.

    Only the duration column is read. The same file carries a person_id column
    that disagrees with complete_step_annotations.json on 19 recordings, and
    the release's own person split shows the CSV's version is the wrong one.

    The file holds 383 rows for 384 recordings, so one recording has no
    duration and callers must handle its absence.
    """
    path = Path(root) / _METADATA
    if not path.is_file():
        return {}
    durations: dict[str, float] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            recording_id = (row.get("recording_id") or "").strip()
            raw = (row.get("duration(sec)") or "").strip()
            if recording_id and raw:
                durations[recording_id] = float(raw)
    return durations


def local_recording_ids(root: Path = DEFAULT_ROOT) -> set[str]:
    """Recording ids whose video is actually downloaded.

    Only the mp4 files count. The release's own fetch script leaves a zero-byte
    .done marker beside each one, and counting those doubles the total.
    """
    video_dir = Path(root) / _VIDEO_DIR
    if not video_dir.is_dir():
        return set()
    return {
        path.name[: -len(_VIDEO_SUFFIX)]
        for path in video_dir.glob(f"*{_VIDEO_SUFFIX}")
        if path.is_file()
    }


def load_corpus(
    root: Path = DEFAULT_ROOT, *, local_video_only: bool = False
) -> tuple[Episode, ...]:
    """Read the release into episodes, sorted by recording id.

    Sorted so the corpus fingerprint and every seeded selection are stable
    across machines and filesystem orderings.
    """
    root = Path(root)
    errors_path = root / _ERRORS
    complete_path = root / _COMPLETE
    for path in (errors_path, complete_path):
        if not path.is_file():
            raise FileNotFoundError(f"CaptainCook4D annotation file missing: {path}")

    errors = json.loads(errors_path.read_text())
    complete = json.loads(complete_path.read_text())

    keep = local_recording_ids(root) if local_video_only else None
    durations = video_durations(root)

    episodes: list[Episode] = []
    for record in errors:
        recording_id = str(record["recording_id"])
        if keep is not None and recording_id not in keep:
            continue

        meta = complete.get(recording_id)
        if meta is None:
            raise KeyError(
                f"{recording_id} has error annotations but no entry in "
                f"{complete_path.name}; the two files are expected to cover the "
                f"same recordings"
            )

        steps = tuple(
            Step(
                step_id=int(raw["step_id"]),
                description=str(raw["description"]),
                start=float(raw["start_time"]),
                end=float(raw["end_time"]),
                error_tags=tuple(str(e["tag"]) for e in raw.get("errors", ())),
            )
            for raw in record["step_annotations"]
        )

        episodes.append(
            Episode(
                recording_id=recording_id,
                activity_id=int(record["activity_id"]),
                has_recorded_error=bool(record["is_error"]),
                steps=steps,
                person_id=str(meta["person_id"]),
                environment_id=str(meta["environment"]),
                duration_seconds=durations.get(recording_id),
            )
        )

    return tuple(sorted(episodes, key=_sort_key))


def _sort_key(episode: Episode) -> tuple[int, int]:
    """Numeric sort, so 1_9 precedes 1_10 rather than following it."""
    activity, _, counter = episode.recording_id.partition("_")
    return (int(activity), int(counter))
