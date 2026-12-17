"""Loading CaptainCook4D into the neutral episode model.

These run against the real release on disk and skip without it. A loader is
exactly the place a benchmark acquires a silent bias, so the tests pin the
specific things Phase 0 found wrong with the release: timestamps that are
sometimes int, and a person_id that disagrees between two shipped files.
"""

import os
from pathlib import Path

import pytest

from hvdq.sources.captaincook4d import DEFAULT_ROOT, load_corpus, local_recording_ids

ROOT = Path(os.environ.get("HVDQ_CC4D_ROOT", DEFAULT_ROOT))

pytestmark = pytest.mark.skipif(
    not (ROOT / "annotations/annotation_json/error_annotations.json").exists(),
    reason=f"CaptainCook4D release not found under {ROOT}",
)


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(ROOT)


def test_the_whole_release_loads(corpus):
    assert len(corpus) == 384
    assert len({e.recording_id for e in corpus}) == 384


def test_episodes_come_back_in_a_stable_order(corpus):
    again = load_corpus(ROOT)
    assert [e.recording_id for e in corpus] == [e.recording_id for e in again]


def test_every_episode_carries_both_subgroup_labels(corpus):
    assert all(e.person_id is not None for e in corpus)
    assert all(e.environment_id is not None for e in corpus)
    assert len({e.person_id for e in corpus}) == 8
    assert len({e.environment_id for e in corpus}) == 10


def test_person_id_comes_from_the_annotation_json_not_the_metadata_csv(corpus):
    # Phase 0: the two shipped sources disagree on 19 recordings, and the
    # release's own person split proves complete_step_annotations.json is the
    # authoritative one. 1_42 is person 1 there and person 7 in the CSV.
    by_id = {e.recording_id: e for e in corpus}
    assert by_id["1_42"].person_id == "1"
    assert by_id["26_39"].person_id == "1"
    assert by_id["13_45"].person_id == "4"


def test_all_timestamps_are_floats_even_where_the_json_holds_ints(corpus):
    # 502 of 11,400 bounds ship as bare ints. Type is not a validity signal
    # here, so the loader normalises rather than reporting on it.
    for episode in corpus:
        for step in episode.steps:
            assert type(step.start) is float
            assert type(step.end) is float


def test_the_recorded_error_flag_matches_the_step_level_tags(corpus):
    # A clean invariant of the release, 384/384. If the loader broke it, the
    # real-versus-planted comparison would be scored against a wrong label.
    for episode in corpus:
        tagged = any(step.error_tags for step in episode.steps)
        assert episode.has_recorded_error == tagged


def test_the_release_error_totals_are_reproduced(corpus):
    assert sum(1 for e in corpus if e.has_recorded_error) == 220
    assert sum(len(s.error_tags) for e in corpus for s in e.steps) == 2574
    assert sum(len(e.steps) for e in corpus) == 5700


def test_skipped_steps_keep_the_sentinel(corpus):
    skipped = [s for e in corpus for s in e.steps if s.is_skipped]
    assert len(skipped) == 287
    assert all(s.start == -1.0 and s.end == -1.0 for s in skipped)


def test_the_pristine_corpus_still_contains_its_known_inconsistencies(corpus):
    # Phase 0 measured these in the release. They are not invariants, and a
    # grader will fire on them. If a future loader "helpfully" repaired them,
    # every false-positive baseline in the project would silently improve.
    overlaps = 0
    out_of_order = 0
    for episode in corpus:
        live = [s for s in episode.steps if not s.is_skipped]
        for before, after in zip(live, live[1:]):
            if after.start < before.end:
                overlaps += 1
            if after.start < before.start:
                out_of_order += 1
    assert overlaps == 484
    assert out_of_order == 83


def test_the_locally_downloaded_subset_is_the_balanced_ninety_six(corpus):
    local = local_recording_ids(ROOT)
    assert len(local) == 96
    by_activity: dict[int, int] = {}
    for episode in corpus:
        if episode.recording_id in local:
            by_activity[episode.activity_id] = by_activity.get(episode.activity_id, 0) + 1
    assert len(by_activity) == 24
    assert set(by_activity.values()) == {4}


def test_loading_only_the_local_subset_returns_exactly_those(corpus):
    local = load_corpus(ROOT, local_video_only=True)
    assert len(local) == 96
    assert {e.recording_id for e in local} == local_recording_ids(ROOT)


def test_a_missing_release_is_reported_by_path():
    with pytest.raises(FileNotFoundError, match="nowhere"):
        load_corpus(Path("/nowhere/at/all"))


def test_every_recording_has_a_video_duration(corpus):
    assert all(e.duration_seconds is not None for e in corpus)

    by_id = {e.recording_id: e for e in corpus}
    assert by_id["1_20"].duration_seconds == pytest.approx(681.15)
    assert by_id["12_43"].duration_seconds == pytest.approx(200.37)


def test_steps_end_within_their_video_only_up_to_csv_rounding(corpus):
    # This near-invariant is the only thing that makes a global time offset
    # detectable without reading pixels, so its exact slack sets the tolerance
    # any duration-bounds grader must use. The release's duration column is
    # rounded to two decimals, and 9 of 384 recordings overrun it by at most
    # 0.0048 s as a result. A grader with a tighter tolerance would report
    # those 9 clean recordings as defective.
    overruns = []
    for episode in corpus:
        live = [s for s in episode.steps if not s.is_skipped]
        if not live or episode.duration_seconds is None:
            continue
        overshoot = max(s.end for s in live) - episode.duration_seconds
        if overshoot > 0.0:
            overruns.append(overshoot)

    assert len(overruns) == 9
    assert max(overruns) < 0.005


def test_most_recordings_leave_real_headroom_after_their_last_step(corpus):
    # Recall of a duration-bounds grader is capped by this headroom: an offset
    # smaller than an episode's slack can never push a step past the end.
    headroom = sorted(
        episode.duration_seconds - max(s.end for s in episode.steps if not s.is_skipped)
        for episode in corpus
        if episode.duration_seconds is not None
        and any(not s.is_skipped for s in episode.steps)
    )
    median = headroom[len(headroom) // 2]
    assert median == pytest.approx(7.97, abs=0.05)


def test_reading_the_metadata_csv_does_not_override_person_id(corpus):
    # The CSV carries a person_id column that disagrees on 19 recordings. The
    # loader takes durations from it and nothing else.
    by_id = {e.recording_id: e for e in corpus}
    assert by_id["1_42"].person_id == "1"
    assert by_id["20_26"].person_id == "1"
