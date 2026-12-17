"""What the language model is shown, and what it is deliberately not shown.

The point of this arm is a fair comparison: the model sees exactly what the
deterministic checks see -- the step list and the length of the video -- and
nothing else. Give it the recording id or the recipe name and it can key on
something the cheap checks never had, which would make any difference between
them uninterpretable.
"""

import pytest

from hvdq.llm.prompt import RUBRIC, render_episode
from hvdq.schema import Episode, Step


def episode(**overrides) -> Episode:
    base = dict(
        recording_id="22_7",
        activity_id=22,
        has_recorded_error=True,
        steps=(
            Step(0, "Crack the eggs into a bowl", 12.5, 48.25),
            Step(1, "Skipped entirely", -1.0, -1.0),
            Step(2, "Fry the tomatoes", 60.0, 180.0),
        ),
        person_id="6",
        environment_id="2",
        duration_seconds=400.0,
    )
    base.update(overrides)
    return Episode(**base)


def test_every_live_step_appears_with_its_timings():
    rendered = render_episode(episode())
    assert "Crack the eggs into a bowl" in rendered
    assert "12.5" in rendered and "48.25" in rendered
    assert "Fry the tomatoes" in rendered
    assert "180" in rendered


def test_a_skipped_step_is_shown_as_skipped_not_as_a_timestamp():
    # Printing -1.0 would hand the model a sentinel to pattern-match, which is
    # the leak the deliberately-excluded skipped_step grader demonstrates.
    rendered = render_episode(episode())
    assert "-1.0" not in rendered
    assert "skipped" in rendered.lower()


def test_the_video_length_is_given():
    assert "400" in render_episode(episode())


def test_an_episode_with_no_known_length_says_so_rather_than_inventing_one():
    rendered = render_episode(episode(duration_seconds=None))
    assert "unknown" in rendered.lower()


def test_the_recording_id_and_subgroup_labels_are_withheld():
    rendered = render_episode(episode())
    assert "22_7" not in rendered
    for label in ("person", "environment", "operator", "site"):
        assert label not in rendered.lower()


def test_the_recipe_identity_is_withheld():
    # Phase 5 showed defect-irrelevant per-recipe structure. Naming the recipe
    # would let the model reproduce that structure instead of judging the data.
    rendered = render_episode(episode())
    assert "activity" not in rendered.lower()
    assert "22" not in rendered.replace("22_7", "")


def test_rendering_is_deterministic():
    assert render_episode(episode()) == render_episode(episode())


def test_the_rubric_is_a_fixed_string():
    # It is the cached prefix of every request in the sweep, so any per-call
    # variation silently costs full price on 1,900 calls.
    assert isinstance(RUBRIC, str)
    assert RUBRIC == RUBRIC.strip()
    assert len(RUBRIC) > 400


def test_the_rubric_names_no_defect_from_the_taxonomy():
    # Telling the model the defect types would make this a different and much
    # easier task than the one the deterministic checks faced.
    lowered = RUBRIC.lower()
    for leak in ("duplicate", "offset", "drift", "boundary shift", "injected", "planted"):
        assert leak not in lowered, leak
