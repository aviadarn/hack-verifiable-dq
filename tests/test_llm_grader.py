"""The grader that reads precomputed model verdicts.

The expensive part is separated from the contract: a batch run writes one
verdict per distinct *prompt*, and the grader is then a pure lookup.

Keying on the prompt rather than on the episode is what makes the sweep
affordable, and it is only correct because the prompt withholds the recording
id. Two episodes the model cannot tell apart must receive the same verdict; at
a 50% injection rate half of every corrupted corpus renders identically to the
clean one, so those are graded once and reused.
"""

import pytest

from hvdq.graders.llm import LLMGrader, prompt_key
from hvdq.schema import Episode, Step


def episode(recording_id: str, start: float = 0.0) -> Episode:
    return Episode(
        recording_id=recording_id,
        activity_id=1,
        has_recorded_error=False,
        steps=(Step(0, "a", start, start + 10.0),),
        duration_seconds=100.0,
    )


def test_it_flags_episodes_whose_verdict_is_defective():
    a, b = episode("1_1"), episode("1_2", start=5.0)
    grader = LLMGrader({prompt_key(a): True, prompt_key(b): False})
    assert grader.flag((a, b)) == {"1_1"}


def test_an_episode_with_no_verdict_is_not_judged():
    assert LLMGrader({}).flag((episode("1_1"),)) == set()


def test_two_episodes_the_model_cannot_tell_apart_share_one_key():
    # Same annotation, different recording. The prompt withholds the id, so one
    # call answers for both -- and must, or the benchmark would record two
    # different verdicts for one question.
    assert prompt_key(episode("1_1")) == prompt_key(episode("9_9"))


def test_a_changed_timing_changes_the_key():
    assert prompt_key(episode("1_1")) != prompt_key(episode("1_1", start=5.0))


def test_a_shared_key_gives_both_episodes_the_same_verdict():
    a, b = episode("1_1"), episode("9_9")
    grader = LLMGrader({prompt_key(a): True})
    assert grader.flag((a, b)) == {"1_1", "9_9"}


def test_it_reports_how_much_of_the_corpus_it_could_judge():
    a, b = episode("1_1"), episode("1_2", start=5.0)
    grader = LLMGrader({prompt_key(a): True})
    assert grader.coverage((a, b)) == pytest.approx(0.5)


def test_a_verdict_map_with_a_non_boolean_is_refused():
    with pytest.raises(ValueError, match="boolean"):
        LLMGrader({"abc": "yes"})
