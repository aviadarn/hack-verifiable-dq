"""A grader backed by precomputed language-model verdicts.

The model call is separated from the Grader contract. A batch run writes one
verdict per distinct prompt, and this grader is then a pure lookup, so the
sweep can be re-scored any number of times without spending again.

Keying on the prompt rather than on the episode is what makes the run
affordable, and it is correct only because the prompt withholds the recording
id: two episodes the model cannot tell apart must get the same verdict, or the
benchmark would record two different answers to one question. At a 50%
injection rate half of every corrupted corpus renders identically to the clean
corpus, so those episodes are graded once.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

from hvdq.graders.base import Grader
from hvdq.llm.prompt import render_episode
from hvdq.schema import Episode


def prompt_key(episode: Episode) -> str:
    """Stable hash of exactly what the model is shown for this episode."""
    return hashlib.sha256(render_episode(episode).encode()).hexdigest()[:20]


class LLMGrader(Grader):
    """Flags episodes a language model judged defective.

    Episodes with no verdict are not judged, matching the other
    reference-dependent graders: staying silent is honest, where flagging would
    measure a missing verdict rather than a defect.
    """

    name = "llm_annotation_audit"

    def __init__(self, verdicts: Mapping[str, bool]) -> None:
        for key, value in verdicts.items():
            if not isinstance(value, bool):
                raise ValueError(
                    f"verdict for {key} is not a boolean: {value!r}. An "
                    f"unparsed model response must be dropped, not coerced."
                )
        self.verdicts = dict(verdicts)

    def flag(self, episodes: tuple[Episode, ...]) -> set[str]:
        return {
            episode.recording_id
            for episode in episodes
            if self.verdicts.get(prompt_key(episode)) is True
        }

    def coverage(self, episodes: tuple[Episode, ...]) -> float:
        """Share of the corpus this grader actually has a verdict for."""
        if not episodes:
            return 0.0
        judged = sum(
            1 for episode in episodes if prompt_key(episode) in self.verdicts
        )
        return judged / len(episodes)
