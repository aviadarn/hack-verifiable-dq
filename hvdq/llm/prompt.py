"""What the language model is shown.

The comparison this arm exists to make is only meaningful if the model sees
exactly what the deterministic checks see: the step list and the length of the
video. So the prompt withholds the recording id, the participant, the site and
the recipe.

Withholding the recipe matters most. Phase 5 found that overlap structure in
this corpus is strongly per-recipe and has nothing to do with any defect, so a
model told the recipe could reproduce that structure and score as a detector
while detecting nothing -- the exact failure the deterministic sweep uncovered,
re-created on purpose.

The rubric is the cached prefix of every request in the sweep, so it is a fixed
module-level string. Any per-call variation would pay full price on every call.
"""

from __future__ import annotations

from hvdq.schema import Episode

RUBRIC = """\
You are auditing time annotations for a video dataset of people performing \
procedural tasks. Each recording has been segmented into labelled steps, and \
each step carries a start time and an end time in seconds.

Your job is to judge whether a recording's annotation is DEFECTIVE: whether \
the times, as given, fail to describe the recording they claim to describe.

You are given only the step list and the total length of the video. You cannot \
see the video. Judge from the internal evidence available: whether the times \
are plausible for the actions described, whether they are consistent with each \
other, and whether they sit sensibly inside the recording's length.

Some things are normal in this dataset and are NOT by themselves defects:

- Steps may overlap in time. People do two things at once.
- Steps may be listed in an order that differs from their time order.
- A step may be marked as skipped, meaning the person did not do it.
- Step durations vary widely, from a second to several minutes.
- A recording may legitimately end well before the video does.

Answer with a verdict and one short sentence of reasoning. Be decisive: a \
verdict of defective should mean you would send this recording back for \
review, not merely that something is unusual."""


def render_episode(episode: Episode) -> str:
    """One recording's annotation, as the model sees it."""
    length = (
        f"{episode.duration_seconds:g} seconds"
        if episode.duration_seconds is not None
        else "unknown"
    )
    lines = [f"Video length: {length}", "", "Steps, in the order the annotation lists them:"]

    for position, step in enumerate(episode.steps, start=1):
        if step.is_skipped:
            lines.append(f"{position}. [skipped] {step.description}")
        else:
            lines.append(
                f"{position}. {step.start:g}s to {step.end:g}s  {step.description}"
            )

    return "\n".join(lines)
