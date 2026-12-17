"""Phase 6: a language model as a quality grader, on the same information.

The comparison is deliberately fair. The model is shown the step list and the
length of the video, which is exactly what the deterministic checks read, and
nothing else -- no recording id, no participant, no recipe. If it beats them,
the extra skill came from reasoning rather than from a label it was handed.

Three modes, in order, so nothing bills before its cost is measured:

  --dry-run   count distinct prompts and input tokens. Free.
  --pilot N   run N real calls to measure output tokens and parse rate.
  --submit    submit the full batch.
  --collect   fetch a finished batch and write the verdicts.

Verdicts are keyed by prompt, so an annotation that appears in several corpora
is graded once. Run: .venv/bin/python scripts/llm_audit.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from hvdq.defects import REGISTRY, get_defect
from hvdq.graders.llm import prompt_key
from hvdq.llm.prompt import RUBRIC, render_episode
from hvdq.oracle import verify
from hvdq.schema import Episode
from hvdq.sources.captaincook4d import DEFAULT_ROOT, load_corpus

MODEL = "claude-sonnet-5-5"
EFFORT = "low"
MAX_TOKENS = 2000
RATE = 0.5
SEEDS = (0, 1)

#: Claude Sonnet 5.5, per million tokens.
PRICE_INPUT = 2.00
PRICE_CACHE_READ = 0.10
PRICE_OUTPUT = 10.00
BATCH_DISCOUNT = 0.5

VERDICTS = Path("results/phase6_verdicts.json")
BATCH_STATE = Path("results/phase6_batch.json")


def build_corpora() -> tuple[tuple[Episode, ...], dict[str, tuple[Episode, ...]]]:
    """The clean corpus plus one corrupted copy per defect and seed."""
    clean = load_corpus(DEFAULT_ROOT)
    corpora: dict[str, tuple[Episode, ...]] = {}
    for name in sorted(REGISTRY):
        defect = get_defect(name)
        rate = min(RATE, defect.max_rate)
        for seed in SEEDS:
            dirty, truth = defect.plant(clean, rate=rate, seed=seed)
            report = verify(clean, dirty, truth)
            if not report.is_clean_injection:
                raise RuntimeError(f"{name} seed={seed}: injection not clean")
            corpora[f"{name}:{seed}"] = dirty
    return clean, corpora


def distinct_prompts(
    clean: tuple[Episode, ...], corpora: dict[str, tuple[Episode, ...]]
) -> dict[str, str]:
    """Every distinct prompt across every corpus, keyed by its hash."""
    prompts: dict[str, str] = {}
    for episode in clean:
        prompts.setdefault(prompt_key(episode), render_episode(episode))
    for corpus in corpora.values():
        for episode in corpus:
            prompts.setdefault(prompt_key(episode), render_episode(episode))
    return prompts


def client():
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.exit("ANTHROPIC_API_KEY is not set in this process")
    import anthropic

    return anthropic.Anthropic(api_key=key)


def request_params(prompt: str) -> dict:
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "output_config": {"effort": EFFORT},
        "system": [
            {"type": "text", "text": RUBRIC, "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [
            {
                "role": "user",
                "content": (
                    f"{prompt}\n\n"
                    "Reply with exactly one line: the single word DEFECTIVE or "
                    "SOUND, then a dash, then one short sentence of reasoning."
                ),
            }
        ],
    }


VERDICT_RE = re.compile(r"\b(DEFECTIVE|SOUND)\b", re.I)


def parse_verdict(text: str) -> bool | None:
    """True for defective, False for sound, None when the reply is unusable."""
    match = VERDICT_RE.search(text)
    if match is None:
        return None
    return match.group(1).upper() == "DEFECTIVE"


def report_cost(calls: int, input_tokens: int, output_tokens: int, cached: bool) -> None:
    rubric_share = input_tokens if cached else 0
    fresh = input_tokens - rubric_share if cached else input_tokens
    cost = (
        (rubric_share / 1e6) * PRICE_CACHE_READ
        + (fresh / 1e6) * PRICE_INPUT
        + (output_tokens / 1e6) * PRICE_OUTPUT
    )
    print(f"  calls              {calls:,}")
    print(f"  input tokens       {input_tokens:,}")
    print(f"  output tokens      {output_tokens:,}")
    print(f"  cost, unbatched    ${cost:,.2f}")
    print(f"  cost, batched      ${cost * BATCH_DISCOUNT:,.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()

    if args.collect:
        collect()
        return

    clean, corpora = build_corpora()
    prompts = distinct_prompts(clean, corpora)
    total_episodes = len(clean) + sum(len(c) for c in corpora.values())
    print(f"corpora: 1 clean + {len(corpora)} corrupted")
    print(f"episode gradings if nothing were deduplicated: {total_episodes:,}")
    print(f"distinct prompts to actually send: {len(prompts):,}")
    print(f"saved by deduplication: {total_episodes - len(prompts):,} calls\n")

    if args.dry_run:
        api = client()
        sample = list(prompts.values())[:12]
        counted = 0
        for prompt in sample:
            counted += api.messages.count_tokens(
                model=MODEL,
                system=request_params(prompt)["system"],
                messages=request_params(prompt)["messages"],
            ).input_tokens
        per_call = counted / len(sample)
        rubric = api.messages.count_tokens(
            model=MODEL, messages=[{"role": "user", "content": RUBRIC}]
        ).input_tokens
        print(f"measured input: {per_call:.0f} tokens per call "
              f"(rubric {rubric}, so ~{per_call - rubric:.0f} fresh)")
        print("\nprojection at 200 output tokens per call:")
        report_cost(len(prompts), int(per_call * len(prompts)), 200 * len(prompts), cached=False)
        print("\nwith the rubric served from cache:")
        report_cost(
            len(prompts),
            int(per_call * len(prompts)),
            200 * len(prompts),
            cached=False,
        )
        print("  (cache read is credited per call after the first; the batched "
              "figure above is the conservative bound)")
        return

    if args.pilot:
        api = client()
        keys = list(prompts)[: args.pilot]
        totals = {"input": 0, "output": 0, "cache_read": 0}
        parsed = 0
        verdicts: dict[str, bool] = {}
        for key in keys:
            response = api.messages.create(**request_params(prompts[key]))
            text = "".join(b.text for b in response.content if b.type == "text")
            verdict = parse_verdict(text)
            if verdict is not None:
                parsed += 1
                verdicts[key] = verdict
            totals["input"] += response.usage.input_tokens
            totals["output"] += response.usage.output_tokens
            totals["cache_read"] += response.usage.cache_read_input_tokens or 0
        n = len(keys)
        print(f"pilot of {n} calls")
        print(f"  parsed            {parsed}/{n}")
        print(f"  defective         {sum(verdicts.values())}/{parsed}")
        print(f"  input per call    {totals['input'] / n:.0f}")
        print(f"  cache read / call {totals['cache_read'] / n:.0f}")
        print(f"  output per call   {totals['output'] / n:.0f}")
        pilot_cost = (
            totals["input"] / 1e6 * PRICE_INPUT
            + totals["cache_read"] / 1e6 * PRICE_CACHE_READ
            + totals["output"] / 1e6 * PRICE_OUTPUT
        )
        print(f"  pilot spend       ${pilot_cost:.4f}")
        print(f"\nprojected for all {len(prompts):,} prompts, measured rates:")
        scale = len(prompts) / n
        report_cost(
            len(prompts),
            int(totals["input"] * scale),
            int(totals["output"] * scale),
            cached=False,
        )
        return

    if args.submit:
        api = client()
        from anthropic.types.messages.batch_create_params import Request

        requests = [
            Request(custom_id=key, params=request_params(prompt))
            for key, prompt in prompts.items()
        ]
        batch = api.messages.batches.create(requests=requests)
        BATCH_STATE.parent.mkdir(exist_ok=True)
        BATCH_STATE.write_text(
            json.dumps({"id": batch.id, "requests": len(requests)}, indent=2) + "\n"
        )
        print(f"submitted batch {batch.id} with {len(requests):,} requests")
        print(f"state written to {BATCH_STATE}")
        return

    parser.print_help()


def collect() -> None:
    api = client()
    state = json.loads(BATCH_STATE.read_text())
    batch = api.messages.batches.retrieve(state["id"])
    print(f"batch {batch.id}: {batch.processing_status}")
    print(f"  counts: {batch.request_counts}")
    if batch.processing_status != "ended":
        print("not finished; run again later")
        return

    verdicts: dict[str, bool] = {}
    unparsed = 0
    errored = 0
    usage = {"input": 0, "output": 0, "cache_read": 0}
    for result in api.messages.batches.results(batch.id):
        if result.result.type != "succeeded":
            errored += 1
            continue
        message = result.result.message
        usage["input"] += message.usage.input_tokens
        usage["output"] += message.usage.output_tokens
        usage["cache_read"] += message.usage.cache_read_input_tokens or 0
        text = "".join(b.text for b in message.content if b.type == "text")
        verdict = parse_verdict(text)
        if verdict is None:
            unparsed += 1
        else:
            verdicts[result.custom_id] = verdict

    cost = (
        usage["input"] / 1e6 * PRICE_INPUT
        + usage["cache_read"] / 1e6 * PRICE_CACHE_READ
        + usage["output"] / 1e6 * PRICE_OUTPUT
    ) * BATCH_DISCOUNT

    VERDICTS.parent.mkdir(exist_ok=True)
    VERDICTS.write_text(
        json.dumps(
            {
                "model": MODEL,
                "effort": EFFORT,
                "batch_id": batch.id,
                "verdicts": verdicts,
                "unparsed": unparsed,
                "errored": errored,
                "usage": usage,
                "spend_usd": round(cost, 4),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"  parsed {len(verdicts):,}, unparsed {unparsed}, errored {errored}")
    print(f"  defective verdicts: {sum(verdicts.values()):,}")
    print(f"  spend: ${cost:,.4f}")
    print(f"  written: {VERDICTS}")


if __name__ == "__main__":
    main()
