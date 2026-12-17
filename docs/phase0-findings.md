# Phase 0 findings

Measured on 2026-12-17 against the CaptainCook4D release at
`~/Documents/cook-assist/data` (annotations pinned at `a8a920a3`). Every number
here was measured, not estimated, unless the line says otherwise.

## 1. The corpus is larger than planned, and free

Two assumptions in the plan were wrong in the useful direction.

**Disk.** Free space on `/` measures **41.77 GB**, not the ~35 GB the plan
assumed. All 384 recordings at 360p come to 41.16 GB in total, of which
10.71 GB is already on disk, so the incremental cost of the other 288 is
**30.45 GB** — it fits, with 11.3 GB left over.

**Features.** `data/features/omnivore/` already holds **1-second Omnivore
embeddings for all 384 recordings** — `(seconds, 1024)` float32, 1.39 GB
extracted, 94.48 hours of video. Full-corpus coverage at zero download and zero
further disk.

So the corpus decision resolves without a trade-off:

| Arm | Corpus | Cost |
|---|---|---|
| Annotation-level defects and graders | **all 384** | free, already local |
| Embedding-level graders | **all 384** | free, already local |
| Pixel-level graders | **96** (ER test 48 + val 48, exactly 4 per activity across all 24 activities) | free, already local |
| Pixel-level graders on all 384 | 384 | 30.45 GB download, deferred |

The 96 local videos are not an arbitrary subset: they are balanced 4 per
activity across all 24 activities, with audio (AAC 189 kbps) and a GoPro
telemetry track. `data/frames/` additionally holds 10,816 JPEGs at 640x360 —
8 frames per annotated step-unit, sampled at `(i + 0.5) / 8` quantiles of each
step's segment time — covering the same 96.

## 2. The subgroup axes exist explicitly

`annotation_json/complete_step_annotations.json` carries **`person_id`** (8
participants) and **`environment`** (10 sites; id 4 is absent) for all 384
recordings. The subgroup analysis does not have to infer groups from split
membership.

The release's own splits are disjoint by group, which is what makes them usable
as subgroup axes rather than only as train/test partitions:

- `person_data_split_*`: train {3,4,5,6}, val {7,8}, test {1,2}
- `environment_data_split_*`: train {1,2,5}, val {6,7}, test {3,8,9,10,11}
- `recordings_data_split_*`: random; every person and activity in every split
- `recipes_data_split_*`: **both files are empty** — `{"train": [], "val": [], "test": []}`

**Authoritative source for `person_id` is `complete_step_annotations.json`, not
`metadata/video_information.csv`.** The two disagree on 19 of 384 recordings.
The splits settle it: grouping `person_data_split_combined.json` by the JSON's
`person_id` gives perfectly disjoint person sets, while grouping it by the CSV's
column does not. The 19 disagreeing recordings are `1_42`, `1_49`, `1_136`,
`1_143`, `13_45`, `15_28`, `15_33`, `16_2`, `16_18`, `16_39`, `17_43`, `18_28`,
`20_26`, `20_44`, `23_38`, `26_36`, `26_39`, `26_42`. Environment ids agree
everywhere.

That disagreement is itself a data-quality defect in a published NeurIPS
dataset, found by the kind of cross-source consistency check this benchmark is
about. It belongs in the writeup.

## 3. What is invariant in the pristine release, and what is not

This is the finding that most changes grader design. Several properties a
reasonable person would check for are **already violated by the clean data**,
so a grader that flags them fires constantly on correct recordings.

**Not invariants — pre-existing in the pristine release:**

| Property | Violations (all 384) | Recordings affected |
|---|---|---|
| Adjacent steps do not overlap in time | 484 pairs | **235 / 384** |
| Steps are in chronological order by start | 83 pairs | **72 / 384** |
| `modified_description` implies an `errors[]` | 15 steps | — |
| `modified_description` differs from `description` | 37 steps identical | — |
| `description` matches `step_idx_description.json` | 7 steps disagree | 5 |
| A time-skipped step carries an error | 6 steps skipped without one | — |
| Timestamps are float | **502 are int** (270 start, 232 end) | — |

**Genuine invariants — hold without exception:**

| Property | Checked |
|---|---|
| `end_time >= start_time` | 0 violations in 5,700 steps |
| The `-1.0` sentinel appears in both bounds or neither | 287 / 287 |
| `is_error` is true exactly when some step has `errors[]` | 384 / 384 |
| `has_errors` is true exactly when that step has `errors[]` | 5,700 / 5,700 |
| Max step `end_time` never exceeds the video duration | 384 / 384 |

**Consequence, binding on Phase 2: every grader reports its false-positive rate
on the pristine corpus before any defect is injected.** A grader scored only
against injected data would be credited with precision it does not have. An
overlap check, for instance, starts at a 61% per-recording false-positive rate
before the benchmark plants anything.

`isinstance(x, float)` on a timestamp is not a validity check on this release.
The loader coerces both bounds to float.

## 4. Error annotations

384 recordings, 5,700 steps, **2,574 error objects** across 1,964 steps, every
object exactly `{tag, description}`.

| Tag | All 384 | Local 96 |
|---|---|---|
| Order Error | 795 | 297 |
| Technique Error | 502 | 127 |
| Preparation Error | 410 | 95 |
| Measurement Error | 331 | 97 |
| Missing Step | 285 | 60 |
| Timing Error | 177 | 47 |
| Temperature Error | 66 | 21 |
| Other | 8 | **0** |

220 of 384 recordings carry at least one error; 49 of the local 96 do. Steps
per recording run 7 / 14 / 26 (min / median / max). Step durations run
1.03 / 35.01 / 1068.21 seconds.

These are **task-execution** errors by the participant, not **capture or
annotation** defects. They are the natural channel the planted channel is
compared against, not a substitute for it.

## 5. `ANNOTATIONS.md` misdescribes its own file

The release's schema document describes `complete_step_annotations.json` as a
list of records with `person`, `is_error`, and per-step `errors[]`. The shipped
file is a dict keyed by recording id, the field is `person_id`, there is no
`is_error` field at all, and its step list carries no `errors[]` and no
`modified_description`. Error detail lives only in `error_annotations.json`.

Relevant because the loader is written against the files, not the document, and
because a benchmark whose ground truth came from the document would be wrong.

Verified alignment across the sibling files, which the loader relies on:
`error_annotations.json`, `step_annotations.json` and
`complete_step_annotations.json` are index-aligned, same length, same order,
with zero disagreement on `start_time`, `end_time` or `description` across all
5,700 steps.

## 6. License is unresolved

`data/annotations/LICENSE` is the **MIT License** ("Copyright (c) 2023
Error-Dataset"). `data/annotations/README.md` states the dataset "is licensed
under the Apache license 2.0". The two contradict each other and the release
does not say which governs. The README also records IRB approval at the
University of Florida and written consent from all participants.

Both candidate licenses permit derivatives, so the contradiction does not block
the work. It does block redistributing the data under a stated license.

**Decision: publish the injector as code and publish annotation-level results.
Do not redistribute participant video or frames under either license until the
authors confirm which applies.** Ask them; the answer is a one-line email and
it is worth having in writing.

## 7. Phase 0 decisions

1. **Corpus:** all 384 for annotation-level and embedding-level work, starting
   now, at zero cost. The 96 local videos for pixel-level work. Defer the
   30.45 GB download until a pixel-level grader needs the other 288.
2. **Subgroup source:** `complete_step_annotations.json` for both `person_id`
   and `environment`. Treat `metadata/video_information.csv`'s `person_id` as
   unreliable and report the 19-recording disagreement as a finding.
3. **Grader protocol:** false-positive rate on the pristine corpus first, for
   every grader, before any injected score is reported.
4. **Timestamps:** coerce to float at load. Do not use type as a validity
   signal.
5. **Publication:** code and annotation-level results only, pending a license
   answer from the authors.

## 8. Still open

- Prior-art check is running separately; nothing here depends on its answer
  except whether the project proceeds at all.
- Defect-rate calibration (which rates put graders in the informative band) is
  not answerable until the first graders exist. It moves to Phase 2.
