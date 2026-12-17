# Prior art

Checked 2026-12-17, before writing the graders. Two papers were read in full
because either could have pre-empted the project. Neither does, but both
constrain what may be claimed as new.

## Verdict

Build it, with the emphasis moved. "Inject known defects into robot data and
score graders" is taken. What is not taken, and what this project leads with:

1. **A defect-rate sweep.** Every existing injection study fixes one rate.
2. **Per-defect precision and recall**, with intervals. Existing work reports
   AUROC or a top-k detection rate, at no stated operating point.
3. **Audit sampling under clustered defects.** Open, and the strongest claim.
4. **Operator and environment subgroup disaggregation of a data-quality score.**
   Open in the ML and embodied literature.
5. **Real egocentric human video**, not a simulator.

## The two papers that nearly pre-empt it

### arXiv 2602.15154 — "Loss Knows Best: Detecting Annotation Errors in Videos via Loss Trajectories"

Alwis, Chandra, Ravikumar, Roy. v2 Sep 2026. The closest work on the
egocentric-video side, and the one that could have killed pillar 1.

It does inject: semantic mislabeling and temporal disordering into Cholec80
test videos, and reordering, label duplication and inserted incorrect steps
into EgoPER. Reports frame-wise AUC and a segment-wise top-k detection rate
(Cholec80 mislabel AUC 92.0, disorder AUC 78.5; EgoPER mean detection 57.0%).

Where it stops, and why this project still has room:

- The injected **fraction is never stated** for the audit sets, and there is no
  rate sweep over them. The paper's own future-work line names
  "multi-rate noise sweeps" as essential and undone.
- **No precision, recall or F1 at any operating point.** Top-k and a threshold
  are used; neither is reported with precision or recall.
- **No confidence intervals**, and seeds or repeated runs are not reported.
  Every number is a single value.
- **No subgroup breakdown** — results are per EgoPER task and per Cholec80
  error type, never per annotator, participant, site or session.
- **No audit sampling.** No sample size, no clustering, no ICC.
- **No downstream measurement** of what an undetected error costs.
- **No capture-pipeline defect** of any kind: no time desync, frame loss,
  duplication, pose dropout, wrong participant, near-duplicate, or systematic
  off-by-N boundary shift. Phase-boundary jitter is named as future work.
- Method cost: a model trained on a disjoint reference set with a checkpoint per
  epoch (E = 200), ~12 h on an A100, and K-fold cross-validation to audit a
  whole dataset.
- CaptainCook4D is not used or mentioned.

### arXiv 2611.22388 — "Hidden Variables Behind Real-Robot Data Quality"

Maniformer Real-World Manipulation Team. 207,030 collection hours, 20,253 task
records, π0.5 as the single policy. The strongest real-robot evidence, and the
paper this project's downstream arm extends rather than duplicates.

**Must be cited as prior work, never re-reported as new:**

- The pause-and-detour dose-response at 0 / 20 / 50 / 80% contamination of 100
  demonstrations: time to final release 25.3 / 28.6 / 29.5 / 32.6 s, handover
  mismatch 0.36 / 0.58 / 0.75 / 0.78, wrist path 0.94 / 0.97 / 1.06 / 1.13 m,
  joint jerk RMS 3.23 / 3.28 / 3.98 / 4.21.
- The calibration mixtures, injecting fixed per-joint offsets batch-wise into 14
  joint states across 100 episodes: all-clean 63.3%, 25%-clean plus biased
  offsets 66.7%, zero-mean offsets with no clean data 20.0%, biased offsets with
  no clean data 26.7% (30 trials each, each rate roughly ±15 points).
- Inference-time calibration mismatch: 30 of 30 trials failed.
- The claim that motion metrics expose contamination before final success does.

Where it stops:

- **The detour levels report motion and timing metrics only — no policy success
  rate per level.** So it is a dose-response on motion, not a defect-rate to
  success-rate curve.
- The calibration experiment is four discrete mixtures, not a magnitude sweep.
- **No automated grader, detector or quality score is built or evaluated.** No
  precision, recall or AUROC for anything. "Quality inspection" is explicitly
  deferred to future work.
- **Timestamp misalignment is named and never tested** — the paper states that
  timestamp offsets make state and action fail to correspond, and runs no
  experiment. Camera calibration is likewise named only.
- Operators appear only as throughput (180-400 rising to 790-1,030 successful
  items per effective hour over 5-7 weeks). **No per-operator quality or success
  breakdown, and no analysis of defects clustering within an operator or
  session.**
- **No audit process at all**: no sampling plan, no sample size, no agreement,
  no acceptance criteria.
- No subgroup-disaggregated quality by site, scene, robot unit, operator or
  task.

## Also prior art, by pillar

**Injection benchmarks for data-quality checks.** Mature for tabular data and
the methodological ancestor whichever way this is framed: REIN
(arXiv 2302.04702) injects 5 error types at varying rates and evaluates 38
detection and repair methods plus downstream accuracy; CleanML (ICDE 2021,
arXiv 1904.09483) covers 5 error types over 14 datasets with paired tests. The
standing critique of both — arXiv 2207.14529 re-ran CleanML with AutoML and
found no significant impact, concluding benchmark datasets contain too few
impactful errors — is the main attack surface on this design and has to be
answered in the validity section.

For label noise across modalities, **AQuA** (NeurIPS 2023 D&B,
arXiv 2306.09467) is the template: 17 datasets over image, text, tabular and
time-series, four single-label injection methods and three multi-annotator
ones. Its gaps are this project's openings — the multi-annotator methods are
implemented but never experimented with, there are no clustered-noise
experiments, no subgroup results, and no video or robotics.

**Robot demonstrations.** arXiv 2606.05588 (Bedi, Jun 2026) is the nearest
miss and does the same shape as pillars 1 and 5: injects defects of known type
and location, hides labels from seven curation metrics plus an oracle, and
reports both detection AUROC and downstream behaviour-cloning success. Best
AUROC on the structural defect is 0.543, at chance, with two metrics inverted;
isolation forest reaches 0.968 on subtle defects. It stops at a single 40%
contamination rate, AUROC without precision or recall, a NumPy proxy simulator,
3 seeds, no audit sampling, no subgroup analysis, and an action-space defect
taxonomy with none of this project's capture defects. Companion results worth
knowing: arXiv 2606.10229 found the best detector (AUROC 0.804) produced the
worst policy, and 5 of 7 metrics were exploiting episode length as a proxy for
the defect label.

**Audit sampling.** Klie et al., ACL 2024 (arXiv 2405.11919) brings industrial
acceptance sampling to annotation audits and cuts required sample sizes by up to
50% at the same guarantees, with a released package. **It assumes independent
draws.** No stratified or clustered-annotator extension was found. The
clustering machinery is textbook outside ML — design effect
`DEff = 1 + (m - 1)·rho`, and cluster-LQAS work showing intercluster correlation
changes classification error dramatically — but the application to ML dataset
audits, and empirical ICC estimates for robot or egocentric collection, are
unpublished. A related warning in this project's favour: arXiv 2610.32126 notes
confident learning assumes errors are the exception, and breaks where errors are
pervasive and directionally consistent, which is exactly the clustered case.

**Disaggregated dataset quality.** Open. The nearest statement of the thesis is
industry, not literature: Scale Labs' "Coverage, not averages" partitions a
benchmark into clusters and finds every system had strengths and weaknesses
hidden by the aggregate — applied to model evaluation, not dataset quality.
Health informatics has the mature per-site version in the WHO Data Quality
Review toolkit. Neither is in the ML or embodied literature. The model-fairness
literature will be cited at this project as related work, so pre-empt it
explicitly.

**Industry.** Scale Labs, "From Video Review to Measurement: Building Better
Robot Data QC" (Jul 2026) is the single most relevant artifact: it argues robot
data QC should be a measurement pipeline rather than one VLM pass, reports cheap
video features plus LightGBM beating VLMs on ego-camera data at AUC 0.8003 over
4,088 labelled demos at a 7.1% failure rate, and routes uncertain clips to
humans. No injected defects, no precision or recall, nothing public. Cleanlab's
lineage (arXiv 2103.14749, confident learning arXiv 1911.00068) stops at
single-label classification, needs a trained model's out-of-sample
probabilities, assumes errors are the exception, and has no temporal, video,
trajectory or sensor-sync defect types and no audit sampling or subgroup
analysis.

**Tools that overlap the grader list — check before building each grader.**
`adduct` on PyPI scans LeRobot datasets and makes precisely this project's
argument in its own docs: its unit suite plants known defects in synthetic
fixtures to measure recall, and cannot measure precision on healthy data; its
separate precision audit over 20 public datasets found six detectors fire on 70%
or more of curated data. That is independent corroboration of Phase 0's finding
that false-positive rate on the pristine corpus must be reported first. Also
`Calibra` (timestamp consistency, dropped frames, duplicate frames, camera
freezes on LeRobot data) and `trajlens`. The only published capture-defect
taxonomy is Vigni, Andriella and Rossi, HRI '24 Companion, a short paper with a
time-continuity validation tool for rosbags.

**Hack-verifiable lineage.** The 14 papers citing arXiv 2605.20744 are all in
agent and RL evaluation — including the direct follow-on Hack-Verifiable
Terminal Bench (arXiv 2608.22103), which is about terminal task environments.
Nobody has moved the idea to training data. Recheck the citation list the week
this is written up; indexing lags.
