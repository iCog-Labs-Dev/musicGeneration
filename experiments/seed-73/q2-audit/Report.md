# Music generation · Q2 conformance review

16 December 2026 · [Linear quarterly plan](https://linear.app/singularitynet/document/q2-2026-quarterly-development-plan-musicgeneration-56d2ebfd4286) · [GitHub main at 82b8869](https://github.com/iCog-Labs-Dev/musicGeneration/commit/82b886987bcfee22760f3bef00f6238471b59d49)

**Decision — keep the release gate open.** The core bridge works on controlled distributions. Both genre presets now run Method B locally. The clearest failed numerical target is candidate recall. The most consequential artifact risks are silent retuning on export and missing Method A endpoint accounting. Long-form and listening qualification remain incomplete.

I assessed the technical criteria in the plan labeled Q2, which specifies 1 July–30 September 2026. I checked today's implementation, without inferring which milestones were met by September. The review excludes meeting cadence and personnel performance.

## Scope and evidence

- Main already contains distributional Method A, section-wise solving, Method B, genre arrangements, trained-prior support, the evaluation harness and audio tooling. Local uncommitted changes on `feature/method-b-genres` extend Method B to genre forms and performance, improve candidate reachability and add prog drum humanization. [Local checkout](../../../).
- I ran the artifact checks on a fresh archive of main using the existing Python environment. I inspected the local code and four seed-73 run manifests and ran targeted tests. The benchmark counts below come from checked-in reports on earlier revisions. They do not certify the current branch.
- “Met” applies only to the stated fixture or capability. “Partial” means a required behavior or its evidence is missing. “Open” means the specified target was missed or no qualifying result was located.

## Objective-by-objective matrix

| Plan criterion | Assessment | Evidence and remaining work |
|---|---|---|
| 1.1 · Artifact workflow and CI · MUS-13/14 | Partial | Both EDOs generated, inspected and re-exported byte-identically with explicit EDO. CI imports modules and compiles the root UI. Core CI uses unittest discovery, which misses plain pytest functions such as those in test_method_A_distribution.py. The separate pytest job lists ML files. Local type checking fails. |
| 1.2 · Schemas and truthful diagnostics · MUS-12 | Partial | Score and note loaders validate content. Standalone Score JSON lacks a version and tuning metadata. RunManifest.from_dict accepted a probe with version 999.0 and no run data. The SB summary derives pruned_nodes from zero-degree counts. Those counts cannot establish the number actually pruned. |
| 1.3 · EDO and rendering · MUS-10/14 | Partial | MPE pitch and MTS frequency-word tests exist. MTS MIDI export is supported and preview explicitly disabled. Default re-export of a 19-EDO score silently uses 12. Prog and developed fusion are 12-only. Basic fusion has a 19-EDO route. The plan requires representative core coverage, so preset restrictions are a separate product limitation. |
| 2.1 · Multi-state Method A · MUS-15 | Met on fixtures | Distribution is the default. The planner preserves multi-state support through feasibility analysis and passes distributions to the solver. Singleton remains available. |
| 2.2 · Unreachable mass and reporting | Partial | The library has explicit feasibility policies and tracks support changes. Both single-pass genre A manifests omit requested, feasible, removed and realized endpoint mass. Method B records it per leg. |
| 2.3 · Marginal error at most 1e-6 | Met on fixtures | The six checked-in 8/16-beat distribution runs report all effective marginals within tolerance. Requested starting distributions were modified in those cells. Low residuals measure the feasible problem. |
| 3.1 · Reproducible randomness · MUS-19 | Implemented on tested paths | RNGKey, derived streams, replay tests and sampled-path tests exist. Reproducing the frozen prog B take at 0.60 returned identical drum audio. This is limited to the tested environment. |
| 3.2 · Candidate pipeline · MUS-22 | Implemented with reporting gap | Separate proposal and outdegree limits, deduplication, legality checks, scoring and pruning exist. Layer diagnostics distinguish counts. Persist them in the standard manifest so users can reconcile the graph. |
| 3.3 · GTTM windows · MUS-23 | Partial | Windowed scoring, scalar/batch checks and raw and weighted terms exist. Three contextual features had nonzero raw values and zero configured weights in all four listening runs. The plan's active-feature requirement remains open. |
| 3.4 · At least 90% recall | **Missed on the reference fixture** | Top-eight membership recall averaged 17.19% at the general budget of 256 and 12.50% at the preset budget of 96. See measurement below. |
| 4.1 · Structural tension · MUS-11 | Partial | Target and realized values exist per transition. Both prog manifests leave the summary target and realized curves empty. Fusion exports both. |
| 4.2 · Generative section preferences · MUS-17 | Partial | Controlled tests vary arcs and style. The listening runs disable direct target scoring. Prog's CLI also omits lambda_section_style when constructing weights. Test effective settings end to end. |
| 4.3 · Section solves and stitching · MUS-16 | Met for the core prototype | The core runs local solves and soft joins with localized failure diagnostics. Single-pass genre A uses one graph. B uses two linked legs. Neither comparison demonstrates a solve for each authored section. The section-wise A entry rejects meter, harmony and performance forms. |
| 5.1 · Long-form scaling · MUS-28 | Open | 64/128 beats have 80 successful runs. The 256-beat profile has two. The evaluation guide extrapolates 512 and 1,024. I found no corresponding measured matrix or 1,024 failure envelope. |
| 5.2 · Ablations and metrics | Partial | No-SB and no-GTTM controls, runtime, memory and structural metrics exist on limited matrices. The 64/128 results use singleton endpoints and the placeholder prior. The smaller distribution and section studies use a placeholder too. Trained-prior preset qualification is outstanding. |
| 5.3 · Blind listening | Partial | Separate audio tooling supports opaque IDs and assignments. The seven MP3s are a labeled development comparison. I found no frozen, blinded MUS-28 package for these genre runs with randomized order, ratings and a private key. |
| 6.1 · Method B · MUS-18 | Capability delivered, release evidence partial | Core on main, both genres in the local checkout. Both B legs converged in each preset. The maximum reported per-side effective marginal error across both takes was 5.56e-17 or smaller. This does not establish listener preference. |
| 6.2 · Backend contract · MUS-21 | Stretch implemented | Backend contract, reference parity and optional JAX tests exist. Numerical parity and musical quality have different acceptance criteria. |
| 6.3 · Release decision | Open | No Q2 release tag in the local refs or final release matrix located in the checkout. This review recommends planner hardening and qualification first. Remote release publication and historical gate order were not verified. |

## Direct findings from the listening runs

| Seed 73, 120 BPM | Fusion A / B | Prog A / B |
|---|---|---|
| Chart | fusion-development | prog-e-minor |
| Meter | 5/4 | 7/8, 4/4, 5/4 |
| Native pulses per take | 360 | 784, equal to 574 quarter notes |
| Method B midpoint | Bar 37 at 1:30 | Bar 74 at 2:24.5 |
| Different groove labels across methods | 177 of 360 | 429 of 784 |
| Lead attacks A / B | 62 / 61 | 157 / 179 |

Across the 2,288 selected transitions the prior and GTTM both had nonzero logged contributions. The direct target-tension, groove-energy and section-style contributions were zero throughout. Head motion, harmonic rhythm and phrase periodicity also had zero weights. Other active terms, fixed schedules and the downstream performance and rhythm planners still shape the music. The comparisons cannot isolate any one contribution. The prog guitar MIDI is identical across methods. The lead, bass, keyboard and drums vary.

The player uses matched portable substitutes for the unavailable Analog Lab library, Neo Soul and SoCal drum samples and TiMidity guitar on prog. All drum variants share the same 2,191 hits. These are useful controls for humanization. Neither the renderer nor the humanizer establishes bridge correctness. Listening player (local artifact) · Comparison checks (local artifact)

## Reproducing the prior and evaluation settings

The workspace's `music-generation-priors.json` sits outside the checkout. Both local presets used trained bundles, but a fresh clone cannot infer those paths. Record the bundle digest, vocabulary revision, effective prior type and rendering fallback per track. A review configuration that requires trained inference should fail explicitly when its bundle is missing.

The [evaluation runner](../../../aimusic/evaluation/runner.py) can load a supplied trained bundle. The published matrices use placeholder priors, and the standard runner dispatches Method A. The guide's older statement that Method B lacks planner dispatch is stale. Add a first-class Method B condition and keep method, prior and endpoint changes independently selectable.

## Two reproducible failures

**Search.** I used the repository's TestTinyVocabularyRecall, its 3-EDO toy vocabulary, fixed source, eight seeds 0–7, prior-guided proposals and top eight. The reference used budget 10,000 and returned the same top eight across all seeds. The mean intersection size divided by eight was 12.50% at 96 proposals, 17.19% at 256 and 50% at 900. The current test requires improvement and at least 40% at 900. It can pass while the plan's 90% default-budget gate fails. Exact membership can be sensitive to near ties. These numbers are neither genre quality scores nor estimated recall for 12- or 19-EDO songs. Add reference spaces in both EDOs and report score regret alongside membership.

**Export.** In each fresh 8-beat run with seed 73, generate with an explicit EDO, inspect the manifest, export the score with the same EDO and compare MIDI bytes. Both matched. Export the 19-EDO score again without the flag. The first lead note changes from MIDI 48 to 76 and 20 nonzero pitch-wheel messages disappear. Preserve EDO, tuning and bend range in the artifact and validate conflicting overrides. [Original](edo19/2c788039-0c77-476b-97bc-95d5f12d8f79.mid) · [Explicit export](edo19/reexport.mid) · [Default export](edo19/default.mid)

## Recommended delivery order

1. **P0 · Protect artifacts and evidence.** Version the Score, reject unsupported versions, preserve tuning, export the single-pass endpoint resolution and real graph counts, and populate prog tension curves. Assert these fields against the source solver objects in CI.
2. **P0 · Enforce the search target.** Gate default-budget recall against exhaustive fixtures with declared tie handling. Benchmark better coverage and ranking against CPU and memory limits before increasing the budgets.
3. **P0 · Verify production controls.** Forward all documented prog weights, record effective values, and test each feature both disabled and enabled on a fixed graph. Compare selected paths and realized MIDI separately. Explicitly decide which features should be active by default.
4. **P1 · Qualify long-form generation.** Freeze a commit, dependency set and prior hashes. Run 64/128/256/512 and attempt 1,024 with time and memory limits. Include both EDOs where supported, both endpoint modes, matched ablations and a mixed-meter section test. Publish failures and confidence intervals alongside successes.
5. **P1 · Close listening and release evidence.** Blind and counterbalance the frozen MP3s, record preferences and join continuity separately, include more seeds, and publish the conformance matrix and carryover before tagging.

## Source map

[CLI](../../../aimusic/app/cli.py) · [Score](../../../aimusic/core/core_types.py) · [Manifest](../../../aimusic/core/diagnostics.py) · [Plans](../../../aimusic/planning/plans.py) · [Graph](../../../aimusic/planning/graph.py) · [Prog](../../../aimusic/progressive_rock.py) · [Search test](../../../tests/test_candidate_proposal_budget.py) · [Evaluation limits](../../../docs/evaluation-suite.md) · [Distribution results](../../../docs/benchmarks/m2_distribution_method_a/report.md) · [Section results](../../../docs/benchmarks/m2_section_wise_sb/report.md) · [Probe](probe.py) · Output (local artifact)

## Implementation notes and test record

**What the zero weights mean.** In [performance.py](../../../aimusic/planning/performance.py), the performance bridge still uses energy to set the chance of an attack and combines energy and tension to score motion. [Joint rhythm](../../../aimusic/planning/joint_rhythm.py) uses energy for density and accents. The zero values concern the separate structural transition costs. Raising those weights changes a different part of the calculation. Use a fixed-graph test to distinguish this effect from changes to the candidate pool.

**Confirmed CLI defect.** I intercepted the weights at the prog composer boundary for both A and B. With section style 0.7, target tension 0.4 and groove energy 0.3, the composer received 0.0, 0.4 and 0.3. The probe bypasses local prior discovery to isolate argument forwarding. [Probe code](weights.py) · Results (local artifact)

**Test environment.** The main targeted run collected 352 cases. Initially 345 passed, six failed importing Plotly and one skipped for an absent generated benchmark. Plotly is a declared dependency missing from this virtual environment. With it installed in an isolated audit directory, both dashboard classes returned 12 passes and the same skip. That resolves all six failures. The two commands together cover 351 unique passes and one skip. First run (local artifact) · Dashboard rerun (local artifact)

**Additional tests.** All 57 cases in the additional batch (local artifact) passed, covering CLI workflows, prior integration, JAX parity and audio blinding. Across the two disjoint selections and the dashboard rerun, 408 unique cases passed and one skipped. This is a targeted audit, not a complete CI run.

**Type checks.** The local branch and fresh archive of main produced the same 25 mypy errors in the evaluation UI, audio review findings and headless plugin types in this environment. I did not verify a remote CI pass. Local (local artifact) · Main (local artifact)

### Reproduction

Run from the checkout with project dependencies available. Use a new output directory for each run. The two probe scripts assume the existing workspace layout and saved listening suite.

```sh
export PYTHONPATH="$PWD"
python ../outputs/q2-audit/probe.py
python ../outputs/q2-audit/weights.py
for n in 12 19; do
  out=$(mktemp -d)
  python -m aimusic.app.cli generate --edo "$n" --seed 73 --beats 8 --out "$out"
  python -m aimusic.app.cli inspect "$out"/*_manifest.json
  python -m aimusic.app.cli export "$out"/*_score.json --edo "$n" --out "$out/reexport.mid"
  cmp "$out"/*-*.mid "$out/reexport.mid"
done
python -m aimusic.app.cli export "$out"/*_score.json --out "$out/default.mid"
cmp "$out/default.mid" "$out/reexport.mid"
```
