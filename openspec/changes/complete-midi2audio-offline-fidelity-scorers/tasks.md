# Tasks

## 1. Reconcile and lock the partial baseline

- [x] 1.1 Audit the completed contracts/profile, target-derivation, snapshot, publication-helper, tests, and docs from `add-offline-audio-fidelity-scorers`; map each retained artifact to this change and verify focused baseline tests pass before new work.
- [x] 1.2 Reconcile the stale partial ledger for its implemented target tasks and add only missing failing edge tests for renderer MIDI, provenance, roles, percussion, or channel-pitch evidence; verify existing canonical target bytes remain stable unless a documented defect requires a versioned change.
- [x] 1.3 Resolve baseline contract contradictions with tests: permit required `unmeasured` evidence only in failed diagnostics, require absent scalar ranking for `fidelity-v1`, and strengthen full request/artifact/target/count validation; verify malformed or contradictory reports fail closed.
- [x] 1.4 Reconcile packaged and repository default profiles through the production loader while retaining `stages.scoring: false`; verify aspirational CLAP/FAD weights cannot enter enabled `fidelity-v1` accidentally.
- [x] 1.5 Correct present-tense scoring documentation to distinguish implemented contracts/targets from unavailable DSP, and add a supersession note to the partial change; verify no document claims executable rhythm/note scoring before measured acceptance.

## 2. Deterministic rhythm fidelity

- [x] 2.1 Add failing unit/property tests for bounded finite PCM loading, deterministic mono analysis, fixed spectral-flux onset extraction, one-to-one minimum-distance matching, tolerance edges, duplicate candidates, and empty references/candidates; verify exact expected states and counts.
- [x] 2.2 Implement fixed-parameter NumPy rhythm analysis and canonical precision/recall/F-score records with explicit numerical identity; verify repeat runs produce identical supported-runtime records.
- [x] 2.3 Add deterministic shift, deletion, insertion, silence, and truncation controls; verify each targeted corruption cannot improve rhythm F-score beyond epsilon and truncation inside the required activity horizon is rejected independently of an otherwise-passing rhythm floor.
- [x] 2.4 Document rhythm evidence as reference onset fidelity rather than groove aesthetics or production quality, and verify claim terms match validator-supported vocabulary.

## 3. Bounded monophonic note fidelity

- [x] 3.1 Add failing tests for reference-domain classification, simultaneous-note rejection, fixed spectral peaks, harmonic-aware fundamental choice, temporal segmentation, pitch/onset/activity matching, unmatched candidates, and frequency boundaries; verify unsupported polyphony cannot receive a measured pass.
- [x] 3.2 Implement deterministic NumPy monophonic candidate extraction and one-to-one note matching with confidence and edge diagnostics; verify supported clean synthetic envelopes and declared timbre variants pass within tolerance.
- [x] 3.3 Add deletion, insertion, pitch-substitution, silence, and truncation controls plus an independent test oracle where useful; verify targeted defects degrade note F1 and a near-end truncation with otherwise-passing F1 still fails activity coverage, without adding a product runtime dependency.
- [x] 3.4 Implement source-track identity and same-role raw-count aggregation, plus mix behavior based only on complete digest-bound stem reports; verify aggregation precedes F1 and unsupported mix note evidence stays `unmeasured`.
- [x] 3.5 Document the monophonic-only domain, timbre sensitivity, unsupported polyphony, and distinction between note fidelity and recognizability; verify examples state both metric state and domain.

## 4. Tuning adapter, admission, and canonical reports

- [x] 4.1 Add failing tests for independently derived controlled tone windows, complete monophonic coverage, unchanged tuning floors, flattened controls, percussion exclusion, and refusal to promote monophonic evidence to polyphonic stems or mixes.
- [x] 4.2 Adapt validated `tuning_check` output into the scoring graph without duplicating f0 logic; verify controlled reference audio passes, original-target flattened audio fails, and unsupported polyphonic tuning remains `unmeasured`.
- [x] 4.3 Implement the independent reference-activity coverage gate from canonical target boundaries and declared tolerance, excluding optional release tail; verify a candidate truncated before late required activity fails even when rhythm/note floors still pass.
- [x] 4.4 Implement per-role and candidate admission as the conjunction of coverage and required measured floors with no `fidelity-v1` scalar ranking; verify failed, unmeasured, not-applicable, malformed, and unsupported positive-weight cases cannot be hidden.
- [x] 4.5 Complete root-report generation and independent validation for canonical `score.targets.json` and `score.report.json`; verify input/profile/scorer/runtime/numerical/coverage/limitation bindings, cold/warm byte equality, and rejection of tampering or contradictory outcomes.
- [x] 4.6 Document admission versus ranking, activity coverage versus optional release tail, and the retained CLAP/FAD, polyphonic-f0, mastering, aesthetic, and production-quality exclusions; verify fixtures and docs use the same four metric states.

## 5. Direct offline score and verify operations

- [ ] 5.1 Add failing command tests for explicit score/verify inputs, canonical stdout results separated from cache receipts, stderr diagnostics, below-floor diagnostic publication with nonzero exit, invalid-input no-publication, create-only destinations, and unknown or abbreviated option rejection.
- [ ] 5.2 Implement shared direct score and verify entry points plus lazy top-level CLI dispatch; verify scoring performs no network or credential access and verification checks bound artifacts without rerunning DSP.
- [ ] 5.3 Add installed-wheel and architecture tests proving help/verification remain lightweight, symbolic-core imports do not load optional audio/scorer modules, and scoring succeeds offline only with the existing audio extra.
- [ ] 5.4 Document POSIX and PowerShell score/verify commands and failure interpretation; verify documented commands run against deterministic scratch fixtures.

## 6. Stage-owned cache identity and orchestrator integration

- [ ] 6.1 Add failing tests for versioned stage-owned code/config and render-manifest projections, the one-time migration, legacy-validator compatibility, disabled behavior, post-render ordering, exact renderer-input identity, scorer fingerprints, cold/warm behavior, scorer-only invalidation, and native-only enablement.
- [ ] 6.2 Implement the cache-identity migration, a versioned render-only `render.json` projection, and shared scoring after successful native stem rendering; verify changes to scoring enablement, floors, tolerances, or scorer code reuse identical rendering while the current report/receipt binds those changes and every render-owned dependency still invalidates rendering.
- [x] 6.3 Reject enabled native scoring at the optional `m2a` bridge before upstream invocation; verify disabled bridge compatibility and absence of endpoint, budget, cache, or publication effects on rejection.
- [ ] 6.4 Add race, tamper, collision, rollback, and unrelated-file-preservation tests for changing candidates, corrupt cache/report evidence, and POSIX/Windows publication paths; verify no failed gate publishes false run success.
- [ ] 6.5 Add a separate bounded audio-run receipt for current scoring configuration, stage/cache status, and report references without placing scoring provenance in cached `render.json`; verify legacy full-config manifests remain explicitly readable but cannot enter the migrated cache.
- [ ] 6.6 Update orchestration/cache documentation with stage ordering, artifact layout, invalidation, migration, and rollback behavior; verify documented inventories match integration-test outputs.

## 7. Integrated acceptance and milestone reconciliation

- [ ] 7.1 Run focused scoring, configuration, MIDI-event, tuning, cache, publication, CLI, architecture, and installed-wheel suites on supported platforms; verify they pass without network, credentials, downloads, SoundFonts, model weights, or committed generated media.
- [ ] 7.2 Run the full unit suite, lint, and type checking; verify the symbolic dependency boundary remains `numpy` plus `mido` and no static `aimusic.audio` import enters core modules.
- [ ] 7.3 Run the optional pinned FluidSynth lane on supported monophonic role stems and repeat cold/warm scoring on one machine; record runtime, asset, target, and report digests plus bounded failures without claiming cross-platform PCM identity or broader note support.
- [ ] 7.4 Reconcile scoring, configuration, roadmap, testing, pipeline, and next-step docs with measured M2A results; verify every quality statement cites generated metrics or is explicitly `unmeasured`.
- [ ] 7.5 Reconcile MUS-29/MUS-36 and the superseded partial OpenSpec change only after every requirement passes; verify MUS-36 is closed only with complete evidence and M2B/MUS-37 remain identified as separate next work.

## Workflow follow-up

- Archive this completion change only after implementation review and required synthetic acceptance evidence are complete.
- Resolve or archive the superseded partial change separately so its completed history remains attributable.
- Keep generated WAVs, licensed/native scorer reports, caches, credentials, SoundFonts, and model assets outside version control.
