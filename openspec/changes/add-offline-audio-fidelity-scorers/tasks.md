# Tasks

## Supersession and baseline reconciliation (2026-12-21)

Unfinished scope was superseded and completed by
`complete-midi2audio-offline-fidelity-scorers`. This ledger is retained as
historical attribution, not a second implementation queue. Its checkboxes remain
an accurate snapshot of where the original partial change stopped; they are not
an active backlog and are not rewritten as duplicate completion claims. See
[the artifact, evidence, and final reconciliation map](baseline-reconciliation.md).
MUS-36 closure belongs to the completion change, not this ledger.

## 1. Scoring contracts and profile

- [x] 1.1 Add failing tests for frozen request/input identities, metric states, support domains, hard floors, weight validation, canonical serialization, and contradictory report rejection; verify the focused contract tests fail for the intended missing behavior.
- [x] 1.2 Implement the versioned scoring request, input-reference, metric, artifact, aggregate, and report records with canonical finite-value validation; verify the focused contract tests pass and malformed/non-finite records fail closed.
- [x] 1.3 Add and validate the explicit `fidelity-v1` support matrix and rhythm/note/tuning configuration, replacing aspirational CLAP/FAD weights only for the packaged M2A profile while leaving `stages.scoring` disabled; verify config tests cover disabled compatibility, supported overrides, unknown metrics, positive unsupported weights, and invalid floors/tolerances.
- [x] 1.4 Document the v1 support matrix, metric meanings, default floors, exclusions, and configuration migration in the audio configuration/scoring docs; verify every documented configuration example parses through the production loader.

## 2. Canonical reference targets

- [ ] 2.1 Add failing tests for deterministic target derivation from the exact renderer-input type-0/type-1 PPQN MIDI, tempo changes, onset groups, sustain-expanded intervals, roles, percussion keys, channel-pitch state, imported-MIDI evidence limits, and original RenderPackage/transformation provenance bindings; verify unsupported or contradictory references are rejected.
- [ ] 2.2 Implement canonical target records from renderer-input `MidiEvents` plus separately bound original Score/reconciliation/tuning and explicit imported-MIDI role mappings; verify expressive timing is scored as rendered, target bytes/digests repeat, and targets remain independent of candidate audio.
- [x] 2.3 Add identity-change, path-alias, unsafe-file, bounded-count/duration, and output-collision tests around scoring input snapshots; implement admission/reverification using existing snapshot and create-only publication invariants and verify no successful target/report output survives failure.
- [ ] 2.4 Document direct reference requirements and the difference between proven RenderPackage metadata and caller-supplied imported-MIDI metadata; verify the examples generate the expected target schema in tests.

## 3. Rhythm fidelity

- [ ] 3.1 Add failing unit/property tests for bounded PCM loading, deterministic mono analysis, spectral-flux onset candidates, one-to-one minimum-distance matching, tolerance boundaries, duplicate candidates, and empty reference/candidate cases; verify exact expected counts and states.
- [ ] 3.2 Implement fixed-parameter NumPy rhythm analysis and precision/recall/F-score reporting with declared numerical epsilon and analysis identity; verify repeat runs produce identical canonical metric records on supported runtimes.
- [ ] 3.3 Add deterministic timing-shift, onset-deletion, onset-insertion, silence, and truncation controls; verify targeted corruption never improves rhythm F-score beyond epsilon and required-floor admission fails where specified.
- [ ] 3.4 Document rhythm evidence as onset fidelity rather than groove aesthetics or production quality; verify documentation claim terms match the report validator's supported vocabulary.

## 4. Bounded monophonic note fidelity

- [ ] 4.1 Add failing tests for monophonic domain classification, simultaneous-note rejection, fixed spectral peak extraction, harmonic-aware fundamental choice, segmentation, pitch/onset/activity matching, extra candidates, and frequency-range boundaries; verify polyphonic and ambiguous inputs cannot receive a measured pass.
- [ ] 4.2 Implement NumPy monophonic note-candidate extraction and one-to-one note matching with confidence/edge diagnostics and precision/recall/F1 reporting; verify supported clean synthetic envelopes pass and deterministic timbre variants remain within declared tolerances.
- [ ] 4.3 Add deterministic note deletion, insertion, pitch-substitution, silence, and truncation controls plus an independent SciPy test oracle where useful; verify targeted corruption degrades or fails note F1 without adding SciPy to product runtime dependencies.
- [ ] 4.4 Implement source-track-stem identity and same-role raw-count aggregation plus mix behavior that binds supported stem reports without claiming source separation; verify shared roles are aggregated before F1 and a mix without valid bound stem reports remains `unmeasured` for notes.
- [ ] 4.5 Document the monophonic-only claim boundary, unsupported polyphony behavior, timbre sensitivity, and why note F1 is reference fidelity rather than recognizability; verify examples identify metric state and domain explicitly.

## 5. Tuning adaptation, admission, and aggregate reports

- [ ] 5.1 Add failing adapter tests for independently derived tone windows, complete controlled monophonic coverage, unchanged tuning floors, flattened controls, percussion exclusion, and refusal to promote mono evidence to polyphonic stems or mixes.
- [ ] 5.2 Adapt validated `tuning_check` reports into the scoring graph without duplicating f0 logic; verify controlled reference audio passes, flattened original-target audio fails, and unsupported polyphonic tuning remains `unmeasured`.
- [ ] 5.3 Implement per-role and candidate admission as the conjunction of required measured floors with scalar ranking absent from `fidelity-v1`; verify failed/unmeasured/not-applicable required metrics and unsupported positive weights cannot be hidden by aggregation or silent renormalization.
- [ ] 5.4 Implement complete root-report validation and canonical `score.targets.json`/`score.report.json` generation with input, profile, scorer, runtime, numerical, and limitation identities but no cache observation; verify cold/warm canonical bytes agree and digest tampering, missing states, inconsistent counts, and contradictory aggregate outcomes are rejected.
- [ ] 5.5 Document admission versus ranking and the retained CLAP/FAD, polyphonic-f0, mastering, aesthetic, and production-quality exclusions; verify report fixtures and documentation use the same four metric states.

## 6. Direct offline commands

- [ ] 6.1 Add failing CLI tests for explicit score and verify inputs, canonical machine-readable stdout with separate cache/result receipt, diagnostics on stderr, valid below-floor diagnostic publication with nonzero exit, invalid-input no-publication, create-only destinations, and unknown/abbreviated option rejection.
- [ ] 6.2 Implement direct `aimusic.audio` score/verify entry points and lazy top-level CLI dispatch using the shared producer/validator; verify score runs without network or credentials and verify checks bound artifacts without rerunning DSP.
- [ ] 6.3 Add installed-wheel tests proving help/verification remain lightweight, symbolic-core imports do not load optional audio/scorer modules, and scoring succeeds offline only when the existing audio extra is provisioned.
- [ ] 6.4 Document PowerShell and POSIX direct-scoring/verification commands and failure interpretation; verify the command sequences run against deterministic test fixtures.

## 7. Orchestrator and identity-safe cache integration

- [ ] 7.1 Add failing orchestration tests for stage-owned code/config dependency sets, the declared one-time cache-version migration, post-render ordering, disabled-stage compatibility, expressive-MIDI reference identity, exact scorer fingerprints, cold/warm behavior, scorer-only invalidation, input/config/runtime changes, native-only enablement, and no successful run publication after failed admission.
- [ ] 7.2 Implement versioned stage-scoped cache identities, then integrate scoring after successful stem rendering using the shared producer, complete cache entries, semantic restore validation, separate run receipt, and create-only output publication; verify scorer changes no longer invalidate post-migration render keys and scoring keys bind every required identity.
- [ ] 7.3 Add race/tamper tests for candidate changes during scoring, corrupt cache manifests/reports, output collisions, rollback, and unrelated-file preservation on POSIX and Windows publication paths; verify failures preserve existing artifacts and publish no false success.
- [ ] 7.4 Add a separate audio-run receipt with bounded scoring-stage/cache status and report references without changing cached `render.json`; update closed review/config identity validation for the new disabled profile shape and verify legacy scoring-disabled manifests remain accepted and deterministic.
- [ ] 7.5 Update orchestration/cache documentation with stage ordering, artifact layout, invalidation rules, and rollback behavior; verify documented output inventories match integration-test artifacts.

## 8. Integrated acceptance

- [ ] 8.1 Run focused scoring, configuration, MIDI-event, tuning, cache, publication, CLI, architecture, and installed-wheel suites on supported platforms; verify all pass without network, credentials, model downloads, SoundFonts, or committed generated media.
- [ ] 8.2 Run the full core unit suite, lint, and type checking; verify the symbolic dependency boundary remains `numpy` plus `mido` and no static `aimusic.audio` import enters core modules.
- [ ] 8.3 Run the optional pinned FluidSynth acceptance lane on supported monophonic role stems, repeat cold/warm scoring on the same machine, and record runtime/asset/report digests and bounded failures without claiming cross-platform PCM identity or broader note support.
- [ ] 8.4 Reconcile roadmap, testing, pipeline, and next-step documentation with measured M2A results and remaining M2B/M3 blockers; verify every quality statement cites a generated scorer metric or is explicitly labelled unmeasured.

## Workflow follow-up

- Archive the change only after implementation review and the required synthetic acceptance evidence are complete.
- Keep generated WAVs, scorer reports from licensed/native assets, caches, credentials, and model assets outside version control.
