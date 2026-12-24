# Design

## Context

See `proposal.md` for motivation and `specs/audio-fidelity-scoring/spec.md` for required behavior. The superseded partial change already delivered frozen scoring request/report records, strict four-state validation, the disabled `fidelity-v1` profile, exact renderer-MIDI target derivation, bounded input snapshots, create-only scoring publication helpers, and their focused documentation/tests. Those artifacts in `aimusic.audio.scoring` are the implementation baseline and must be preserved and reverified rather than recreated.

The native orchestrator currently executes analysis, optional expressivization, and role-stem rendering through complete content-addressed cache entries. `AudioStagesConfig` already exposes `scoring`, and the packaged default config declares supported weights and floors, but `_run_stages` stops after rendering. The only executable audio scorer remains the NumPy-only controlled monophonic `tuning_check`; review admission separately performs gross signal and provenance gates but does not provide rhythm or note metrics.

The source side is stronger than the candidate side: admitted RenderPackages provide a frozen `Score`, structure roles, tuning intent, exact MIDI, and reconciliation evidence, while imported MIDI provides normalized paired notes and tempo maps. Expressivization can intentionally change timing before the renderer consumes MIDI. Render output already has source-track role stems and a renderer manifest; several stems can share one role. The new stage must consume those artifacts without weakening snapshot, cache, publication, optional-dependency, or microtonal claim boundaries.

The current orchestrator hashes every Python file under `aimusic.audio` and most of the effective config into upstream stage keys. Scorer-only invalidation therefore requires a deliberate cache-identity refactor and one cache-version migration; it cannot preserve existing render keys byte-for-byte.

The partial task ledger understates the baseline: its target tasks 2.1, 2.2, and 2.4 are present in code, tests, and documentation but unchecked. It also leaves contradictions to resolve before DSP work: report records currently permit a scalar ranking although `fidelity-v1` forbids one, required `unmeasured` metrics cannot currently be represented in a failed diagnostic report, repository and packaged defaults diverge, and current documentation describes unimplemented DSP in present tense.

## Goals / Non-Goals

**Goals:**

- Define one versioned scorer request/report boundary shared by direct scoring, orchestration, cache validation, and later selection.
- Measure rhythm and bounded note activity from waveform evidence against independently derived MIDI/Score targets.
- Support a useful initial domain without claiming general transcription: rhythm on admitted stems and mixes; note fidelity on monophonic pitched stems; controlled tuning where existing tone-window evidence applies.
- Make profile support, metric applicability, hard-floor admission, and ranking aggregation separate explicit decisions.
- Keep default CI deterministic, asset-free, network-free, and independent of learned model weights.

**Non-Goals:**

- General polyphonic transcription, instrument/role recognizability, source separation, polyphonic-f0 certification, or a production-quality metric.
- CLAP, FAD, LUFS/mastering, reference-corpus ranking, paid endpoints, restyle, or search.
- Replacing review-bundle admission or adding scorer claims to existing showcase/review archive schemas.
- Changing symbolic generation, optimizing GTTM weights, or implementing host-conditioned planning.

## Decisions

### 1. Score immutable artifact snapshots, not live orchestration objects

Introduce a versioned scoring request that references the exact verified MIDI snapshot consumed by the renderer, the original admitted-source identity and transformation provenance, role mapping, renderer manifest, candidate WAVs, optional controlled tuning intent, and a fully expanded scoring profile. The request records SHA-256 and bounded file metadata before analysis; the stage verifies those identities again before cache publication and before user-tree publication. Direct CLI scoring builds the same request from explicit paths rather than discovering nearby assets.

This follows the existing `InputSnapshot`, cache identity, and create-only publication model. Passing mutable `Score` objects or reopening the caller's original RenderPackage during analysis was rejected because it would create a second, weaker identity path.

### 2. Use an explicit `fidelity-v1` capability profile

The first profile declares this support matrix:

| Candidate | Rhythm | Notes | Tuning |
|-----------|--------|-------|--------|
| Drum stem | required | not applicable | not applicable |
| Monophonic bass/lead stem | required | required | required only for a controlled microtonal intent |
| Polyphonic pitched stem | required | unmeasured | unmeasured |
| Rough mix with bound stem reports | measured | aggregate of supported stem note reports | aggregate only from applicable controlled reports |
| Rough mix without bound stem reports | measured | unmeasured | unmeasured |

Domain classification is derived from reference overlap, roles, tuning metadata, and render provenance, never from a successful-looking waveform. Imported MIDI without trustworthy role or tuning evidence can still receive rhythm measurements but must fail any profile that requires unavailable note or tuning measurements.

A required metric that is unsupported makes admission fail. `not_applicable` is reserved for a metric that the profile deliberately does not require for that role; `unmeasured` means the metric would be relevant but this implementation cannot establish it. This avoids treating the absence of a claim as success.

General polyphonic note scoring and source separation were rejected for v1 because a lightweight heuristic cannot support those claims reliably. Requiring a learned transcription model was rejected because it would add downloaded weights, runtime variability, licensing/provenance work, and a much heavier optional lane before the deterministic M2 foundation exists.

### 3. Derive reference targets once from normalized MIDI timing

Build canonical target records from renderer-input `MidiEvents`: absolute seconds from the tempo map, paired note intervals including sustain-expanded `sounding_end`, source-track/role identity, MIDI pitch plus channel-pitch state where supported, and deterministic onset groups. RenderPackage scoring binds but does not substitute original Score/reconciliation/tuning metadata for transformed renderer-input timing; imported MIDI uses only evidence that its admission path can prove. Percussion targets retain drum keys but do not become pitched-frequency targets.

All timing and pitch tolerances are profile values included in the report and cache identity. Target records are canonical JSON sidecars so corruption tests and independent report validation can distinguish reference derivation from waveform estimation.

### 4. Use fixed NumPy signal analysis with explicit numerical domains

Decode bounded finite PCM through the existing optional audio stack, reject unsupported rates/channels/durations and malformed or non-finite samples, then derive a deterministic mono analysis signal without changing published media.

Rhythm analysis uses a fixed-window short-time spectral-flux onset envelope, deterministic local-maximum selection, and one-to-one minimum-distance matching to reference onset groups inside the configured tolerance. It reports true/false positives and false negatives plus precision, recall, and F-score. Empty-reference and empty-candidate cases are explicit states rather than division-by-zero conventions.

Monophonic note analysis uses fixed-window spectral peak candidates, harmonic-aware fundamental selection constrained only by the profile's global supported frequency range, temporal segmentation, and one-to-one pitch/onset/activity matching to reference notes. The reference chooses evaluation windows but does not directly force a passing pitch candidate; off-target peaks and extra segments remain false positives. Confidence and edge exclusions are recorded. Simultaneous reference notes above the profile limit reject note measurement before signal analysis.

Only NumPy is required by product code; SciPy may act as an independent test oracle but not as the production scorer. Platform-sensitive FFT results are quantized only at documented report boundaries, with comparison epsilon recorded. Broad adaptive or learned onset/transcription alternatives were rejected because they obscure scorer identity and complicate reproducibility.

Candidate duration is also a separate validity gate, not an emergent F-score. The canonical targets define a required activity horizon: the latest pitched `sounding_end` or onset-only event boundary plus its declared evaluation tolerance. Candidate duration plus the activity tolerance must reach that horizon. A declared renderer release tail after the horizon is optional and does not affect admission. This catches late truncation even when earlier matches leave aggregate F-scores above their floors.

### 5. Adapt the existing tuning checker rather than creating a second f0 contract

Controlled microtonal requests translate canonical target windows into the existing `ToneWindow` input and embed the validated `TuningReport` measurements in the scorer report. The adapter retains original independently derived expected frequencies and existing coverage/mean/P95 floors. It cannot promote a monophonic result to a polyphonic stem or mix result.

Reimplementing tuning inside the note scorer was rejected because it would create competing cents and window semantics. Note matching can identify a semitone-class substitution, while tuning remains the authority for bounded cents error.

### 6. Separate metric state and hard-floor admission; defer ranking

Each metric record has exactly one state (`passed`, `failed`, `unmeasured`, or `not_applicable`), its support-domain identity, raw counts/measurements, and any floor. Measurements are keyed by source-track stem; same-role raw counts are summed before precision/recall/F-score calculation. Admission is the conjunction of required metric floors. A required unsupported metric may be represented as `unmeasured` in a valid failed diagnostic report, but can never produce admission. Invalid inputs that prevent trustworthy evidence still produce no report.

`fidelity-v1` requires `ranking` to be absent because tuning normalization and inapplicable per-role weights are not yet defined. Existing generic record support and tests that accept a numeric ranking must be narrowed for this profile. Retained weights are validated configuration reserved for a later ranking contract and are never silently renormalized.

The packaged M2A profile replaces the currently aspirational positive CLAP/FAD weights with supported rhythm/note/tuning weights while preserving the documented floors (`rhythm_f >= 0.85`, `notes_f1 >= 0.70`, `tuning_cents_p95 <= 15`). Configuration validation remains dormant when `stages.scoring` is false, preserving current default rendering. Enabling scoring with unknown metrics, positive CLAP/FAD weights, invalid weights/floors, or an incompatible role requirement fails before rendering/scoring work is published.

### 7. Publish one canonical report graph and validate it independently

Use frozen records and canonical JSON for a root `aimusic.audio-fidelity-report/1` document containing request identity, scorer/runtime identity, target sidecar digest, per-artifact analyses, per-role metric records, aggregate admission, and limitations. Cache hit/miss is excluded because it would make cold and warm report bytes differ; it belongs in a separate run receipt or command result. Validation recomputes internal relationships and rejects missing states, contradictory counts, unsupported claims, digest mismatches, non-finite values, and an aggregate that disagrees with required metrics.

The orchestrated output is `score.targets.json` plus `score.report.json`; a direct verification command validates those records and bound local artifacts without rerunning signal analysis. Publication uses the existing create-only transaction layer. Human-readable summaries may be projected later but are not authoritative.

### 8. Add scoring as a post-render cached stage

Extend `_run_stages` after successful role-stem rendering. First replace the global audio-code/config identity with versioned stage-owned code dependency sets and stage-relevant configuration projections for analysis, expressivization, render, and scoring. This intentionally invalidates prior stage caches once. The scoring fingerprint then contains renderer-input reference/original-source identities, every candidate digest, render manifest digest, expanded profile, scorer source identity, and runtime/numerical identity. Cache entries contain exactly the target and report files plus the existing cache manifest. A hit is restored privately, semantically validated against current snapshots, then published create-only with the rest of the run.

The migrated `render.json` is a versioned render-owned provenance document, not a snapshot of the entire application configuration. Its `effective_config` projection contains only values consumed by stem planning or rendering; its code identity contains only declared render dependencies. Scoring enablement, profile, floors, tolerances, scorer code, and cache observations live in `score.report.json` and the separate run receipt. Legacy full-config render manifests remain readable under their old schema but are never candidates for the new cache version. Validators distinguish both schemas explicitly rather than treating stale scoring settings in a restored render manifest as current provenance.

Scoring does not mutate render artifacts and is not part of the post-migration render cache key. A scorer change invalidates only scoring entries. Scoring status and cache observations live in a separate run receipt, not cached `render.json`. Direct scoring uses the same producer/validator without requiring the whole orchestrator. Native orchestration supports `fidelity-v1`; the `m2a` bridge must reject enabled scoring locally until a separate bridge integration exists rather than forwarding an unsupported stage upstream.

Invalid inputs, changing identities, or invalid reports publish nothing. A valid direct measurement below a floor may publish a create-only diagnostic report and returns nonzero. A required orchestrated gate failure aborts successful run publication; any private diagnostics remain explicitly rejected evidence and are never copied into an admitted run.

### 9. Treat corruption tests as metric-specific contracts

Generate small deterministic synthetic references and WAVs in test scratch space. Apply one controlled mutation at a time: onset shifts across tolerance, deletion, insertion, pitch substitution, pitch flattening, silence, and truncation. Assert exact count/state behavior where defined and monotonic degradation only for the targeted metric. Include a near-end truncation whose surviving matches remain above metric floors but whose activity-coverage gate fails. Also test that unrelated metrics may remain stable; the suite must not invent a universal scalar-quality ordering.

Real FluidSynth acceptance remains opt-in and records asset/runtime identities. Default CI uses deterministic synthetic waveforms, so no generated WAV, SoundFont, model weight, or acceptance report enters version control.

## Risks / Trade-offs

- **[Simple signal analysis can be timbre-sensitive]** -> Limit v1 note claims to declared monophonic domains, include harmonic and confidence diagnostics, test multiple synthetic envelopes, and require separate native evidence before broadening support.
- **[Reference-aligned windows could hide extra content]** -> Extract candidate peaks independently within bounded windows and surrounding guard regions, count unmatched segments as false positives, and include insertion controls.
- **[FFT/platform variation can break byte reproducibility]** -> Fix transforms and dtypes, reject non-finite input, record runtime identity and comparison epsilon, and quantize only canonical report values.
- **[Role metadata may be absent or wrong for imported MIDI]** -> Measure only what admitted evidence proves; require explicit role mapping for role-dependent profiles and fail required metrics otherwise.
- **[A mix score may be mistaken for source separation]** -> Mix reports aggregate digest-bound stem reports for note/tuning and label waveform-only mix metrics separately.
- **[Existing aspirational CLAP/FAD weights are incompatible]** -> Ship an explicit M2A profile, validate enabled metrics strictly, document migration, and never reinterpret old positive weights as optional.
- **[Packaged and repository defaults currently disagree]** -> Choose the packaged `fidelity-v1` shape as canonical, reconcile the repository example, and test both through the production loader while keeping scoring disabled.
- **[Present-tense docs can overstate unfinished support]** -> Label existing contract/target behavior separately from executable DSP until acceptance generates measured reports.
- **[The cache identity refactor invalidates prior caches once]** -> Version stage identities, document the migration, keep old entries non-candidates, and prove later scorer-only changes do not invalidate rendering.
- **[A reused render manifest could expose stale scoring provenance]** -> Version and validate a render-only manifest projection; bind current scoring settings only in the score report and run receipt.
- **[Scoring increases run time]** -> Bound input duration/rate/count, stream or window analysis where practical, and isolate content-addressed scoring cache invalidation from rendering.
- **[A passing score can be overstated as aesthetic quality]** -> Keep report vocabulary to reference fidelity and preserve explicit exclusions for timbre quality, recognizability, mastering, preference, CLAP, and FAD.

## Migration Plan

1. Reverify the existing contracts, profile, target, and snapshot baseline and close any incomplete target/doc edge cases without changing established canonical bytes gratuitously.
2. Implement rhythm analysis and its corruption suite, then monophonic note analysis and its separate corruption suite.
3. Add the tuning adapter, admission logic, stem/role aggregation, and complete report validation; leave scalar ranking absent.
4. Add direct lazy CLI score/verify commands and installed-wheel/offline architecture tests.
5. Migrate to stage-owned cache identities, then integrate the post-render cache stage and separate run receipt behind `stages.scoring`; retain `false` in all existing profiles until explicit scorer acceptance completes.
6. Run synthetic cross-platform tests and the optional pinned FluidSynth lane, recording bounded evidence without committing generated media.
7. Reconcile the superseded partial OpenSpec change, roadmap, configuration, and Linear state only after every bounded gate passes.

Rollback disables `stages.scoring` and reverts the scorer integration; rendering and prior caches remain usable because the stage has an independent key and create-only outputs. Scoring reports are immutable evidence and are not rewritten or relabelled after rollback.
