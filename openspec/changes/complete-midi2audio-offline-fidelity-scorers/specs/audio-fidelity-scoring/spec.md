# Spec Delta

## Purpose

Provide deterministic, offline, provenance-bound measurements that determine whether supported MIDI-to-audio candidates preserve reference rhythm, note activity, and applicable tuning before later selection or processing.

## ADDED Requirements

### Requirement: Explicit immutable scoring inputs
The scoring operation SHALL consume an explicit reference, candidate audio files, effective scoring configuration, and output destination, and SHALL bind every accepted input by identity before reporting success.

#### Scenario: Valid inputs are scored
- **WHEN** the reference, candidate files, roles, analysis domains, and effective configuration pass validation and remain unchanged
- **THEN** the operation measures those exact inputs and records their identities in the score report

#### Scenario: Expressivization precedes rendering
- **WHEN** the renderer consumes an expressive MIDI produced from an admitted source
- **THEN** fidelity targets come from that exact renderer-input MIDI while the original source and transformation provenance remain separately bound

#### Scenario: An input changes or aliases output
- **WHEN** an admitted input changes during scoring, aliases a generated output, is missing, or has an unsupported or ambiguous identity
- **THEN** scoring fails without publishing a successful report

### Requirement: Bounded supported analysis domains
Each metric SHALL declare and validate the roles, signal properties, reference evidence, polyphony, and tuning conditions it supports; an unsupported domain SHALL never produce a measured passing value.

#### Scenario: Supported domain is measured
- **WHEN** the candidate and reference satisfy a metric's declared analysis domain
- **THEN** the report identifies that domain and records a finite bounded measurement

#### Scenario: Unsupported domain is requested
- **WHEN** a role, polyphony level, tuning route, file property, or reference lacks required support
- **THEN** the metric is `unmeasured` with an actionable reason, or the operation fails if the selected profile requires that metric

### Requirement: Reference-aligned rhythm fidelity
The rhythm scorer SHALL compare candidate onset evidence with reference onset targets using declared timing tolerances and one-to-one matching, and SHALL report precision, recall, and F-score in the closed interval from zero to one.

#### Scenario: Aligned onsets are measured
- **WHEN** a supported candidate contains onset evidence aligned with all reference targets inside the declared tolerance
- **THEN** rhythm precision, recall, and F-score are reported as passing complete alignment

#### Scenario: Timing events are corrupted
- **WHEN** reference events are shifted outside tolerance, removed, or accompanied by unmatched candidate onsets
- **THEN** the corresponding match becomes a false negative or false positive and cannot improve the rhythm F-score

### Requirement: Reference-aligned note fidelity
The note scorer SHALL compare candidate note-activity evidence with reference note targets using declared pitch, onset, and activity-window tolerances and one-to-one matching, and SHALL report precision, recall, and F1 in the closed interval from zero to one.

#### Scenario: Supported note activity is preserved
- **WHEN** candidate note evidence matches every supported reference target without unmatched candidates
- **THEN** note precision, recall, and F1 are reported as passing complete fidelity

#### Scenario: Note content is corrupted
- **WHEN** a supported target is deleted or pitch-substituted, or an unmatched candidate note is inserted
- **THEN** the defect is counted against note recall or precision and cannot improve note F1

#### Scenario: Polyphony exceeds the declared estimator domain
- **WHEN** the requested note metric cannot distinguish the candidate's declared simultaneous note activity
- **THEN** note fidelity is `unmeasured` or required-profile scoring fails rather than reporting a surrogate passing value

### Requirement: Applicable tuning evidence
The scoring profile SHALL evaluate tuning only from independently declared pitch targets and candidate evidence supported by the existing bounded tuning contract, and SHALL keep unsupported polyphonic tuning explicitly unmeasured.

#### Scenario: Controlled tuning is applicable
- **WHEN** complete supported tone windows and independently derived intended frequencies are supplied
- **THEN** coverage, per-window errors, aggregate errors, and the configured tuning floor are recorded

#### Scenario: General polyphonic tuning is requested
- **WHEN** no supported independent polyphonic-f0 measurement exists for the candidate
- **THEN** polyphonic tuning remains `unmeasured` and cannot inherit a monophonic result

### Requirement: Fail-closed hard-floor admission
Every profile SHALL identify its required metrics and floors. A candidate SHALL be admitted only when each required metric is measured, finite, valid, and passes its floor.

#### Scenario: Every required floor passes
- **WHEN** all profile-required metrics are measured and meet their configured floors
- **THEN** the report classifies the candidate as `passed`

#### Scenario: A required result is absent or below floor
- **WHEN** any required metric is failed, unmeasured, not applicable, non-finite, malformed, or below its floor
- **THEN** the candidate is not admitted and no weighted aggregate overrides that decision

#### Scenario: A valid direct measurement fails a floor
- **WHEN** direct scoring completes valid measurements but a required metric is below its floor
- **THEN** an explicitly `failed` diagnostic report may be published create-only and the command returns a non-success result

#### Scenario: An orchestrated required gate fails
- **WHEN** scoring is required inside an orchestrated audio run and a required metric does not pass
- **THEN** the user-visible run is not successfully published and private diagnostic evidence is not relabelled as an admitted output

#### Scenario: An unsupported weighted metric is enabled
- **WHEN** an enabled profile assigns positive weight to a metric unavailable in that profile, including CLAP or FAD
- **THEN** configuration or scoring fails instead of silently renormalizing the remaining weights

### Requirement: Reference activity coverage
A candidate SHALL cover the complete required reference activity horizon before metric floors can admit it. Optional release tail after that horizon SHALL not be required.

#### Scenario: Candidate covers required activity
- **WHEN** candidate duration reaches every required reference note end and onset evaluation boundary within the declared activity tolerance
- **THEN** duration coverage permits metric admission while any declared optional release tail remains outside the gate

#### Scenario: Late activity is truncated
- **WHEN** candidate media ends before the final required reference activity boundary beyond tolerance
- **THEN** admission fails even if the remaining matched events keep rhythm or note scores above their floors

### Requirement: Canonical provenance-bound reports
Successful scoring SHALL publish a canonical machine-readable report that binds metric definitions, tolerances, floors, states, measurements, configuration, input digests, runtime identity, and scorer identity.

#### Scenario: A report is reproduced
- **WHEN** identical supported inputs, configuration, and scorer identity are evaluated in the same declared runtime domain
- **THEN** the canonical report payload and digest are identical

#### Scenario: Evidence is incomplete or contradictory
- **WHEN** a report omits a required state, input binding, threshold, measurement definition, or contains inconsistent aggregate and metric outcomes
- **THEN** report validation fails

#### Scenario: Cold and warm executions use the same evidence
- **WHEN** identical scoring inputs are computed once and later restored from a valid cache entry
- **THEN** the canonical target and report bytes remain identical while cache hit or miss is recorded only in a separate execution receipt or command result

### Requirement: Stem and role aggregation boundaries
Candidate measurements SHALL be keyed by source-track stem identity before role aggregation, and mix note or tuning results SHALL derive only from digest-bound supported stem reports rather than source separation.

#### Scenario: Several stems share one role
- **WHEN** multiple rendered source-track stems map to the same canonical role
- **THEN** their raw match counts are combined before role-level precision, recall, and F-score are calculated

#### Scenario: A mix lacks bound stem evidence
- **WHEN** a mix has no complete valid set of supported digest-bound stem reports
- **THEN** mix note and tuning metrics remain `unmeasured` even if mix rhythm is measurable

### Requirement: Direct scoring and verification
The audio interface SHALL expose direct offline operations that produce scoring artifacts from explicit inputs and verify existing artifacts without rerunning signal analysis.

#### Scenario: Direct scoring passes
- **WHEN** supported explicit inputs produce measurements that satisfy every required floor and the destination is unused
- **THEN** canonical targets and report artifacts are published create-only and the machine-readable result identifies success separately from cache status

#### Scenario: Valid measurements fail admission
- **WHEN** direct analysis completes but a required measured metric is below its floor
- **THEN** a canonical failed diagnostic report may be published create-only and the operation returns a non-success result

#### Scenario: Existing evidence is verified
- **WHEN** a caller requests verification of complete digest-bound targets and report artifacts
- **THEN** their schema, identities, states, and aggregate outcome are validated without rerunning DSP

#### Scenario: Inputs or destination are invalid
- **WHEN** an input is invalid or changed, an option is unknown or ambiguous, or the destination collides with an existing artifact
- **THEN** the operation fails without overwriting files or publishing false success

### Requirement: Offline and optional execution
Scoring SHALL remain optional `aimusic.audio` functionality and SHALL perform no network request, endpoint call, credential lookup, model download, or mutation of symbolic-core inputs.

#### Scenario: Scoring is disabled
- **WHEN** the scoring stage is not enabled
- **THEN** existing analysis, expressivization, and rendering behavior remains unchanged and no scorer dependency is imported by the symbolic core

#### Scenario: Scoring is enabled offline
- **WHEN** all explicit inputs and installed optional dependencies are available locally
- **THEN** scoring completes without network access or credentials

### Requirement: Post-render orchestration and atomic publication
When enabled, orchestration SHALL score the exact successful native-render outputs after rendering and SHALL publish a successful run only after scoring admission and create-only artifact publication complete.

#### Scenario: Disabled-stage compatibility
- **WHEN** scoring remains disabled in an existing valid configuration
- **THEN** prior render behavior and accepted disabled-stage manifests remain deterministic and compatible

#### Scenario: Enabled scoring passes
- **WHEN** native rendering succeeds and every required score passes
- **THEN** targets, report, and a separate bounded execution receipt are published without changing the cached render manifest

#### Scenario: Enabled scoring fails
- **WHEN** scoring inputs change, a required floor fails, cache evidence is invalid, publication collides, or any scoring step errors
- **THEN** no successful run is published, existing unrelated artifacts are preserved, and partial public scoring outputs are rolled back

### Requirement: Identity-safe scoring cache
Cached scoring results SHALL be reusable only when all reference, candidate, configuration, runtime, and scorer identities match, and cached reports SHALL pass the same validation as newly computed reports.

#### Scenario: Exact identities match
- **WHEN** a valid cached report binds every current input and effective setting exactly
- **THEN** the operation may reuse it and records the cache decision

#### Scenario: Any identity differs
- **WHEN** audio bytes, reference evidence, configuration, floor, tolerance, runtime, or scorer identity differs
- **THEN** the stale cache entry is not reused

#### Scenario: Unrelated stage implementation changes
- **WHEN** code or configuration outside a stage's declared dependency set changes
- **THEN** that unrelated change does not alter the stage cache identity after the declared cache-version migration

#### Scenario: Scoring-only inputs change after rendering
- **WHEN** scoring enablement, floors, tolerances, profile, or scorer implementation changes while every render-owned input remains identical
- **THEN** rendering and its render-owned manifest may be reused while the current score report and execution receipt bind the changed scoring inputs

### Requirement: Corruption sensitivity evidence
The scorer suite SHALL include deterministic, bounded controls demonstrating that each claimed metric responds to the defects it is designed to measure and that silence or truncated media cannot be admitted.

#### Scenario: Targeted corruptions are evaluated
- **WHEN** timing shifts, event deletions or insertions, pitch substitutions, tuning flattening, silence, and truncation controls are scored in their supported domains
- **THEN** each affected metric degrades, fails its declared floor, or fails the independent activity-coverage gate while unrelated metric behavior is reported without an unsupported monotonicity claim

#### Scenario: A corruption unexpectedly improves its target metric
- **WHEN** a deterministic targeted corruption produces a better target score than its accepted baseline beyond declared numerical tolerance
- **THEN** scorer acceptance fails and the regression is retained as evidence rather than hidden by aggregation
