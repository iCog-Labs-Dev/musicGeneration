# Spec Delta

## MODIFIED Requirements

### Requirement: Accessible reviewer explanation
The Markdown guide SHALL explain the showcase to project managers in broadly accessible language, including prerequisites, rendering, comparisons, results, and claim boundaries, while keeping technical detail in linked canonical records.

#### Scenario: Reviewer follows the guide
- **WHEN** a reviewer reads `README.md` after successful offline verification
- **THEN** the reviewer can identify each condition's source, treatment, outputs, evidence status, limitations, and relative archive links without needing HTML, JavaScript, network access, or specialist audio knowledge

#### Scenario: A bounded result is presented
- **WHEN** the guide describes an admitted render, measured tuning result, event-only result, unavailable bridge, or rejected control
- **THEN** it uses the canonical status and limitation records and makes no unsupported aesthetic or production-quality claim

#### Scenario: Rendering prerequisites are reviewed
- **WHEN** a project manager reads the guide before requesting a new render
- **THEN** it explains how to verify required software and inputs, what a SoundFont contributes, how FluidSynth uses it, and which assets remain caller-supplied

### Requirement: Descriptive controlled tuning material
The showcase SHALL include designated 12-EDO and 19-EDO comparison sources with identical form, rhythm, note roles, and melodic scale-degree sequence, mapped separately to each temperament. Controlled 19-EDO sources SHALL span at least 8 bars and contain at least 16 positive-velocity note-on events.

#### Scenario: Paired comparison sources are generated
- **WHEN** the designated 12-EDO and 19-EDO comparison sources are built
- **THEN** their form, tempo, meter, event ordering, rhythm, roles, velocities, and scale-degree sequence match while their temperament-specific pitch encodings differ

#### Scenario: Controlled tuning sources are generated
- **WHEN** the fixed tuning fixtures are built for a showcase
- **THEN** each controlled 19-EDO fixture meets both the 8-bar musical-span floor and the 16-note-on floor before rendering

#### Scenario: Flattened control is derived
- **WHEN** the flattened 12-TET calibration control is created from the designated 19-EDO comparison source
- **THEN** its note count, note pitches, velocities, channels, ordering, and absolute timing match that source while its pitch-wheel values are flattened as declared

#### Scenario: A tuning fixture is too short
- **WHEN** a controlled tuning source fails a musical minimum, its declared evidence windows exceed the rendered material, or the paired comparison structure differs
- **THEN** showcase publication fails rather than packaging an under-descriptive or invalid comparison

### Requirement: Acceptance assets remain external
Real acceptance SHALL render the complete refreshed matrix with the approved GeneralUser GS v2.0.3 identity pinned to commit `684543d5e5efaef08d02be50dcda8d552478fa60` while keeping generated media, archives, SoundFonts, logs, caches, and credentials outside version control.

#### Scenario: Revised showcase acceptance is recorded
- **WHEN** the new archive is generated and independently verified with the approved asset
- **THEN** every required condition uses the new declared source revision, all required audio outputs are freshly rendered, and documentation reports bounded source, archive, runtime, and scorer evidence without adding generated or sensitive artifacts to git

#### Scenario: Optional bridge remains unavailable
- **WHEN** pinned `m2a` is not installed in the acceptance environment
- **THEN** the archive records `unavailable` with reason `not_installed` and does not substitute native audio

## ADDED Requirements

### Requirement: Bounded project-manager guide
The canonical `README.md` SHALL be no more than 1,500 words and SHALL summarize rather than inline machine-readable records.

#### Scenario: Guide is projected
- **WHEN** a current showcase archive is assembled
- **THEN** `README.md` contains no serialized JSON object or array and remains within the word limit while linking the canonical records

#### Scenario: Detail exceeds the readable budget
- **WHEN** complete provenance or observations cannot fit in the readable summary
- **THEN** the guide links the corresponding declared archive member instead of embedding or omitting the authoritative detail

### Requirement: Transparent condition results
The guide SHALL summarize every fixed showcase condition using canonical records and state how it was rendered, what it demonstrates, why it is included, its result, and the result's principal limitation.

#### Scenario: Condition summary is rendered
- **WHEN** a fixed condition appears in the coverage matrix
- **THEN** the guide contains exactly one concise summary for it with all five explanation fields and links to its primary audio and evidence

#### Scenario: Result is unavailable, unmeasured, or rejected
- **WHEN** a condition or optional path lacks a positive measured result
- **THEN** the summary states that status and reason directly rather than implying successful quality or substituting another condition's result

### Requirement: Complete sound-example refresh
Publication of the revised showcase SHALL require newly generated source identities, audio outputs, evidence, and archive identity for every fixed condition under one declared matrix revision.

#### Scenario: Revised archive is published
- **WHEN** generation and independent verification succeed
- **THEN** every fixed condition references the declared revised source set and newly rendered output hashes, with no audio member carried forward from the prior acceptance archive

#### Scenario: A prior example is retained
- **WHEN** any required condition references an old source revision or reuses an audio payload hash from the prior acceptance archive
- **THEN** publication of the revised archive fails

### Requirement: Prior archive readability
Previously supported archive versions SHALL remain independently verifiable using their original readable-projection contracts.

#### Scenario: Prior archive is checked after the guide changes
- **WHEN** a verifier receives a supported prior archive and its independently trusted digest
- **THEN** it validates the original projection bytes without regenerating them under the new guide contract or rewriting the archive
