# Spec Delta

## Purpose

Provide a portable, independently verifiable capability showcase whose readable guidance and controlled musical examples let reviewers understand demonstrated MIDI-to-audio behavior without overstating quality.

## ADDED Requirements

### Requirement: Canonical Markdown guide
Each newly generated showcase archive SHALL contain one canonical `README.md` readable projection of its machine-readable records and SHALL NOT contain an HTML index.

#### Scenario: New archive is assembled
- **WHEN** showcase generation succeeds under the current archive schema
- **THEN** the exact inventory contains `README.md` and contains no `.html` member

#### Scenario: Markdown projection is changed
- **WHEN** `README.md` differs from the deterministic projection of the canonical records
- **THEN** independent archive verification fails

### Requirement: Accessible reviewer explanation
The Markdown guide SHALL explain in broadly accessible language how sources are produced, which timing, cleanup, rendering, tuning, and bridge treatments apply, how outputs and evidence should be compared, and what the evidence does not establish.

#### Scenario: Reviewer follows the guide
- **WHEN** a reviewer reads `README.md` after successful offline verification
- **THEN** the reviewer can identify each condition's source, treatment, outputs, evidence status, limitations, and relative archive links without needing HTML, JavaScript, or network access

#### Scenario: A bounded result is presented
- **WHEN** the guide describes an admitted render, measured tuning result, event-only result, unavailable bridge, or rejected control
- **THEN** it uses the canonical status and limitation records and makes no unsupported aesthetic or production-quality claim

### Requirement: Portable and safe Markdown
The Markdown projection SHALL be deterministic UTF-8 text whose links resolve only to declared relative archive members and whose untrusted record text cannot introduce active or external content.

#### Scenario: Canonical records contain Markdown syntax
- **WHEN** labels or explanatory values contain Markdown metacharacters
- **THEN** projection preserves their literal meaning without creating unintended headings, tables, code, images, or links

#### Scenario: A link is rendered
- **WHEN** the guide references a source, media output, evidence record, or canonical manifest
- **THEN** its destination is a normalized relative path to that declared archive member

### Requirement: Descriptive controlled tuning material
The `reference-19` and `multitrack-19` source MIDIs SHALL each span at least 8 musical bars and contain at least 16 positive-velocity note-on events; the flattened calibration control SHALL preserve the reference source's note events and timing while flattening only its tuning control.

#### Scenario: Controlled tuning sources are generated
- **WHEN** the fixed tuning fixtures are built for a showcase
- **THEN** each fixture meets both the 8-bar musical-span floor and the 16-note-on floor before rendering

#### Scenario: Flattened control is derived
- **WHEN** the flattened 12-TET calibration control is created from `reference-19`
- **THEN** its note count, note pitches, velocities, channels, ordering, and absolute timing match the reference while its pitch-wheel values are flattened as declared

#### Scenario: A tuning fixture is too short
- **WHEN** a controlled tuning source fails either minimum or its declared evidence windows exceed the rendered material
- **THEN** showcase publication fails rather than packaging an under-descriptive or invalid example

### Requirement: Version-aware archive verification
The archive format SHALL distinguish the Markdown-bearing schema from prior HTML-bearing archives so a verifier never interprets one projection contract as the other.

#### Scenario: Current archive is verified
- **WHEN** an archive declares the Markdown-bearing schema
- **THEN** verification requires canonical `README.md` bytes and rejects an HTML index

#### Scenario: Prior archive is verified
- **WHEN** an archive declares the supported prior schema and its independent digest is supplied
- **THEN** verification applies that schema's original inventory and readable-projection rules without upgrading or rewriting the archive

### Requirement: Acceptance assets remain external
Real acceptance SHALL use the approved GeneralUser GS v2.0.3 identity pinned to commit `684543d5e5efaef08d02be50dcda8d552478fa60` while keeping generated media, archives, SoundFonts, logs, caches, and credentials outside version control.

#### Scenario: Revised showcase acceptance is recorded
- **WHEN** the new archive is generated and independently verified with the approved asset
- **THEN** documentation reports bounded source, archive, runtime, and scorer evidence while no generated or sensitive artifact is added to git

#### Scenario: Optional bridge remains unavailable
- **WHEN** pinned `m2a` is not installed in the acceptance environment
- **THEN** the archive records `unavailable` with reason `not_installed` and does not substitute native audio
