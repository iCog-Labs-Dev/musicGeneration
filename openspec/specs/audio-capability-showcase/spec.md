# audio-capability-showcase Specification

## Purpose

Provide a portable, independently verifiable record of the MIDI-to-audio pipeline's currently implemented sound-generation capabilities and their explicit limitations.

## Requirements

### Requirement: Explicit trusted inputs
The showcase builder SHALL accept an existing 12-EDO RenderPackage, an explicit license-approved SoundFont, and a fresh destination without discovering, downloading, or modifying source assets.

#### Scenario: Inputs are accepted
- **WHEN** the package passes contract validation, the approved asset identity passes validation, and the destination does not exist
- **THEN** generation uses snapshots of those exact inputs and records their identities

#### Scenario: A prerequisite is invalid
- **WHEN** a required input changes, fails validation, aliases an output, or the destination already exists
- **THEN** generation fails without publishing a successful showcase archive

### Requirement: Declared native capability coverage
The showcase SHALL contain a machine-readable coverage manifest with one successful example for every required native condition and no undeclared substitution or fallback.

#### Scenario: Required native matrix is complete
- **WHEN** showcase generation succeeds
- **THEN** the manifest covers simple 12-EDO preview, FluidSynth 12-EDO, RenderPackage and imported-MIDI inputs, groove off, groove on, light cleanup, role stems, click, rough mix, controlled monophonic 19-EDO, supported polyphonic 19-EDO rendering, and a flattened 12-TET calibration control

#### Scenario: Required path cannot be generated
- **WHEN** a required renderer, input route, timing mode, output kind, or tuning condition fails
- **THEN** the complete showcase is not published and no alternative path is labelled as that capability

### Requirement: Optional bridge coverage
The showcase SHALL report the pinned `m2a` bridge as either demonstrated with a RenderPackage-derived example or unavailable with an actionable reason.

#### Scenario: Pinned bridge is available
- **WHEN** the configured pinned bridge dependency is installed and its identity is accepted
- **THEN** the archive includes its output and provenance as an additional demonstrated capability

#### Scenario: Pinned bridge is unavailable
- **WHEN** the bridge dependency is absent or does not match the supported identity
- **THEN** the archive marks bridge coverage unavailable and does not substitute native output

### Requirement: Reproduction provenance
Every demonstrated example SHALL identify its source, exact invocation, effective configuration, code revision, runtime, backend, renderer, tuning route, assets, and resulting files sufficiently for a qualified operator to repeat it.

#### Scenario: SoundFont provenance is recorded
- **WHEN** a FluidSynth example is included
- **THEN** its records contain FluidSynth and binding versions plus the SoundFont name, source or approval reference, digest, and license digest without embedding the SoundFont or its license file

#### Scenario: Example provenance is inspected
- **WHEN** a reader follows an example from the index
- **THEN** the reader can locate its source identity, command, effective configuration, backend decision, reports, outputs, and hashes inside the archive

### Requirement: Evidence-backed claim boundaries
The showcase SHALL distinguish measured admission evidence, event-level evidence, human-readable limitations, intentionally rejected controls, and unmeasured capabilities.

#### Scenario: Bounded tuning evidence is reported
- **WHEN** controlled 19-EDO examples are packaged
- **THEN** supported channel-pitch event evidence and available controlled monophonic frequency results are linked while polyphonic frequency accuracy remains labelled unmeasured

#### Scenario: Flattened calibration control is packaged
- **WHEN** the flattened 12-TET control is evaluated against the original 19-EDO targets
- **THEN** it is retained as a rejected counterexample and never listed as an admitted render

#### Scenario: Unsupported claim is requested
- **WHEN** coverage is summarized
- **THEN** MTS, general MPE, arbitrary-import tuning certification, aesthetic groove improvement, role recognizability, rhythm and note scorers, CLAP/FAD, restyle, mastering, paid services, and production quality are explicitly excluded

### Requirement: Readable and machine-readable inventory
The archive SHALL provide a readable index and canonical machine-readable records that agree on examples, coverage status, paths, digests, and limitations.

#### Scenario: Inventory is complete
- **WHEN** the archive is verified
- **THEN** every packaged regular file except the archive manifest is referenced by the machine-readable inventory or by a referenced per-example record

#### Scenario: Human index disagrees with records
- **WHEN** the readable index claims a capability, path, status, or metric not supported by canonical records
- **THEN** verification rejects the archive

### Requirement: Canonical bounded archive
The showcase SHALL be a bounded, portable, deterministic ZIP of allowlisted regular files with canonical names and metadata, per-member hashes, and a separately reportable whole-archive SHA-256 digest.

#### Scenario: Archive is assembled
- **WHEN** all required examples and records pass validation within configured count, size, and duration limits
- **THEN** members are emitted in canonical order with normalized ZIP metadata and the archive is verified before create-only publication

#### Scenario: Archive contents are unsafe or over budget
- **WHEN** a member is a link, special file, nonportable or colliding path, unexpected file, invalid audio container, or exceeds a configured limit
- **THEN** assembly fails before successful publication

### Requirement: Independent archive verification
The verifier SHALL validate a showcase without executing generation code, loading a synthesizer, accessing the network, or trusting paths and claims that are not bound by archive hashes.

#### Scenario: Verified archive is intact
- **WHEN** an archive and its independently supplied whole-archive digest are provided
- **THEN** the verifier checks canonical ZIP encoding, exact inventory, member sizes and digests, schema consistency, coverage declarations, and supported claim vocabulary

#### Scenario: Archive or digest is altered
- **WHEN** any byte, member declaration, coverage record, or expected archive digest differs
- **THEN** verification fails without exposing the archive as a valid showcase

### Requirement: Symbolic and review boundaries remain intact
Showcase generation SHALL remain optional-audio functionality and SHALL NOT alter the symbolic core, RenderPackage source, existing sealed review archives, or private reviewer records.

#### Scenario: Core installation is inspected
- **WHEN** the showcase capability is not installed or invoked
- **THEN** core imports and dependencies remain limited to the established symbolic boundary

#### Scenario: Showcase is packaged
- **WHEN** archive assembly selects its members
- **THEN** it excludes credentials, caches, SoundFont bytes, private blind maps, reviewer identities, assignments, findings, and unrelated local files

### Requirement: Canonical Markdown guide
Each newly generated showcase archive SHALL contain one canonical `README.md` readable projection of its machine-readable records and SHALL NOT contain an HTML index.

#### Scenario: New archive is assembled
- **WHEN** showcase generation succeeds under the current archive schema
- **THEN** the exact inventory contains `README.md` and contains no `.html` member

#### Scenario: Markdown projection is changed
- **WHEN** `README.md` differs from the deterministic projection of the canonical records
- **THEN** independent archive verification fails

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

### Requirement: Portable and safe Markdown
The Markdown projection SHALL be deterministic UTF-8 text whose links resolve only to declared relative archive members and whose untrusted record text cannot introduce active or external content.

#### Scenario: Canonical records contain Markdown syntax
- **WHEN** labels or explanatory values contain Markdown metacharacters
- **THEN** projection preserves their literal meaning without creating unintended headings, tables, code, images, or links

#### Scenario: A link is rendered
- **WHEN** the guide references a source, media output, evidence record, or canonical manifest
- **THEN** its destination is a normalized relative path to that declared archive member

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

### Requirement: Version-aware archive verification
The archive format SHALL distinguish the Markdown-bearing schema from prior HTML-bearing archives so a verifier never interprets one projection contract as the other.

#### Scenario: Current archive is verified
- **WHEN** an archive declares the Markdown-bearing schema
- **THEN** verification requires canonical `README.md` bytes and rejects an HTML index

#### Scenario: Prior archive is verified
- **WHEN** an archive declares the supported prior schema and its independent digest is supplied
- **THEN** verification applies that schema's original inventory and readable-projection rules without upgrading or rewriting the archive

### Requirement: Acceptance assets remain external
Real acceptance SHALL render the complete refreshed matrix with the approved GeneralUser GS v2.0.3 identity pinned to commit `684543d5e5efaef08d02be50dcda8d552478fa60` while keeping generated media, archives, SoundFonts, logs, caches, and credentials outside version control.

#### Scenario: Revised showcase acceptance is recorded
- **WHEN** the new archive is generated and independently verified with the approved asset
- **THEN** every required condition uses the new declared source revision, all required audio outputs are freshly rendered, and documentation reports bounded source, archive, runtime, and scorer evidence without adding generated or sensitive artifacts to git

#### Scenario: Optional bridge remains unavailable
- **WHEN** pinned `m2a` is not installed in the acceptance environment
- **THEN** the archive records `unavailable` with reason `not_installed` and does not substitute native audio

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
