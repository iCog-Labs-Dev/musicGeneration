# Spec Delta

## Purpose

Provide a portable, independently verifiable record of the MIDI-to-audio pipeline's currently implemented sound-generation capabilities and their explicit limitations.

## ADDED Requirements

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
