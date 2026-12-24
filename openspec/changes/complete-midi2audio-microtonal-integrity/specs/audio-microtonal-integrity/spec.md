# Spec Delta

## Purpose

Provide deterministic microtonal scale interchange and a fail-closed integrity boundary before optional MIDI-to-audio endpoints receive controlled non-12-EDO material.

## ADDED Requirements

### Requirement: Deterministic Scala scale interchange
The system SHALL parse supported Scala scale documents into a canonical EDO-generic representation and SHALL write that representation deterministically without requiring optional audio dependencies.

#### Scenario: Canonical EDO scale is round-tripped
- **WHEN** a valid supported 12-EDO or 19-EDO scale document is parsed, written, and parsed again
- **THEN** the resulting scale has the same ordered pitch intervals and period and the serialized bytes are canonical and repeatable

#### Scenario: Scala input is malformed or unsupported
- **WHEN** a scale document has invalid counts, intervals, ordering, period, encoding, size, or unsupported syntax
- **THEN** parsing fails with an actionable reason and produces no partial scale result

### Requirement: Validated MTS bulk-tuning interchange
The system SHALL encode, decode, and validate supported MIDI Tuning Standard bulk-tuning data through one reusable deterministic contract.

#### Scenario: Existing symbolic export is preserved
- **WHEN** the established tuning table is encoded through the reusable contract
- **THEN** the emitted MTS bytes, frequencies, device and program fields, and checksum match the established symbolic MIDI export

#### Scenario: MTS data is corrupt or out of range
- **WHEN** an MTS payload has an invalid envelope, length, field value, frequency entry, or checksum
- **THEN** validation fails without returning a trusted tuning table

### Requirement: Native MTS rendering remains uncertified
The system SHALL reject native-audio admission for MTS material unless that exact renderer route has separate passing capability and tuning evidence.

#### Scenario: MTS material reaches an uncertified native renderer
- **WHEN** tuning analysis identifies MTS material and the selected native renderer lacks certified MTS support
- **THEN** rendering is rejected without fallback, tuning substitution, or successful publication

### Requirement: Microtonal endpoint use is opt-in
The system SHALL deny microtonal material at the optional endpoint boundary by default and SHALL consider it only when the effective configuration explicitly enables microtonal diffusion.

#### Scenario: Microtonal diffusion is disabled
- **WHEN** controlled microtonal material reaches the endpoint boundary while microtonal diffusion is disabled or unspecified
- **THEN** admission is denied before endpoint invocation, budget mutation, cache creation, output staging, or publication

#### Scenario: Twelve-EDO material reaches the boundary
- **WHEN** material is established as 12-EDO and satisfies all other endpoint policies
- **THEN** the microtonal opt-in policy does not itself deny admission

### Requirement: Enabled microtonal use requires complete tuning evidence
The system SHALL admit explicitly enabled microtonal material only when its supported route has complete, finite, passing controlled tuning evidence for every required target window.

#### Scenario: Controlled tuning evidence passes
- **WHEN** microtonal diffusion is enabled and every declared controlled target has a finite confident measurement within the configured per-tone and aggregate floors
- **THEN** the tuning-integrity boundary admits the material for subsequent endpoint policies

#### Scenario: Tuning evidence is absent or incomplete
- **WHEN** required evidence is missing, partial, low-confidence, non-finite, out of range, or does not cover every declared target
- **THEN** admission is denied before any endpoint or externally visible side effect

#### Scenario: Tuning evidence exceeds a floor
- **WHEN** any required per-tone, mean, or percentile error exceeds its configured floor
- **THEN** admission is denied and the failed floor is reported without substituting a different tuning route

### Requirement: Unmeasured microtonal claims remain bounded
The system SHALL distinguish rendered event-level support from measured frequency accuracy and SHALL NOT promote unmeasured evidence into a tuning-integrity pass.

#### Scenario: Polyphonic frequency accuracy is requested
- **WHEN** the available evidence demonstrates supported polyphonic channel-pitch events but lacks a certified polyphonic frequency measurement
- **THEN** the result remains unmeasured and cannot satisfy endpoint tuning admission

#### Scenario: A flattened calibration control is evaluated
- **WHEN** 12-TET audio is evaluated against unchanged controlled 19-EDO targets
- **THEN** the control is rejected and cannot be presented as admitted microtonal evidence

### Requirement: Optional-audio quarantine is preserved
The microtonal integrity capability SHALL preserve symbolic-core purity, lazy optional-audio loading, immutable source custody, and the exclusion of secrets, generated media, SoundFonts, caches, and model weights from version control.

#### Scenario: Core installation is used
- **WHEN** optional audio functionality is not installed or invoked
- **THEN** Scala and MTS symbolic helpers remain usable within the established core dependency boundary and no audio backend is imported eagerly

#### Scenario: Admission fails
- **WHEN** any microtonal integrity check denies an optional endpoint operation
- **THEN** source RenderPackages and imported MIDI remain unchanged and no private or generated artifact is published as success
