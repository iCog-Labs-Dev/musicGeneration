# Spec Delta

## Purpose

Provide an optional, fail-closed MIDI-to-audio restyle stage that can invoke one
provider under explicit authorization, preserve structural and tuning evidence,
select only M2A-admitted candidates, and publish independently verifiable results.

## ADDED Requirements

### Requirement: Restyle is explicit and disabled by default
The system SHALL keep prompt and restyle stages disabled in packaged and repository defaults and SHALL require an explicit supported execution mode whenever restyle is enabled.

#### Scenario: Default profile is loaded
- **WHEN** an operator loads any shipped profile without an explicit M3 override
- **THEN** no provider, cassette, endpoint cache, restyle staging, or restyle publication effect occurs

#### Scenario: Enabled restyle has no mode
- **WHEN** restyle is enabled without selecting mock, replay, or live mode
- **THEN** configuration fails before input capture, budget mutation, provider access, cache creation, or output publication

#### Scenario: Credentials are absent
- **WHEN** mock or replay mode is selected and no provider credential exists
- **THEN** the selected mode proceeds without changing to live mode or requiring a secret

### Requirement: Live invocation requires separate authorization
The system SHALL require live mode, a locally supplied credential, and an explicit paid-call authorization for every execution that can reach the provider network.

#### Scenario: Live mode lacks authorization
- **WHEN** live mode is selected without both a valid credential and paid-call authorization
- **THEN** execution fails before DNS, HTTP, budget, cache, staging, or publication effects

#### Scenario: Replay is selected
- **WHEN** replay mode is selected with an accepted cassette
- **THEN** any attempted unmatched network request fails and cannot fall through to a live provider

### Requirement: Effective M3 configuration is bounded and canonical
The system SHALL validate and canonically serialize provider mode, endpoint identity, prompt limits, chunk policy, search space, retry policy, budget, scorer profile, and selection order before execution.

#### Scenario: Effective configuration is valid
- **WHEN** all fields use supported finite values within declared count, duration, size, retry, and cost bounds
- **THEN** one immutable effective configuration identity governs prompts, calls, caches, scoring, selection, receipts, and verification

#### Scenario: Configuration is contradictory or unbounded
- **WHEN** restyle is enabled with disabled scoring, an unknown endpoint or mode, unsupported positive metric, duplicate search value, non-finite number, empty search space, or value outside a declared bound
- **THEN** configuration fails without external or publication effects

### Requirement: Prompts derive from bound musical facts
The system SHALL produce deterministic bounded prompts from the exact admitted source identity and available tempo, meter, key, section, role, tension, and tuning facts without using an unapproved generative prompt service.

#### Scenario: Structural facts are complete
- **WHEN** a supported role and chunk have trusted RenderPackage structure
- **THEN** the canonical prompt record binds the source facts, template identity, positive text, negative text, role, chunk, and tuning class

#### Scenario: Meter is not four-four
- **WHEN** the source chunk uses a non-4/4 meter
- **THEN** the prompt declares the actual meter and includes the configured negative four-on-the-floor constraint

#### Scenario: Required facts conflict
- **WHEN** source, analysis, role, timing, or tuning records disagree
- **THEN** prompt generation fails before endpoint admission or provider effects

### Requirement: Chunk plans honor structural boundaries
The system SHALL derive a deterministic complete chunk plan from exact bar timing, preferring descending `boundary_lvl` downbeats and applying the configured bounded overlap.

#### Scenario: A source requires multiple chunks
- **WHEN** a role stem exceeds the configured provider duration
- **THEN** chunks cover the source exactly in order, seams use eligible downbeats, and every overlap and source-frame range is recorded

#### Scenario: No eligible plan exists
- **WHEN** timing is missing, non-monotonic, outside the stem, or cannot satisfy provider and overlap bounds
- **THEN** the role is rejected before any provider call

#### Scenario: A short source fits one request
- **WHEN** the complete bounded source fits the provider duration
- **THEN** the plan contains one chunk and introduces no artificial seam

### Requirement: Chunk reconstruction is deterministic and bounded
The system SHALL validate returned chunk format and duration and SHALL reconstruct each candidate with declared channel handling and equal-power overlap joins at planned seams.

#### Scenario: Valid chunks are reconstructed
- **WHEN** every returned chunk matches its bound request, sample rate, channel policy, duration tolerance, and frame limit
- **THEN** reconstruction produces the declared source horizon deterministically and records every trim and overlap operation

#### Scenario: Provider output is malformed
- **WHEN** a response is truncated, oversized, non-audio, non-finite, mismatched, unexpectedly silent, or outside duration or channel bounds
- **THEN** that candidate is invalid and its bytes cannot enter a successful cache or publication

#### Scenario: Restyle is bypassed
- **WHEN** no transformation is requested for a chunk
- **THEN** reconstruction preserves the admitted input sample bytes for that chunk rather than applying a nominal crossfade or conversion

### Requirement: Endpoint admission precedes every endpoint effect
The system SHALL evaluate material and tuning admission for each role and chunk before budget reservation, provider invocation, endpoint-cache lookup or write, staging, and publication.

#### Scenario: Direct 12-EDO material is admitted
- **WHEN** the source is proven direct 12-EDO and all other preconditions pass
- **THEN** endpoint processing may continue through the guarded invocation seam

#### Scenario: Controlled microtonal material is admitted
- **WHEN** microtonal diffusion is explicitly enabled and exact complete controlled tuning evidence passes unchanged floors
- **THEN** endpoint processing may continue with the evidence identity bound to requests and post-restyle scoring

#### Scenario: Material is unsupported or evidence fails
- **WHEN** material is MTS, MPE, event-only, unmeasured, disallowed, incomplete, malformed, or below a required tuning floor
- **THEN** no budget, provider, endpoint-cache, staging, or publication effect occurs

### Requirement: Source fidelity gates paid search
The system SHALL require the rendered source to pass its compatible M2A fidelity profile before scheduling any restyle candidate.

#### Scenario: Source report passes
- **WHEN** the canonical source report passes all required measured floors and activity coverage
- **THEN** its exact targets, report, profile, and candidate identities are bound into the restyle request graph

#### Scenario: Source report fails or is unsupported
- **WHEN** any required source metric fails, is unmeasured, is not applicable, lacks coverage, or uses an incompatible domain
- **THEN** no restyle endpoint call is scheduled and no successful restyle receipt is published

### Requirement: Provider requests and responses are provenance-bound
The system SHALL bind each call to a canonical request identity and SHALL accept only bounded responses attributable to the configured endpoint and request.

#### Scenario: A call succeeds
- **WHEN** the provider returns an accepted audio response
- **THEN** records bind endpoint and model identity, request, prompt, source chunk, seed, strength, output format, response size and digest, timing, retry count, and declared price estimate without storing a credential

#### Scenario: A provider returns an error
- **WHEN** authentication, credits, moderation, payload, validation, rate-limit, or server failure occurs
- **THEN** the error is classified canonically, retained only as bounded diagnostics, and never represented as a candidate success

#### Scenario: A retry is considered
- **WHEN** a configured retryable failure occurs
- **THEN** another attempt is made only if retry and budget limits permit it, and every attempt remains separately identifiable

### Requirement: Budget is reserved before invocation
The system SHALL conservatively reserve declared call and price estimates before each provider attempt and SHALL never exceed configured call or estimated-cost limits.

#### Scenario: The next attempt fits
- **WHEN** admission passes and the complete estimated attempt fits the remaining budget
- **THEN** the reservation is recorded before provider invocation

#### Scenario: The next attempt does not fit
- **WHEN** scheduling another attempt would exceed either budget limit
- **THEN** no further call occurs and the search terminates with admitted best-so-far evidence or a bounded no-candidate failure

#### Scenario: A reserved attempt fails
- **WHEN** a provider attempt errors after reservation
- **THEN** the attempt remains counted conservatively unless independently verified provider evidence proves it was not chargeable

### Requirement: Candidate scoring is complete and fail-closed
The system SHALL score each reconstructed candidate against the exact bound M2A targets and SHALL admit only candidates that pass every required measured floor and coverage check.

#### Scenario: Candidate passes
- **WHEN** canonical candidate evidence passes complete report validation and all configured required floors
- **THEN** the candidate becomes eligible for deterministic selection

#### Scenario: Candidate fails
- **WHEN** any required metric fails, is unsupported, is unmeasured, is not applicable, lacks coverage, or has malformed provenance
- **THEN** the candidate remains failed diagnostic evidence and cannot be selected or published as success

#### Scenario: Post-restyle tuning is required
- **WHEN** a controlled microtonal candidate was admitted to the endpoint
- **THEN** the returned candidate must independently pass the original controlled tuning targets and unchanged floor

### Requirement: Selection is deterministic without scalar ranking
The system SHALL select among admitted candidates using an explicit lexicographic vector of supported required metric values, followed by lower estimated cost and canonical candidate identity, and SHALL NOT create a combined scalar or aesthetic score.

#### Scenario: Several candidates pass
- **WHEN** two or more admitted candidates are available for a role
- **THEN** canonical metric-name order and each metric's declared comparison direction determine the lexicographic winner before cost and identity tie-breaks

#### Scenario: Candidates have identical metric vectors
- **WHEN** admitted candidates compare equally on every required metric
- **THEN** lower reserved estimated cost wins, followed by lexicographically smaller canonical candidate identity

#### Scenario: No candidate passes
- **WHEN** search completes or budget stops it without an admitted candidate for every required role
- **THEN** the run fails with diagnostics and publishes no selected restyle output or successful receipt

### Requirement: Best-so-far search is bounded and reproducible
The system SHALL enumerate the canonical finite prompt, strength, and seed search space in declared order and SHALL retain the current admitted winner without depending on completion of all planned calls.

#### Scenario: Search completes
- **WHEN** all scheduled candidates finish within budget
- **THEN** the selected identities and complete attempted search inventory are reproducible from canonical records

#### Scenario: Budget ends search early
- **WHEN** no further configured attempt fits but every required role has an admitted candidate
- **THEN** deterministic best-so-far candidates are selected and the receipt records budget-limited completion

#### Scenario: Parallel completion order differs
- **WHEN** provider results arrive in a different order
- **THEN** selection and canonical records remain identical for the same complete result set

### Requirement: Restyle caches are stage-owned and tamper-evident
The system SHALL separate prompt, endpoint-result, candidate-score, and selection cache identities and SHALL validate complete bounded contents before reuse.

#### Scenario: A valid cache entry is restored
- **WHEN** every input, configuration, implementation, runtime, provider, request, response, scorer, and output identity matches
- **THEN** exact validated bytes may be reused without provider or DSP execution and the run receipt records the hit

#### Scenario: An entry is incomplete or altered
- **WHEN** a manifest, prompt, request, response, audio payload, target, report, selection, inventory, size, digest, or identity differs
- **THEN** restoration fails closed rather than repairing, partially reusing, or silently making a live call

#### Scenario: Only selection policy changes
- **WHEN** bound prompts and endpoint responses are unchanged but the selection vector changes compatibly
- **THEN** endpoint-result bytes may be reused while selection is recomputed under a new selection identity

### Requirement: Cassettes and diagnostics contain no secrets
The system SHALL sanitize authorization values and other configured sensitive fields before any cassette, diagnostic, log, cache, receipt, or published record is persisted.

#### Scenario: A live interaction is recorded by an authorized operator
- **WHEN** cassette recording is explicitly enabled outside default CI
- **THEN** the resulting bounded cassette contains no credential, authorization header, secret query value, private user identifier, or unbounded provider payload

#### Scenario: A cassette contains forbidden data
- **WHEN** replay validation detects a secret-shaped value, unexpected host, unmatched request, unbounded body, or unsupported interaction
- **THEN** replay fails before orchestration and the cassette is not accepted as test evidence

### Requirement: Successful publication is atomic and independently verifiable
The system SHALL publish selected audio and canonical prompt, chunk, request, candidate, score, selection, budget, cache, and run records as one create-only transaction after exact-byte verification.

#### Scenario: A restyle run succeeds
- **WHEN** every required role has a selected admitted candidate and all retained bytes pass final validation
- **THEN** the output inventory contains only declared artifacts and one bounded success receipt that binds them all

#### Scenario: A late failure occurs
- **WHEN** input, cache, candidate, report, receipt, destination, or publication ownership changes before commit
- **THEN** all transaction-owned outputs roll back without deleting or replacing unrelated files and no false success receipt survives

#### Scenario: Evidence is verified later
- **WHEN** a verifier receives the published records and selected files
- **THEN** it can validate provenance, identities, metric admission, selection, budget, cache observations, and exact bytes without provider access or rerunning DSP

### Requirement: Native and bridge behavior is explicit
The system SHALL execute enabled restyle only through the native orchestrator and SHALL reject unsupported bridge routing before upstream, budget, cache, staging, or publication effects.

#### Scenario: Native restyle is enabled
- **WHEN** the native backend receives a compatible explicit M3 profile
- **THEN** it executes source scoring, prompts, guarded restyle, candidate scoring, selection, and publication in declared order

#### Scenario: Bridge restyle is requested
- **WHEN** the optional `m2a` bridge is selected with restyle enabled
- **THEN** the request is rejected before invoking the bridge because the pinned external M3 path does not satisfy native admission and custody contracts

### Requirement: Offline acceptance requires no paid service
The system SHALL provide deterministic mock and replay acceptance that exercises the complete M3 graph without live credentials, network access, downloads, or committed generated media.

#### Scenario: Default acceptance runs
- **WHEN** CI executes the M3 fixture suite
- **THEN** prompts, chunking, guarded calls, candidate scoring, selection, caching, verification, and rollback are tested with mocks or sanitized replay and zero paid calls

#### Scenario: Optional live acceptance runs
- **WHEN** an authorized operator supplies credentials, paid-call approval, and external evidence storage
- **THEN** live results are recorded as bounded provider-specific evidence without claiming cross-platform identity, aesthetics, mastering, production quality, or broader provider support
