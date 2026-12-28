# Proposal

## Why

MUS-36/M2A now supplies fail-closed fidelity admission, so the next high-priority
MIDI-to-audio milestone is MUS-37: one provider-backed restyle path that can be
exercised end to end without making paid calls in default CI. The repository has
configuration placeholders and a guarded endpoint seam, but no native prompt,
chunk, provider, candidate-search, cache, or publication implementation.

## What Changes

- Add a native, immutable restyle endpoint contract and one Stable Audio
  audio-to-audio adapter
  with explicit mock, cassette-replay, and separately authorized live modes; no
  missing-credential fallback may silently change modes.
- Validate prompts, provider requests and responses, bounded audio payloads,
  retry/error classes, pricing identity, and secret-free provenance while keeping
  paid restyle disabled by default.
- Generate role- and section-aware prompts from RenderPackage facts and build
  deterministic chunk plans at descending `boundary_lvl` downbeats with bounded
  overlap and equal-power joins.
- Route every provider call through the existing endpoint-admission and budget
  seam before provider, cache, staging, or publication effects.
- Score every returned candidate with supported M2A metrics and reject candidates
  that fail a required floor. Select among admitted candidates by a declared,
  deterministic non-perceptual metric vector with estimated cost and canonical
  identity tie-breaks; do not introduce a scalar score or aesthetic ranking.
- Add stage-owned prompt, endpoint-result, diagnostic, and selection identities;
  independently validate restored entries and publish selected stems, canonical
  records, and a bounded run receipt atomically.
- Add a disabled-by-default M3 profile and CLI/orchestrator activation surface.
  Default CI uses mocks and secret-filtered VCR.py replay only; live recording and
  paid invocation require explicit local authorization.
- Add fixture E2E, denial-ordering, budget, corruption, cache, race, rollback,
  cassette-safety, installed-wheel, and documentation acceptance coverage.
- Keep M2B perceptual ranking, CLAP/FAD, learned or general polyphonic
  transcription/f0, mastering, multiple providers, native Windows provider
  certification, production-quality claims, and B4 out of scope.

## Capabilities

### New Capabilities

- `audio-restyle-orchestration`: Provider-neutral prompt/chunk/restyle execution,
  guarded budgeted invocation, M2A-constrained candidate selection, safe caching,
  and atomic evidence publication for one optional Stable Audio path.

### Modified Capabilities

- None. The existing `audio-capability-showcase` contract continues to exclude
  restyle and is not expanded by this change.

## Impact

- Primary code areas: `aimusic.audio` configuration, prompts, restyle, chunking,
  candidate search, scoring orchestration, cache identities, run receipts, CLI,
  publication transactions, and architecture checks.
- External boundary: Stability AI's Stable Audio audio-to-audio HTTP API behind an optional
  adapter; VCR.py is test/replay tooling with authorization data removed before
  cassette persistence.
- Existing M2A scoring artifacts and hard floors remain authoritative admission
  evidence; their no-scalar-ranking rule remains intact.
- The symbolic core remains limited to `numpy` plus `mido`, and no static audio
  imports, credentials, generated media, provider payloads, or paid calls enter
  core/default CI.
- Linear sequencing: completes MUS-37/M3 after MUS-36; MUS-38 and M4–M6 remain
  later, while M2B remains a separate capability rather than an implicit part of
  endpoint selection.
