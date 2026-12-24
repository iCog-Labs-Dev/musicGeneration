# Proposal

> Supersession (2026-12-21): unfinished work continues in
> `complete-midi2audio-offline-fidelity-scorers`. Retained contracts/profile,
> targets, and safe snapshots/publication are mapped in
> [baseline-reconciliation.md](baseline-reconciliation.md). This partial change
> is not complete and does not establish executable rhythm/note DSP acceptance.

## Why

The audio pipeline can render, preserve provenance, and measure a controlled monophonic tuning fixture, but it cannot yet quantify whether a rendered candidate preserves the reference rhythm and note activity. The configured M2 scoring stage and hard floors are therefore non-functional, which blocks accountable candidate selection and must be resolved before any generative restyle work.

## What Changes

- Add deterministic, offline reference-aligned rhythm and note-fidelity scorers for explicitly supported rendered stems and mixes.
- Combine rhythm, note, and applicable existing tuning evidence into a canonical, digest-linked score report with explicit `passed`, `failed`, `unmeasured`, and `not_applicable` states.
- Enforce configured hard floors without silently converting unsupported, missing, or invalid measurements into passing scores.
- Integrate scoring as an opt-in, cacheable `aimusic.audio` stage while keeping default rendering unchanged and network-free.
- Refine audio-stage cache identities so rendering and scoring bind only their stage-owned code and configuration; accept one deliberate cache-version migration rather than coupling every stage to all `aimusic.audio` files.
- Add bounded synthetic corruptions that demonstrate timing, deletion, insertion, pitch, tuning, silence, and truncation defects reduce or fail the corresponding metrics.
- Keep CLAP, FAD, learned transcription models, restyle endpoints, mastering, polyphonic-f0 certification, and closed-loop symbolic optimization out of scope.

## Capabilities

### New Capabilities

- `audio-fidelity-scoring`: Offline, provenance-bound measurement and hard-floor admission of rhythm, note, and applicable tuning fidelity for supported MIDI-to-audio candidates.

### Modified Capabilities

None. The existing `audio-capability-showcase` continues to exclude scorer claims until a separate change explicitly integrates measured scorer records into that archive contract.

## Impact

- Primary code areas: a new scorer package under `aimusic.audio.scoring`, scorer contracts and reports, stage-scoped orchestration/cache identities, audio configuration/review-identity validation, and lazy CLI dispatch.
- Tests: deterministic fixtures, scorer unit/property tests, corruption monotonicity and threshold tests, cache/provenance tests, unsupported-domain rejection, installed-wheel and architecture-boundary coverage.
- Dependencies: retain the optional-audio boundary and prefer the existing NumPy/SciPy test envelope; no network, model download, committed weights, SoundFont, or generated audio is required by default CI.
- Later work: optional perceptual/learned CLAP and FAD adapters and combined search ranking remain a separate M2 follow-up; M3 restyle remains blocked until the required M2 gates are merged.
