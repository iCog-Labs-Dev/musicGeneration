# Proposal

## Why

MUS-36 already has validated scoring contracts, a disabled-by-default `fidelity-v1` profile, canonical target derivation, and safe scoring snapshots, but it still lacks executable rhythm/note scoring, aggregate admission, direct commands, and orchestrator integration. Completing those remaining M2A gates now is required before any M3 endpoint work can make accountable fidelity claims.

## What Changes

- Complete deterministic offline rhythm fidelity for supported stems and mixes, with bounded PCM analysis, one-to-one onset matching, hard floors, reference-activity coverage, and synthetic corruption evidence.
- Complete bounded monophonic note fidelity, including domain classification, harmonic-aware pitch/activity matching, same-role stem aggregation, truncation rejection independent of F1, and explicit refusal to measure unsupported polyphony.
- Adapt existing controlled `tuning_check` reports into one canonical scoring graph without duplicating f0 estimation or widening current tuning claims.
- Produce and validate provenance-bound `score.targets.json` and `score.report.json` artifacts whose required metric states fail closed and whose scalar ranking remains intentionally absent.
- Add direct offline score/verify commands and integrate the same producer and validator as an opt-in post-render native-orchestrator stage.
- Introduce stage-owned cache identities, a render-only manifest projection, and a one-time cache-version migration so scorer-only changes do not invalidate rendering or leave stale scoring provenance while every scoring input, profile, implementation, runtime, and output remains bound.
- Finish platform, installed-wheel, corruption, cache, publication, documentation, and optional FluidSynth acceptance evidence, then reconcile MUS-29/MUS-36 with M2B/M3 still blocked as appropriate.
- Supersede only the unfinished scope of `add-offline-audio-fidelity-scorers`; preserve and reverify its completed contracts, profile, target, and snapshot work rather than reimplementing it.
- Keep CLAP/FAD, learned transcription, paid or active restyle providers, mastering, general polyphonic note/f0 certification, native Windows synthesis certification, and B4 closed-loop planning out of scope.

## Capabilities

### New Capabilities

- `audio-fidelity-scoring`: Complete offline, provenance-bound measurement and hard-floor admission of rhythm, bounded monophonic note activity, and applicable controlled tuning for supported MIDI-to-audio outputs.

### Modified Capabilities

None. `audio-capability-showcase` remains unchanged; later work may consume validated reports but this change does not expand its archived review claims.

## Impact

- Primary code areas: `aimusic.audio.scoring`, audio CLI dispatch, native orchestration, stage cache identity, create-only publication, run receipts, configuration/review validation, and scoring documentation.
- Existing baseline retained: frozen report/profile contracts, `fidelity-v1`, target derivation, bounded scoring snapshots, and controlled tuning/endpoint-admission behavior.
- Tests: deterministic synthetic DSP and corruption fixtures, report/admission invariants, cache/tamper/race/rollback cases, CLI and installed-wheel coverage, architecture checks, and optional pinned FluidSynth evidence.
- Dependencies: keep symbolic core at `numpy` plus `mido`; scoring remains optional, offline, and disabled by default, with no network, credentials, downloads, SoundFonts, generated media, or model weights committed.
- Sequencing: this completes MUS-36/M2A. Perceptual M2B and MUS-37/M3 remain separate follow-up changes.
