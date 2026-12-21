# Audio stages (STAGE 1–6)

Design digest from `AUDIO_PIPELINE_ARCHITECTURE.pdf` §4. Tables and later-stage
ideas below are targets, not blanket capability claims. Implemented native M3
behavior is described in [orchestration](audio-restyle-orchestration.md); see
[roadmap](audio-roadmap.md) for deferred work.

## STAGE 1 — Symbolic expressivization

Generated MIDI is grid-quantized with near-flat velocities. STAGE 1 is the
difference between a mock-up and music.

- Authored `GrooveSpec` (pydantic) + measured templates from references
- Pure applicator: `(Score|MIDI, GrooveSpec, rng_key) -> (MIDI, DiffReport)`
- Extensions: track-name keys, `section_overrides`, tension coupling to SB curve,
  `edo_safe` for microtonal tracks, `groove_id_hint` from planner

## STAGE 2 — Deterministic stem rendering

Routing table keyed by `(role, microtonal, policy)`:

| Role | 12-EDO default | Microtonal |
|------|----------------|------------|
| drums | fluidsynth / SFZ | same |
| bass | sfizz | sfizz + `.scl` / MPE |
| comping | sfizz / Pianoteq | Pianoteq / Surge + `.scl` |
| lead | sfizz / MIDI-DDSP | MIDI-DDSP (f0-driven) |

Also emit click, rough mix, and `bar_table` timestamps (from structure).
Run `tuning_check` on **dry** microtonal stems before spending endpoint calls.

## STAGE 3 — Generative restyle

- Implemented: canonical structural chunks, configured frame-resolved overlap,
  frame-exact reconstruction and equal-power joins only at transformed seams.
- Implemented: finite prompt-variant/strength/seed search, conservative per-attempt
  budget, one guarded Stable Audio adapter, explicit mock/replay/live modes.
- Hard rule: all exact source/chunk admissions pass before M3 ledger/cache effects;
  controlled microtonal material also needs `allow_microtonal_diffusion` and measured
  unchanged tuning floors. No fallback on a denied required role.
- Role/tension-dependent strength scheduling remains a design target, not M3 behavior.

## STAGE 4 — Prompt synthesis

Seed prompts with planner facts from `structure.json` (tempo, meter including
odd meters, key, section, role). Explicit meter + negative `four-on-the-floor`
for non-4/4 prog sections.

## STAGE 5 — Scoring, selection, search

M2A `fidelity-v1` contracts, canonical targets, offline rhythm and monophonic-note
DSP, controlled-tuning adaptation, complete reports, direct commands, and native
post-render integration are implemented and focused-accepted with synthetic
metrics. The domain is reference-onset fidelity, bounded monophonic notes, and
applicable controlled tuning; hard floors precede admission. Approved
same-machine FluidSynth cold/repeat/warm evidence completed with
`quality_failed` at unchanged floors and no admitted success; see the
[dated evidence](audio-m2a-acceptance-2026-12-21.md). Unsupported required
evidence must fail closed. Native M3 now selects complete admitted candidates by
`bounded_fidelity_lexicographic_v1`: actual required metric vectors, then lower
reserved estimated cost and identity. It never fabricates tuning. CLAP/FAD,
learned transcription, scalar/perceptual ranking and M2B remain deferred. Live
search is gated and has not been accepted against a paid provider. See [audio configuration](audio-config-skeleton.md#offline-fidelity-scoring-profile).

## STAGE 6 — Mix and master

LUFS by role, cross-correlation align, static mix, optional cover blend,
Matchering, final audit (rhythm + tuning). A master that drifts to 12-TET is a
**failed** run.

## CLI surface (historical target)

```bash
python -m aimusic.app.cli generate --seed 11 --beats 256 --edo 19 --out ./outputs
python -m aimusic.app.cli render-audio ./outputs/run_<hash>/ --profile config/profiles/prog.yaml
python -m aimusic.app.cli expressivize ./outputs/run_<hash>/ --groove-spec ./specs/funk.json
python -m aimusic.app.cli audit ./outputs/audio/run_<hash>/
```

Audio subcommands must **lazy-import** `aimusic.audio` (never static from core).

For executable delivered mock/replay commands and the standalone M3 verifier,
use [native M3 orchestration](audio-restyle-orchestration.md#reproducible-offline-workspace).
The historical `audit` example above is not an implemented M3 command.
