# DECISIONS.md

Agent-maintained decision log for audio-pipeline integration into `aimusic`.
Canonical narrative: sibling `midi2audio_generative/AUDIO_PIPELINE_ARCHITECTURE.pdf`
and [docs/audio-pipeline.md](docs/audio-pipeline.md).

## 2026-08-21 — Audio pipeline integration (M0 / PR1)

### Package quarantine (B2)

- **Decision:** All audio DSP / restyle / scoring lives under `aimusic.audio`,
  behind optional extra `[audio]`. Core install stays `numpy` + `mido` only.
- **Rationale:** Preserves functional purity and install weight. Enforced by
  `tests/test_architecture.py`.
- **Alt considered:** Vendoring `m2a` into the root package — rejected.

### Import rules

- **Decision:**
  1. No module outside `aimusic.audio` may import `aimusic.audio`.
  2. `aimusic.audio` may import only `aimusic.core.*` and `aimusic.theory.*`.
  3. Importing `aimusic.core` must not pull `torch`, `librosa`, `madmom`, or `demucs`.
- **Rationale:** PDF §2.4; B4 feedback travels as data files, never reverse imports.

### Always emit structure.json / RenderPackage

- **Decision:** `generate` always emits a `RenderPackage` (`structure.json` +
  `tuning.json` + score/MIDI/manifest) into `run_<hash>/`. Legacy flat artifacts
  are also written for Gradio/UI compatibility.
- **Rationale:** Cost is negligible; every symbolic run is audio-ready (PDF §10 #6).

### Tick rounding (groove apply)

- **Decision:** Round-half-even to nearest tick; offsets are absolute per note
  relative to the quantized onset (not cumulative across successive transforms).
- **Rationale:** Matches m2a M1 property tests; stable under Hypothesis.

### Crossfade at chunk seams

- **Decision:** Equal-power crossfade; default overlap 2 bars, seams chosen by
  descending `boundary_lvl` then snapped to downbeats.
- **Rationale:** PDF §4.3 / §10 #2.

### LUFS targets

- **Decision:** drums −12, bass −13, comping −15, lead −12, master −10 LUFS
  (integrated), matching `config/audio.default.yaml`.
- **Rationale:** PDF appendix B; adjustable via config.

### Microtonal cents tolerance

- **Decision:** A track is `microtonal: true` when any pitch class is more than
  **8 cents** from the nearest 12-TET pitch. Tuning floor: mean and P95 f0
  deviation from the intended EDO lattice must stay within **15 cents** (P95)
  or the candidate is rejected.
- **Rationale:** PDF appendix B defaults.

### Backend-interface exemption

- **Decision:** Audio DSP (librosa/torch/…) is exempt from the NumPy→JAX backend
  protocol used by the symbolic core. Recorded here so agents do not force a
  shared numeric backend across the quarantine.
- **Rationale:** PDF §1.3 / §10 #5.

### E_host normalization (B4 — deferred)

- **Decision:** Deferred to next quarter. When implemented, `E_host` participates
  in the same weighted energy sum as GTTM features (not a post-hoc edge mask).
- **Rationale:** Keeps SB theory clean; PDF §10 #7.

### Bridge then port

- **Decision:** Phase 1 may consume `midi2audio-generative` (`m2a`) via optional
  git dependency. Phase 2 ports modules into `aimusic.audio` and drops the git
  dep once parity tests pass. M0 does **not** add the git dependency yet.
- **Rationale:** Fast E2E while preserving reviewable PRs (ADR-003).

### Fork-first contribution path

- **Decision:** Integration PRs land on `arsenylosev/musicGeneration` (`main`)
  first; org PR to iCog is a separate human step after fork CI is green.
- **Rationale:** Keeps reviewable PRs; agents must not open org PRs unasked.

## 2026-09-30 — M1 PR3 CI-safe spine + m2a bridge

### Simple render default in product CI

- **Decision:** Native M1 spine uses `render.backend: simple` (additive numpy
  synth). Fluidsynth is deferred to a later optional extra; registry falls back
  to simple when `allow_simple_fallback` is true.
- **Rationale:** Reviewable PRs must stay green without SoundFont / libfluidsynth.

### Bridge pin

- **Decision:** `[audio-bridge]` pins
  `git+https://github.com/arsenylosev/midi2audio_generative.git@46b3dfe`
  (public `main` tip with M1–M3). Retag `v0.1.0` after pushing newer local m2a
  commits is a later chore, not a blocker.
- **Rationale:** No tags existed on the public repo; SHA pins are reproducible.

## 2026-12-21 — Bounded microtonal integrity completion

- **Decision:** Scala/MTS interchange validity, native renderer certification,
  and optional endpoint admission are separate contracts. Native MTS remains
  unsupported; microtonal endpoints default to denied and require exact,
  controlled tuning evidence before budget or provider effects.
- **Rationale:** Wire-valid tuning data and event-level MIDI evidence do not prove
  rendered frequencies. Central fail-closed ordering prevents unsupported
  material from reaching future providers or their caches.
- **Canonical record:** [ADR-010](docs/decisions/ADR-010-separate-microtonal-interchange-rendering-and-endpoint-admission.md).
