# MIDI → Audio Pipeline Architecture

**Status:** M0 landed (RenderPackage contract); M1 PR2 entry spine + M1 PR3
CI-safe deterministic spine (`from_score`, groove, simple render, orchestrator,
optional m2a bridge). Clean-room FluidSynth dispatch is implemented behind
`[audio-render]`; [four pinned native demos](audio-demo-sources.md) are measured
locally and [accepted as rough demos, including human timing review](audio-listening-review.md).
No aesthetic groove improvement is claimed. [Final integration review is complete](audio-testing.md#final-acceptance-review-114)
(**42/42** tasks); generative stages remain out of scope.
**Canonical design:** sibling repo `midi2audio_generative/AUDIO_PIPELINE_ARCHITECTURE.pdf`
(*From BeatState to Master*, v0.1). This document is the in-repo product digest.

## Executive summary

This repository is a **symbolic composer**: configs → GTTM energies → sparse graph →
Schrödinger Bridge → `BeatState` trajectory → multi-track `Score` → MIDI.

The implemented optional audio spine provides analysis, symbolic
expressivization, and deterministic stems. Its longer-term design adds
generative restyle → automated scoring → mix/master; those stages are not
production-quality claims. Offline scoring implements bounded rhythm/monophonic-note evidence and an
opt-in native post-render gate, with measured synthetic acceptance. The approved
same-machine FluidSynth cold/repeat/warm procedure also completed; it recorded
bounded `quality_failed` evidence at unchanged floors and correctly admitted no
successful run ([dated status](audio-m2a-acceptance-2026-12-21.md)).

The systems meet at exactly one artifact: a **RenderPackage** directory
(`run_<hash>/`). Integration is a **file contract**, not shared in-memory objects.

## Design bets

| ID | Bet | Why |
|----|-----|-----|
| **B1** | Structural bypass | Emit `structure.json` from planner `BeatState` fields; MIDI inference is fallback + reconcile cross-check |
| **B2** | Effects quarantine | Audio lives under `aimusic.audio` + optional `[audio]` extra; core stays `numpy` + `mido` |
| **B3** | Microtonality first-class | Route/render/restyle by `(role, edo, pitch content)`; gate with tuning-preservation floors |
| **B4** | Host-conditioned planning | Inject host onset lattice into planning (next quarter); see [audio-b4-host-planning.md](audio-b4-host-planning.md) |

## System context

```text
aimusic (symbolic)  →  RenderPackage  →  aimusic.audio / m2a bridge  →  stems / master
```

The only backward arrow (Phase 4 / B4) is a **data file** (`host_lattice.json`),
never a reverse import from audio into planning.

## Package layout (target)

```text
aimusic/
├── core/render_package.py     # contract producer (landed in M0)
├── render/package.py          # thin re-export
├── theory/edo.py              # pitch math; pure scala.py / mts.py interchange
├── app/cli.py                 # + render-audio / expressivize / audit (later)
└── audio/                     # optional quarantine (stub in M0)
    ├── analysis/ groove/ render/ restyle/ prompts/
    ├── scoring/ search/ mixmaster/
    └── orchestrator.py
config/audio.default.yaml
tests/test_architecture.py
tests/test_render_package.py
```

## Import rules (enforced)

1. Nothing outside `aimusic.audio` may import `aimusic.audio`.
2. `aimusic.audio` may import only `aimusic.core.*` and `aimusic.theory.*`.
3. Importing `aimusic.core` must not pull `torch`, `librosa`, `madmom`, or `demucs`.

See [test_architecture.py](../tests/test_architecture.py) and [DECISIONS.md](../DECISIONS.md).

## Backend selection (M1 PR3+)

Native `aimusic.audio` is the default product path
(``AIMUSIC_AUDIO_BACKEND=native`` or unset). Optional bridge:
``AIMUSIC_AUDIO_BACKEND=m2a`` after ``pip install -e ".[audio-bridge]"``
(pins ``midi2audio-generative@46b3dfe``). Default render backend is ``simple``
(CI-safe additive synth). Optional FluidSynth setup and evidence limits:
[audio-fluidsynth.md](audio-fluidsynth.md).

## Determinism, caching, provenance

- Cache keys resolve actual per-role renderers first and include verified inputs,
  normalized config/routes, capabilities/runtime/code and SoundFont bytes. Complete
  manifests verify every cached output; see [renderer/cache contracts](audio-renderer-cache.md).
- Nondeterministic steps (LLM groove authoring, paid endpoints) sit behind artifact
  boundaries; cache hits are bit-identical.
- Rendering uses a versioned render-only manifest; current execution/scoring
  observations have a separate bounded `audio.run.json` receipt. It is emitted
  with successful enabled scoring runs; disabled runs retain their inventory; see the
  [migration contract](audio-renderer-cache.md#stage-identity-migration-offline-scoring-foundation).
- Budget: `max_endpoint_calls` / `max_usd_estimate` consulted before every paid call.

### Optional endpoint admission order

No endpoint provider is active in the current pipeline. Future provider adapters
must use `aimusic.audio.endpoint_admission.invoke_guarded_endpoint`; direct
provider calls are prohibited. The required order is:

1. derive an immutable admission decision without side effects;
2. require admission;
3. reserve budget;
4. invoke the provider and only then perform cache/staging work; and
5. publish only after downstream validation.

Denial therefore occurs before endpoint invocation, budget mutation, endpoint
cache creation, output staging, or publication. `allow_microtonal_diffusion` is
false when absent and only opts material into consideration; it does not itself
certify a renderer or satisfy any later endpoint policy. Established 12-EDO is
not denied by this microtonal policy alone.

Enabled controlled microtonal material additionally requires a complete
controlled `TuningReport`: every declared pitched window must have finite,
in-range, sufficiently confident frequency evidence and all per-tone, mean, and
P95 floors must pass. Stable denials distinguish disabled policy, missing or
incomplete/failed evidence, uncertified MTS rendering, and unmeasured MPE,
event-only, or other material.

These are bounded admission claims. Current evidence covers controlled
monophonic 19-EDO only. Scala/MTS interchange validity does not certify native
MTS synthesis; channel-pitch events do not establish polyphonic f0 accuracy;
and this seam does not claim paid restyle, general MPE, native Windows synthesis,
or aesthetic/production quality.
- MIDI-GPT (CC-BY-NC) stays behind a config flag defaulting **off**.

## Current capability note

Symbolic Method A, multi-track decode, and 12/19-EDO MIDI (including MPE/MTS paths)
are already on fork `main`. Audio work still develops against a **fixture corpus**
so DSP never blocks on symbolic changes. The contract is the decoupler.

Pure [Scala/MTS interchange](microtonal-interchange.md) is reusable by symbolic
export without audio dependencies. **MTS native rendering remains unsupported**:
valid tuning data is not renderer certification, and unsupported native routes
fail before caches, transformations or successful publication.

## Related docs

- [audio-imported-midi.md](audio-imported-midi.md) — validation-first MIDI/package CLI and preview evidence
- [audio-stems.md](audio-stems.md) — logical stems, safe filenames and role index
- [render-package-contract.md](render-package-contract.md)
- [audio-roadmap.md](audio-roadmap.md) — M0–M6 quarter plan
- [audio-stages.md](audio-stages.md) — STAGE 1–6 design
- [audio-next-steps.md](audio-next-steps.md) — agent backlog
- [docs/decisions/](decisions/) — ADRs
- [audio-publication-safety.md](audio-publication-safety.md) - publication containment, rollback, and crash recovery
