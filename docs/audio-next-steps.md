# Audio next steps (agents)

Ordered backlog. Prefer one P0/P1 item per session. Full roadmap:
[audio-roadmap.md](audio-roadmap.md).

## P0 — M0 contract (this PR)

- [x] Document architecture / ADRs / contract / roadmap in this repo
- [x] Architecture quarantine tests + `aimusic.audio` stub
- [x] RenderPackage producer + always emit from `generate`
- [x] Merge PR to fork `main`; keep CI green

## P1 — Bridge / deterministic spine

- [x] Optional `[audio-bridge]` extra declared (runtime bridge deferred to PR3)
- [x] CLI `render-audio` with lazy import; validate-only default in PR2
- [x] Native `from_score` loader; prefer planner `structure.json`
- [x] Port M1 CI-safe remainder: groove apply, simple render, orchestrator + m2a bridge
- [x] Human rough-demo acceptance of the implemented clean-room FluidSynth backend
  (`[audio-render]`): [all four embedded players worked; rough demos accepted](audio-listening-review.md).
  Human timing comparison is recorded (“No defects heard”); no aesthetic groove
  improvement claimed. [Final integration review is complete](audio-testing.md#final-acceptance-review-114)
  (**42/42** demo tasks). The subsequent bounded MUS-35 implementation is
  verified. MUS-36/M2A now has focused asset-free scorer acceptance, while its
  final full-suite rerun and optional FluidSynth scorer evidence remain pending.
- [ ] CI reconcile on fixtures

## P2 — Safe generative loop

- [ ] Profile with prompts+restyle+scoring (mock only)
- [x] CI tests install PyYAML via `requirements.txt` for `tests/test_audio_*.py`
- [ ] Never require live API keys in default CI

## P3 — B3 microtonal integrity

- [x] Enforce `allow_microtonal_diffusion` before endpoint calls through the
  provider-neutral guarded callback seam; no provider is active
- [x] Hard-reject missing, incomplete, unmeasured, or floor-failing controlled
  `tuning_check` evidence
- [x] Validate controlled monophonic `reference-19` evidence and reject the
  flattened 12-TET control; polyphonic f0 remains unmeasured
- [x] Add deterministic bounded Scala and MTS interchange while retaining native
  MTS renderer rejection

MUS-35 evidence is complete within these bounded claims. M2A offline scorer
orchestration is implemented and focused-accepted; see the
[dated acceptance record](audio-m2a-acceptance-2026-12-21.md). Do not merge that
bounded result into M2B or begin MUS-37 restyle work before MUS-36's remaining
acceptance/reconciliation gates are complete.

## P4 — M4–M6 / B4

- [ ] Matchering when installed; FAD vs corpus; ClearML tags
- [ ] Live Suno/MusicGen behind flags + vcrpy
- [ ] B4 host lattice → planning energy — next quarter only

## Explicitly not now

- Closed-loop optimization of GTTM weights via audio scorers
- Replacing symbolic purity with in-process audio buffers
- Git submodules of `midi2audio_generative`
- Opening org PRs to `iCog-Labs-Dev/musicGeneration` without an explicit ask
