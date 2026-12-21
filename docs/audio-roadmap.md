# Audio pipeline roadmap (M0–M6)

Derived from `AUDIO_PIPELINE_ARCHITECTURE.pdf` §7 (13-week quarter plan).
Executed as fork PRs into `arsenylosev/musicGeneration:main` first; org PR to
iCog is a separate human step after fork CI is green.

## Sequencing rule

**Do not begin M3 before M2 is merged.** A restyle layer without a scorer produces
unaccountable output and wastes paid calls.

## Milestones

| Milestone | Deliverables | Exit criterion | Fork PR phase |
|-----------|--------------|----------------|---------------|
| **M0 — Contract** | `render_package`, structure schema v1, DECISIONS, extras packaging, architecture tests, fixture path | `generate` emits valid RenderPackage; dependency-rule tests pass; core install has no torch | **PR1 (this)** |
| **M1 — Deterministic spine** | `from_score`/`from_midi`/`reconcile`; groove spec+apply; fluidsynth/simple render; orchestrator+cache; CLI `expressivize` | Fixture MIDI → grooving stems; property tests on offsets; reconcile within tolerance | PR2–PR3 |
| **M1.5 — Microtonal spine (B3)** | EDO-generic Scala/MTS interchange; `render/tuning.py`; controlled tuning check; fail-closed endpoint admission | Canonical interchange passes; native MTS rejects; controlled monophonic 19-EDO passes <=5¢ per tone and flattened control rejects | PR4 (verified) |
| **M2A — Offline fidelity** | deterministic rhythm/monophonic notes/applicable tuning; corruption suite | Supported metrics degrade under known corruptions and enforce hard floors | PR4 |
| **M2B — Perceptual scoring** | optional CLAP/FAD and ranking contract | Separately accepted learned-metric evidence | Later |
| **M3 — One endpoint E2E** | RestyleEndpoint + Stable Audio; chunking on `boundary_lvl`; prompts; search+budget; vcrpy | Best candidate per stem without human input, inside budget, from fixtures | PR5 |
| **M4 — References** | groove extract; stylecard; FAD corpus; mixmaster+Matchering; HTML audit | Unattended master + audit from refs + RenderPackage | Later |
| **M5 — Breadth** | Suno cover blend; MusicGen search branch; GrooVAE drums (flagged); inpaint | Cover blend improves objective on ≥1 fixture without breaching floors | Later |
| **M6a — Single-ref seams** | host analysis; lattice re-quant; single_ref/mixfit scores; profile | Self-consistency fixture; lattice re-quant near no-op on aligned input | Later |
| **Hardening** | Docs consolidation; CI budget; next-quarter B4/closed-loop scope | Fluidsynth-only E2E fixture under ~60s in CI | Later |

M1.5 verification does not certify native MTS synthesis, general MPE,
polyphonic f0, paid restyle, native Windows synthesis, or production quality.
M2A now has focused asset-free acceptance for its offline rhythm, monophonic-note,
and controlled-tuning graph, direct commands, native post-render gate, stage-owned
cache, receipt, and atomic publication. The [dated evidence](audio-m2a-acceptance-2026-12-21.md)
records **429 passed, 1 PowerShell-unavailable skip, and 763 subtests**. The final
full suite passed **1,878 tests with 63 skipped**. The approved same-machine
FluidSynth cold/repeat/warm procedure completed deterministically with bounded
negative evidence (`quality_failed`) and no false success publication. MUS-36/M2A
is complete; M2B perceptual scoring and MUS-37/M3 remain separate work.

## Deferred to next quarter

- **B4** host-conditioned planning (`candidates` gate + `E_host`)
- `hostsampler.py` auto-SFZ
- Closed-loop groove / GTTM-weight optimization
- MIDI-DDSP lead path beyond prototype

## Parallel symbolic track (historical)

The PDF listed Method A / decoder / MPE as parallel blockers. On current fork
`main` those symbolic pieces largely exist; keep developing audio against
fixtures so halves stay decoupled.

## Related

- [audio-next-steps.md](audio-next-steps.md)
- [audio-stages.md](audio-stages.md)
- [audio-pipeline.md](audio-pipeline.md)
