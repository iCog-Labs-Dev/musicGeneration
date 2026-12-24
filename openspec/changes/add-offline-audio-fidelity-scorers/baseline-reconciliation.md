# Retained baseline and supersession — 2026-12-21

Only unfinished scope moved to `complete-midi2audio-offline-fidelity-scorers`.
The original baseline reconciliation recorded evidence for completion tasks
1.1–1.5 without rewriting this historical ledger.

## Final reconciliation — 2026-12-21

The completion change subsequently delivered and accepted the remaining bounded
M2A implementation. The original unchecked boxes below remain historical state,
not unfinished work and not duplicate completion claims. MUS-36 is closed by the
completion change; MUS-29 remains in progress, while M2B and MUS-37/M3 remain
separate next work. This partial change is intentionally not archived here.

Final evidence is recorded in `docs/audio-m2a-acceptance-2026-12-21.md`. It
includes deterministic synthetic acceptance and bounded same-machine FluidSynth
negative evidence at unchanged floors. CLAP/FAD, ranking, general polyphonic
note/f0, mastering, aesthetics, production quality, native Windows synthesis,
paid providers, and B4 remain excluded or `unmeasured`.

## Artifact map

| Retained artifact | Historical task | Completion task | Evidence |
| --- | --- | --- | --- |
| `aimusic/audio/scoring/fidelity_model.py` | 1.1–1.2 | 1.1, 1.3 | `tests/test_audio_fidelity_model.py`: frozen records, canonical round-trip, states, thresholds, aggregate consistency |
| `aimusic/audio/scoring/profile.py` | 1.3 | 1.1, 1.4 | Profile support matrix, finite floors/tolerances, enabled-weight rejection; retained without reimplementation |
| `aimusic/audio/resources/audio.default.yaml`, `aimusic/audio/config.py` | 1.3 | 1.4 | `tests/test_audio_config.py`: loader-validation, dormant legacy compatibility; repository `config/audio.default.yaml` scoring section now matches packaged defaults |
| `aimusic/audio/scoring/targets.py` | 2.1–2.2 (implemented despite unchecked ledger) | 1.1–1.2 | `tests/test_audio_fidelity_targets.py`: PPQN type 0/1, tempo/sustain, exact onset groups, expressive MIDI, original package/import provenance, roles, percussion, channel pitch, rejected contradictions |
| `aimusic/audio/scoring/snapshots.py` | 2.3 | 1.1 | `tests/test_audio_scoring_snapshots.py`: bounded capture/reverification, unsafe/aliased inputs, duration, collision, failed publication |
| Existing `aimusic/audio/inputs.py` and `aimusic/audio/publication*.py` helpers | 2.3 dependencies | 1.1 | `tests/test_audio_inputs.py`, `tests/test_audio_publication.py`; no replacement snapshot/publication mechanism introduced |
| `docs/audio-fidelity-scoring.md` | 1.4, 2.4 (target documentation implemented despite unchecked ledger) | 1.1–1.2, 1.5 | Direct-reference schema example is checked by `test_documented_direct_reference_schema_is_generated` |
| `docs/audio-config-skeleton.md`, `docs/audio-stages.md` | 1.4 | 1.4–1.5 | Loader example tests and explicit distinction between implemented contracts and pending DSP acceptance |

Existing target edge coverage already exercises every requested category. No
missing target edge was found, and no target implementation or schema changed.
Canonical hashes captured before edits and now pinned by
`test_retained_type_zero_and_one_canonical_target_hashes`:

- Type 0: `4e22929b640424f09ef4c82d1dd26e43d810c49a39ea1cd44deec22bcdf86d9f`
- Type 1: `1e64005ee8d85ba450be543751b4455b6fe0c5c8d5721a4374cde1d74ea19df8`

## Contract reconciliation

New failing tests preceded implementation. Required `unmeasured` metrics can
appear only in failed diagnostic reports; required `not_applicable` remains
invalid. `fidelity-v1` forbids scalar ranking. Reports now require unique complete
candidate coverage, matching roles, all metric states, enabled profile identity,
profile-bound floors/comparison direction, integer match counts, consistent
F-score/optional precision and recall, and nonempty scorer/runtime identities.
Duplicate JSON keys cannot conceal contradictions.

`FidelityReport.validate_bindings(request, targets)` checks the full request hash,
profile, every input record, exact target-byte digest, and target renderer-input
identity. It is a binding check, not a replacement for independent semantic
target validation, activity coverage, DSP, or the complete report verifier
planned in task 4.5.

Both default scoring sections retain `stages.scoring: false`. Loader tests also
explicitly enable each profile and reject added CLAP/FAD weights. Repository
renderer routes and unrelated settings are unchanged.

Present-tense claims in scoring/config/stage/pipeline/roadmap docs were narrowed
to implemented contracts and targets. Executable rhythm/note acceptance,
commands, and integration remain pending; M2B and MUS-37 stay separate.

## Verification

Before edits:

```text
.venv/bin/python -m pytest tests/test_audio_fidelity_model.py tests/test_audio_fidelity_targets.py tests/test_audio_scoring_snapshots.py tests/test_audio_config.py -q
66 passed, 82 subtests passed
```

TDD red run: contract/config suite produced 29 failures (including subtests),
covering ranking, required-unmeasured diagnostics, identities/counts, missing
binding validation, duplicate JSON keys, and divergent defaults. The separate
documentation guard produced three failing subtests before prose edits.

After edits:

```text
TMPDIR=/private/var/folders/85/56fj_6651qbfh0p8_wsy7xcw0000gn/T/opencode .venv/bin/python -m pytest tests/test_audio_fidelity_model.py tests/test_audio_fidelity_targets.py tests/test_audio_scoring_snapshots.py tests/test_audio_config.py tests/test_audio_midi_events.py tests/test_audio_channel_pitch.py tests/test_audio_inputs.py tests/test_audio_publication.py tests/test_audio_tuning_check.py tests/test_audio_docs.py tests/test_architecture.py tests/test_render_package.py -q
213 passed, 504 subtests passed
```

The initial expanded run hit the existing macOS `/var` symlink ancestor refusal
in channel-pitch publication tests. Selecting the real approved `/private/var`
temporary directory resolves that environment issue without relaxing safety.
The shell has no bare `python`; the existing `.venv/bin/python` works.

Focused flake8 and mypy checks pass for the model and changed test modules.
No network, providers, downloads, native assets, or committed generated media
were used. Full-suite, native/Windows acceptance, and DSP completion are outside
this bounded baseline reconciliation.
