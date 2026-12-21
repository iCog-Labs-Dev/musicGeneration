# M2A acceptance record — 2026-12-21

This record covers the bounded, offline M2A scorer only: reference-aligned
rhythm, monophonic note activity, applicable controlled tuning, direct
score/verify commands, and opt-in native post-render integration. It is not M2B
or MUS-37 evidence. CLAP/FAD, scalar ranking, mastering, aesthetics, production
quality, general polyphonic f0/transcription, native Windows synthesis, and B4
remain unmeasured or out of scope.

## Asset-free acceptance on macOS

The focused offline lane completed with **429 passed, 1 skipped, and 763 passed
subtests**. The skip was native PowerShell execution because PowerShell was
unavailable. It used no credentials, SoundFont, model weights, or network
service. The accepted implementation includes the complete report graph,
direct score/verify commands, native post-render scoring, a stage-owned scoring
cache, the separate `audio.run.json` receipt, and create-only atomic run
publication. Repository and packaged defaults retain `stages.scoring: false`.

Generated synthetic evidence establishes only the declared metric domains:

- Clean MIDI-derived graph evidence is admitted; its canonical cold/repeat
  reports are byte-identical and scalar ranking is absent
  (`tests/test_audio_scoring_graph.py::ScoreGraphTests::test_cold_warm_bytes_and_independent_validation_without_dsp`).
  The clean rhythm F-score and monophonic note F1 are both **1.0**.
- Rhythm corruption controls reduce F-score from **1.0** to **0.0** (shift),
  **6/7** (deletion), **8/9** (insertion), and **0.0** (silence), with exact
  TP/FP/FN counts (`tests/test_audio_scoring_rhythm.py`). From a clean note F1
  of **1.0**, monophonic deletion, insertion, pitch substitution, and silence
  reduce F1 to **0.8**, **6/7**, **2/3**, and **0.0**, respectively, with exact
  TP/FP/FN counts (`tests/test_audio_fidelity_notes.py`).
- A truncation control retains passing rhythm F-score **1.0** but fails required
  activity coverage; another graph control retains passing rhythm and note
  states but fails aggregate admission (`tests/test_audio_scoring_rhythm.py`,
  `tests/test_audio_scoring_graph.py`).
- Controlled synthetic microtonal audio has complete coverage and mean absolute
  cents below **5**, while the flattened candidate has P95 absolute cents above
  **15** and fails (`tests/test_audio_scoring_tuning.py`). General polyphonic
  tuning remains `unmeasured`.

The final full unittest run passed **1,878 tests with 63 skipped**.
Full-repository `flake8` and `mypy` were clean across **364 source files**. The
symbolic dependency and static audio-import architecture checks passed with the
suite.

## Optional FluidSynth prerequisite refusal

The opt-in FluidSynth attempt found **FluidSynth runtime 2.6.3** but no installed
`pyfluidsynth` binding package metadata and no approved
`AIMUSIC_FLUIDSYNTH_MANIFEST` or SoundFont. The selected lane exited **1**, with
**1 passed and 5 setup errors**, before audio rendering or scoring. Asset,
target, and report digests are therefore unavailable, and native FluidSynth
scorer acceptance remains **unmeasured**.

An unapproved `pretty_midi` `TimGM6mb.sf2` candidate was discovered with SHA-256
`82475b91a76de15cb28a104707d3247ba932e228bada3f47bba63c6b31aaf7a1` and size
**5,994,284 bytes**. It was not supplied through the approval manifest and was
not used. Discovery does not make an asset approved.

Earlier approved FluidSynth renderer/listening evidence used a different pinned
runtime and approved asset; it does not transfer to this scorer lane.

This outcome is a bounded prerequisite refusal, not a scorer quality failure,
renderer certification, or production-quality judgment. A later native attempt
must provide the approved manifest, asset, and binding/runtime prerequisites and
must record its own generated digests and metrics.
