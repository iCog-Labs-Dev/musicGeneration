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

## Optional FluidSynth bounded native evidence

After an initial prerequisite refusal, the previously approved GeneralUser GS
2.0.3 asset was restored from pinned source commit
`684543d5e5efaef08d02be50dcda8d552478fa60`. Its SHA-256 was
`9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe`;
the local manifest SHA-256 was
`2a48956ff545f5995c6f5c5345b99fbd26775c4ccc922b7bec0d2c702df4dd06`.
The one-machine run used `pyfluidsynth` 1.3.4 and FluidSynth 2.6.3.

Cold, independent cold-repeat, and warm scoring completed with unchanged floors.
All three produced identical target, report, and candidate digests. Warm rendering
and the isolated failed-diagnostic scorer cache hit; neither cold run did. The
procedure exited **2** with `status: quality_failed` and
`procedure_complete: true`:

- targets: `102ce50adc6d57b77e9b590bae6cc0b48cb679bc54d9b5e583f5809dd687c8f1`
- report: `cab6fdfa145cdf404414cb7c8d6b3bbd62003d20b1f67782a31d139b0bc3875c`
- bass/lead/mix candidates: `2eb9646abe0b80b426fb0b45b2377d84353d7552e79121ad197ed9b9e8787875`,
  `8c26bf878b6e7b816280d48c81fce050f554d58f4c2950d6c85c3adda356e7df`,
  and `49db9d74087a3fbe67ef1b56d9ddce1ef3544c22206fceb600004c8f426f41ec`.

Bass rhythm passed at **1.0**, while note F1 failed at **0.5**. Lead rhythm
passed at **1.0** and note F1 passed at **0.7058823529411765**. Mix rhythm
failed at **0.7272727272727273** and note F1 failed at **0.64**. Stem tuning
was not applicable; mix tuning remained `unmeasured`. Failed diagnostics were
never admitted: every public run directory remained empty and no
`audio.run.json` was published.

An unapproved `pretty_midi` `TimGM6mb.sf2` candidate was discovered with SHA-256
`82475b91a76de15cb28a104707d3247ba932e228bada3f47bba63c6b31aaf7a1` and size
**5,994,284 bytes**. It was not supplied through the approval manifest and was
not used. Discovery does not make an asset approved.

This is bounded same-machine scorer evidence and an honest quality-gate failure,
not cross-platform PCM identity, native Windows certification, broader note or
tuning support, or a production-quality judgment.
