# Offline rhythm fidelity

The isolated scorer in `aimusic/audio/scoring/rhythm.py` measures
`reference_onset_fidelity`: reference onset preservation, **not groove aesthetics or production quality**.
It makes no claim about notes, tuning, timbre, recognizability, CLAP, FAD,
mastering, or preference. Direct commands and orchestrator admission are separate
integration work; this module alone does not publish a complete score report.

## Inputs and fixed analysis

`load_pcm` in `aimusic/audio/scoring/pcm.py` accepts an admitted WAV snapshot
(bytes or a path), not a live-source identity substitute. It checks complete
RIFF chunks, uncompressed integer/float PCM, finite normalized samples in
[-1, 1], one or two channels, 8–96 kHz, and nonempty media. Defaults bound encoded
bytes to 64 MiB, frames to 16 million, and duration to 1800 seconds; every bound
applies. Header limits are checked before decoding. Smaller resource limits can
be supplied with `PCMLimits`.

Analysis uses a copied read-only float64 mono signal. Stereo uses the arithmetic
mean, without resampling, normalization, trimming, or choosing the louder
channel. Antiphase cancellation is consequently a limitation; it is not hidden
by channel selection. Published audio remains unchanged.

`hann-positive-spectral-flux-v1` uses a symmetric 32 ms Hann window and an 8 ms
hop, both rounded to sample counts. Frames are centered and zero-padded at file
edges. Positive differences between successive magnitude spectra, divided by
window length, are summed into the flux envelope. To exclude release edges,
window-weighted mean-square energy must rise by more than both 1e-8 and 1% of
the previous frame energy. Local maxima must reach
0.005; plateaus prefer their first sample. Strongest-first suppression retains
peaks at least 50 ms apart (earliest wins equal strength). There is no learned,
adaptive, or reference-informed onset threshold. Very soft attacks, dense
rolls, sustained textures, and timbre changes can therefore cause missed or
extra candidates. This is bounded evidence, not universal onset transcription.

## Matching, states, and numerical identity

`match_onsets` maximizes one-to-one match count, then minimizes total absolute
timing distance inside the onset tolerance (default 0.05 seconds). The bounded
ordered dynamic program has a four-million-cell work limit and an 8192-event
limit per sequence. Duplicates remain distinct candidates: only one can match a
single reference event, and every unmatched candidate is a false positive.
Inputs may be unsorted; returned pairs identify original input indices.
Reference onset groups should come from canonical renderer-MIDI targets.

The canonical `rhythm` metric records `tp`, `fp`, `fn`, reference/candidate
counts, precision, recall, F-score, onset evidence, and match pairs:

- `passed`: measured F-score meets the configured floor (default 0.85).
- `failed`: measured F-score is below the floor. A nonempty reference with no
  detected candidates has zero precision, recall, and F-score, with all events
  counted as false negatives.
- `unmeasured`: no reference onsets, even if both sequences are empty; the value,
  precision, and recall are absent, and the reason is `no_reference_onsets`.
  This cannot admit a required metric.
- `not_applicable`: reserved by the shared contract for deliberately irrelevant,
  non-required metrics. Rhythm analysis does not synthesize this state.

These terms are the shared `MetricResult` validator vocabulary. Counts are
integers; finite report times are rounded to 12 decimal places. Count-derived
ratios retain their deterministic float64 value so rounding cannot change an
exact hard-floor result. Floor comparison uses that reported F-score.
Matching and activity comparisons use declared numerical epsilon (default
1e-9), not extra musical timing tolerance. Numerical identity records method,
parameters, sample rate, float64, Python/NumPy versions, OS and architecture.
Repeated scoring in the same declared runtime yields identical canonical
records; cross-platform FFT or rendered-PCM byte identity is not claimed.

## Independent activity coverage

`score_rhythm` requires `required_activity_end_sec` separately from onset times.
It must be derived from canonical reference sounding ends and onset-only
evaluation boundaries (including their evaluation tolerance), **never** from
candidate peaks or surviving matches. Coverage passes only when candidate
duration plus the activity tolerance (default 0.08 seconds) reaches that required
horizon. Renderer release tail after the horizon is optional.

The result retains both the onset metric and coverage state. Its overall state
passes only when both pass. Thus truncating a sustained ending can leave onset
F-score at 1.0 while coverage fails. A caller must not use `metric.state` alone
as admission. Artifact digests, full profile validation, and other required
metrics belong to the enclosing scoring/report graph.

## Reproducible evidence

Run the asset-free suite:

```sh
.venv/bin/python -m pytest tests/test_audio_scoring_rhythm.py -q
```

The suite constructs scratch WAVs and deterministic impulses, checks exact
match counts and states, compares matching against an exhaustive small oracle,
and repeats canonical output. Four-note pitched attack/release controls pass
at 8, 44.1, 48, and 96 kHz, with no release-edge false positives. Its four-event baseline has F-score 1.0; shifting
all events by 120 ms yields 0, deleting one yields 6/7, and inserting one yields
8/9. Silence yields 0. Each targeted corruption is non-improving within 1e-9.
A 1.6-second candidate preserving all four onsets still fails the independent
1.9-second required activity horizon despite F-score 1.0. No downloaded assets,
credentials, renderer installation, generated committed media, or network calls
are needed for this evidence.
