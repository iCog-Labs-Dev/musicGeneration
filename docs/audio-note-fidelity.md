# Bounded monophonic note fidelity

The offline implementation is
[`aimusic/audio/scoring/notes.py`](../aimusic/audio/scoring/notes.py).
It measures **reference note fidelity**, not instrument recognizability,
timbre preference, production quality, or general transcription. Tuning remains
owned by `tuning_check`; a note match is not a controlled tuning certificate.
This module does not enable scoring, publish reports, or implement orchestration.

## Supported reference domain

`score_notes` receives finite PCM, a sample rate, canonical `NoteTarget` records
for **one source-track stem**, its declared role, and the expanded fidelity
profile. `classify_note_domain` uses the reference's half-open sounding intervals
(including sustain), role, and pitch evidence **before** waveform analysis:

- Monophonic `bass` and `lead`, `direct_12` or supported `channel_pitch` event
  frequencies: domain `monophonic-pitched-stem-v1`.
- Simultaneous reference notes, including sustained overlap: `unmeasured`,
  reason `unsupported_polyphony`. Raising the profile polyphony limit does not
  turn this estimator into a polyphonic estimator.
- Declared candidate polyphony greater than one: `unmeasured`.
- Missing roles/pitches, unsupported roles or frequencies, and empty pitched
  references: `unmeasured` with a reason; no invented perfect score.
- Percussion: `not_applicable`, domain `percussion`.
- Contradictory source-track identities, roles, or malformed intervals: error.

The default supported pitch range is 40–2000 Hz, inclusive. These are global
bounds, never a narrow search around the expected reference note. The defaults
accept mono/stereo normalized PCM at 8–96 kHz, at most 600 seconds. Stereo is
analyzed by its arithmetic mean; phase cancellation can therefore lose evidence.
No role, pitch, or tuning intent is inferred from a successful-looking waveform.

## Fixed analysis and matching

Scorer identity: `numpy-spectral-harmonic-notes/1`. Default analysis uses float64,
a 96 ms Hann window, a 5 ms hop, four-times power-of-two FFT padding,
log-parabolic spectral-peak interpolation, and deterministic harmonic-energy
selection. A fundamental must be an observed peak at least 3% as large as the
largest peak. Up to 32 peaks and eight harmonics are considered. Confidence is
explained tonal energy, **not a calibrated probability**; the default cutoff
is 0.75.

Activity uses 5 ms RMS blocks, an absolute floor of `1e-5`, and a threshold of
1.5% of peak block RMS. Segments shorter than 35 ms are excluded. Stable pitch
changes beyond 70 cents split segments. This is timbre-sensitive: missing
fundamentals, noisy attacks, very soft events under a much louder event,
reverberation, very short notes, vibrato, and unresolved same-pitch legato
reattacks are not certified by the synthetic acceptance lane. Low confidence,
short segments, frequency exclusions, and zero-padded boundary frame counts
remain visible in `NoteExtraction` diagnostics. An active island with no stable
supported pitch (including short/noisy/out-of-range inserted content) contributes
an unresolved false positive rather than disappearing from precision.

The estimator never clamps an observed pitch into range. A 0.02 Hz numerical
range allowance accommodates interpolated boundary estimates; reference pitch
bounds themselves are strict. This allowance does not widen matching tolerances.
All activity in the buffer is analyzed, including events outside reference
windows. Extra supported segments remain false positives.

Matching requires all three inclusive tolerances from the bound profile:

| Default tolerance | Value |
|---|---:|
| Onset | 0.05 seconds |
| Pitch | 50 cents |
| Sounding end/activity | 0.08 seconds |
| Comparison epsilon | `1e-9` |

A deterministic maximum-cardinality bipartite assignment permits at most one
candidate per reference and one reference per candidate. Distance orders ties;
this is not a claim of globally minimum total assignment cost. Raw TP/FP/FN
produce precision, recall and F1; zero denominators yield zero, not success.
Pitch/confidence/segment-time report boundaries are rounded to nine decimals.
The analysis digest binds settings, the expanded profile, scorer version,
float64 identity and the installed NumPy version. Repeat tests assert identical
records within the same supported runtime; no cross-platform PCM identity is
claimed.

## Metric state is not admission

`NoteEvidence.state` is the metric's floor comparison; `activity_covered` is
independent. `admitted` requires both a `passed` metric and complete duration
coverage. Duration plus the declared activity tolerance must reach the latest
required sounding end. Optional renderer tail after that end is not required.
`NoteEvidence.metric(required=...)` adapts to the shared `MetricResult` contract;
callers must still include coverage in root admission.

The following measured examples are produced by
[`tests/test_audio_fidelity_notes.py`](../tests/test_audio_fidelity_notes.py)
using analytic sine/harmonic oscillators, not renderer-derived target pitches:

| Example | Domain | State | TP/FP/FN | F1 | Coverage |
|---|---|---|---|---:|---|
| Clean three-note stem | monophonic-pitched-stem-v1 | passed | 3/0/0 | 1.0 | true |
| Delete one note | monophonic-pitched-stem-v1 | passed | 2/0/1 | 0.8 | true |
| Insert one note | monophonic-pitched-stem-v1 | passed | 3/1/0 | 0.857143 | true |
| Substitute one pitch | monophonic-pitched-stem-v1 | failed | 2/1/1 | 0.666667 | true |
| Silence | monophonic-pitched-stem-v1 | failed | 0/0/3 | 0 | true |
| Truncate ten-note stem at 3.79 s (required end 3.95 s) | monophonic-pitched-stem-v1 | passed | 9/1/1 | 0.9 | **false** |
| Simultaneous reference pitches | monophonic-pitched-stem-v1 | unmeasured | absent | absent | false |
| Mix without complete bound stems | bound-stem-mix-note-aggregate-v1 | unmeasured | absent | absent | false |

Deleting or inserting a note degrades F1 without necessarily crossing the 0.70
floor. The truncation example **cannot be admitted** despite passing F1.
Flat, attack/release-ramped and decaying envelopes, including a weak fundamental
with stronger second/third harmonics, pass the declared synthetic cases. These
results do not certify arbitrary SoundFonts or native renderer timbres.

## Stem, role and mix identity

`BoundStemNotes` retains the source-track index, audio path/digest, complete target
digest, role, and canonical evidence digest. It rejects relabelled source-track
reports. `aggregate_role_notes` rejects duplicate identities and inconsistent
profile/runtime/target bindings. It **sums raw counts before computing F1**:
a perfect one-note stem and silent nine-note same-role stem yield `2/11`, not the
mean of their F1 values (`0.5`). Unsupported pitched stems cannot disappear behind
supported ones. Percussion roles remain `not_applicable`.

`aggregate_mix_notes` accepts no waveform. Its expected complete stem inventory
must come from the caller's **verified render manifest/report graph**; it is not
a list discovered from whatever successful reports happen to exist. Every
source-track, path, role, audio digest, target digest and report digest must match.
Missing, extra, corrupt, duplicate or unsupported pitched evidence makes mix
notes `unmeasured`. The caller must separately bind the mix audio and inventory's
provenance. This is stem aggregation, never source separation or polyphonic-f0
measurement.

## Local acceptance

```bash
.venv/bin/python -m pytest tests/test_audio_fidelity_notes.py -q
.venv/bin/flake8 aimusic/audio/scoring/notes.py tests/test_audio_fidelity_notes.py
.venv/bin/mypy aimusic/audio/scoring/notes.py tests/test_audio_fidelity_notes.py
```

Tests include exhaustive small-graph matching as an independent oracle, exact
tolerance edges, harmonic fundamentals, contiguous/repeated segmentation,
corruption controls, source identity and digest tampering, and duration coverage.
No network, model, credential, SoundFont or generated committed media is needed.
