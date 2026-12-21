# Restyle reconstruction and exact audio custody

This is the task 5 reconstruction boundary for the optional
[M3 restyle stage](audio-restyle.md). It is pure and has no provider, cache,
filesystem, staging, or publication effects. Successful reconstruction is **not**
candidate admission: the complete reconstructed stem still needs its M2A gate.

## Returned WAV contract

`aimusic.audio.restyle_wave` retains the adapter's bounded standard-library WAV
reader and adds strict container checks. The accepted wire format is RIFF WAVE,
uncompressed little-endian PCM16, one or two channels. Float WAV (including NaN
and infinity), compressed audio, undeclared channel conversion, and resampling
are rejected. All PCM16 sample values are finite by representation.

Validation requires exact RIFF length, exactly one ordered format and data chunk,
complete aligned frames, consistent byte rate and alignment, and at most 128 RIFF
chunks. Bounded ancillary chunks are allowed; their bytes are included in the full
WAV digest. Both full-container and interleaved-sample SHA-256 digests are retained.
The request supplies sample rate, channels, expected frames, and response byte
limit. `validate_response_wav` also checks the response's request identity, size,
and digest and retains its attempt identity. Activity is checked across channels
without downmixing; opposite stereo channels do not cancel the activity check.

Duration tolerance is an explicit integer in frames, from zero through one second
at the requested sample rate. It allows **trailing excess frames only**:

```
expected_frames <= returned_frames <= expected_frames + tolerance_frames
```

Short responses always fail: padding or stretching would invent source frames.
There is no latency/onset alignment, leading trim, silence trim, normalization, or
sample-rate conversion. Reconstruction defaults to zero tolerance; callers must
supply their declared tolerance. The existing adapter's initial check uses its
20 ms frame tolerance; reconstruction revalidates against the caller's policy.
An active response whose actually retained interval becomes silent after both
provider-tail and unused-context trimming is rejected, even if bypassed neighbors
keep the complete output active. Activity in discarded context is not evidence.

## Source and request binding

Native source custody is separate from the PCM16 provider response contract.
`read_native_wav` accepts PCM16 and finite normalized IEEE FLOAT32 native WAVs;
provider responses still accept **PCM16 only**. Native FLOAT sample bytes are
retained unchanged for bypass, including signed zero and subnormal samples.

Use `prepare_source_chunk(source_wav, plan, index, channels=...)` to prepare the
provider request and obtain its explicit conversion record. `source_chunk_wav`
is the compatibility bytes-only view of that preparation; reconstruction repeats
and records the same conversion. PCM16 intervals are copied without requantizing;
a whole-source PCM16 interval retains its original container.

FLOAT request preparation uses `float32_to_pcm16_round_even_saturate_v1`: multiply
by 32768, round nearest with ties to even, and saturate to `[-32768, 32767]`.
The record binds chunk index, policy, original native sample digest, converted
PCM16 sample/container digests, and saturation count. No resampling, channel
conversion, dither, or normalization occurs. This lossy **request-only** conversion
never replaces the admitted native source or its bypass bytes.

Bind `ProviderRequest.chunk_sha256` to `chunk_identity(plan, index)`, which hashes
both the complete plan identity and the chunk record. Reconstruction checks this
identity, source WAV size/digest, expected frames, channels, and sample rate. The
plan must reproduce the canonical structural planner. An altered source interval,
missing/reordered response, substituted digest, or mismatched request fails.

`reconstruct_chunks` accepts one `ReturnedChunk` or explicit `None` per planned
chunk. `None` means bypass; it is not a failed provider result or a fallback. Only
`channel_policy="preserve"` is supported. Mono stays mono; stereo stays interleaved
stereo. Other native source subtypes are rejected rather than silently converted.
A fully transformed candidate remains PCM16. If a FLOAT source has any bypassed
chunks, the output remains FLOAT32: transformed PCM16 samples are promoted exactly
by division by 32768, recorded as `pcm16_to_float32_exact_v1`. Seams still use the
unchanged PCM16 join algorithm before promotion. Native bypass bytes are copied,
never quantized. All-bypass reconstruction performs no sample conversion.

The maximum byte limit is at most 512 MiB. The source plus all returned containers
must fit that aggregate limit, each response must also fit its request limit, and
the output must fit the limit. At most 256 chunks and 100,000 structural boundaries
are accepted. Validation happens before reconstruction output allocation.

## Joins, trimming, and bypass

Each adjacent pair has an operation record:

- Two transformed chunks with shared planned source frames use `equal_power` over
  that exact shared interval. For `N > 1`, frame `i` uses
  `cos(pi*i/(2*(N-1)))` for the left chunk and `sin(pi*i/(2*(N-1)))` for the right.
  The first/last gains are exactly `(1, 0)` and `(0, 1)`. A one-frame overlap uses
  `sqrt(0.5)` for both gains. Channels are processed separately.
- PCM16 seam samples round to nearest integer, ties to even. Values outside
  `[-32768, 32767]` saturate, and each join records `clipped_samples`. There is no
  hidden gain normalization. Later scoring remains mandatory.
- No overlap, or either chunk bypassed, means a recorded zero-length
  `hard_boundary` at the planned core boundary. A bypassed core's samples are
  copied byte-for-byte, including its first and last frame.
- Intersecting joins or overlaps extending outside the adjacent core pair fail
  rather than inventing an undeclared triple-chunk mix.

Every discarded input range has a `TrimOperation`: `provider_tail` for declared
excess duration, `unused_context` for source context not used by a join. Coordinates
in trim and used ranges are local to the returned/source chunk; join and core
coordinates are global source frames. All intervals are half-open. Trimmed ranges
and the used range partition every input frame exactly once. Copy regions plus
join regions partition every output frame exactly once.

One-chunk reconstruction has no join. An exact-length transformed chunk retains
its entire returned WAV container; an untransformed one retains the entire source
container. Multi-chunk bypass preserves sample bytes, not ancillary container
layout. Non-seam PCM16 is never requantized; FLOAT mixed outputs only promote
transformed PCM16 samples using the explicitly recorded exact conversion.

## Evidence and offline verification

The frozen `ReconstructionRecord` binds the source, plan, channel policy, tolerance,
request/attempt/response identities, original native source sample digests, all
used/trim/join ranges, and exact output size and digests. When needed it adds
`source_conversions` and `output_conversion`; those fields are absent for unchanged
PCM16 paths, retaining the existing canonical golden manifest. Sample widths in
this bounded contract distinguish PCM16 (2) from IEEE FLOAT32 (4). Its schema is
`aimusic.audio.restyle-reconstruction/1`; serialization is canonical JSON.
`verify_reconstruction` reproduces the local joins and rejects any changed manifest
or output byte. It does not call a provider or score audio, and is not the later
standalone publication verifier.

The small synthetic fixture
[`reconstruction.json`](../tests/fixtures/audio_restyle/reconstruction.json)
contains a 96-frame stereo source, three returned chunks, two 16-frame joins at
`[16, 32)` and `[48, 64)`, and two trimmed tail frames per response. Tests regenerate
its exact canonical bytes, check golden PCM seam samples, account for every input
and output frame, and compare bypass **bytes**, not approximate decoded values.
Native FLOAT tests additionally check actual native-compatible WAV containers,
exact bypass sample bytes, request quantization and recorded digests, single-chunk
container custody, mixed bypass, and activity confined to discarded context/tails.
No provider-generated media or credentials are retained.

From an activated development environment:

```bash
python -m unittest tests.test_audio_restyle_wave tests.test_audio_restyle_reconstruction tests.test_audio_restyle_provider -v
python -m flake8 aimusic/audio/restyle_source.py aimusic/audio/restyle_wave.py aimusic/audio/restyle_reconstruction.py tests/test_audio_restyle_wave.py tests/test_audio_restyle_reconstruction.py
python -m mypy aimusic/audio/restyle_source.py aimusic/audio/restyle_wave.py aimusic/audio/restyle_reconstruction.py tests/test_audio_restyle_wave.py tests/test_audio_restyle_reconstruction.py
```

These checks establish bounded local frame and byte custody only. They make no
claim about provider quality, aesthetics, mastering, or cross-platform identity.
