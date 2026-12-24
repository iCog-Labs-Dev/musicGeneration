# Microtonal interchange (symbolic core)

These helpers describe tuning data; successful interchange is **not renderer certification**.
They require no optional audio dependencies and perform no file or network I/O.

## Scala subset

Public helpers in `aimusic.theory.scala`:

- `ScalaScale(description, intervals_cents)`: frozen, hashable value. Intervals
  are strictly increasing cents above implicit unison; the last is the period.
  Octave and non-octave periods are supported. Input collections are copied to
  tuples. `pitch_count` includes the period; unison is not listed.
- `edo_scale(n)`: equal octave divisions for any integer `n` from 1 through 256.
- `parse_scala(text_or_utf8_bytes)`: returns a complete value or raises
  `ValueError` with the failed bound/syntax/invariant. No partial result.
- `write_scala(scale)`: returns canonical text. Encode as UTF-8 for file bytes.

The subset accepts LF or CRLF, blank lines, `!` comments (whole-line or inline),
a nonempty description, an integer count, and exactly that many intervals.
Intervals are unsigned decimal cents **with a decimal point**, or positive
integer ratios (`3/2`, or `2` meaning `2/1`). All intervals must be strictly
positive and increasing through the final period. There is no separate period
line. Description whitespace is stripped; controls and `!` are not retained.

Bounds are deliberate: 65,536 UTF-8 bytes, 1,024 LF-separated lines (including
an empty line after a terminal newline), 1,024 characters per line, 1–256
intervals, 64 characters per numeric token, ratio components 1–10^12, and
intervals/period in 0.000001–192,000 cents inclusive. Invalid UTF-8, BOMs,
non-finite values, signs, exponent notation, free-form interval annotations,
keyboard mappings (`.kbm`), and other Scala extensions are unsupported. This is
not a general Scala application or a claim of full Scala-format compatibility.

For example, a three-step scale mixing cents and ratios:

```scl
! ignored source comment
Example scale
3
100.0
3/2
2
```

The writer replaces comments with `! aimusic Scala scale`, uses decimal cents
only, LF and a terminal newline. Ratios are converted to floating-point cents;
original ratio spelling, comments and whitespace are intentionally lost. The
shortest round-tripping float spelling is expanded without exponent notation,
retaining a decimal point so an integer cent value cannot be read as a ratio.
Semantic parse/write/parse equality includes the normalized description and
ordered cents, not the original source bytes. Repeated canonical output is
byte-stable. Deterministic [12-EDO](../tests/fixtures/scala/12edo.scl) and
[19-EDO](../tests/fixtures/scala/19edo.scl) fixtures and executable documentation
examples are covered by `tests/test_scala.py`.

Scala interchange does not change MIDI rendering, imply synthesizer support,
or certify native MTS, general MPE, polyphonic frequency accuracy, or production
quality. The [audio renderer capability contract](audio-renderer-cache.md)
remains authoritative for native rendering.

## MTS bulk tuning subset

`aimusic.theory.mts` is the reusable source of symbolic MTS bytes:

- Frozen `MTSFrequency(semitone, fraction)` stores a 7-bit semitone and a 14-bit
  fraction. `midi_pitch` and `frequency_hz` expose the quantized intended pitch.
  `from_midi_pitch(pitch)` requires a finite pitch in `[0,128)` and uses the
  exporter's established round-half-even quantization.
- Frozen `MTSBulkDump(device_id, program, name, entries)` requires exactly 128
  entries, 7-bit device/program values, and at most 16 printable ASCII name
  characters. An entry of `None` is the `7F 7F 7F` **no-change** sentinel, never
  a frequency measurement. Names are NUL-padded to 16 bytes.
- `edo_mts_bulk_dump(n, base_tuning)` preserves the symbolic key mapping:
  `anchor = floor(base_tuning + 0.5)`, then key `k` targets
  `base_tuning + (k - anchor) * 12/n`. Out-of-range targets use no-change.
- `encode_mts_bulk_dump(dump)` returns exactly **406 SysEx data bytes**, without
  `F0`/`F7` framing: `7E device 08 01 program`, 16 name bytes, 128 three-byte
  entries, and the XOR checksum. These are suitable as `mido` SysEx `data`.
- `decode_mts_bulk_dump(data)` validates the entire length, envelope, 7-bit
  fields, name, entries and checksum before returning a table.
  `validate_mts_bulk_dump(data)` performs the same checks and returns `None`
  on success. Both raise `ValueError` on corrupt or unsupported input.

Only the existing non-real-time, program-based bulk dump is supported: no
banked dumps, real-time single-note changes, tuning requests, or framed SysEx
parsing. Quantization carries a full fraction into the next semitone; rounding
beyond key 127 produces no-change. The otherwise reserved maximum word is
reduced by one fraction step to preserve the old export bytes. Full MIDI
byte fixtures cover 12/19-EDO, integer/fractional anchors, and single/multitrack
export (`tests/test_mts_midi_compatibility.py`). XOR detects corruption; it is
not authentication and does not prove a renderer honored the table.

Native MTS audio rendering is still **unsupported**, including valid payloads.
Do not flatten MTS to 12-TET or replace it with a channel-pitch route. Native
preflight rejects before analysis caching for raw MIDI and before any stage
cache for validated contexts; no groove, synthesis, render-cache entry or
successful artifact publication follows. Private custody scratch and empty
cache/output directories may exist. The asset-free rejection regression covers
fallback on/off for simple, portable and mocked FluidSynth. Separate exact-route
capability and measured tuning evidence would be required to change this status.
