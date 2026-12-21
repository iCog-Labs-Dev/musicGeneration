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
