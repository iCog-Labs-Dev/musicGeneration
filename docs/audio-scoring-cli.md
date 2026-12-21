# Direct offline fidelity commands

Install the existing `[audio]` extra to **score**. **Verify** needs only the core
installation (MIDI parsing uses its `mido` dependency); it does not import NumPy,
SoundFile, feature extractors, target producers, or renderers. Verification
rechecks canonical records, matching, compound tuning gates, source identities,
MIDI semantics, bounded WAV metadata, coverage, and aggregates without rerunning
DSP. Producer runtime versions describe the recorded run, not the verifier's
machine. These are integrity bindings, not authenticity signatures.

## Explicit files

The examples assume `reference.mid` is the exact imported renderer-input MIDI,
`lead space.wav` is source track 0, `render.json` is its explicit render provenance,
and `profile.json` contains the scoring-profile JSON object (not the whole audio
configuration). `render.json` must be a valid JSON **object**, without duplicate
keys or non-finite values. Whitespace need not be canonical: the exact supplied
bytes are bound. Anonymous metadata such as `{}` makes no renderer-certification
claim. Native `aimusic.render/2` documents and the existing unversioned native
legacy shape must pass their closed repository validators. Unknown declared
schemas and partial native manifests are rejected rather than guessed. Native
renderer-input/original MIDI identities, source-track inventory, declared roles,
and candidate sample rates must agree with the explicit inputs. Native manifests
do not contain candidate WAV digests; those bytes are bound by the scoring
request, not inferred from nearby media or filenames. An omitted original package is **not inferred**: direct scoring
records imported-MIDI provenance and cannot invent original controlled tuning
intent. The library producer accepts richer admitted package/transformation and
controlled-intent inputs; the direct command deliberately does not discover them.

The enabled `fidelity-v1` profile may be fully expanded or specify overrides;
for example `{"name":"fidelity-v1","enabled":true}` uses the packaged profile
constants. Roles are declarations for imported MIDI, not recognizability claims.

### POSIX

```sh
python -m aimusic.app.cli score-audio \
  --reference "reference.mid" --render-manifest "render.json" \
  --profile "profile.json" --candidate "lead space.wav" \
  --role lead --source-track 0 --out "scored-posix"
python -m aimusic.app.cli verify-audio-score \
  --targets "scored-posix/score.targets.json" --report "scored-posix/score.report.json" \
  --input-name "reference.mid" --input "reference.mid" \
  --input-name "render.json" --input "render.json" \
  --input-name "candidates/000.wav" --input "lead space.wav"
```

### PowerShell

```powershell
python -m aimusic.app.cli score-audio `
  --reference "reference.mid" --render-manifest "render.json" `
  --profile "profile.json" --candidate "lead space.wav" `
  --role lead --source-track 0 --out "scored-powershell"
python -m aimusic.app.cli verify-audio-score `
  --targets "scored-powershell/score.targets.json" --report "scored-powershell/score.report.json" `
  --input-name "reference.mid" --input "reference.mid" `
  --input-name "render.json" --input "render.json" `
  --input-name "candidates/000.wav" --input "lead space.wav"
```

Repeated `--candidate`, `--role`, and `--source-track` lists pair by position.
Use `--source-track mix --role mix` for a mix. Candidate identities are stable
`candidates/000.wav`, `candidates/001.wav`, etc., in argument order; they do not
encode local paths. Verification pairs repeated `--input-name` and `--input`
lists by position. Windows drive letters, spaces and punctuation stay ordinary
quoted path arguments: there is no packed `path:role` or `path=identity` syntax.
Every local file is explicit; neither operation searches nearby directories.
The equivalent direct entry points are `python -m aimusic.audio.scoring.cli score`
and `python -m aimusic.audio.scoring.cli verify` with the same options.

## Results and failures

Both operations emit exactly one canonical JSON result record to stdout.
Diagnostics (including library, fd1 and child-process stdout) go to stderr.
There are no cache receipts in stdout or the canonical score artifacts.

| Exit | Meaning | Publication |
|---|---|---|
| `0` | Valid evidence and admitted candidate | Score creates exactly `score.targets.json` and `score.report.json` |
| `3` | Valid evidence, admission failed (floor, coverage, or required unsupported evidence) | Score creates both **failed diagnostic** artifacts; verify only reads |
| `1` | Invalid/mutated input, tampered evidence, dependency failure, or destination collision | Neither new artifact is published; existing files are preserved |
| `2` | Missing, unknown or abbreviated option | No artifacts; parser diagnostic on stderr |

Publication is create-only and transactional. A destination may contain unrelated
files, but either scoring filename already present causes refusal without
replacing it. Verification never rewrites reports or changes a failed diagnostic
into an admitted one. A failed command may leave an empty destination directory. Output leaf symlinks
and Windows reparse points are rejected before resolution. The platform
publication backend retains the selected directory identity throughout snapshot
capture, DSP and publication; replacing or retargeting that directory aborts
without publishing into either the old directory or its replacement. Unrelated
files in either directory are preserved. Ancestor aliases are canonicalized
before pinning, as for the existing local-input/publication APIs.

Before publication, score runs the same serialized targets/report/local-byte
verification gate as verify. Both therefore reject contradictory RIFF lengths,
byte rates, alignment, duplicate format chunks and unsupported PCM encodings,
even if a decoder would tolerate them. Integer PCM (8/16/24/32-bit), IEEE float
(32/64-bit), and supported extensible WAV metadata are checked without decoding
during verification.
Scoring performs no network/credential access, download, discovery or synthesis.
No result certifies CLAP/FAD, polyphonic f0, mastering, aesthetics or production
quality; see [metric domains and limitations](audio-fidelity-scoring.md).

The documentation tests execute both command blocks against deterministic real
MIDI/WAV fixtures. POSIX executes as shell commands; on platforms without `pwsh`,
the PowerShell block's quoted argument vectors are executed directly, with a
separate native-PowerShell test enabled when `pwsh` is installed.

## Verification maintenance boundary

`scoring.serialized` and its private `_verify_*` helpers contain only serialized
records, matching, MIDI/provenance reconstruction, and bounded WAV inspection.
They intentionally do not import `graph`, `targets`, or the DSP implementations.
This duplicates some pure producer-side checks: the alternative, importing the
producer graph, violates bare-wheel verification. A drift test compares the
shared graph validation functions and runs the producer's corruption suite
against this independent entry point. Any graph hardening must update both
validators until the pure contracts can be consolidated without disturbing
ongoing graph/stage integration. Float64 tuning summaries replay the producer's
reduction/interpolation order; they do not estimate f0 again.
