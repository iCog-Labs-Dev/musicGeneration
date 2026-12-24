# MIDI-to-audio capability showcase

The capability showcase is a transparent engineering artifact for the currently
implemented MIDI-to-audio paths. It is separate from the blinded
[review bundle workflow](audio-review-bundles.md), the optional
[audio pipeline](audio-pipeline.md), and the
[RenderPackage contract](render-package-contract.md).

It records what was run, the effective configuration, source/runtime/backend/asset
identities, exact output hashes, objective evidence, and explicit limitations. It
does **not** contain human findings and does not claim aesthetic or production
quality.

## Archive layout

The create-only ZIP uses stored (uncompressed) canonical entries with fixed
timestamps, regular-file permissions, portable relative names, and lexical member
order:

```text
manifest.json                 aimusic.showcase-archive/3; every payload hash/size
showcase.json                 aimusic.showcase/2 canonical capability graph
README.md                     bounded manager guide projected from showcase.json
sources/...                   declared source snapshots only
media/...                     declared WAV/MIDI outputs only
evidence/...                  declared bounded evidence only
bridge/...                    declared m2a outputs, only when demonstrated
```

Every regular file except `manifest.json` is bound by the manifest. Every selected
source, media, evidence, or bridge file is also referenced by `showcase.json`.
`README.md` is regenerated from that record during verification; changing a claim,
status, link, command, hash, or limitation makes verification fail. The archive
never includes SoundFont bytes, caches, credentials, absolute local paths, private
blind maps, assignments, reviewer identities, findings, or unrelated files.

New assembly emits only version 3 and rejects HTML members. Supported version-1 HTML
(`aimusic.showcase-archive/1`, `index.html`) and version-2 Markdown
(`aimusic.showcase-archive/2`, `README.md`) archives retain their original projection bytes
and `aimusic.showcase/1` graph decoders for read-only verification. The verifier
selects the declared version before decoding and projecting; it neither upgrades
nor rewrites sealed archives. Substituting another version's projection fails.

The current manager guide contains at most **1,500 whitespace-delimited words**,
with no inline serialized JSON. Read purpose and prerequisites first, then
verify/extract/listen, the tuning comparison, condition summaries and the evidence
legend. Each of the ten fixed conditions has exactly one summary with five fields:
**How rendered**, **Demonstrates**, **Included because**, **Result** and
**Principal limitation**, plus primary audio/evidence links. `demonstrates` and
`included_because` are canonical fixed vocabulary (at most 160 characters and
20 words each), not unbound page copy. Other fields derive from source, render,
status and evidence records. Full provenance and observations stay in linked
`showcase.json`, `manifest.json` and declared source/evidence files.

## Generate from explicit trusted inputs

Generation requires the `[audio-render]` extra, an existing 12-EDO RenderPackage,
an explicit license-approved SoundFont and license file, and fresh private and ZIP
destinations. Nothing is discovered, downloaded, installed, or overwritten.

A SoundFont is an instrument sample bank. FluidSynth is the synthesizer that reads
MIDI and uses the bank to produce audio; it does not compose the score. The native
FluidSynth library and approved asset are separate from the Python wheel. Ask the
operator to run the following checks in the rendering environment. The one-line
Python probe tests the Python binding and native library by creating and deleting
a synthesizer without opening audio output; no SoundFont is needed.

```console
python -m pip check
fluidsynth --version
python -c "import fluidsynth; synth = fluidsynth.Synth(); synth.delete()"
```

Stop if a check fails. Also confirm the package files and license approval, and
check that work/ZIP destinations do not exist. See
[FluidSynth setup](audio-fluidsynth.md) for platform-specific prerequisites.
Dependency checks, a library version and successful construction do not prove
rendering correctness or audio quality.

```console
python -m aimusic.audio.showcase generate \
  --package /absolute/input/run_HASH \
  --soundfont /absolute/approved/instrument.sf2 \
  --soundfont-license /absolute/approved/LICENSE.txt \
  --asset-name APPROVED_ASSET_NAME \
  --asset-approval-reference APPROVAL_RECORD \
  --work-root /absolute/private/showcase-new \
  --out /absolute/delivery/showcase.zip
```

The command returns canonical JSON containing the archive path and SHA-256 only
after generation, admission, assembly, rereading, and independent verification
succeed. Record the printed digest through a channel separate from the ZIP. Failed
or interrupted work-root residue is diagnostic only; never resume it as success.

## Verify and play

Verification is offline and dependency-light. It does not load a synthesizer,
renderer, SoundFont, NumPy, or soundfile, and it never obtains trust from the ZIP's
own manifest:

```console
python -m aimusic.audio.showcase verify \
  --archive /absolute/received/showcase.zip \
  --expected-sha256 REPLACE_WITH_INDEPENDENTLY_CONFIRMED_SHA256
```

SHA-256 detects change relative to the independently trusted digest. It is not a
signature and does not prove authorship, asset licensing, or that provenance text
was honest. The verifier checks the whole digest before parsing, bounded canonical
ZIP encoding, exact inventory and hashes, strict schemas and cross-links, generated
projection bytes, WAV structure/dimensions/duration, statuses, and claim vocabulary.

Only after successful verification, extract into a **fresh trusted-local directory**
without overwriting existing files. Keep custody of that view; verification is not
a serving-time lock against later local mutation. Open `README.md` in a local
Markdown viewer or text editor. Its labelled relative WAV links can open or download
files; playback depends on the viewer and may require an external audio player.
There are no embedded players, inline HTML, images, remote resources, or autoplay
instructions. No JavaScript or network is required. Start at low volume. Keep the
extracted directory intact. If playback or a download fails, re-verify and
re-extract; never substitute another file.

## Compare sources and treatments

- Fixtures are deterministic test scores, not newly composed songs. The package
  condition uses symbolic composer output and planner metadata; the imported MIDI
  condition instead infers roles from events, without planner reconciliation.
  These are refreshed input-route examples, not the controlled tuning pair.
  Supply newly generated package material when refreshing the matrix; the same
  package MIDI is used by both routes.
- The simple renderer is an additive synthesis baseline. FluidSynth uses the
  recorded SoundFont. Compare matching sources before attributing differences to
  the renderer. Listen to role stems separately and then the rough mix; the click
  is a timing reference, not a musical stem in that mix. Fixed showcase runs do
  not discover `AIMUSIC_SOUNDFONT`; the snapshotted explicit asset (or no asset for
  the simple baseline) is the only permitted selection. The deterministic 1 kHz
  click can be byte-identical across fresh runs; freshness comes from the one-shot
  capture transaction, not from forcing a novel timing-cue digest.
- Compare untreated output with groove timing and light cleanup using the
  expressive MIDI and groove diff. Timing changes do not establish aesthetic
  improvement; consult each condition's effective configuration and evidence.
- Source `aimusic.listening-sources/3` defines the shared scale-degree composition.
  Compare `fixture-12` (rendered by `fluidsynth-12`) with `multitrack-19`: form,
  rhythm, roles, velocities and degree sequence agree, while temperament mappings
  differ. Compare the selected 12-EDO lead stem with `reference-19` to hear the
  same lead without accompaniment. Both use eight-bar I–IV–V–I repeated twice;
  the degree maps are `(0, 2, 4, 5, 7, 9, 11)` and `(0, 3, 6, 8, 11, 14, 17)`.
  See [source intent and reproduction](audio-demo-sources.md).
- Current `reference-19` and `multitrack-19` fixtures each span at least 8 bars in
  fixed 4/4 and contain at least 16 positive-velocity note-on events. Independent
  channel pitch-wheel controls carry tuning. Monophonic steady windows support
  frequency checks; multitrack event-only evidence does not certify polyphonic f0.
- The flattened control preserves note pitches, velocities, channels, ordering and
  timing but zeros pitch-wheel values. It is measured against the original 19-EDO
  targets, not retargeted to pass. Its `rejected_control` status is a calibration
  counterexample, not a positive render. Consult the recorded tuning metrics and
  thresholds rather than judging admission by listening alone.

## Evidence meanings

- `passed` / `failed`: a named method and hashed evidence are present. These states
  describe that bounded check, not general quality.
- `event_only`: supported MIDI/control events were reconstructed, but audio-frequency
  accuracy was not measured.
- `unmeasured`: no measurement is packaged; no result may be inferred.
- `excluded`: the showcase explicitly makes no such claim.
- `not_applicable`: the check does not apply to that source or path.
- `admitted`: all required implemented gates for that condition passed.
- `rejected_control`: the flattened 12-TET calibration counterexample is retained
  for contrast and is never an admitted render.
- bridge `unavailable`: the pinned optional `m2a` identity was absent or mismatched;
  no native output is relabelled as bridge output.

## Explicit non-claims

The showcase excludes MTS, general MPE, arbitrary-import tuning certification,
aesthetic groove improvement, role recognizability, rhythm scorer results, note
scorer results, CLAP, FAD, restyle, mastering, paid services, and production
quality. Controlled monophonic 19-EDO may include measured frequency evidence;
multitrack 19-EDO is event-verified while polyphonic f0 remains unmeasured.

Native PCM repeatability is scoped to the recorded code, Python/platform,
dependency, FluidSynth, and SoundFont identities. Canonical assembly does not imply
cross-platform sample identity. Separate fresh builds can also have different
archive digests: original private groove reports include a wall-clock value, and
the public admission record retains their original render-graph digest. The raw
timestamp is not exported or rewritten. Byte-identical ZIP assembly is guaranteed
for identical admitted member bytes, not for every fresh generation.
An `m2a` demonstration is optional and only valid
for its recorded pinned installed identity.

### Current version-3 acceptance status

On 2026-11-11, a fresh `aimusic.showcase-archive/3` native matrix was generated
with Python 3.13.12 on macOS arm64, FluidSynth 2.6.2, pyFluidSynth 1.3.4,
libsndfile 1.2.2, soundfile 0.14.0, and GeneralUser GS v2.0.3 from upstream commit
`684543d5e5efaef08d02be50dcda8d552478fa60`. The approved SoundFont SHA-256 was
`9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe`; its
separately obtained license SHA-256 was
`7b32efefdf95ce38a043799f0659853ddc00fbaa14d8c50f0aca16b9b8b405be`.
The asset and license came from their commit-pinned paths in the
[`mrbumpy409/GeneralUser-GS`](https://github.com/mrbumpy409/GeneralUser-GS/tree/684543d5e5efaef08d02be50dcda8d552478fa60)
repository; neither is included in the archive.

The resulting `aimusic-capability-showcase-generaluser-gs-v3.zip` has 48 ZIP
entries: `manifest.json` plus 47 inventoried canonical payloads. Its independently
recomputed and verifier-confirmed SHA-256 is
`723fd5d0e405002824c5842be82aa3afb8b37dae439adb793ca16edea0fd4291`.
Its fresh 12-EDO RenderPackage has content hash
`843b9ff3246abd7ddfe92bb3b30d1883d517a017480e5ea285225a405b35ed0f`
and MIDI SHA-256
`3aab8c18d632b690793ce7ea354bd92aaf7bf0841d3ac17f1cac29e9420fe3ed`.
The shared controlled composition identity is
`118caaf09851b9773fa6424964a8a1bff3aa7f825739c842f1365d8f0e3745b8`.
Its source MIDI SHA-256 values are
`d529c0ae08ef9a0ec2acf6a6821ea8405cfb158b5b46941f6ab59cba6073eae1`
(`fixture-12`),
`3c2a2ed4f1b50a3aaa8b8e86b0da5a0381bfd4c5220bcefc3669e52b5e8ac2c7`
(`reference-19`),
`854e2216aeffa19cb5509159248c7cab93eba655a364eef2da09df03910ea695`
(`multitrack-19`), and
`1c1036d27c28797771549049f9ea0c92d149d5455fa96884cadc68c3ba47d2e8`
(`flattened-12-control`). Key output identities are
`dc973d600120ffc3cfef8b08b6ee375c68fd8a7efb62350e09ddda22d95b0c55`
for the 12-EDO FluidSynth rough mix,
`0c9d71532b3a68ed0867d26e13dc0765ea152d010a7a1d0a93cb794e08027805`
for the monophonic 19-EDO rough mix,
`a869f2e2c458e8869662de841081bc666a42f6f7f1d9da0b6acabab573651375`
for the multitrack 19-EDO rough mix, and
`62219c38321ddc2501dc7a0230cbcf615d3a5b9d6237a6bed307e6e2ddce9c78`
for the flattened control. The canonical inventory records every other output
identity.

The previous accepted v2 archive SHA-256 was
`a92ab62a37ed22fc6bfe7fe2b0bbddd320b930b69ddf54f09b2c04b890d094bb`.
No declared v3 WAV reused any of its 15 WAV payload identities. The ZIP, input
asset, and generation/verification logs remain in external OS scratch storage;
none was added to or staged in git.
All nine positive conditions were admitted and the flattened calibration was
retained as `rejected_control`. The controlled monophonic 19-EDO check measured
mean absolute error **0.579 cents** and P95 **1.210 cents** with 100% window
coverage; the flattened control measured **9.261 cents** mean and **21.165
cents** P95 and failed as required. Polyphonic frequency accuracy remains
unmeasured. Post-verification inspection found 15 finite 48-kHz WAVs, labelled
MIDI/evidence files, a 1,131-word canonical `README.md` whose 48 relative links
all resolve, and no HTML member. The bridge probe recorded exactly `unavailable` /
`not_installed` with zero outputs; bridge audio was **not** demonstrated and no
native output was substituted for it. These are bounded technical checks, not
aesthetic or production-quality findings.

## Public reproduction records

The canonical `showcase.json` link is the source of truth for every README entry.
Per-render provenance retains effective configuration, stage dependency versions,
renderer capabilities, tuning route, native library/binding versions and code
hashes. The code revision includes the actual installed audio-source digest, plus
Git HEAD when available; uncommitted code is not identified by HEAD alone.
Code revision, nonempty code hashes, complete renderer identities and all five
invocation bindings are mandatory at the canonical-record boundary. Every native
render revision must equal the root revision; renderer SoundFont hashes and
native/bridge command bindings must match the public package/asset/recipe records.
Rehashing a record does not waive these consistency checks. The authoritative
package is resolved through `package-12` → its render → its source, never from
source order. Exactly one `render_package` source is permitted; native and bridge
bindings use this same resolution, so an unused decoy cannot supply identity.
In the current matrix, `imported-12` also resolves through its render to its source
and must share the package source's `midi_sha256`. Rehashing different MIDI bytes
on either route cannot satisfy that cross-source constraint.

Logical command variables preserve the exact option arguments without publishing
local paths. `PACKAGE` binds to the RenderPackage content hash; `SOUNDFONT` and
`SOUNDFONT_LICENSE` bind to their file SHA-256 digests. `WORK_ROOT` and `ARCHIVE`
bind to the **recipe digest** (canonical matrix revision, package hash and asset
record), and mean fresh operator-chosen destinations, not existing output bytes.
The whole-archive digest is returned separately to avoid a circular hash.

The current `aimusic.showcase-matrix/3` recipe binds every fixed condition to one
render and excludes unused render/source records. Fixture, renderer and timing
conditions all use the source `/3` intent. Their public identity records bind
`source_schema`, `composition_id`, MIDI and intent digests; the preserved intent
contains `logical_note_id`, `scale_degree`, form and temperament mapping.
All fixture conditions share the composition identity, including the flattened
control, whose original reference targets remain unchanged. The package/import
routes instead bind the caller's package and MIDI identities. Matrix `/3` is part
of every destination recipe digest; relabelling an old recipe cannot refresh it.

The source MIDI and controlled-tuning intent bytes are retained unchanged.
Free-form MIDI text, opaque system-exclusive data and private metadata are rejected
before export, never silently stripped from those source bytes. `track_name` and
`instrument_name` accept only these exact, case-sensitive generated labels:
`Conductor`, `default`, `12-EDO Export`, `19-EDO Export`, `fixture-12`,
`reference-19`, `multitrack-19`, `reference`, `drums`, `bass`, `comping`, `lead`.
Other names (including paths, emails, and reviewer text) fail capture; arbitrary
user-labelled MIDI is not a public showcase source. Accepted SMF bytes must have
an exact six-byte header, valid format-0/1 track counts, and complete declared
`MTrk` chunks with no trailing bytes. Parsing and re-encoding must preserve every
byte, including metadata payloads; ignored header/event payloads and encodings
that the writer would normalize are rejected rather than silently sanitized.
The validated original bytes, not a rewritten MIDI file, are exported.
Original RenderPackage member hashes and sizes are recorded, but its raw manifest
is not copied: it contains timestamps, local paths and unrestricted diagnostics.
Operators repeating the package condition supply the original digest-matching
RenderPackage; the public source projection is not a replacement package.

Bridge probing accepts only installed PEP 610 Git metadata for the configured
`46b3dfe` pin and distribution-owned `m2a/__init__.py` and
`m2a/orchestrator.py` files. Parent and child import paths, including cached
modules, must match those files. The probe does not import either module, so
rejecting a shadow parent cannot execute its initializer. It never installs
or downloads anything. A supported run uses the m2a-only RenderPackage bridge,
not ambient native backend selection. Only bounded verified MIDI/WAV files and
`bridge/provenance.json` are exported. That canonical record binds the complete
original output inventory; raw backend JSON is inspected but not redistributed.
Unsafe output or a runtime error after an accepted probe fails the build, rather
than turning into an unavailable or native demonstration.

## Installed-wheel workflow

Use a trusted wheel outside the checkout. Generation needs `aimusic[audio-render]`
plus a separately installed native FluidSynth library; the wheel does not contain
FluidSynth or a SoundFont. All prerequisites below are **caller-owned** absolute
paths. Destination directories need **existing parents**, with private permissions
(or a private Windows ACL) for work, and **fresh destinations** for each invocation.
Neither the work directory nor the ZIP may already exist. Do not use an input
package directory as an output parent. Package MIDI names must satisfy the public
vocabulary above; arbitrary user-labelled MIDI is intentionally refused.

### POSIX

Replace each path with your own retained package, approved asset/license, trusted
wheel and existing operator directories. The virtual environment is also new.

```sh
Wheel=/absolute/wheels/aimusic-0.1.0-py3-none-any.whl
Venv=/absolute/operator/showcase-venv
Package=/absolute/input/run_HASH
SoundFont=/absolute/approved/instrument.sf2
SoundFontLicense=/absolute/approved/LICENSE.txt
WorkRoot=/absolute/private/showcase-new
Archive=/absolute/delivery/showcase-new.zip
python -m venv "$Venv"
. "$Venv/bin/activate"
python -m pip install "${Wheel}[audio-render]"
cd /absolute/operator
python -m pip check || exit 1
fluidsynth --version || exit 1
python -c "import fluidsynth; synth = fluidsynth.Synth(); synth.delete()" || exit 1
python -m aimusic.app.cli generate-audio-showcase --help
python -m aimusic.audio.showcase verify --help
python -m aimusic.app.cli generate-audio-showcase \
  --package "$Package" --soundfont "$SoundFont" \
  --soundfont-license "$SoundFontLicense" --asset-name APPROVED_ASSET_NAME \
  --asset-approval-reference APPROVAL_RECORD \
  --work-root "$WorkRoot" --out "$Archive"
# Obtain this digest independently, not from the received ZIP or its manifest.
ExpectedSHA256=REPLACE_WITH_INDEPENDENTLY_CONFIRMED_SHA256
python -m aimusic.app.cli verify-audio-showcase \
  --archive "$Archive" --expected-sha256 "$ExpectedSHA256"
```

### PowerShell

These commands describe the same interface; they are not native-Windows rendering
acceptance evidence. Native library and filesystem support still require the
separate Windows qualification described in [publication safety](audio-publication-safety.md).

```powershell
$Wheel = 'C:\operator\wheels\aimusic-0.1.0-py3-none-any.whl'
$Venv = 'C:\operator\showcase-venv'
$Package = 'C:\input\run_HASH'
$SoundFont = 'C:\approved\instrument.sf2'
$SoundFontLicense = 'C:\approved\LICENSE.txt'
$WorkRoot = 'C:\private\showcase-new'
$Archive = 'C:\delivery\showcase-new.zip'
python -m venv $Venv
if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed' }
$Python = Join-Path $Venv 'Scripts\python.exe'
& $Python -m pip install "${Wheel}[audio-render]"
if ($LASTEXITCODE -ne 0) { throw 'Wheel installation failed' }
Set-Location 'C:\operator'
& $Python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed' }
fluidsynth --version
if ($LASTEXITCODE -ne 0) { throw 'Native FluidSynth check failed' }
& $Python -c "import fluidsynth; synth = fluidsynth.Synth(); synth.delete()"
if ($LASTEXITCODE -ne 0) { throw 'Python/native FluidSynth probe failed' }
& $Python -m aimusic.app.cli generate-audio-showcase --help
& $Python -m aimusic.audio.showcase verify --help
$Result = & $Python -m aimusic.app.cli generate-audio-showcase `
  --package $Package --soundfont $SoundFont `
  --soundfont-license $SoundFontLicense --asset-name APPROVED_ASSET_NAME `
  --asset-approval-reference APPROVAL_RECORD `
  --work-root $WorkRoot --out $Archive
if ($LASTEXITCODE -ne 0) { throw 'Showcase build failed; retain private diagnostics' }
$Result | ConvertFrom-Json
# Confirm the returned archive_sha256 separately before trusting a received ZIP.
$ExpectedSHA256 = 'REPLACE_WITH_INDEPENDENTLY_CONFIRMED_SHA256'
& $Python -m aimusic.app.cli verify-audio-showcase `
  --archive $Archive --expected-sha256 $ExpectedSHA256
if ($LASTEXITCODE -ne 0) { throw 'Archive verification failed' }
```

Direct entry points are `python -m aimusic.audio.showcase generate` and
`python -m aimusic.audio.showcase verify`, with the same options as their top-level
aliases. A verifier-only installation can use the wheel without dependencies
(`python -m pip install --no-deps /absolute/wheels/aimusic-0.1.0-py3-none-any.whl`)
and the direct verification entry point; it does not need audio extras or assets.
Core CLI help needs only the existing symbolic core dependencies.

Successful stdout is canonical `aimusic.showcase-result/1` JSON with `operation`,
`archive`, and `archive_sha256`. Diagnostics go to stderr; failures return nonzero
and emit no success JSON. The ZIP contains no sidecar claiming its own digest.
Independent verification finishes before create-only publication. A live
publication failure rolls back the owned leaf; interrupted transaction residue
requires explicit inspection, not implicit reuse or a crash-atomicity claim.

The builder checks conservative evidence-read budgets before provenance capture,
then exact selected-member byte/count and WAV-duration budgets during sealing.
Every native condition is re-admitted; source, asset, code and selected output pins
are rechecked through publication. Private raw manifests/caches are not members.
The installed-wheel smoke test uses isolated `-I -S` processes outside the checkout,
verifies a synthetic ZIP without DSP, and exercises actual generation/admission/
publication with a synthetic renderer and unavailable bridge. It is not evidence
of real FluidSynth, SoundFont quality, or bridge audio.
