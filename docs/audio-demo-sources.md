# Reproducible listening sources (revision 3)

The three controlled fixtures use `aimusic.listening-sources/3`. They now share
one immutable eight-bar composition rather than unrelated musical examples.
Prior [native measurements](audio-native-listening-evidence.json) and
[human rough-demo acceptance](audio-listening-review.md) describe historical
source bytes, **not acceptance of this revision**. New native results must bind
new source and output hashes; see the [showcase workflow](audio-capability-showcase.md).

## Exactly four sources

All sources use 480 PPQN, 120 BPM, 4/4 and SMF type 1. Channels and programs below
are zero-based. Use the same seed (default **11**) for all controlled sources.

| Source | Producer | Current musical intent |
|---|---|---|
| Eight-bar 12-EDO arrangement | `aimusic.audio.demo_sources fixture-12` | 16 s; drums/bass/comping/lead = 96/16/48/64 notes (224 total); programs 0/33/0/81, channels 9/0/1/2. |
| Fresh 12-EDO passage | Existing **Method A planner + decoder** CLI, seed **11**, **4 beats**, default MAP path | 2 s; programs 33/4/0/81 and channels 1/2/9/3. Retain the RenderPackage and compare exported MIDI counts with its `score.json`. |
| Eight-bar 19-EDO reference | `demo_sources reference-19` | 16 s; monophonic lead projection of the shared score; 64 notes and 64 windows, one lead track, channel 5, program 81. |
| Eight-bar 19-EDO arrangement | `demo_sources multitrack-19` | 16 s; the same 224 logical notes and 96/16/48/64 role counts as fixture-12; programs 0/33/0/81, drums channel 9, bass 1, comping 2–4, lead 5. |

## Shared score and bounded comparison

The form is **I–IV–V–I**, repeated twice, one chord per bar. `scale_degree` is a
signed diatonic distance from C4: 0 is C4, 7 is C5, -14 is C2. For bar roots
`(0, 3, 4, 0) * 2`, bass degrees are root minus 14; comping is root plus
`(0, 2, 4)` on each half-bar. The eight lead degrees per bar are root plus 7 plus
`(0, 2, 4, 2, 1, 3, 4, 1)`, at 240-tick intervals with 180-tick durations.
Bass/comping notes last 840 ticks; kick/snare and hats last 120 and 90 ticks.

Map the seven scale degrees separately:

- 12-EDO: `(0, 2, 4, 5, 7, 9, 11)`.
- 19-EDO: `(0, 3, 6, 8, 11, 14, 17)`.

For `(octave, degree) = divmod(scale_degree, 7)`, the intended step from A4 is
`octave * edo + scale_steps[degree] - scale_steps[5]`. Both temperaments anchor
A4 at 440 Hz; their C4 tonics are respectively -9 and -14 steps from A4.
Expected Hz is `440 * 2 ** (step / edo)`, calculated from this score, never MIDI
wheels or rendered audio. Drums retain GM keys **36/38/42**, channel 9, and no
pitch controls; their scale degree, EDO step and expected Hz are `null`.

`expected.json` records stable `logical_note_id`, role, voice, `scale_degree`,
onset/end ticks, velocity, drum key and `temperament_mapping`. The full
arrangements have matching form, rhythm, event order, roles and velocities;
only melodic pitch mapping and required channel encoding differ. The reference
keeps every 19-EDO lead note, including its logical identity and timing; only its
physical track index changes to 1.

`composition_id` is the SHA-256 of the canonical complete logical score
(notes, form, tempo, meter and PPQN), before temperament mapping or lead
selection. All three projections share it for a given seed. The explicit,
immutable `RNGKey` stream varies lead velocities from 82 through 104 identically
in every projection. Changing the seed changes velocities and composition
identity, not pitch degrees, note IDs, form or timing. Every source manifest
records that seed and composition identity.

Compare the 12-EDO and 19-EDO arrangements with the same renderer, approved
SoundFont, gain and timing treatment; compare the 12-EDO lead stem with the
monophonic reference for a less masked comparison. Structural equivalence does
not establish that either temperament sounds better. Polyphonic f0 remains
**unmeasured**; mono windows only support bounded controlled-frequency evidence.
The flattened control zeros only reference pitch-wheel values and retains its
notes, keys, channels, velocities, event order, timing and **original 19-EDO targets**.
It is a rejected calibration control, not the valid 12-EDO arrangement.
The fresh Method A package/imported-MIDI pair demonstrates input routes and is
**not a temperament comparison**.

`source.mid`, `expected.json` and `source.json` are deterministic bytes in a
pinned runtime. JSON uses sorted keys, compact separators, ASCII, finite numbers
and a trailing newline; the manifest hashes MIDI and expected intent, without
timestamps or output paths. Fixture revisions require new hashes and review of
intent. No checked-in binary MIDI is needed.

The fresh source uses the existing core generator and explicit RNG threading.
Its MIDI and Score repeat for the same seed/runtime; run IDs, directory names
and manifests also include execution identity. Preserve that metadata rather
than claiming whole-package byte identity.

## Installation and runtime

Python >=3.11; from the repository, in an activated virtual environment:

```bash
python -m pip install -e '.[audio,dev]'
```

Record `python -VV`, `python -m pip freeze`, OS/architecture, git commit and
commands alongside local outputs. Source generation and simple preview need no
GPU, service key, model, network call or licensed asset after installation.
Measure native runtime separately; preview timing does not establish it.

Bindings (`.[audio-render]`, pyfluidsynth 1.3.4), the **native FluidSynth library**,
and a user-selected **license-approved SoundFont** are three separate prerequisites.
See [Windows/Linux installation and license record requirements](audio-fluidsynth.md).
Do not download an arbitrary SoundFont. Record its filename, supplier/source URL,
license/redistribution terms, SHA-256, native/binding versions and hardware before
native acceptance. The configured native synth disables chorus/reverb for dry tests.

## Generate and preview locally

POSIX shell (bash/zsh; on Windows use WSL or translate shell variables to PowerShell).
Run from the checkout with the activated environment. `set -e` plus a **fresh**
directory guards the existing core generator against accidental reruns. New fixture
publication also refuses every existing target (including dangling links), never
opens a destination for overwrite, and rolls back its own files on errors. Empty
folders can remain on failure; process-crash leftovers must be inspected, not reused.

```bash
set -eu
export AIMUSIC_AUDIO_BACKEND=native   # application backend; NOT the instrument renderer
unset AIMUSIC_SOUNDFONT
mkdir -p outputs
DEMO="$(mktemp -d "$PWD/outputs/listening-v3.XXXXXX")"
export DEMO

python -m aimusic.audio.demo_sources fixture-12 --seed 11 --out "$DEMO/fixture-12"
mkdir "$DEMO/generated-12"           # deliberately no -p; refuse an existing generation destination
python -m aimusic.app.cli generate --seed 11 --beats 4 --edo 12 --tempo-bpm 120 --meter 4/4 --out "$DEMO/generated-12"
python -m aimusic.audio.demo_sources reference-19 --seed 11 --out "$DEMO/reference-19"
python -m aimusic.audio.demo_sources multitrack-19 --seed 11 --out "$DEMO/multitrack-19"

python -m aimusic.app.cli render-midi "$DEMO/fixture-12/source.mid" --profile preview --out "$DEMO/fixture-preview" --no-validate-only
python -m aimusic.app.cli render-midi "$DEMO"/generated-12/run_*/score.mid --profile preview --out "$DEMO/generated-preview" --no-validate-only
```

Each preview produces copied `source.mid`, expressive MIDI/diff, inferred analysis,
reconciliation marked **not applicable**, `render.json` (effective config,
application and instrument backends, versions/code and asset hashes), logical
stem MIDI/WAVs/renderer sidecars, role index, click, and `stems/rough_mix.wav`.
The click is excluded from the mix. No SoundFont means an explicit **null** asset
hash, not missing provenance. Default expressivization has no nontrivial groove
spec; it must not be described as audible groove improvement.

For the fresh passage's authoritative planner reconciliation, use the retained
package instead (this is the **same** source, not a fifth example):

```bash
python -m aimusic.app.cli render-audio "$DEMO"/generated-12/run_* --profile preview --out "$DEMO/generated-package-preview" --no-validate-only
```

An imported MIDI run does **not** ingest `expected.json` or automatically issue a
lattice/f0 certificate. Keep the fixture sidecars with the source directory. The
existing `preview` and `listening` profiles are versioned packaged resources.

### Expected 19-EDO refusal, not preview audio

```bash
for source in reference-19 multitrack-19; do
  if python -m aimusic.app.cli render-midi "$DEMO/$source/source.mid" --profile preview --out "$DEMO/$source-preview" --no-validate-only; then
    echo 'ERROR: microtonal preview unexpectedly succeeded' >&2
    exit 1
  fi
done
```

Expect `simple does not support tuning channel_pitch`, no successful `render.json`
or WAVs. Validation-only can admit the source without allocating a renderer:

```bash
python -m aimusic.app.cli render-midi "$DEMO/reference-19/source.mid" --profile listening
```

### Listening commands (approved native prerequisites required)

After explicit approval and installation, set `SF` to the approved local file;
**do not** execute with a placeholder. SoundFont selection is CLI > profile/config
> environment, and listening never falls back to simple.

```bash
SF=/absolute/path/to/license-approved.sf2
python -m aimusic.app.cli render-midi "$DEMO/fixture-12/source.mid" --profile listening --soundfont "$SF" --out "$DEMO/fixture-listening" --no-validate-only
python -m aimusic.app.cli render-audio "$DEMO"/generated-12/run_* --profile listening --soundfont "$SF" --out "$DEMO/generated-listening" --no-validate-only
# These require the proven native 2.6.2 channel_pitch subset:
python -m aimusic.app.cli render-midi "$DEMO/reference-19/source.mid" --profile listening --soundfont "$SF" --out "$DEMO/reference-listening" --no-validate-only
python -m aimusic.app.cli render-midi "$DEMO/multitrack-19/source.mid" --profile listening --soundfont "$SF" --out "$DEMO/multitrack-listening" --no-validate-only
```

Missing resources and unsupported tuning must fail without fallback. Keep
source bytes, effective configuration, asset/backend provenance and signal
checks for every run. Native acceptance of this revision is separate from
historical listening results. The generated passage uses its **RenderPackage**,
not the inferred MIDI route, when planner reconciliation is required.

## Supported source-event subset and independent expectations

“MPE” here means independent **per-channel pitch wheels**, not full MPE zones.
For 19-EDO, every melodic channel gets program setup then RPN **0** (CC101=0, CC100=0), Data
Entry **2 semitones / 0 cents** (CC6=2, CC38=0), then RPN null (CC101=127,
CC100=127). Before each note-on, set wheel to
`round((69 + step*12/19 - nearest_midi_key) / 2 * 8192)`. Each melodic channel has at most
one sounding note, with gaps before reuse; no sustain, zone/master expression,
NRPN, relative Data Entry, fine/coarse tuning, SysEx or MTS. Comping's three member
channels remain **one logical source-track stem**. Admission is `channel_pitch`,
not zone `mpe`; the unchanged drum stem remains `direct_12`. **MTS remains unsupported** and is rejection-tested.

Expected Hz is **440 × 2^(step/19)** from original intended integer steps, never
from rendered MIDI, wheel values, measured audio or nearest-lattice inference.
Reference `expected.json` contains **64 windows** at **48 kHz**, one per lead
note. Window names are the logical note IDs. For note index `i = 0..63`, the
half-open bounds are `[i * 12000 + 3000, i * 12000 + 6000)` samples: the middle
60 ticks (62.5 ms) of each 180-tick note. First window: `[3000,6000)`; last:
`[759000,762000)`. They exclude attacks/releases and fit within the 16-second
source. These original dry-timing windows are not portable to a shifted groove
or another sample rate without independent recomputation from source timing;
never move pitch targets to match bad output. The full arrangements deliberately
have **no monophonic windows**.

Once a native **dry original-timing** reference stem exists, run the standalone
checker against original targets (this does not implement native capability or
wire the checker into orchestrator publication):

```bash
python - "$DEMO/reference-19/expected.json" "$DEMO/reference-listening/stems" "$DEMO/reference-tuning.json" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf
from aimusic.audio.scoring.tuning_check import ToneWindow, analyze_tuning
expected = json.loads(Path(sys.argv[1]).read_text())
stems = Path(sys.argv[2])
index = json.loads((stems / 'role_index.json').read_text())
assert len(index['stems']) == 1
pcm, rate = sf.read(stems / index['stems'][0]['wav'], always_2d=True)
assert rate == expected['sample_rate']
report = analyze_tuning(np.mean(pcm, axis=1), rate,
                        tuple(ToneWindow(**row) for row in expected['windows']))
with Path(sys.argv[3]).open('x') as stream:
    json.dump(report.to_dict(), stream, sort_keys=True, allow_nan=False, indent=2)
report.require_pass()
PY
```

Use the **role-index filename** for the reference stem; no general polyphonic
pitch claim follows from this check. Repeat with independently shifted windows
for a controlled groove-on run, and with deliberately flattened audio using the
**same original Hz targets** (must fail).

## Listening checklist and floors (not mastered quality)

- Verify source/sidecar SHA-256, seed, code/runtime versions and effective routing;
  planner counts/programs exact, tempo within **0.001 BPM**, boundaries within
  **one source tick** where planner reconciliation applies.
- Source-event pitch after groove/serialization/isolation: **<=1 cent**; preserve
  counts, channels, program, tempo/meter and source-track identities.
- Stems and mix: configured **48 kHz**, equal frame counts including **0.25 s**
  release tail, finite samples, active-region **RMS >1e-5**, peak **<=0.95**.
- Controlled mono tones: **100% window coverage**, **<=5 cents every tone**;
  mean and P95 **<=15 cents**, stricter settings allowed. Silence/low-confidence
  windows fail. Polyphonic f0 remains **unmeasured**.
- Listen quietly to each stem, then mix: bass/comping/lead recognizable with the
  approved native asset, GM percussion not pitched sine notes, no clipping,
  truncated/stuck notes, lost voices or gross timing errors. Compare groove on/off
  at matched gain; record reviewer/date/findings and any asset-specific failure.
- Preview is additive sine audio, **not instrument recognizability**. Full rhythm
  F-score **>=0.85** and notes F1 **>=0.70** are future scorer floors, **not measured
  here**. No CLAP/FAD, mastering/LUFS or production quality is claimed; historical
  human acceptance in [the listening review](audio-listening-review.md) does not certify this revision.

## Local verification / artifact policy

```bash
python -m pytest tests/test_audio_demo_sources.py tests/test_audio_showcase_tuning.py tests/test_audio_showcase_docs.py -q
python -m pytest tests/test_architecture.py tests/test_render_package.py -q
python -m unittest discover -s tests -p 'test_*.py'
flake8 aimusic tests ui.py
mypy aimusic tests ui.py
openspec validate revise-showcase-audio-and-manager-guide --strict
```

Wheel smoke builds/installs offline, excludes checkout/PYTHONPATH, executes the
installed fixture module and preview CLI. Tests cover all four sources, byte
repeats, canonical sidecars/digests, independent pitch math, safe refusal,
serialization/groove/isolation, readable preview audio and microtonal/MTS rejection.

Keep generated MIDI/WAVs, full reports, caches, runtime freeze files and all licensed
assets **local/untracked**. Only the compact, path-relative measured JSON summary
is versioned; it links the full local evidence by SHA-256. Use `outputs/` (already ignored) or an external scratch
directory. SoundFonts live outside the repository. Never commit credentials,
weights, WAVs or vendor assets; never add broad ignores for source fixtures or
OpenSpec. `.gitignore` needs **no change**. Check `git status` before staging;
stage source/test/doc paths explicitly. No upload or Linear update is authorized.

On macOS, publication deliberately rejects symlinked path ancestors. If the
default temporary directory uses `/var`, set `TMPDIR` to a real, caller-owned
scratch directory under `/private/var` before running tests; do not weaken the
publication checks.
