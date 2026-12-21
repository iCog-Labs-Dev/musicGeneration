# Audio configuration and setup

Install the lightweight Python stack with `pip install -e ".[audio,dev]"`.
No native FluidSynth, SoundFont, service keys or models are needed for config
loading, preview tests or the wheel smoke test.

## Packaged defaults and profiles

Runtime defaults live in
[`aimusic/audio/resources/audio.default.yaml`](../aimusic/audio/resources/audio.default.yaml),
loaded via `importlib.resources`, not a checkout-relative path.
`preview.yaml`, `listening.yaml`, `portable-preview.yaml`, and `m3.yaml` in that directory
overlay the defaults:

| Profile | Instrument renderer | Simple fallback |
| --- | --- | --- |
| Unspecified / `preview` | `simple` | permitted for compatible input |
| `listening` | `fluidsynth` | forbidden |
| `portable-preview` | `portable` stereo synth | not needed (built-in renderer) |
| `m3` | `simple`; restyle remains dormant | permitted for compatible input |

All keep paid restyle and MIDI-GPT **off**. Renderer selection is separate
from `AIMUSIC_AUDIO_BACKEND=native|m2a`, which selects the orchestrator.
These profiles define effective settings; the native adapter, registry
capability enforcement and CLI SoundFont flag wiring are later implementation
slices. Loading `listening` is not evidence of an instrument-quality render.

```python
from pathlib import Path
from aimusic.audio.config import load_audio_config

preview = load_audio_config()                  # same settings as "preview"
listening = load_audio_config("listening")
custom = load_audio_config(Path("my-audio.yaml"))
settings = custom.to_dict()                    # detached effective settings
```

An explicit YAML file overlays shipped defaults. Existing file-path profiles,
including `config/audio.default.yaml`, remain accepted. Only bare string names
`preview`, `listening`, `portable-preview`, and `m3` select resources; use `Path("preview")` or
`"./preview"` for a file with that name. Missing files and non-mapping YAML fail.
`AudioConfig.raw` is recursively read-only; conversions retain all settings
and never reopen the original YAML. `source_path` is the resolved explicit
file path, or `None` for packaged profiles. Values must be JSON-like: null,
strings, booleans, finite numbers, lists and string-keyed mappings. YAML sets,
ordered maps/pairs, dates, binary values and recursive aliases are rejected
with their field path rather than retained as shared mutable objects.

For the frozen M3 profile, explicit mock/replay/live configuration and optional
`[audio-restyle]` boundary, see [M3 restyle configuration](audio-restyle-config.md).
Selecting `m3` alone never enables prompts/restyle or authorizes paid calls.

## Canonical routing and compatibility

```yaml
render:
  backend: simple
  routing:
    comping: {default: simple, microtonal: fluidsynth}
```

`render.role_map: {comp: fluidsynth}` remains accepted and expands to
`render.routing.comping: {default: fluidsynth, microtonal: fluidsynth}`.
The role alias `comp` normalizes to `comping`. Equivalent or complementary
aliases merge; contradictory assignments for the same role and tuning class
fail with both definitions in the diagnostic. The existing registry consumes
canonical `default` routes and accepts legacy direct dictionaries; tuning-aware
capability dispatch remains a later slice. A profile can override shipped
defaults; conflicting aliases *within that profile* cannot mask one another.
Renderer capability validation still decides whether a requested route can
preserve the input's tuning; a route is not a tuning certificate.

## SoundFont precedence

The audio-owned resolver is ready for later CLI wiring:

```python
from aimusic.audio.config import resolve_soundfont
asset = resolve_soundfont(listening, explicit=Path("/local/approved-bank.sf2"))
```

Precedence is **explicit CLI argument > selected config/profile
`paths.soundfont` > `AIMUSIC_SOUNDFONT`**. A specified invalid path is an error,
never permission to try a lower-precedence asset. The resolver checks that the
selected path is a readable regular file without importing a native library;
actual SoundFont format acceptance belongs to the renderer.

Relative `paths.soundfont` resolves against the explicit YAML file's directory
at load time, surviving later working-directory changes or deletion of the
YAML. Relative CLI/environment paths use the working directory at resolution;
`~` expands to the user's home. Cache/output directories retain their existing
working-directory-relative behavior. With no asset specified, the resolver
returns `None`; the renderer must require an asset for listening.

Python bindings, the native FluidSynth library, and the user-supplied SoundFont
are separate prerequisites for real rendering. Do not download an arbitrary
asset or commit SoundFonts/WAVs. Record the chosen asset's origin, license and
SHA-256 before native acceptance. See [verification lanes](audio-testing.md).

Other groups retain their defaults: `edo`, `groove`, `restyle`, `scoring`,
`search`, `budget`, `mixmaster`, `stages`, and `paths`. Restyle and MIDI-GPT
remain opt-in rather than enabled by a profile.

## Offline fidelity scoring profile

The packaged and repository defaults both declare `fidelity-v1` and retain
`stages.scoring: false`. Configuration, canonical targets, rhythm/monophonic-note
DSP, complete reports, direct commands, and native post-render integration are
implemented and focused-accepted with synthetic metrics. Enabling the flag is
still an explicit opt-in, not FluidSynth, polyphonic, aesthetic, or production
quality certification. The following is a configuration example; direct command
usage is documented in [audio-scoring-cli.md](audio-scoring-cli.md):

```yaml
stages:
  scoring: true
scoring:
  name: fidelity-v1
  weights: {rhythm: 0.45, notes: 0.45, tuning: 0.10}
  floors: {rhythm_f: 0.85, notes_f1: 0.70, tuning_cents_p95: 15.0}
  tolerances:
    onset_tolerance_sec: 0.05
    pitch_tolerance_cents: 50.0
    activity_tolerance_sec: 0.08
    numeric_epsilon: 1.0e-9
  max_polyphony: 1
```

The contract requires hard floors before admission or any future ranking.
`rhythm_f` denotes onset-match F-score; `notes_f1` denotes bounded monophonic note activity;
and `tuning_cents_p95` is an upper bound on absolute cents error for separately
established controlled tuning evidence. `fidelity-v1` forbids scalar weighted
ranking. The table describes the implemented bounded measurement domain:

| Candidate domain | Rhythm | Notes | Tuning |
| --- | --- | --- | --- |
| drums | required | not applicable | not applicable |
| monophonic bass/lead | required | required | not applicable without controlled intent; required with supported controlled intent; otherwise unmeasured |
| polyphonic comping | required | unmeasured | unmeasured |
| rough mix | required | unmeasured unless derived from complete bound stem reports | unmeasured unless derived from complete bound stem reports |

The measured synthetic domain is documented in the
[dated M2A acceptance record](audio-m2a-acceptance-2026-12-21.md). The profile
does not perform source separation, general polyphonic transcription/f0, CLAP,
FAD, mastering, restyling, closed-loop GTTM
optimization, or `E_host`. Unsupported required evidence fails closed; weights
are never silently renormalized.

Older disabled configurations containing aspirational `clap` or `fad` weights
remain loadable while `stages.scoring: false`. To enable scoring, migrate to the
explicit profile above: remove unsupported weights and legacy `role_overrides`,
provide the three floor and
four tolerance values (or inherit packaged defaults), and keep only
`rhythm`, `notes`, and `tuning` weights. An enabled profile with an unknown
metric, a positive unsupported weight, a non-finite value, or an invalid range
is rejected.

## Offline wheel smoke test

```bash
python -m pytest tests/test_audio_config.py tests/test_audio_analysis.py tests/test_audio_wheel.py -q
```

The wheel test uses the dev build tools (`pip`, `setuptools>=68`, `wheel`),
builds with `--no-build-isolation --no-index`, and installs with
`--no-deps --no-index` into a temporary target. It supplies only the existing
PyYAML dependency offline, removes the copied build source, and loads defaults
and both profiles in a fresh `python -I -S` process outside the checkout.
`PYTHONPATH`, host site-packages and editable-install hooks are excluded.
Missing packaged YAML makes the test fail; no native assets or network are used.

## Headless stereo preview profile

Install the optional `.[audio-vst3]` dependencies to use local VST3 presets with
the native stem pipeline. A YAML profile can select a palette by exact MIDI
track name and opt into stereo summing.

```yaml
stages:
  expressivization: false
render:
  backend: headless
  sample_rate: 44100
  release_tail_sec: 3.0
  stereo_mix: true
  headless_palette: instruments.json
```

The JSON palette lives beside the profile in this example. Paths inside it
resolve relative to the palette itself. A VST3 assignment can set
`parameters` on its primary preset and add a second preset for the same
instrument with `layer_preset`. Both presets play the track's MIDI events.
`layer_gain_db` sets the second preset's level before track gain and pan.

```json
{
  "lead": {
    "plugin": "/local/Analog Lab V.vst3",
    "preset": "Jup Sync Lead.vstpreset",
    "midi_channel": 1,
    "buffer_size": 256,
    "gain_db": -6
  },
  "guitar": {"timidity": true}
}
```

Assign every sounding track. Stock SoCal assignments use `socal_instrument`
and `socal_samples`; SoCal requires 44.1 kHz. The headless adapter admits
direct 12-EDO MIDI. A VST3 assignment can also set `"verified_live_bends": true`
after checking the local preset's ±2-semitone wheel response. That mode
requires one non-overlapping melodic channel and the initial ±2-semitone RPN
setup. A profile can be run on an exported MIDI file with
`render-midi song.mid --profile profile.yaml --no-validate-only`. Native validation,
stem manifests, the click track, and the rough-mix WAV remain part of the
same run.

When an optional headless instrument asset is unavailable, the native renderer
uses the built-in portable synth for that stem. This includes missing SoCal
kit or sample files, Analog Lab bundles or presets, and TiMidity. Available
tracks keep their assigned instruments. The render manifest identifies each
fallback and its cause. Set `render.allow_simple_fallback: false` to require
all assigned instruments.

Install `.[audio]` and use `generate --rough-mix` on a checkout without local
genre audio profiles. For existing MIDI, use
`render-midi song.mid --profile portable-preview --no-validate-only`.
The portable profile produces stereo synth and drum previews with no external
instrument assets. It supports 12-EDO MIDI and the same monophonic ±2-semitone
live bends as the headless genre profiles.

### Fusion woodwind lead

The local fusion headless palette uses `woodwinds` for the directory with
Flute Solo Legato, Clarinet Solo Legato and Alto Sax EXS maps, and
`woodwind_samples` for the GarageBand Sampler Files directory. This
44.1 kHz sampler follows a single 12-EDO lead with optional ±2 semitone
pitch wheel. Flute and clarinet double at pitch, alto sax an octave below.
The three instruments have their own stereo positions. Missing local
assets use the renderer's existing missing-resource handling.

The structural MIDI retains a single lead for planning and verification.
For a single-channel 12-EDO fusion melody the CLI also writes an editable
GM MIDI file under `woodwinds/` with separate programs and channels.
MIDI playback uses the receiving device's instruments. The stock samples
are used in the headless audio mix and are not included in the MIDI.
