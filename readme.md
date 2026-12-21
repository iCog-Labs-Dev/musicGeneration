# GTTM + Schrödinger Bridge: A Symbolic Music Generator

This repository implements the design described in the **Software Design Specification: GTTM + Schrödinger Bridge** document. It provides a modular architecture for generating long-form, EDO-generic symbolic music using functional programming principles.

The system is designed for MIDI-oriented symbolic music generation, with future support for richer rendering and optional neural priors.

---

## Abstract

This project defines a modular software architecture for generating long-form symbolic music using a hybrid of:

1. **GTTM-inspired structural energies**
2. **Corpus-based statistical priors**
3. **Optional neural predictive models**
4. **Schrödinger Bridge inference**

The goal is to produce coherent musical trajectories between endpoint passages while maintaining long-range structure, novelty, and musical consistency.

The design targets progressive rock and jazz fusion compositions of approximately **5–15 minutes**. It supports multiple equal divisions of the octave, including **12-EDO** and **19-EDO**, using a single configurable parameter.

The immediate output format is **MIDI**. Audio rendering is a downstream task.
Optional MIDI→audio integration (RenderPackage contract, quarantined
`aimusic.audio`) is documented under [`docs/audio-pipeline.md`](docs/audio-pipeline.md)
and tracked in [`docs/audio-roadmap.md`](docs/audio-roadmap.md).

---

## 1. Scope and Objectives

### 1.1 Primary Objectives

The main goals of this project are to:

- Generate 5–15 minute pieces with multi-level musical structure, including:
  - meter
  - grouping
  - harmonic motion
  - tension arcs
- Ensure that generated music remains novel rather than simply derivative of a training corpus.
- Support two generation plans:
  - **Method A:** Generate start and end passages, then compute a Schrödinger Bridge trajectory between them under a combined prior.
  - **Method B:** Generate start and middle passages, compute a bridge from start to middle, then a second bridge from middle back to start.
- Support both:
  - **Algorithmic mode:** GTTM + Schrödinger Bridge only
  - **Hybrid mode:** GTTM + Schrödinger Bridge with an optional neural predictive model
- Support EDO as a configurable parameter `N`, rather than hard-coding the system to 12-EDO.
- Treat both **12-EDO** and **19-EDO** as first-class use cases.

### 1.2 Non-Goals for the Initial Implementation

The initial implementation does not focus on:

- Direct audio generation
- Full timbral modeling
- Advanced production-level mixing or mastering

---

## 2. Design Principles

### 2.1 Functional Style and Modularity

The implementation should follow a functional-programming-inspired style where practical in Python.

The codebase should:

- Prefer immutable configuration and data objects using `dataclasses` with `frozen=True`.
- Prefer pure functions with minimal hidden side effects.
- Avoid hidden global state.
- Thread randomness explicitly, similar to the style used in JAX.
- Define clear protocol-style interfaces for pluggable components.
- Keep modules separated by responsibility to avoid circular dependencies.

### 2.2 Backend-Agnostic Numerics

Core algorithms should be written against a small backend interface.

The initial backend is **NumPy**, but the design should preserve the possibility of using **JAX** later.

### 2.3 Replaceable music-generation components

Use the shared application factory to select a distance formula, candidate generator, whole-score decoder, or renderer. Omitted selections keep the existing implementations. Select trusted installed factories with `--components components.json` in CLI generation/export or at UI startup (`python ui.py --components components.json`). CLI and UI record effective implementations, explicitly public options and known MIDI settings under manifest `config.components`. Constructor options stay private unless named in `public_options`; unpublished options contribute only a count. Python object injection remains available for embedding.

| Interface | Location | Default implementation |
| --- | --- | --- |
| `TonalMetric` | `aimusic.core.protocols` | Existing tonal functions, exposed through `ExistingTonalMetric` |
| `CandidateGenerator` | `aimusic.planning.protocols` | `MetricBoundCandidates`, which calls `get_valid_next_states` with the selected metric |
| `ScoreDecoder` | `aimusic.core.protocols` | `decode_path_to_score` |
| `ScoreRenderer` | `aimusic.core.protocols` | `MidiRenderer`, behind a format-neutral `RenderResultAdapter` |

`run_method_a` accepts `tonal_metric` and `candidate_generator` in both single-pass and section-wise planning. CLI/UI resolve all four components through `aimusic.app.components.create_components`. The single renderer protocol accepts a `Score` and `RenderRequest`, returning `RenderResult` with path, format and file size. MIDI tuning/program settings are bound in the concrete adapter. Direct legacy `render_midi` calls keep their existing signature and `None` return. The demo is composed in `aimusic.app.demos`, with the old planning entry point retained as a compatibility delegate.

The whole-score decoder differs from the existing per-beat `TrackGenerator`. Both keep explicit random keys. The neutral renderer returns `RenderResult`; direct legacy `render_midi` calls retain the project `EDO` input and `None` return. CLI/UI packaging requires valid MIDI output.

Start with the [component extension guide](docs/extending-components.md) for a checked example and contracts. See the [REQ-10 implementation record](docs/req-10-implementation.md) for changes and verification, or [ADR-007](docs/decisions/ADR-007-pluggable-component-protocols.md) for the design decision.

Before presenting, follow the [manual browser and playback checks](docs/req-10-manual-checks.md). Automated replacement tests do not assess the browser experience or how the music sounds.

---

## 3. Setup and Installation

This project uses a standard Python virtual environment to manage dependencies such as MIDI generation tools and testing frameworks.

### 3.1 Clone the Repository

First, clone the repository and navigate into the project directory:

```bash
git clone https://github.com/iCog-Labs-Dev/musicGeneration.git
cd musicGeneration
```

### 3.2 Create a Virtual Environment

Create a new Python virtual environment:

```bash
python -m venv venv
```

### 3.3 Activate the Virtual Environment

On **Linux/macOS**:

```bash
source venv/bin/activate
```

On **Windows Command Prompt**:

```cmd
venv\Scripts\activate
```

On **Windows PowerShell**:

```powershell
venv\Scripts\Activate.ps1
```

### 3.4 Install Required Dependencies

This project tracks its dependencies in a `requirements.txt` file.

After activating the virtual environment, install all required libraries by running:

```bash
pip install -r requirements.txt
```

This installs the required packages, including dependencies such as `mido` and `pytest`.

For development checks, also install the editable package and its development extras:

```bash
pip install -e ".[dev]"
```

---

## 4. Running Tests

The project uses `pytest` for the test suite.

To run all tests, execute:

```bash
pytest
```

This verifies that:

- Python module paths are configured correctly.
- Functional math utilities behave as expected.
- Planning and routing logic works correctly.
- MIDI exports remain deterministic.

The repository also requires lint and static type checks:

```bash
python -m flake8 aimusic tests ui.py
python -m mypy aimusic tests ui.py
```

`tests/test_protocol_typing.py` checks the real component implementations against their protocols and verifies that incompatible examples are rejected. Type annotations describe callable shapes; behavior tests check actual results.

---

## 5. CLI Workflow

The current CLI lives at `aimusic.app.cli` and supports three artifact-oriented commands:

- `generate`: run the current Method A pipeline, decode a `BeatState` path into a multi-track `Score`, export multitrack MIDI, and write a run manifest.
- `export`: render an existing serialized `Score` JSON file to multitrack MIDI.
- `inspect`: print a compact report from a saved run manifest.

### 5.1 Generate a New Score

This command runs the current implementation end to end and writes three files into the output directory:

- `*_score.json`
- `*.mid`
- `*_manifest.json`

Basic example:

```bash
python3 -m aimusic.app.cli generate \
  --seed 11 \
  --beats 8 \
  --meter 4/4 \
  --groove-family straight \
  --tempo-bpm 120 \
  --out ./outputs
```

#### Bridge performance for both genres

The fusion and progressive-rock CLI presets use joint lead performance
planning and a conditional bass and drum bridge by default. Use
`--no-joint-rhythm` for the previous rhythm arranger. Add `--bridge-comping`
to let another conditional bridge select keyboard voicings and attacks. See [bridge performance](docs/bridge-performance.md) for the candidate
vocabularies, section controls, comparison flags and audit fields. Use
`--no-bridge-performance` to replay the earlier arrangers.

#### Fusion/prog arrangement

```bash
python -m aimusic.app.cli generate --arrangement fusion-prog \
  --seed 42 --beats 128 --tempo-bpm 100 --sample-path --out ./outputs/fusion-prog
```

The Method A bridge chooses key, chord, melodic head, and groove on each beat.
The arranger adds fusion chord extensions, coordinates the kick and bass, and
articulates the planned lead and places the comping. A full 32-bar
form includes the organ and overdriven-guitar bridge at bars 17–24. Use 12-EDO or
19-EDO, 4/4, and whole bars. Set a track's density to `0` to mute it.
`--track-program` can override that track's program for the whole run.

An optional `--prior-bundle` can guide the bridge. The bundle must support
4/4 and both the straight and syncopated groove families. Its tuning normally
matches the run. A 19-EDO fusion run can also query a trained 12-EDO count prior
by projecting key and chord roots to the nearest 12-EDO classes. GTTM scoring
and note rendering use 19-EDO. Use the default MPE rendering for 19-EDO. The manifest's chord timeline includes
the arranger's extensions on the bridge's selected chords.
The generated MIDI contains the full mix and program changes, which are also
recorded in the run manifest.

Add `--fusion-drums` for a drum-only pass. Kick attacks follow the bass,
with space for chromatic pickups. The kit moves from rim clicks and straight
eighths through a build into ride bell and linear fills, then thins for the
return. Selected dominant-to-major arrivals get a snare/crash pickup on
the preceding bar's & of 4.

#### Named jazz progressions

Use `--harmony` with either `fusion-prog` or `progressive-rock` to constrain
the bridge to a repeating chord chart. The bridge still chooses the groove
and melodic targets from the legal states at each pulse. The preset voices
the full written chord, using the corresponding basic chord family for
bridge scores and for trained-checkpoint compatibility.

```bash
python -m aimusic.app.cli generate --arrangement fusion-prog \
  --harmony minor-ii-v-i --seed 42 --sample-path --beats 32 \
  --out ./outputs/minor-ii-v-i
```

`generate --help` lists the progressions and variants. A fusion run with a
named progression defaults to one full cycle. The progressive-rock preset
keeps its 44-bar form and maps each chart bar to the meter at that point.

Add `--melodic-rules` with `major-ii-v-i`, `minor-line-cliche`, `modal-vamp`,
or `modal-vamp-iv` in 12-EDO to sample lead fragments with a second Schrödinger Bridge.
That pass uses the backing plan's melodic targets as a scoring preference.
It enforces the major ii–V semitone resolution, the line cliché's descending
downbeats, or a repeated modal cell across the vamp's chord change. The score
and MIDI contain the new lead. BeatState exports describe the backing plan.

#### Cm7 pentatonic lead

```bash
python -m aimusic.app.cli generate --arrangement fusion-prog \
  --harmony cm7-vamp --edo 12 --fusion-pentatonic home \
  --seed 42 --beats 320 --tempo-bpm 100 --out ./outputs/cm7-home
```

Use `superimposed` for D- and G-minor pentatonic responses over Cm7.
Use `side-slip` to add occasional exact semitone transpositions of the
opening motif and a return to its opening pitch within the bar. Keep the
seed and generation settings fixed to compare lead pitches over the same
backing, onsets, and accents.

#### Fusion scales, intervals, and articulation

```bash
python -m aimusic.app.cli generate --arrangement fusion-prog \
  --harmony fusion-scales --edo 12 --fusion-vocabulary expressive \
  --seed 42 --beats 320 --tempo-bpm 100 --pitch-bend-range 12 \
  --out ./outputs/fusion-vocabulary
```

The chart pairs Lydian dominant with C7#11, altered with G7alt,
half-whole diminished with G7b9, Dorian #4 with Cm7, and whole tone with
C7#5. The dominant-to-minor transitions lead from B to C. Select
`scales` for scale runs or `intervallic` for fourths, fifths, diminished
cells, and C/D triad pairs. The `expressive` mode adds groups of 5, 7, and
9 notes, laid-back legato phrasing, and tight sixteenths and sextuplets.

Expressive leads use MIDI pitch-wheel curves for bends, vibrato, and falls.
Use a matching bend range in your instrument if it ignores MIDI pitch-bend
sensitivity messages. A range of 12 semitones enables octave falls. The
default range of 2 gives whole-step falls.

#### Runtime fusion lead form

Pass `--fusion-lead-form lead-form.json` to shape any fusion lead mode
over its backing. The section lengths set the total duration. If you also
pass `--beats`, it must match the sum of the section bars times the meter's
quarter-note beats per bar.

```json
{
  "sections": [
    {"name": "Intro", "bars": 8, "lead_activity": 0},
    {"name": "Head", "bars": 16, "lead_activity": 0.5, "max_notes_per_bar": 3},
    {"name": "Break", "bars": 8, "lead_activity": 0},
    {"name": "Solo", "bars": 24, "lead_activity": 0.75, "max_phrase_bars": 4},
    {"name": "Head reprise", "bars": 16, "lead_activity": 0.5, "max_notes_per_bar": 3},
    {"name": "Outro", "bars": 8, "lead_activity": 0.25, "max_notes_per_bar": 2}
  ]
}
```

```bash
python -m aimusic.app.cli generate --arrangement fusion-prog \
  --harmony fusion-scales --fusion-vocabulary expressive \
  --fusion-lead-form lead-form.json --seed 42 --tempo-bpm 100 \
  --out ./outputs/fusion-balanced
```

`lead_activity` sets the maximum share of bars with a lead entrance
(0 to 1, rounded down). `max_phrase_bars` defaults to 2 consecutive bars.
`min_rest_bars` defaults to 1 between phrases and carries across section
boundaries. `max_notes_per_bar` and `max_sounding_beats_per_bar` can further
limit the number and combined duration of lead notes in active bars.
The run manifest records the section settings and scheduled bar numbers.

Add `--fusion-comping-response` to give the lead more room. The comping
uses shorter, quieter two-note voicings under lead phrases and places
fuller stabs in gaps of at least an eighth note when there is room.
The response uses the chord sounding at the answer.

Set `--fusion-bass-kick locked` to put bass and kick attacks together, or
`--fusion-bass-kick counterpoint` for a sparser kick with melodic offbeat
bass answers. `--fusion-pocket-ms 12` moves both voices 12 ms behind the
grid. A negative value moves them ahead. The offset stays within half a
sixteenth note at the chosen tempo. Setting only the offset selects
locked mode.

#### Developed fusion arrangement

```bash
python -m aimusic.app.cli generate --arrangement fusion-prog \
  --fusion-development --seed 42 --sample-path \
  --fusion-lead-form lead-form.json --out ./outputs/fusion-developed
```

This variant defaults to 118 BPM, bass–kick counterpoint, a 12 ms laid-back
pocket, dynamic drums, and a square-wave lead. It repeats a 16-bar form
with twelve bars of C13#11 and four bars of Fm9, B-flat13, E-flatmaj9#11,
and G7alt. Explicit tempo, pocket, and program settings override the
defaults. Selecting locked bass–kick mode keeps the shared attacks intact.

The bass alternates quieter ghost notes with longer upper-register notes
in lead gaps and anticipates selected downbeats by a sixteenth. The lead
combines short bursts and sustained notes with pitch-wheel swells, and
still follows the runtime lead form. The keyboard moves between upper
structures and quartal shapes over C, and holds selected chords in the
space between lead phrases.

Add `--meter 5/4` to use a 3+2 grouping, with the kick marking the start
of each group and the snare marking its end. The same lead-form file and
chord schedule retain their original bar counts.

Use `--fusion-finale --meter 5/4` for an 81-bar version. The head occupies
bars 1–32, bass and keys have room in bars 33–56, and the closing solo
builds from bar 57. Quiet comping keeps three-note shells. Bar 81 resolves
the last G7alt with a rolled Cmaj9#11 and a crash. A custom lead-form file
can replace the first 80 bars, with one tonic tag appended after its sections.

Add `--fusion-groove-detail` in developed 5/4 fusion to hear the bridge's
four groove labels as separate bass, comping, and cymbal patterns. Straight
eighths and sixteenths subdivide from the beat, while the syncopated labels
place the cymbal pulse on the offbeat or across the inner sixteenths.
Counterpoint keeps the kick anchors of the 3+2 grouping.

#### Odd-meter progressive rock

```bash
python -m aimusic.app.cli generate --arrangement progressive-rock \
  --seed 42 --out ./outputs/progressive-rock
```

This 12-EDO preset generates a 44-bar form (174 quarter-note beats) at 110 BPM
by default. A 7/8 guitar riff alternates with 4/4 choruses and a 5/4 bridge.
The Method A bridge runs across the fixed section lengths and meters. It
chooses key, chord, groove, and melodic head at each native pulse. The guitar,
bass, and organ follow the selected harmony, and the lead uses the selected
melodic heads at the planned entrances. In 7/8, each of the seven
eighth-note pulses is represented separately, and pulses 1, 3, and 5 carry the
2+2+3 accents. The score, MIDI, and RenderPackage preserve the section meters
and bar positions. Use `--tempo-bpm` to change the speed.

For a longer form with a recurring four-bar guitar riff and an E-minor prog-rock
chart, use `--beats 254 --harmony prog-e-minor --prog-rhythm responsive`.
The 64-bar form runs for 2:19 at 110 BPM. Use `--prog-rhythm locked` to keep
bass and kick on the guitar attacks. In `responsive` mode, they retain the
2+2+3 accents and can answer in the remaining space. The guitar, lead, and
organ stay the same with either rhythm setting.

Add `--prog-motif-lead` with `--harmony prog-e-minor` to leave space for the
7/8 guitar riff and use a recurring, chord-tone-led chorus melody.

To steer this form, pass `--sections-file` with the preset's section names and
ranges on its native meter pulse grid. In the 254-quarter-note form the ranges
are 0–28, 28–112, 112–160, 160–220, 220–304, and 304–352.
`--lambda-groove-energy` lets the selected groove and energy arc steer 7/8
riff pickups. `--lambda-target-tension` controls the structural
tension penalty. The performance layer also uses the supplied curves for
motif scoring and expression, even when the two structural weights are zero.

With a motif and section file, `--prog-tension-phrasing` is on by default.
Rising, flat and falling tension favor build, hold and resolve variants.
Use `--no-prog-tension-phrasing` for neutral articulation. The joint solver
can change other parts when these preferences change. For the older fixed-path
phrasing comparison, use `--no-bridge-performance` on both runs.

For local genre prior defaults, put `music-generation-priors.json` beside the
checkout. Map `fusion-prog` and `progressive-rock` to trained bundle directories
relative to that file, or use absolute paths. Run the CLI from an environment
with the optional prior dependencies installed. An explicit `--prior-bundle`
selects a different trained bundle for that run.

Add a `rough_mix_profiles` object to the same file to enable automatic stereo
rough mixes. Map either genre to its headless stereo audio profile, relative
to the defaults file. Install the `audio-vst3` extra for Analog Lab palettes
and make the profile's sampler libraries available to the renderer. For
12-EDO generation, the mix is written to
`audio/<run-id>/stems/rough_mix.wav` under the generation output directory.
Missing headless instruments are replaced per track by the portable synth
and drum kit. The render manifest records the substitutions. On a checkout
without local audio profiles, install `.[audio]` and pass `--rough-mix`
to use the portable stereo profile.
Use `--no-rough-mix` for a MIDI-only generation. Non-12-EDO generations
produce MIDI with the configured prior and skip automatic audio rendering.

In a checkout without a configured prior, the preset can run with GTTM scores
alone. To produce a prog-rock count prior, train with the denominator-aware
grid and load that bundle:

```bash
python -m aimusic.ml.cli train --midi-dir ./corpus --output ./prog-prior \
  --edo 12 --meter 4/4 --meter 5/4 --meter 7/8 \
  --groove-family straight --groove-family syncopated
python -m aimusic.app.cli generate --arrangement progressive-rock \
  --seed 42 --prior-bundle ./prog-prior --out ./outputs/progressive-rock
```

Older bundles lack the corrected 7/8 pulse data and must be retrained for
this preset. Its score duration is in quarter notes, but `beatstates.jsonl`
uses denominator pulses (244 pulses plus the terminal state for this form).

Example with instrument overrides:

```bash
python3 -m aimusic.app.cli generate \
  --beats 8 \
  --meter 4/4 \
  --groove-family straight \
  --track-program bass=34 \
  --track-program comping=5 \
  --track-program lead=88 \
  --drum-track drums \
  --out ./outputs
```

Useful flags:

- `--sample-path` switches from MAP extraction to sampled bridge-path extraction.
- `--drum-density`, `--bass-density`, `--comping-density`, and `--lead-density` control decode density.
- `--edo`, `--pitch-bend-range`, and `--rendering-method` control MIDI rendering behavior.
- MPE export uses per-note pitch bends; MTS export uses a byte-correct bulk tuning dump.
- Built-in audio previews reproduce MPE pitch bends. MTS previews are disabled with an
  actionable message because preview converters cannot guarantee MTS support; audition
  downloaded MTS files with an MTS-compatible synthesizer.
- `--track-program track=program` overrides the General MIDI program for a symbolic track.
- `--drum-track track` forces a symbolic track onto the percussion channel.

Default symbolic-track mappings:

- `bass -> 33`
- `comping -> 4`
- `lead -> 81`
- `drums -> percussion channel`

### 5.2 Export a Saved Score to MIDI

If you already have a serialized `Score` JSON artifact, you can render it directly:

```bash
python3 -m aimusic.app.cli export ./outputs/example_score.json --out ./outputs/example.mid
```

Export with instrument overrides:

```bash
python3 -m aimusic.app.cli export ./outputs/example_score.json \
  --out ./outputs/example.mid \
  --track-program lead=81 \
  --track-program bass=38 \
  --drum-track drums
```

For score-based export, the CLI defaults to `--base-tuning 0` so decoded score pitch heights map correctly into MIDI note space.

### 5.3 Inspect a Run Manifest

```bash
python3 -m aimusic.app.cli inspect ./outputs/example_manifest.json
```

---

## 6. Conceptual Pipeline

The system is organized as a layered generation pipeline.

A typical run follows this sequence:

```text
Configs + vocabularies + priors
-> endpoint plan, Method A or Method B
-> build sparse layered graph of BeatState candidates
-> solve Schrödinger Bridge on that graph
-> sample or MAP a BeatState trajectory
-> decode BeatState trajectory to multi-track symbolic Score
-> render Score to MIDI using aimusic.render
```

---

## 7. Core Representations

### 7.1 EDO Configuration

Pitch classes are represented in `Z_N`, where `N` is the number of equal divisions of the octave.

Pitch heights are represented as integers measured in EDO steps.

Examples:

- `N = 12` for 12-EDO
- `N = 19` for 19-EDO

### 7.2 Beat-Level Structural State

The beat-level structural state is represented using `BeatState`.

A `BeatState` is a compact token-based representation of the musical state at a beat.

It includes:

```text
meter_id
beat_in_bar
boundary_lvl
key_id
chord_id
role_id
head_id
groove_id
```

### 7.3 Score-Level Representation

The score-level representation uses `NoteEvent`.

A `NoteEvent` represents a single note using:

```text
ton
toff
h
v
e
track
```

Where:

- `ton` is the note onset time.
- `toff` is the note offset time.
- `h` is the pitch height.
- `v` is the velocity.
- `e` is the EDO or tuning-related field.
- `track` identifies the musical track or instrument layer.

---
## 8. Repository Organization

The project is organized around the main `aimusic/` package, with tests kept separately under `tests/`. The selected modules below show the main responsibilities and component extension points.

```text
musicGeneration/
├── aimusic/
│   ├── __init__.py
│   ├── app/
│   │   ├── __init__.py
│   │   ├── cli.py
│   │   ├── components.py
│   │   ├── demos.py
│   │   └── main.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── component_types.py
│   │   ├── config.py
│   │   ├── core_types.py
│   │   ├── protocols.py
│   │   ├── rng.py
│   │   └── vocab.py
│   ├── planning/
│   │   ├── __init__.py
│   │   ├── candidates.py
│   │   ├── graph.py
│   │   ├── plans.py
│   │   ├── protocols.py
│   │   └── sb.py
│   ├── scoring/
│   │   ├── __init__.py
│   │   ├── gttm_features.py
│   │   ├── priors.py
│   │   └── rhythm_features.py
│   ├── theory/
│   │   ├── __init__.py
│   │   ├── edo.py
│   │   └── tonal.py
│   └── render/
│       ├── __init__.py
│       ├── adapters.py
│       ├── midi_adapter.py
│       └── midi_render.py
├── tests/
├── requirements.txt
└── readme.md
```

| Package / Module  | Responsibility |
| --- | --- |
| `aimusic/` | Main Python package for the symbolic music generation system. |
| `aimusic.app.cli` | CLI entrypoint with `generate`, `export`, and `inspect` subcommands. |
| `aimusic.app.main` | Application and demo entrypoint for running generation workflows. |
| `aimusic.core.config` | Immutable configuration dataclasses for generation, EDO settings, scoring, and planning. |
| `aimusic.core.core_types` | Canonical shared data types such as `BeatState`, `Layer`, `Edge`, `Score`, and related structures. |
| `aimusic.core.component_types` | Validated candidate/note/instrument values and neutral rendering request/result; old implementation-module imports remain aliases. |
| `aimusic.app.components` | Shared component configuration, construction, call-shape checks and manifest provenance. |
| `aimusic.app.demos` | Application-owned composition of the compatibility bridge demo. |
| `aimusic.render.midi_adapter` | Bound MIDI settings and the neutral score renderer implementation. |
| `aimusic.render.adapters` | Format-neutral artifact validation and atomic publication. |
| `aimusic.core.protocols` | Typed tonal-metric, whole-score decoder, and renderer interfaces. |
| `aimusic.core.vocab` | Token vocabularies for meters, grooves, chords, keys, roles, and other symbolic categories. |
| `aimusic.core.diagnostics` | Run manifests, SB diagnostics, tension curves, and structural diagnostics. |
| `aimusic.core.rng` | Deterministic random-number-generation helpers used by sampling and planning code. |
| `aimusic.theory.edo` | EDO pitch math, pitch-class operations, and microtonal helper functions. |
| `aimusic.theory.tonal` | Tonal-system definitions, chord templates, tonal distances, and harmonic utilities. |
| `aimusic.scoring.gttm_features` | GTTM-inspired feature functions and weighted structural-energy computation. |
| `aimusic.scoring.priors` | Prior model interfaces, including `NullPrior`, placeholder `NeuralPrior`, manifests, and prior scoring utilities. |
| `aimusic.scoring.rhythm_features` | Rhythm-related scoring helpers and compatibility layer over beat-state scoring. |
| `aimusic.planning.candidates` | Candidate proposal and hard-gating logic for valid beat-level states. |
| `aimusic.planning.protocols` | Typed candidate-generator interface with the existing proposal inputs and result/key pair. |
| `aimusic.planning.graph` | Sparse layered-graph construction, layer expansion, edge building, and pruning. |
| `aimusic.planning.plans` | Endpoint generation, section metadata, and orchestration for Method A and Method B workflows. |
| `aimusic.planning.sb` | Schrödinger Bridge solver, bridge extraction, trajectory sampling, and MAP path extraction. |
| `aimusic.decode` | BeatState path to multi-track symbolic Score decoding (drums, bass, comping, lead). |
| `aimusic.render` | Rendering package for converting symbolic scores into output formats such as MIDI. |
| `aimusic.render.midi_render` | MIDI generation and deterministic MIDI file export, kept separate from planning logic. |
| `tests/` | Test suite for validating core math, planning, scoring, routing, and deterministic MIDI behavior. |
| `requirements.txt` | Project dependency list used to install required Python packages. |
| `README.md` | Project overview, setup instructions, architecture notes, and development checklist. |

---

## 9. Implementation Checklist

The current implementation progress is tracked below.

- [x] Define configs and token vocabularies, starting with 12-EDO and then extending to 19-EDO.
- [x] Implement GTTM feature energies and a simple rule-based tonal distance metric.
- [x] Implement candidate generation and sparse graph building with pruning.
- [x] Implement the Schrödinger Bridge solver on sparse edges using the NumPy backend.
- [x] Implement the Method A planning workflow.
- [x] Implement the Method B workflow.
- [x] Implement decoder components for drums, bass, comping, and lead.
- [x] Formalize pluggable tonal metrics, candidate generators, whole-score decoders, and renderers (REQ-10).
- [x] Implement MIDI rendering.
  - [x] 12-EDO direct mapping implemented.
  - [x] 19-EDO MPE rendering and cent-accuracy validation implemented.
  - [x] MTS bulk tuning dump rendering and frequency validation implemented.
- [ ] Add the placeholder `NeuralPrior` seam and artifact contract.
- [ ] Integrate the external neural prior implementation when available.
- [ ] Add section-wise Schrödinger Bridge generation and richer diagnostics.

---

## 10. Notes for Development

When developing this project, remember to:

- Activate the virtual environment before running commands.
- Install dependencies from `requirements.txt`.
- Run tests with `pytest` after making changes.
- Keep new modules responsibility-focused.
- Avoid introducing circular imports.
- Preserve deterministic behavior where possible, especially for sampling and MIDI export.
- Keep EDO logic generic and avoid hard-coding assumptions specific to 12-EDO.


## Method B and natural decoding

```bash
python -m aimusic.app.cli generate --method b --beats 8 --loop-midpoint 4 --meter 4/4 --seed 11 --decoder-style natural --out outputs
```

Method B uses two solves with one shared midpoint distribution. A single-meter loop needs a whole
number of bars in a starting meter. Closing candidates are weighted by opening
preferences so both endpoints use the same legal marginal. For the default arrangement, the midpoint defaults
to half the CLI horizon and may fall inside a bar. Infeasible shared mass fails
with leg context. MAP uses a joint pass. With `--sample-path`, the second leg
continues from the sampled midpoint. The terminal state may differ from the
opening state within the same support. For an exact return use
`MethodBRunConfig(..., endpoint_mode=EndpointMode.SINGLETON)` with
`run_method_b(config, key=RNGKey(11))`. The result and advanced key follow the
section-wise API. Inspect `sb_stats.sections`, `joins` and `path_score` for
endpoint resolutions and the joint log probability.

For **jazz fusion and progressive rock**, add `--method b` to either genre command.
The solver cut follows the meter map and both legs use the same chart and musical form.
Use `--endpoint-mode singleton` for an exact structural return. See the
[genre examples and midpoint units](docs/bridge-performance.md#method-b-in-both-genres).

For the default arrangement, omit charts and explicit sections. The optional
natural decoder uses the existing head vocabulary, phrase patterns, and independent
track keys. Use `--no-humanize` to disable its timing and velocity jitter.
The basic decoder remains the default.
