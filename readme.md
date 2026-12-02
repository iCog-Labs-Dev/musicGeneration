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

The immediate output format is **MIDI**. Audio rendering is considered a downstream task.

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

- `--method a|b` selects start-to-end Method A or cyclic start-to-middle-to-start Method B.
- `--loop-midpoint N` sets Method B's middle anchor (defaults to half of `--beats`).
- `--section-names intro,theme,solo,return` enables section-wise Method A planning.
- `--prior-mode null|neural` selects algorithmic scoring or an external neural prior.
- `--neural-model-factory module:function` loads an external neural prior implementation.
- `--sample-path` switches from MAP extraction to sampled bridge-path extraction.
- `--drum-density`, `--bass-density`, `--comping-density`, and `--lead-density` control decode density.
- `--decoder-style natural|basic` selects the default groove/tension-driven decoder or the original one-event-per-beat decoder.
- `--no-humanize` disables the random performance humanization layered on top of the tension-driven expression.
- `--swing-ratio R` sets where the swung off-beat falls (0.5 = straight, default 0.64).
- `--edo`, `--pitch-bend-range`, and `--rendering-method` control MIDI rendering behavior.
- `--track-program track=program` overrides the General MIDI program for a symbolic track.
- `--drum-track track` forces a symbolic track onto the percussion channel.

Default symbolic-track mappings:

- `bass -> 33`
- `comping -> 4`
- `lead -> 65` (alto sax; was 81, sawtooth synth lead)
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

### 6.1 EDO Configuration

Pitch classes are represented in `Z_N`, where `N` is the number of equal divisions of the octave.

Pitch heights are represented as integers measured in EDO steps.

Examples:

- `N = 12` for 12-EDO
- `N = 19` for 19-EDO

### 6.2 Beat-Level Structural State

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

`head_id` is the melodic head token π = (δ, κ, ρ) from the spec (notes 7.1 / 8.3):

- **κ (tone type)** is the token's `tone`: `root`, `third`, `fifth`, `seventh`, `extension`,
  `upper_approach`, `lower_approach`, or `rest`.
- **δ** is not stored. Given the beat's chord and key, κ fixes it as the head pitch class
  measured from the region tonic, so `pc(h*) = tonic(k) + δ (mod N)`
  (`aimusic.theory.tonal.head_delta` / `head_pitch_class`).
- **ρ (motion type)** is the token's `motion`: `step`, `leap`, or `repeat` relative to the
  previous head (`none` for rests). The bare labels (ids 0–7, e.g. `third`) are the step
  forms; `third:leap`, `root:repeat`, … are appended after them, so ids 0–7 are unchanged.

Candidate generation only proposes motions the two head pitch classes can realise. Leaps are
offered on strong beats and boundaries, and on weak beats only when no tone can be reached smoothly.

The meter changes only between complete bars, at a phrase boundary. The graph builder counts
bars along each path, so phrase boundaries fall on a 4-bar grid and section boundaries on a
16-bar grid, also across meter changes; a piece, leg or section may end on any bar. The `head_motion` GTTM feature prefers stepwise motion
and gap-fill after a leap. The decoders place each head note to realise its ρ.

### 6.3 Score-Level Representation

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
- `h` is the pitch height in EDO steps. **Exception:** on the `drums` track, `h` holds an
  abstract `DrumVoice` id (`aimusic.core.core_types.DrumVoice`: kick, snare, hats, ride,
  crash, toms) instead of a pitch, because percussion has no EDO pitch. The MIDI renderer
  maps each voice to its General MIDI percussion key (`GM_DRUM_KEYS` in
  `aimusic/render/midi_render.py`) and never applies EDO conversion or pitch bend to drums,
  so decoding stays independent of MIDI details (spec SDS 12.2). Older scores that stored
  GM key numbers (27 and above) directly in `h` still render unchanged, since those values
  cannot collide with the `DrumVoice` ids 0–12.
- `v` is the velocity.
- `e` holds the optional per-note expressive controls (pressure/brightness-like dimensions).
- `track` identifies the musical track or instrument layer.

---
## 8. Repository Organization

The project is organized around the main `aimusic/` package, with tests kept separately under `tests/`. The codebase is grouped by responsibility so that core data structures, theory utilities, scoring logic, planning logic, rendering, and application entrypoints remain independent and easier to maintain.

```text
musicGeneration/
├── aimusic/
│   ├── __init__.py
│   ├── app/
│   │   ├── __init__.py
│   │   └── main.py
│   ├── decode.py
│   ├── decoding/
│   │   ├── __init__.py
│   │   ├── humanize.py
│   │   ├── natural.py
│   │   └── structure.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── core_types.py
│   │   ├── rng.py
│   │   └── vocab.py
│   ├── planning/
│   │   ├── __init__.py
│   │   ├── candidates.py
│   │   ├── graph.py
│   │   ├── plans.py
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
│       └── midi_render.py
├── tests/
├── requirements.txt
└── README.md
```

| Path | Responsibility |
| --- | --- |
| `aimusic/` | Main Python package for the symbolic music generation system. |
| `aimusic.app.main` | Application and demo entrypoint for running generation workflows. |
| `aimusic.core.config` | Immutable configuration dataclasses for generation, EDO settings, scoring, and planning. |
| `aimusic.core.core_types` | Canonical shared data types such as `BeatState`, `Layer`, `Edge`, `Score`, and related structures. |
| `aimusic.core.vocab` | Token vocabularies for meters, grooves, chords, keys, roles, and other symbolic categories. |
| `aimusic.core.rng` | Deterministic random-number-generation helpers used by sampling and planning code. |
| `aimusic.theory.edo` | EDO pitch math, pitch-class operations, and microtonal helper functions. |
| `aimusic.theory.tonal` | Tonal-system definitions, chord templates, tonal distances, and harmonic utilities. |
| `aimusic.scoring.gttm_features` | GTTM-inspired feature functions and weighted structural-energy computation. |
| `aimusic.scoring.priors` | Prior model interfaces, including `NullPrior`, placeholder `NeuralPrior`, manifests, and prior scoring utilities. |
| `aimusic.scoring.rhythm_features` | Rhythm-related scoring helpers and compatibility layer over beat-state scoring. |
| `aimusic.decode` | Decoder entry point (`decode_path`), track generators, and the basic decoder. |
| `aimusic.decoding` | Natural decoder (`natural`), groove grids and tension (`structure`), and performance humanization (`humanize`). |
| `aimusic.planning.candidates` | Candidate proposal and hard-gating logic for valid beat-level states. |
| `aimusic.planning.graph` | Sparse layered-graph construction, layer expansion, edge building, and pruning. |
| `aimusic.planning.plans` | Endpoint generation, section metadata, and orchestration for Method A and cyclic Method B workflows. |
| `aimusic.planning.sb` | Schrödinger Bridge solver, bridge extraction, trajectory sampling, and MAP path extraction. |
| `aimusic.render` | Rendering package for converting symbolic scores into output formats such as MIDI. |
| `aimusic.render.midi_render` | MIDI generation and deterministic MIDI file export, kept separate from planning logic. |
| `tests/` | Test suite for validating core math, planning, scoring, routing, and deterministic MIDI behavior. |
| `requirements.txt` | Project dependency list used to install required Python packages. |
| `README.md` | Project overview, setup instructions, architecture notes, and development checklist. |

---

## 8. Implementation Checklist

The current implementation progress is tracked below.

- [x] Define configs and token vocabularies, starting with 12-EDO and then extending to 19-EDO.
- [x] Implement GTTM feature energies and a simple rule-based tonal distance metric.
- [x] Implement candidate generation and sparse graph building with pruning.
- [x] Implement the Schrödinger Bridge solver on sparse edges using the NumPy backend.
- [x] Implement Method A and cyclic Method B plans.
- [x] Implement decoder components for drums, bass, comping, and lead.
- [x] Implement MIDI rendering.
  - [x] 12-EDO direct mapping implemented.
  - [x] 19-EDO MPE support implemented.
- [x] Add the placeholder `NeuralPrior` seam and artifact contract.
- [x] Provide CLI integration for external neural priors through a model factory.
- [x] Add section-wise Schrödinger Bridge generation and richer diagnostics.

---

## 9. Notes for Development

When developing this project, remember to:

- Activate the virtual environment before running commands.
- Install dependencies from `requirements.txt`.
- Run tests with `pytest` after making changes.
- Keep new modules responsibility-focused.
- Avoid introducing circular imports.
- Preserve deterministic behavior where possible, especially for sampling and MIDI export.
- Keep EDO logic generic and avoid hard-coding assumptions specific to 12-EDO.

---
Core algorithms should be written against a small backend interface, starting with NumPy and preserving the possibility of using JAX later.

## 3. Conceptual Pipeline

The system is organized as a layered pipeline. A typical run executes:

1.  `Configs + vocabularies + priors`
2.  `-> endpoint plan (A or B)`
3.  `-> build sparse layered graph of BeatState candidates`
4.  `-> solve Schrodinger bridge on that graph`
5.  `-> sample or MAP a BeatState trajectory`
6.  `-> decode BeatState trajectory to multi-track symbolic Score`
7.  `-> render Score to MIDI`

## 4. Core Representations

-   **EDO Configuration:** Pitch classes are in Z_N, and pitch heights are integers measured in EDO steps.
-   **Beat-level Structural State (`St`):** A compact, token-based representation of the musical state at a beat: `(meter_id, beat_in_bar, boundary_lvl, key_id, chord_id, role_id, head_id, groove_id)`.
-   **Score-level Representation (`NoteEvent`):** A tuple representing a single note: `(ton, toff, h, v, e, track)`.

## 13. Repository Organization

The implementation now lives under the `aimusic/` package and is grouped by responsibility:

| Package / Module                     | Responsibility                                               |
| ------------------------------------ | ------------------------------------------------------------ |
| `aimusic.core.config`                | Immutable configuration dataclasses.                         |
| `aimusic.core.core_types`            | Canonical shared types such as `BeatState`, `Layer`, `Edge`, and `Score`. |
| `aimusic.core.vocab`                 | Token vocabularies for meters, grooves, chords, keys, and roles. |
| `aimusic.core.rng`                   | Deterministic RNG helpers for pure sampling code.            |
| `aimusic.theory.edo`                 | EDO pitch math and rendering helpers.                        |
| `aimusic.theory.tonal`               | Tonal system definition, chord templates, tonal distances.   |
| `aimusic.scoring.gttm_features`      | Feature functions and weighted energy computation.           |
| `aimusic.scoring.priors`             | `NullPrior`, placeholder `NeuralPrior`, manifests, and prior scoring helpers. |
| `aimusic.scoring.rhythm_features`    | Compatibility facade over the GTTM beat-state scoring layer. |
| `aimusic.planning.candidates`        | Hard gating and candidate proposal functions.                |
| `aimusic.planning.graph`             | Layer expansion, sparse edge building, pruning.              |
| `aimusic.planning.plans`             | Endpoint generation, section metadata, and Method A/Method B orchestration. |
| `aimusic.planning.sb`                | Schrödinger bridge solver, bridge extraction, sampling, and MAP path extraction. |
| `aimusic.decode`                     | BeatState path to multi-track symbolic Score decoding.       |
| `aimusic.app.main`                   | Application / demo entrypoints.                              |

The test suite lives under `tests/` and imports the packaged modules directly.

## 17. Implementation Checklist (Practical)

A recommended implementation order:

1.  Define configs and token vocabularies (12-EDO first, then 19-EDO).
2.  Implement GTTM feature energies and tonal distance metric (simple, rule-based).
3.  Implement candidate generation and sparse graph builder with pruning.
4.  Implement SB solver on sparse edges (NumPy backend).
5.  Implement Method A plan, then Method B.
6.  Implement decoder (drums, bass, comping, lead) and MIDI rendering.
7.  Add the placeholder `NeuralPrior` seam and artifact contract.
8.  Integrate the external neural prior implementation when it is available.
9.  Add section-wise SB and richer diagnostics.
