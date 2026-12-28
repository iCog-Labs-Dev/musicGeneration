# Design

## Context

See `proposal.md` for motivation and `specs/audio-capability-showcase/spec.md` for required behavior. The native orchestrator already validates RenderPackages and imported MIDI, applies deterministic groove transformations, selects per-role renderers, emits isolated MIDI/WAV stems plus click and attenuation-only rough mix, and records source/config/runtime/backend/asset identities. Existing demo sources cover 12-EDO, controlled monophonic 19-EDO, and multitrack 19-EDO. Objective review admission can recompute source, event, routing, cache, signal, and controlled-tuning evidence.

The review archive is deliberately reviewer-safe and blinded. Its fixed 14-exposure schema omits private provenance, so it cannot serve as a transparent engineering showcase. The optional `m2a` bridge is RenderPackage-only and pinned, but its output inventory is backend-defined. FluidSynth and SoundFonts remain separately installed local prerequisites; no repository artifact may redistribute them.

## Goals / Non-Goals

**Goals:**

- Build one bounded archive whose records and readable index trace each included sound to verified source, configuration, runtime, backend, asset identity, and evidence.
- Demonstrate all declared implemented paths with a fixed matrix rather than environment-dependent discovery.
- Make archive verification lightweight, offline, and independent of synthesizer availability.
- Reuse established canonical-record, bounded-read, WAV-validation, and create-only publication patterns without weakening the review archive.

**Non-Goals:**

- General-purpose export of arbitrary audio runs or directories.
- A new review, blind assignment, quality benchmark, or production-readiness certificate.
- New synthesis, tuning, scoring, restyle, mastering, or endpoint functionality.
- Packaging external assets, caches, credentials, local absolute paths, or reviewer data.
- Completing or replacing the paused native-Windows and human-review evidence tasks.

## Decisions

### 1. Use a dedicated transparent showcase schema

Add a separate `aimusic.showcase/1` graph and `aimusic.showcase-archive/1` manifest rather than extending `aimusic.review-*`. The root record owns ordered capability declarations, source/render records, selected media, evidence, limitations, and bridge status. Every reference carries a safe relative path, byte size, and SHA-256 digest. The readable `index.html` is generated solely from the validated root record and is itself hash-bound.

Alternative: reuse the review bundle and unblind it. Rejected because review projection intentionally strips provenance, has fixed panels, carries reviewer-specific concepts, and must remain privacy-safe.

### 2. Generate a fixed native matrix

The builder accepts a retained 12-EDO RenderPackage and approved SoundFont, snapshots both identities, then uses fixed versioned sources/configurations:

| Condition | Source/input | Renderer and transformation | Packaged media |
|---|---|---|---|
| `simple-12` | fixture-12 imported MIDI | all roles forced to simple; no fallback | rough mix |
| `fluidsynth-12` | fixture-12 imported MIDI | all roles forced to FluidSynth; no fallback | rough mix, role stems, click |
| `package-12` | supplied RenderPackage | FluidSynth; expressivization off | rough mix |
| `imported-12` | exact package `score.mid` | FluidSynth; expressivization off | rough mix |
| `groove-off` | fixture-12 | FluidSynth; expressivization off | rough mix |
| `groove-on` | fixture-12 | versioned nonempty groove spec | rough mix and expressive MIDI diff |
| `light-cleanup` | fixture-12 | same groove spec plus light cleanup | rough mix and expressive MIDI diff |
| `reference-19` | controlled reference | FluidSynth channel-pitch | mono WAV and tuning report |
| `multitrack-19` | bounded multitrack fixture | FluidSynth channel-pitch | rough mix |
| `flattened-12-control` | reference with wheels zeroed | FluidSynth direct rendering against original targets | rejected mono WAV and tuning report |

Duplicate conditions may reference the same admitted bytes only when their records explicitly share one immutable render identity; otherwise each condition has its own run. The matrix records that multitrack event integrity is admitted while polyphonic f0 is unmeasured. Required runs disable renderer fallback.

Alternative: copy the existing 14-exposure review matrix. Rejected because it has no simple-renderer or light-cleanup condition and presents duplicate listening exposures rather than a capability inventory.

### 3. Treat `m2a` as optional declared coverage

Probe only the installed distribution metadata and importable pinned bridge; never install or download it. If the supported pinned identity is present, run it through the existing RenderPackage-only bridge into a private directory, validate a bounded regular-file inventory, and package its outputs and environment identity. If absent or mismatched, emit canonical `unavailable` status with the install hint and expected pin. Runtime failure after an accepted probe fails the build rather than being relabelled unavailable.

Alternative: require `m2a` for every archive. Rejected because it is an optional extra and a complete native showcase must remain buildable without it.

### 4. Separate generation, admission, selection, and assembly

The command performs four fail-closed phases in a fresh private work root:

1. snapshot and validate explicit inputs;
2. generate each fixed condition with the real orchestrator or bridge;
3. read outputs back through objective admission and construct immutable records;
4. select only declared source/evidence/media files and assemble the archive.

No source tree walk determines archive membership. Residue from a failed private build is diagnostic only and cannot be resumed as success. Publication occurs only after a complete in-memory archive has passed the independent verifier.

Alternative: ZIP existing output directories directly. Rejected because caches, unbounded backend files, private paths, stale artifacts, and unverified claims could leak into the deliverable.

### 5. Reuse primitives, not the sealed-review wire format

Factor or reuse canonical JSON, safe relative-path validation, bounded regular-file reads, deterministic stored-ZIP emission, WAV container checks, and create-only single-file publication. Keep showcase limits distinct and tight enough for the declared matrix. The verifier checks the whole-archive digest before parsing, canonical ZIP metadata/order, exact root graph and member inventory, generated index bytes, WAV bounds, capability vocabulary, and cross-record links.

Archive determinism means identical admitted member bytes produce identical ZIP bytes: member order, timestamps, permissions, compression method, and JSON encoding are canonical. Native PCM repeatability remains scoped to the same pinned runtime. Wall-clock fields and machine-local absolute paths are excluded from semantic showcase records and selected members; they are not rewritten to fabricate equality.

Alternative: import and call private helpers from `review_archive.py`. Rejected where those helpers encode reviewer-specific members or limits; shared generic behavior may be extracted with regression tests for the existing archive.

### 6. Generate the readable index from canonical records

The index lists each capability, player/download, source kind, transformation, backend/runtime/asset identity, evidence status, exact logical command, effective configuration, hashes, and limitations. Logical commands preserve subcommand and option values while external absolute paths are represented by documented variables bound to recorded digests. There is no JavaScript, network dependency, autoplay, or unsupported metric interpretation.

Alternative: hand-maintain Markdown/HTML. Rejected because it can drift from the machine-readable inventory and make claims the verifier cannot validate.

### 7. Expose lazy optional-audio commands

Provide generation and verification entry points under `aimusic.audio`, and add top-level CLI dispatch only through `importlib`, matching current audio quarantine. Generation requires `[audio-render]`; verification uses only the standard library and shared dependency-free record/ZIP validation code. The CLI prints canonical success JSON containing the output path and archive digest; failures return nonzero and print no success record.

Alternative: add a standalone script outside the package. Rejected because installed-wheel users need the same supported command and lazy dependency boundary as other audio workflows.

## Risks / Trade-offs

- **[Archive size exceeds current review limits]** → Define showcase-specific count/byte/duration ceilings, package only capability-relevant media/evidence, and preflight before loading payloads.
- **[Simple and FluidSynth outputs differ across platforms]** → Record exact runtime/code/asset identities and claim canonical assembly, not cross-platform PCM identity.
- **[Optional bridge output shape changes]** → Bind support to the pinned distribution identity, enforce a bounded complete inventory, and fail an attempted supported run on unexpected output.
- **[Existing admission assumes one renderer per run]** → Use uniform renderer routing for matrix runs and add a showcase adapter over admitted records; do not weaken review admission.
- **[Flattened audio could be mistaken for valid tuning]** → Give it a distinct rejected-control status and require the unchanged original targets plus a passing negative-control gate.
- **[Shared archive refactoring regresses sealed review safety]** → Prefer additive generic helpers; retain all review archive tests and add byte-level compatibility coverage before moving existing code.
- **[Provenance leaks local information]** → Allowlist fields, replace external path arguments with semantic variables, and scan records/index for prohibited absolute paths and credentials before assembly.

## Migration Plan

1. Add schemas, independent verifier, and synthetic archive tests without changing existing review behavior.
2. Add native matrix generation/admission and optional bridge handling behind a new lazy CLI path.
3. Add installed-wheel and real FluidSynth opt-in acceptance, then document the exact operator workflow and limitations.
4. Roll back by removing the new command/modules/docs; no persistent format, existing archive, or RenderPackage migration is required.
