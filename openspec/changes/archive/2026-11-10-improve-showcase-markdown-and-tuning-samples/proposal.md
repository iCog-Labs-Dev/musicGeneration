# Proposal

## Why

The capability-showcase ZIP currently relies on an HTML index and uses short tuning fixtures that do not give reviewers enough musical context to understand the demonstrated treatment. A portable, plain-text guide and longer controlled examples will make the same bounded evidence easier to inspect without turning it into an unsupported quality claim.

## What Changes

- **BREAKING**: New showcase archives replace `index.html` with one canonical `README.md`; no HTML member is emitted.
- Expand the Markdown projection into a user-friendly guide that explains, in accessible language, how sources are produced, which transformations and rendering paths are applied, how evidence and controls should be interpreted, and which conclusions remain unsupported.
- Keep the Markdown projection deterministic, offline, relative-link-only, and verifiably consistent with canonical machine-readable records.
- Expand the controlled `reference-19`, `multitrack-19`, and derived flattened-control musical material so each source spans at least 8 bars and contains at least 16 note-on events. The click track and other already-sufficient fixtures are outside this expansion.
- Preserve GeneralUser GS v2.0.3 at commit `684543d5e5efaef08d02be50dcda8d552478fa60` as the approved acceptance SoundFont and preserve `m2a` as `unavailable/not_installed`; do not substitute a native result.
- Regenerate bounded acceptance evidence and independently verify the revised archive without committing generated media, archives, assets, logs, caches, or credentials.

## Capabilities

### New Capabilities

- `audio-capability-showcase`: Defines the portable Markdown guide and minimum descriptive scope for controlled tuning examples in the capability-showcase archive.

### Modified Capabilities

None. The project has no archived main capability specs yet; this delta extends the same `audio-capability-showcase` path established by the completed predecessor change.

## Impact

- Archive presentation and verification: `aimusic/audio/showcase_pages.py`, `aimusic/audio/showcase_archive.py`, and related model/provenance code if schema versioning requires it.
- Controlled source generation and evidence windows: `aimusic/audio/demo_sources.py`, tuning matrix/admission integration, and duration/frame assumptions.
- Tests covering Markdown projection, archive inventory and mutation rejection, source duration/note counts, tuning evidence, and real opt-in FluidSynth integration.
- Operator documentation and acceptance records in `docs/audio-capability-showcase.md`.
- New archives and their hashes are incompatible with the prior exact inventory; backward verification of already-published version-1 archives must remain explicit rather than silently reinterpreting them.
