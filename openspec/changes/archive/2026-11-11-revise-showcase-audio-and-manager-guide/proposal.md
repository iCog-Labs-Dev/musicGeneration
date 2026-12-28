# Proposal

## Why

The current showcase makes reviewers inspect different musical material and large escaped JSON values, so tuning differences and the meaning of each result are harder to understand than necessary. The archive should provide a controlled, audible comparison and a concise project-manager guide while preserving complete machine-readable evidence and bounded claims.

## What Changes

- Refresh every rendered showcase example and its acceptance evidence rather than updating only the tuning files.
- Introduce paired 12-EDO and 19-EDO comparison sources with the same rhythm, form, and scale-degree melody; only the temperament-specific pitch mapping differs.
- Keep the flattened 12-TET negative control derived from the 19-EDO comparison source so it remains a valid calibration counterexample.
- Replace the archive `README.md` with a deterministic project-manager summary capped at 1,500 words (approximately 2–3 rendered pages), without inline JSON dumps.
- Explain prerequisites, SoundFonts, FluidSynth, generation, verification, playback, and claim boundaries in non-specialist language while linking canonical records for technical detail.
- Give every showcase condition a concise explanation of how it was rendered, what it demonstrates, why it is included, its result, and the limits of that result.
- Regenerate and independently verify the complete archive with the approved external SoundFont; update acceptance records and remove stale fixture documentation.
- Preserve prior archive verification compatibility and do not upgrade or rewrite previously sealed archives.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `audio-capability-showcase`: Require musically equivalent 12-EDO/19-EDO comparisons, a bounded project-manager README, transparent per-condition result explanations, and refreshed complete-matrix acceptance evidence.

## Impact

- Source fixtures and condition mapping in `aimusic/audio/demo_sources.py` and `aimusic/audio/showcase_matrix.py`.
- Canonical records and readable projection in `aimusic/audio/showcase_model.py` and `aimusic/audio/showcase_pages.py`.
- Archive versioning and independent verification in `aimusic/audio/showcase_archive.py` if the projection contract requires a new schema version.
- Showcase, tuning, provenance, archive, Markdown-safety, and documentation tests.
- `docs/audio-capability-showcase.md`, `docs/audio-demo-sources.md`, external generated media, and bounded acceptance evidence.
- No symbolic-core dependency changes, embedded SoundFont, paid-service use, or new aesthetic/production-quality claim.
