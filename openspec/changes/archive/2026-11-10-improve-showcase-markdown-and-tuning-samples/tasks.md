# Tasks

## 1. Expand and enforce controlled tuning sources

- [x] 1.1 Add failing source tests for `reference-19` and `multitrack-19` requiring fixed 4/4 timing, at least 8 bars, at least 16 positive-velocity note-on events, in-note evidence windows, and deterministic bytes; verify the focused `tests/test_audio_demo_sources.py` cases fail for the current short fixtures.
- [x] 1.2 Expand both 19-EDO fixtures, derive monophonic windows from note timing, and advance `aimusic.listening-sources` and showcase-matrix revisions; verify focused source tests pass and the 12-EDO fixture remains byte-stable.
- [x] 1.3 Add independent showcase-matrix validation and tests that reject a short or sparse controlled MIDI before rendering, and prove the flattened control preserves all note semantics and absolute timing while changing only declared pitch-wheel values; verify `tests/test_audio_showcase_matrix.py` and tuning-focused tests pass.
- [x] 1.4 Update fixture-coupled tuning, admission, and native integration expectations—including frame counts, window counts, hashes, and duration budgets—without weakening scorer thresholds; verify `tests/test_audio_showcase_tuning.py`, `tests/test_audio_review_admission.py`, and mocked FluidSynth integration tests pass.

## 2. Build the deterministic Markdown guide

- [x] 2.1 Replace HTML-focused showcase-page tests with failing Markdown contract tests covering deterministic UTF-8 bytes, plain-language production/treatment/evidence sections, complete canonical-record coverage, relative links, hostile Markdown text, no inline HTML, no remote resources, and no image/autoplay syntax; verify `tests/test_audio_showcase_pages.py` fails against the current renderer.
- [x] 2.2 Implement the current `README.md` renderer from validated `Showcase` records while isolating the old renderer as a version-1 verification helper; verify page and provenance link-coverage tests pass and no archive-specific claim is sourced from free-form static prose.
- [x] 2.3 Update operator guidance for Markdown playback/download limitations, verification-before-extraction, low-volume listening, treatment interpretation, evidence states, controls, and non-claims; verify `tests/test_audio_showcase_docs.py` asserts the revised `README.md` instructions and rejects stale current-format `index.html` guidance.

## 3. Version and verify the archive contract

- [x] 3.1 Add failing archive tests for `aimusic.showcase-archive/2`, exact `README.md` inventory, HTML rejection, Markdown drift/rebinding rejection, and read-only verification of a canonical version-1 fixture; verify the focused archive suite fails before implementation.
- [x] 3.2 Implement version-aware archive-manifest parsing and projection dispatch, make assembly emit only version 2, reserve the correct projection member per version, and retain all existing count, size, hash, path, WAV, and canonical-ZIP checks; verify `tests/test_audio_showcase_archive.py` passes for valid v1/v2 archives and rejects cross-version member substitution.
- [x] 3.3 Update showcase orchestration and provenance tests for the renamed current projection and revised source/matrix identities; verify `tests/test_audio_showcase.py`, `tests/test_audio_showcase_provenance.py`, and `tests/test_audio_showcase_model.py` pass without changing unrelated blinded-review HTML contracts.

## 4. Integrate and produce bounded acceptance evidence

- [x] 4.1 Run architecture and complete automated gates (`python -m pytest tests/test_architecture.py tests/test_render_package.py -q`, `python -m unittest discover -s tests -p 'test_*.py'`, `flake8 aimusic tests ui.py`, and `mypy aimusic tests ui.py`) and resolve regressions without skips, suppressions, relaxed thresholds, or deleted assertions.
- [x] 4.2 With approved external GeneralUser GS v2.0.3 bytes pinned to commit `684543d5e5efaef08d02be50dcda8d552478fa60`, run the opt-in FluidSynth suite and verify all five tests pass with the expanded controlled material; retain assets and logs outside git.
- [x] 4.3 Generate a fresh version-2 showcase from explicit trusted inputs into a fresh external work root, independently recompute its SHA-256, run offline verification, and inspect that `README.md` links resolve, no HTML is present, both tuning sources meet the 8-bar/16-note floors, all WAVs are finite, and `m2a` is exactly `unavailable/not_installed` with no substitution.
- [x] 4.4 Replace historical current-acceptance values in `docs/audio-capability-showcase.md` with the dated version-2 member count, archive/source digests, runtime identities, and measured tuning metrics while retaining bounded non-claims; verify documentation tests and a second independent archive verification pass.
- [x] 4.5 Audit the final diff and repository status to verify no generated WAV/MIDI/ZIP, SoundFont, license asset, log, cache, credential, local absolute path, weakened Windows restoration task, or MUS-40 scope has entered the change.

## Workflow follow-up

- Sync or archive the completed predecessor `package-midi2audio-capability-showcase` before this additive capability delta so both contracts accumulate under `audio-capability-showcase`.
- Archive this change only after implementation review and the external acceptance evidence are complete.
