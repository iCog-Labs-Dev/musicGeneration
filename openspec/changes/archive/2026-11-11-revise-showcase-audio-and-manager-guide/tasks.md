# Tasks

## 1. Shared musical source revision

- [x] 1.1 Add failing semantic tests for an eight-bar 12-EDO/19-EDO pair with matching composition identity, form, rhythm, roles, velocities, logical note IDs, and scale degrees; verify the new assertions fail against source schema `/2` in `tests/test_audio_demo_sources.py`.
- [x] 1.2 Implement the immutable scale-degree score and its 12-EDO and 19-EDO projections, advance the source schema to `/3`, and verify `python -m pytest tests/test_audio_demo_sources.py -q` passes with deterministic bytes and valid tuning controls.
- [x] 1.3 Derive the monophonic 19-EDO reference and its measurement windows from the shared lead progression, preserve flattened-control invariants, and verify `python -m pytest tests/test_audio_demo_sources.py tests/test_audio_showcase_tuning.py -q` passes.
- [x] 1.4 Update `docs/audio-demo-sources.md` to describe source `/3`, the shared scale maps and progression, current note counts/windows, and bounded comparison meaning; verify `python -m pytest tests/test_audio_showcase_docs.py -q` detects no stale `/1` or short-fixture claims.

## 2. Matrix and canonical result explanations

- [x] 2.1 Add failing model and matrix tests requiring every fixed condition to carry bounded `demonstrates` and `included_because` metadata and all controlled conditions to use source `/3`; verify the targeted tests fail before implementation.
- [x] 2.2 Extend canonical condition records and strict validation with the two presentation fields, bump the graph or matrix schema as designed, and verify `python -m pytest tests/test_audio_showcase_model.py tests/test_audio_showcase_matrix.py -q` passes.
- [x] 2.3 Update provenance capture and source validation for the shared composition identity, scale-degree intent, refreshed matrix revision, and complete required-condition mapping; verify `python -m pytest tests/test_audio_showcase_provenance.py tests/test_audio_showcase_matrix.py -q` passes.
- [x] 2.4 Update matrix documentation to distinguish controlled tuning comparisons from refreshed package/import input-route examples, and verify `python -m pytest tests/test_audio_showcase_docs.py -q` passes without adding an unsupported quality claim.

## 3. Project-manager README and archive compatibility

- [x] 3.1 Add failing page tests for the 1,500-word ceiling, absence of inline serialized JSON, prerequisite/SoundFont/FluidSynth explanations, one five-field summary per fixed condition, exact declared links, and hostile-text safety; verify they fail against the v2 projector.
- [x] 3.2 Implement the concise README projection from canonical presentation and result records, retaining deterministic UTF-8, escaping, and relative-link restrictions; verify `python -m pytest tests/test_audio_showcase_pages.py tests/test_audio_showcase_provenance.py -q` passes.
- [x] 3.3 Add archive schema `/3` assembly and verification while pinning the original v1 and v2 projection paths and fixtures; verify `python -m pytest tests/test_audio_showcase_archive.py -q` passes for all supported versions and rejects cross-version projection substitution.
- [x] 3.4 Update archive and operator documentation with the manager-oriented reading flow, rendering prerequisites, SoundFont definition, FluidSynth role, and canonical-record links; verify `python -m pytest tests/test_audio_showcase_docs.py -q` passes.

## 4. Complete refreshed showcase acceptance

- [x] 4.1 Update complete-matrix tests to require source `/3`, the new matrix/archive identity, fresh audio for all fixed conditions, and no payload hash reused from the documented prior acceptance archive; verify `python -m pytest tests/test_audio_showcase.py tests/test_audio_showcase_tuning.py -q` passes with mocked renderers.
- [x] 4.2 Generate a fresh 12-EDO RenderPackage and run the complete native showcase in an external scratch directory with the approved GeneralUser GS v2.0.3 asset pinned to commit `684543d5e5efaef08d02be50dcda8d552478fa60`; verify all positive conditions are admitted, the flattened control is rejected, and `m2a` remains exactly `unavailable/not_installed` when absent.
- [x] 4.3 Independently verify the new ZIP and inspect every declared WAV/link, then update `docs/audio-capability-showcase.md` with the new archive digest, member count, source/output identities, runtime, tuning metrics, and explicit limitations; verify no generated media, SoundFont, logs, cache, credentials, or absolute scratch paths are tracked by git.

## 5. Cross-cutting verification

- [x] 5.1 Run `python -m pytest tests/test_architecture.py tests/test_render_package.py -q` and `python -m unittest discover -s tests -p 'test_*.py'`; verify the symbolic-core and RenderPackage boundaries remain intact and the full suite passes.
- [x] 5.2 Run `flake8 aimusic tests ui.py` and `mypy aimusic tests ui.py`; verify lint and type checking pass without new suppressions.
- [x] 5.3 Run `openspec validate revise-showcase-audio-and-manager-guide --strict`; verify the change and its delta spec pass strict validation before implementation review.
