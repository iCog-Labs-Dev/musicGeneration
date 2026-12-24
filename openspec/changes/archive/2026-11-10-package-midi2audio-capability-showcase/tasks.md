# Tasks

## 1. Showcase records and verification core

- [x] 1.1 Add failing tests for strict frozen showcase records, canonical JSON, safe relative references, fixed capability/status vocabulary, unknown-field rejection, finite bounded values, and cross-record identity; verify the focused tests fail before implementation.
- [x] 1.2 Implement `aimusic.showcase/1` records and validation without importing optional DSP/render modules; verify the record tests pass and `python -c "import aimusic.audio.showcase_model"` does not load `numpy`, `soundfile`, or renderer modules.
- [x] 1.3 Add failing archive-verifier tests for digest mismatch, malformed/noncanonical ZIPs, unsafe or colliding names, links/special metadata, missing/extra members, size/count/duration limits, altered member references, invalid WAVs, and unsupported claims; verify each mutation is rejected.
- [x] 1.4 Implement bounded `aimusic.showcase-archive/1` parsing and offline verification with canonical stored-ZIP encoding and exact inventory checks; verify focused synthetic archives pass and all adversarial archive tests fail closed.
- [x] 1.5 Add regression tests proving sealed review archive bytes and verification behavior are unchanged by any shared generic helper extraction; verify the complete review-archive test set passes.

## 2. Readable transparent presentation

- [x] 2.1 Add failing tests for an accessible, script-free, offline index generated solely from a validated showcase record, including labelled players/downloads, capability statuses, hashes, commands, configurations, evidence, and limitations; verify drifted or unsupported claims are rejected.
- [x] 2.2 Implement deterministic index generation with local-only media links, no autoplay/network dependencies, and canonical bytes; verify byte-repeatability and index/record agreement tests pass.
- [x] 2.3 Document the archive layout, trust model, playback guidance, digest verification, evidence meanings, and explicit non-claims in `docs/audio-capability-showcase.md`; verify documentation tests check commands, links, and exclusions.

## 3. Fixed 12-EDO native matrix

- [x] 3.1 Add failing matrix tests for explicit package/SoundFont inputs, input snapshots, fresh private/output locations, no discovery/download, source mutation detection, and no success publication on failure; verify tests fail before generation code exists.
- [x] 3.2 Implement the versioned matrix configurations for all-simple and all-FluidSynth 12-EDO fixture runs with fallback disabled; verify admitted rough mixes identify the requested/effective renderer and asset correctly.
- [x] 3.3 Implement supplied RenderPackage and exact imported-`score.mid` parity runs with expressivization disabled; verify package reconciliation is passed, import reconciliation is not applicable, and both source identities are linked without claiming byte-identical audio.
- [x] 3.4 Implement groove-off, versioned groove-on, and light-cleanup runs; verify expressive MIDI and diff evidence match recomputation and each condition retains its distinct effective configuration.
- [x] 3.5 Select and validate FluidSynth role stems, isolated MIDI, click, and attenuation-only rough mix without copying caches or undeclared outputs; verify drums, bass, comping, lead, click exclusion from the mix, finite samples, alignment, signal floors, and peak ceilings.

## 4. Bounded tuning evidence and claims

- [x] 4.1 Add failing tests for controlled mono 19-EDO, multitrack 19-EDO event evidence, and flattened-control classification, including rejection of MTS, fallback, shared-channel violations, missing targets, altered windows, and false polyphonic-f0 claims.
- [x] 4.2 Implement the controlled reference-19 and multitrack-19 FluidSynth conditions using the supported channel-pitch subset; verify event reconstruction, renderer capabilities, source intent links, and explicit `polyphonic_f0: unmeasured` records.
- [x] 4.3 Implement flattened-wheel control generation against unchanged original 19-EDO targets; verify full measurement coverage, required P95-floor breach, `rejected_control` classification, and exclusion from admitted-render summaries.
- [x] 4.4 Adapt existing objective admission results into showcase evidence without weakening `ReviewBundle` admission rules; verify all implemented common gates are recomputed while rhythm, notes, CLAP, FAD, role recognizability, groove aesthetics, and mastering remain unmeasured or excluded.

## 5. Provenance and optional bridge

- [x] 5.1 Add failing provenance tests for code revision, logical command arguments, effective config, runtime/dependency versions, backend/code identity, tuning route, SoundFont/source/license digests, per-file hashes, and rejection of absolute local paths, credentials, SoundFont bytes, caches, and reviewer data.
- [x] 5.2 Implement allowlisted provenance capture and source/output records with external paths represented by digest-bound semantic variables; verify every human-index link resolves to the same canonical machine record.
- [x] 5.3 Add failing tests for optional `m2a` states: absent, wrong identity, supported and successful, supported then failed, unsafe/unbounded output, and attempted native substitution.
- [x] 5.4 Implement installed-distribution pin checks and RenderPackage-only bridge capture: record actionable `unavailable` when absent/mismatched, include bounded verified output when supported, and fail the build on a supported runtime error; verify with mocks and the optional installed-bridge test.

## 6. Assembly, publication, and CLI

- [x] 6.1 Add failing end-to-end synthetic tests proving generation, admission, selection, index rendering, canonical assembly, independent verification, create-only publication, rollback, and a separately returned whole-archive digest.
- [x] 6.2 Implement the one-shot builder over a fresh private work root with explicit allowlists, preflight budgets, repeated source/asset verification, deterministic ZIP metadata, and verification before publication; verify identical admitted members produce identical archive bytes.
- [x] 6.3 Add lazy top-level generation and verification CLI dispatch plus direct `aimusic.audio` module entry points; verify core help/imports need no audio extras, verification needs no renderer/DSP imports, failures emit no success JSON, and successful stdout is canonical JSON.
- [x] 6.4 Extend installed-wheel tests and operator documentation with POSIX and PowerShell commands using caller-owned absolute prerequisites and fresh destinations; verify the wheel can show help, verify a synthetic archive, and exercise mocked generation without a checkout.

## 7. Native artifact and integration acceptance

- [x] 7.1 Run the focused showcase, review-archive, renderer, tuning, bridge, CLI, architecture, and RenderPackage suites; fix only root causes and verify all required tests pass with optional native/bridge skips reported distinctly.
- [x] 7.2 Run the opt-in pinned FluidSynth lane with the approved local SoundFont and a fresh 12-EDO RenderPackage, generate the actual showcase ZIP, independently verify its digest, and inspect its index/media; retain the ZIP and logs outside git and record only reproducible non-secret evidence in documentation.
- [x] 7.3 If the pinned `m2a` dependency is installed, run and verify its real archive condition; otherwise verify the archive's canonical unavailable record and document that bridge output was not demonstrated.
- [x] 7.4 Run `python -m unittest discover -s tests -p 'test_*.py'`, `flake8 aimusic tests ui.py`, `mypy aimusic tests ui.py`, architecture/render-package tests, `git diff --check`, and strict OpenSpec validation; verify no SoundFonts, WAVs, ZIPs, caches, credentials, model weights, or unrelated local files are staged.

## Workflow follow-up

- Create or update the dedicated Linear implementation issue under MUS-29, preserve the MUS-35 → MUS-36 → MUS-37 → MUS-38 dependency chain, and link the verified completion evidence without marking unrelated backlog work done.
- Keep `harden-windows-audio-and-expand-listening-evidence` paused at 40/45 until native Windows evidence and approved human reviewers are available.
- Archive this change only after implementation review and native artifact verification are complete.
