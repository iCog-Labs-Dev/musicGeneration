# Native M3 offline acceptance — 2026-12-21

Scope: `complete-midi2audio-one-restyle-endpoint`, native orchestration tasks
10.1 and 10.4–10.7, and offline acceptance tasks 11.1–11.5. Existing configuration,
provider, reconstruction, admission, cache, CLI and bridge work is integrated,
not replaced. This integration did not edit OpenSpec checkboxes. No commit, archive, Linear
update, organization PR, real-credential use or live/paid request was performed.

**Status:** offline acceptance passed on this host. This does not establish live
provider quality. The sole quality claim is `bounded_fidelity_admission_only`.

## Delivered boundary and resolved integration defects

- Native order is dry render → private source score → complete prompt/chunk
  planning and admission → guarded attempts → reconstruction → candidate score
  → per-role selection → create-only publication. Source, plan, admission and
  initial-budget denials create no M3 ledger, endpoint cache, restyle staging or
  public output. Existing native dry caches are separate.
- Every actual attempt uses `invoke_source_with_retries` with the exact retained
  full-source WAV and submitted PCM16 chunk. Native FLOAT32 is explicitly converted;
  it is not falsely labeled as provider PCM16.
- All existing endpoint pointers are validated before any missing endpoint is
  invoked. A missing earlier entry cannot conceal a corrupt later target or
  authorize an unrelated provider call. Missing/corrupt referenced targets fail
  without repair.
- Fresh responses remain provisional until reconstructed candidate admission.
  Failed candidates retain bounded digest-only assessments, not successful endpoint
  WAVs or published audio. Completed attempts survive a denied next reservation;
  adapter/cache/receipt failures use the same sanitized categorical diagnostic.
- Selection uses actual required per-domain metrics, then conservatively rounded
  reserved cost and identity. It does not fabricate tuning. Every required role
  must have an admitted result, including budget-limited success.
- Replay uses validated synthetic cassettes with no-record interception and a
  transport that forbids unmatched requests. There is no live or mock fallback.
  The shared recorder suppresses dependency body logs before sanitization can
  reject a response. Context-local source-logger filters preserve application
  logging and unrelated contexts; nested scopes restore on exceptional exit.
- The standalone verifier checks source-derived material and exact chunks, original
  role/tuning requirements, closed restyle inventory, attempt/reservation and ledger
  bindings, reports, selection and semantic cache observations. Tests include
  consistently resealed inventories and cross-role request substitutions.
- Root, dry `stems/` and selected `restyle/` participate in the existing publication
  group. Exact-byte and final inventory checks retain rollback ownership; unrelated
  racing files are preserved. This is exception-transactional, **not** crash-atomic
  multi-file visibility.

## Measured fixture, not provider-quality evidence

The asset-free fixture is eight seconds at 8 kHz, with separate monophonic
12-EDO bass and lead. The chunked mock test makes four guarded attempts over two
chunks per role. The documented mock/replay procedure uses one eight-second
chunk per role to satisfy the replay wire-duration contract.

Both documented modes produced `notes_f1 = 1.0` and `rhythm_f = 1.0` for both
roles, against configured floors of **0.70** and **0.85**, respectively. Selection
contains exactly those required metrics; tuning is not claimed for this direct-12
fixture. Controlled-tuning admission and unchanged **15-cent p95** floors have
component/adversarial coverage, not a live-provider certification.

Each documented mode retains two attempts and **200,000 micro-USD** of synthetic
reserved estimates under an eight-call / 1,000,000-micro-USD limit. These are local
accounting fixtures, not actual billing or a claim about current provider prices.
Warm mock execution reused endpoint/candidate evidence without new calls.

## Verification results

Environment: macOS 27.2.1 arm64, Python 3.14.10. Commands use the checkout's
`.venv/bin/python`. All M3 integration runs forbid socket connections and blank
`STABILITY_API_KEY`.

| Check | Exact command or procedure | Result |
|---|---|---|
| M3 + architecture + RenderPackage | `.venv/bin/python -m pytest tests/test_audio_restyle_*.py tests/test_architecture.py tests/test_render_package.py -q` | 223 passed, 540 subtests passed in 146.07 s |
| Full suite | `.venv/bin/python -m unittest discover -s tests -p 'test_*.py'` | 2,110 tests in 985.150 s; OK (64 skipped) |
| Lint | `.venv/bin/python -m flake8 aimusic tests ui.py` | Passed, no diagnostics |
| Types | `.venv/bin/python -m mypy aimusic tests ui.py` | Passed: 412 source files; two existing untyped-body notes |
| Packaging | `.venv/bin/python -m pip wheel --no-deps --no-build-isolation --no-index --wheel-dir "$RELEASE/dist" "$RELEASE/source"` (isolated copy of `aimusic/`, `pyproject.toml`, `readme.md`) | Built `aimusic-0.1.0-py3-none-any.whl`, 842,976 bytes; SHA-256 `a794e4631d38473a1b2578a1a89d7d377f83636dae37ab9241056d7d3f5d43de` |
| Documented CLI procedures | Executed the fixture-workspace shell blocks from [orchestration](audio-restyle-orchestration.md#reproducible-offline-workspace) and [restyle](audio-restyle.md#cassette-replay-and-recording-custody) in separate new external workspaces, with socket/DNS calls forbidden and DEBUG logging enabled | Both exited 0 after the logging fix; mock/replay receipts independently verified |
| Secret scan | `scan_sensitive_paths` over `tests/fixtures/audio_restyle`, both generated documentation workspaces (including cassettes, caches, ledgers and receipts), both execution logs, build log and final suite logs | 0 findings across 523 files, including final M3 and full-suite logs |
| OpenSpec | `openspec validate complete-midi2audio-one-restyle-endpoint --strict --no-interactive` | Valid |
| Whitespace | `git diff --check` | Passed |
| Local documentation links | Resolve relative Markdown paths and anchors in updated M3 docs | 88 links in 13 documents; 0 failures |

The installed-wheel lane is part of the M3 suite. It builds/installs without an
index and executes native mock/replay CLI and the verifier outside the checkout,
with no bridge, paid key, FluidSynth, GPU or socket access. The wheel verifier
runs with scorer production patched to fail if invoked.

Earlier verification exposed cache-order sensitivity, lost retry history on
budget exhaustion, adapter/cache diagnostic drift, stale replay documentation,
and a rejected synthetic secret logged before VCR response sanitization.
They were fixed rather than excluded from acceptance. Only final reruns count
in the table above.

## Exact integration file map

- Native/publication integration: `aimusic/audio/orchestrator.py`,
  `aimusic/audio/scoring/stage.py`, `aimusic/audio/restyle_stage.py`,
  `aimusic/audio/restyle_planning.py`, `aimusic/audio/restyle_receipt.py`.
- Custody and verification: `aimusic/audio/restyle_index.py`,
  `aimusic/audio/restyle_verify.py`, `aimusic/audio/restyle_run_source.py`,
  `aimusic/audio/restyle_run_cache.py`.
- Replay and categorical attempt records: `aimusic/audio/restyle_offline.py`,
  `aimusic/audio/restyle_transport.py`, `aimusic/audio/restyle/stable_audio.py`,
  `aimusic/audio/restyle_cassette.py`.
- Acceptance: `tests/test_audio_restyle_orchestration.py`,
  `tests/test_audio_restyle_install.py`, `tests/audio_restyle_fixture.py`,
  `tests/test_audio_restyle_cassette.py`.
- Documentation: this record; `audio-restyle-orchestration.md`, `audio-restyle.md`,
  `audio-restyle-config.md`, `audio-restyle-admission-budget.md`,
  `audio-restyle-cache.md`, `audio-publication-safety.md`, `audio-roadmap.md`,
  `audio-stages.md`, `audio-next-steps.md`, `audio-pipeline.md`, `audio-testing.md`,
  and `decisions/ADR-003-native-audio-with-m2a-bridge.md` (all under `docs/`).

The working tree also contains pre-existing task 1–9 and CLI/bridge changes.
This map does not attribute those concurrent changes to this completion slice.

## Limits and follow-up

- One verified RenderPackage and one supported isolated stem per role; required
  roles are never silently dropped. Ambiguous tempo/meter and unrepresented render
  tails are rejected. The fixture explicitly disables release tail.
- The shipped one-candidate profile needs an explicit search-bound override for
  multi-role input. Interrupted reservations remain charged; uncertain calls are
  not automatically repeated. Warm acceptance uses the same effective configuration
  and ledger; a spent ledger can deny work before endpoint cache lookup.
- Public verification establishes internally consistent evidence and exact bytes,
  not provider authenticity, actual billing or omitted response-sample arithmetic.
  Complete private cache restoration also checks response audio and reconstruction.
- No M2B perceptual ranking, scalar/aesthetic score, recognizability, mastering,
  production-quality, CLAP/FAD, general polyphonic f0/MPE/MTS, native Windows paid
  endpoint operation, or B4 acceptance is claimed.
- Live acceptance needs separate user authorization, credentials, budget and
  evidence/recording decisions. It is not required for this offline record.
  Release reconciliation and archive remain explicit follow-up actions.
