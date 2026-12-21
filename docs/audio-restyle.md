# Optional restyle stage (M3)

The native M3 restyle path is an optional audio-only stage. It is disabled by
default, paid calls require separate authorization, and its M2A measurements are
bounded fidelity evidence—not aesthetic, mastering, or production-quality claims.

## Prompt provenance

Prompts are local deterministic projections, not LLM output. A prompt record binds
the exact source and analysis SHA-256 identities, chunk id, canonical role, tempo,
meter, optional key/section/tension facts, tuning class, template version, variant,
and final positive and negative text. Missing optional musical facts are written as
`unknown`; they are never inferred. Non-4/4 records include the configured
`no four-on-the-floor pulse` negative constraint. Controlled microtonal records
explicitly require preservation and forbid automatic 12-EDO correction.

The canonical example is
[`tests/fixtures/audio_restyle/prompt.json`](../tests/fixtures/audio_restyle/prompt.json).
`tests.test_audio_restyle_planning` regenerates it from `project_prompt` and checks
exact canonical bytes.

## Structural chunk planning

Chunk plans use integer source frames. Reconciled `bar_table` seconds become frame
boundaries, while each section's `boundary_lvl` is attached to its starting
downbeat. Planning validates the complete timing horizon before any endpoint
admission or other effect. When a stem exceeds the provider frame limit, the plan
chooses the strongest eligible boundary and the longest frame on a tie. Chunk core
ranges are contiguous and cover every source frame exactly once.

Overlap is configured in bars but stored as exact `source_start_frame` and
`source_end_frame` request ranges. Overlap is reduced deterministically when the
provider duration bound would otherwise be exceeded. A source that fits one
request has one chunk and no artificial seam. Reconstruction behavior—including
equal-power joins and sample-byte-identical bypass—is specified separately and is
not implied by creating a plan.

The canonical example is
[`tests/fixtures/audio_restyle/chunk-plan.json`](../tests/fixtures/audio_restyle/chunk-plan.json).
The planning tests regenerate it and require exact canonical bytes.

Invalid, missing, conflicting, non-monotonic, out-of-horizon, or infeasible timing
fails during pure M3 planning. Consequently these inputs cannot reach M3 ledger
creation, endpoint/cache effects, restyle staging or public-root creation. Native
dry rendering and source scoring precede this planning and retain their own
private caches.

## Provider wire contract

The first optional adapter is `stable_audio_a2a` with local contract identity
`stable-audio-2-a2a/2026-12-21`. It allowlists only:

```
POST https://api.stability.ai/v2beta/audio/stable-audio-2/audio-to-audio
```

The multipart body binds `prompt`, source `audio`, `model`, `duration`, `seed`,
`strength`, and `output_format=wav`. `Accept: audio/*` requires direct WAV bytes;
base64 JSON and MP3 are rejected. Live mode alone adds an Authorization bearer
header, read from the dedicated runtime credential source. The credential is not
part of configuration, request/result records, hashes, diagnostics, or examples.

The external field names and route are from the current official
[Stable Audio audio-to-audio reference](https://docs.stability.ai/api-reference/stable-audio-2/audio-to-audio).
Model names, duration/strength bounds, credits, prices, routes, statuses, and
moderation behavior are mutable provider facts. The effective configuration and
each request therefore bind explicit contract and pricing versions; unknown or
out-of-range values fail rather than silently adopting provider defaults.

Provider failures reduce to bounded local classes: invalid request,
authentication, insufficient credits, moderation, payload too large,
unprocessable input, rate limit, server, and transport. Only rate-limit, server,
and transport failures can be retried, and every retry is a separately identified
guarded attempt with a new budget reservation. Error text is bounded and scrubbed
before it can become diagnostic evidence.

Default tests use the in-process deterministic PCM fixture in
`aimusic.audio.restyle_transport`; they contain neither a provider credential nor
provider-generated media. Mock and replay modes require an injected offline
transport and cannot fall through to live HTTP. Live mode requires both a local
credential and explicit paid-call authorization before budget or HTTP effects.

Passing this wire contract and M2A hard floors establishes only attributable,
bounded structural fidelity for that candidate. It does **not** establish
perceptual quality, aesthetics, recognizability, mastering, production readiness,
cross-platform PCM identity, or support for providers other than this adapter.

## Cassette replay and recording custody

Restyle is disabled by default. For explicit offline replay, orchestration
validates the cassette and enters the shared no-record context. The replay
transport forbids any request the cassette does not intercept. The programmatic
boundary calls `validate_cassette(cassette)` and wraps request execution in
`with cassette_context(cassette):`; the native CLI owns this scope.

Use the complete [fixture workspace procedure](audio-restyle-orchestration.md#reproducible-offline-workspace),
which creates its synthetic cassette by recording **mock transport only**:

```bash
python -m tests.audio_restyle_fixture /absolute/new-m3-workspace
PACKAGE=$(cat /absolute/new-m3-workspace/package.txt)
AIMUSIC_AUDIO_BACKEND=native python -m aimusic.app.cli render-audio "$PACKAGE" \
  --profile /absolute/new-m3-workspace/fixture.yaml --restyle-mode replay \
  --restyle-cassette /absolute/new-m3-workspace/synthetic.yaml \
  --no-validate-only --out /absolute/new-m3-workspace/replay
python -m aimusic.audio.restyle_verify /absolute/new-m3-workspace/replay
```

Replay never needs a credential. The shared matcher binds the allowlisted HTTPS
route, method, accepted response, and canonical multipart fields and source bytes.
An unmatched request fails instead of reaching DNS or live HTTP.

The shared recorder suppresses raw VCR logs during cassette entry, execution and
exit, including rejection paths. The pinned VCR version logs response bodies
before its response sanitizer, so persistence filters alone are insufficient.
Context-local filters at the emitting VCR loggers keep payloads away from both
local and root handlers, even at DEBUG. They do not disable application logging
or unrelated VCR work outside that context; nested scopes restore on exceptions.
Use bounded adapter diagnostics and canonical records for troubleshooting instead
of dependency body dumps. The wrapper supports the repository's `record_mode`
and `use_cassette(...)` interface, not arbitrary mutable VCR configuration.

The repository's executable offline procedure (using only a temporary synthetic
cassette) is:

```bash
.venv/bin/python -m unittest tests.test_audio_restyle_cassette.TestRestyleCassette.test_shared_replay_is_semantic_offline_and_secret_free
```

Recording is a separate operator action—not a live-mode side effect. It requires
both `record=True` and `authorize_recording=True`, and its destination must resolve
outside the repository:

The programmatic boundary is `cassette_context(external_path, record=True,
authorize_recording=True, repository_root=...)`. It does not itself authorize
paid requests: those still need live mode, the dedicated credential and the
per-command spending opt-in. No live recording was performed for this change.

Omitting `authorize_recording=True` raises before creating a directory, cassette,
budget reservation, or provider request. Never put a credential in a command,
configuration file, cassette, fixture, receipt, cache, diagnostic, or log.
The refusal path is executable without credentials or network:

```bash
.venv/bin/python -m unittest tests.test_audio_restyle_cassette.TestRestyleCassette.test_recording_requires_authorization_and_external_destination
```

The validator rejects non-regular files, unknown hosts or interactions, secret
patterns, retained authorization/cookie/key headers, unsupported body forms,
malformed YAML, more than 64 interactions, requests over 49 MB, responses over
100 MB, and cassettes over 128 MB. Retain only the minimal sanitized cassette and
its approval record for the acceptance window. Delete external raw captures after
sanitization and validation; do not copy them into the repository. Run
`scan_sensitive_paths` over cassette, fixture, diagnostic, cache, receipt, and log
roots before retaining or publishing any evidence.
