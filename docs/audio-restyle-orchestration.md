# Native M3 orchestration and verification

M3 is opt-in and **native only**. Selecting profile `m3` alone does not enable
restyle. `[audio-restyle]` supplies the optional provider/replay dependencies;
core CLI help remains lazy and default rendering remains offline. See
[configuration](audio-restyle-config.md) and [provider contract](audio-restyle.md).

## Execution boundary

`orchestrator.py` runs render → private source score → prompts/chunks → guarded
attempts → frame-exact reconstruction → candidate score → bounded selection →
one create-only publication group. M3 source scoring covers every submitted
isolated stem, not the diagnostic rough mix. Non-M3 scoring is unchanged.

`restyle_stage.py` revalidates **all** source gates, graphs, admission decisions,
and full-source/chunk bindings before creating an M3 ledger or looking up an M3
cache. It then validates all existing endpoint pointers before invoking a missing
request; corrupt targets cannot trigger repair or unrelated calls. Every actual attempt uses `invoke_source_with_retries`, including the
captured full-source WAV. Source FLOAT32 bytes remain source evidence; provider
PCM16 conversion is explicit in reconstruction records. Direct-12 lead/bass
require notes/rhythm, drums require rhythm, and controlled lead/bass additionally
require measured tuning. No tuning value is fabricated.

A failing role cannot be dropped. Budget exhaustion can publish best-so-far only
when every required role has an admitted candidate. Failed candidates stay
private. Missing authorization, unmatched replay, invalid source evidence,
corrupt caches and final publication races never become a successful receipt.
The bridge rejects enabled restyle before upstream invocation.

## Reproducible offline workspace

From a checkout with development and audio-restyle dependencies installed, choose
a new external workspace. These commands were executed for the acceptance record;
the installed-wheel test also exercises the same CLI modes and verifier:

```bash
python -m tests.audio_restyle_fixture /absolute/new-m3-workspace
PACKAGE=$(cat /absolute/new-m3-workspace/package.txt)
AIMUSIC_AUDIO_BACKEND=native python -m aimusic.app.cli render-audio "$PACKAGE" \
  --profile /absolute/new-m3-workspace/fixture.yaml --restyle-mode mock \
  --no-validate-only --out /absolute/new-m3-workspace/mock
python -m aimusic.audio.restyle_verify /absolute/new-m3-workspace/mock
AIMUSIC_AUDIO_BACKEND=native python -m aimusic.app.cli render-audio "$PACKAGE" \
  --profile /absolute/new-m3-workspace/fixture.yaml --restyle-mode replay \
  --restyle-cassette /absolute/new-m3-workspace/synthetic.yaml \
  --no-validate-only --out /absolute/new-m3-workspace/replay
python -m aimusic.audio.restyle_verify /absolute/new-m3-workspace/replay
```

The fixture utility records **only an in-process mock transport**. It blanks the
credential and forbids socket connections. This is not live cassette recording.
Replay validates that cassette, uses no-record mode and a forbidding transport,
and fails on an unmatched request rather than falling through to HTTP or mock
success. Installed-wheel acceptance runs both CLI modes outside the checkout.

Live remains separately gated by `--restyle-mode live`,
`--allow-paid-restyle`, and the dedicated `STABILITY_API_KEY` environment source.
No key belongs in arguments, YAML, cache identities or receipts. No live/paid
acceptance was run. `--restyle-diagnostics` chooses external private diagnostics;
otherwise the conservative ledger stays under the configured private cache.

## Artifacts and trust limits

- `audio.run.json`: `aimusic.audio-run/2`, exact bounded inventory, mode,
  completion reason, effective M3 configuration and `restyle.json` digests,
  current cache hit/miss counts. Non-M3 receipts retain their previous schema.
- `restyle.json`: `aimusic.audio.restyle-run/1`, source gate, original structure,
  prompts/plans/requests/attempts, candidate reports and reconstruction custody,
  required metric selection, budget snapshot and cache observations/envelopes.
- `restyle/<role>.wav`: selected admitted stems only. Candidate reports and
  explicitly mapped original scoring inputs accompany them. Original `stems/`,
  `render.json`, source targets and source report retain their dry identities.

Endpoint response bodies remain in private memory until their reconstructed
candidate passes scoring and independent cache validation. A failed candidate
retains only a bounded sanitized assessment under `restyle-assessments-v1`, not
endpoint success WAVs. Public cache evidence retains canonical documents and audio digests, not raw
provider response bodies, credentials, cassettes or failed audio. The standalone
verifier validates the declared inventory **before opening paths**, exact bytes,
original source/report bindings, independently rederived material and exact
PCM16 submitted chunks, role-bound admission, candidate metrics, selected audio,
selection, budget totals and cache document identities. It never invokes a
provider or reruns scorer DSP. It does not authenticate provider claims, establish
actual billing, or reconstruct omitted provider response samples. Full private
cache restore additionally checks response audio and reconstruction arithmetic.
Hashes bind evidence; they are not signatures.

Publication uses the existing `publication_group` across root, `stems/` and
`restyle/`. Destinations must be empty. Participants retain rollback ownership
through final input/configuration, inventory and exact-byte checks; unrelated
racing files are never deleted. Replay context exit is checked before publication.

## Bounded domain and remaining integration limits

The delivered fixture is direct-12 monophonic bass/lead, eight seconds at 8 kHz,
with notes and rhythm F1 **1.0** in the identity-transform mock. This is not
provider-quality evidence. Controlled tuning is covered by component tests, not
certified by this direct-12 fixture.

The current stage requires a verified RenderPackage, one supported isolated stem
per role, unambiguous tempo/meter within each chunk, and structural terminal frame
equal to the renderer horizon. The fixture explicitly sets zero release tail;
unrepresented render tails are rejected rather than guessed. Full role/chunk
search must fit `max_candidates`; the shipped one-candidate profile needs an
explicit override for multi-role searches. Interrupted reservations remain
charged; uncertain attempts are not automatically repeated. Warm acceptance uses
the same effective configuration and persistent ledger. A spent ledger may deny
work before endpoint cache lookup; cache presence does not override budget policy.

M2B perceptual ranking, aesthetics, recognizability, mastering, CLAP/FAD, general
polyphonic f0/MPE/MTS, native Windows provider operation and B4 are excluded.
See the [acceptance record](audio-m3-acceptance-2026-12-21.md),
[cache contract](audio-restyle-cache.md),
[ADR-003](decisions/ADR-003-native-audio-with-m2a-bridge.md) and
[admission policy](audio-restyle-admission-budget.md).
