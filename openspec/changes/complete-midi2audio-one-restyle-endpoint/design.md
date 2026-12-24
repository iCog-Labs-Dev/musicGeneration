# Design

## Context

See `proposal.md` for motivation and
`specs/audio-restyle-orchestration/spec.md` for normative behavior.

The native orchestrator currently renders, optionally scores the dry result, and
publishes one transaction. It declares prompt and restyle stage names but does
not execute them. `endpoint_admission.py` already provides the mandatory pure
material decision and guarded admission → budget → callback ordering. Existing
M2A code provides canonical targets/reports, hard-floor admission, independent
validation, stage-owned cache identities, and exact-byte publication checks.

Restyle/search/budget YAML is presently aspirational raw data. There is no native
provider protocol, prompt or chunk model, persistent budget record, candidate
graph, or endpoint cache. The pinned external bridge contains useful reference
code but bypasses current native admission/custody rules, silently substitutes a
mock, uses process-random names, and relies on obsolete scoring. ADR-003 makes the
native path the product source of truth; ADR-010 requires every endpoint to use
the central guarded seam.

The selected Stability boundary is the current Stable Audio audio-to-audio API,
not text-only generation: a multipart HTTPS POST carries source audio and prompt,
and the adapter requests direct WAV bytes. Provider limits, model names, credits,
and error behavior can change, so all accepted values and price estimates are
versioned configuration/provenance rather than timeless product constants.

## Goals / Non-Goals

**Goals:**

- Make one native provider path reviewable end to end under mock, sanitized
  replay, and separately authorized live modes.
- Reuse existing source scoring, microtonal admission, budget, cache,
  publication, and verification invariants instead of creating provider-local
  exceptions.
- Produce deterministic prompts, structural chunks, candidate identities,
  hard-floor reports, bounded selection, and independently verifiable receipts.
- Preserve exact failure ordering so denied material or invalid evidence cannot
  spend money, disclose audio, seed a cache, or publish artifacts.

**Non-Goals:**

- Perceptual or aesthetic ranking, CLAP/FAD, scalar aggregation, human-free claims
  of musical quality, mastering, or production readiness.
- More than one live provider, provider failover, asynchronous distributed jobs,
  general MPE/MTS/polyphonic-f0 support, or native Windows provider certification.
- B4 feedback into symbolic planning, changes to the showcase contract, or
  permanent compatibility with the pinned bridge M3 implementation.

## Decisions

### 1. Port the behavior natively behind immutable contracts

Create responsibility-focused native modules under `aimusic.audio` for prompt
records, structural chunk plans, provider request/result records, bounded search,
selection, and restyle-stage evidence. Provider adapters live under
`aimusic.audio.restyle` and must call the guarded admission seam on every path.
Frozen records and pure planning/selection functions precede orchestrator wiring.

The bridge remains a reference and is rejected when restyle is enabled. Copying
its implementation or adding a submodule was rejected because its fallback,
scoring, naming, chunking, and custody behavior conflict with current contracts.

### 2. Add a narrow optional provider extra

Add an optional `audio-restyle` extra layered on `[audio]`, containing a pinned
compatible HTTPX range and VCR.py range. HTTPX supplies injectable sync transport
for live and mock paths; current VCR.py supports HTTPX transport interception.
No broad bridge dependency, librosa, SciPy, Torch, Music21, or Tenacity enters the
native runtime. Retry scheduling remains a small deterministic policy so budget
reservation and attempt identity cannot be hidden inside a client decorator.

Direct VCR.py use is preferred over a pytest plugin: production replay and tests
share one cassette validator, explicit record mode, matcher set, and sanitizer.
VCR.py filtering removes authorization and configured secret fields before
persistence; an additional repository validator rejects unexpected hosts,
headers, bodies, and secret-shaped values.

### 3. Make execution mode a closed state machine

Typed effective configuration admits exactly `mock`, `replay`, or `live` when
restyle is enabled. Mock injects an in-process transport. Replay uses a supplied,
validated cassette in no-record/no-network mode. Live requires all of:

1. explicit live mode;
2. a credential supplied through a dedicated environment variable;
3. a per-command `--allow-paid-restyle` authorization;
4. a finite declared provider/model credit and USD estimate identity.

Cassette recording is a fourth operator action layered on live mode, guarded by
an additional explicit recording switch and external destination. It is never a
shipped profile or CI mode. Secrets are read only at invocation and never enter
effective config, hashes, logs, caches, exceptions, receipts, or publications.
Missing prerequisites are errors; there is no mock fallback.

### 4. Pin and validate the Stable Audio A2A wire contract

The first adapter allowlists the configured Stability host and the versioned
Stable Audio audio-to-audio route. It sends multipart source WAV, bounded prompt,
model, duration, seed, strength, and WAV output selection; authorization is a
Bearer header and `Accept` requests direct audio bytes. Configuration must fit
both local bounds and the selected provider contract.

The adapter streams into a bounded private file, validates status/content type,
then uses the existing WAV reader and exact digest capture. JSON provider errors
are reduced to bounded canonical classes: invalid request, authentication,
insufficient credits, moderation, payload too large, unprocessable input, rate
limit, and server failure. Only declared rate-limit/server/transport failures are
retryable. Response text is size-limited and sanitized before diagnostics.

Using provider-returned base64 JSON was rejected because it expands payloads and
increases secret/error parsing surface. Accepting MP3 was rejected for M3 because
lossy decode and decoder identity would complicate deterministic M2A evidence.

### 5. Preserve source admission, then score each transformed candidate

The native stage order becomes:

1. analyze / expressivize / render;
2. run the existing compatible M2A source gate privately;
3. derive canonical prompts and chunk plans;
4. classify material and obtain endpoint-admission decisions;
5. schedule guarded candidate attempts under budget;
6. reconstruct and score each returned candidate against the original targets;
7. select admitted candidates;
8. verify and atomically publish the full run.

The source gate avoids spending on an already invalid baseline. Candidate scoring
uses the same producer and independent validator but distinct request/cache
identities. Controlled microtonal input binds its original tone windows through
provider admission and post-restyle tuning evaluation. Unsupported roles/domains
fail rather than silently dropping a required metric.

Changing the existing `scoring` stage into an aesthetic objective was rejected.
M2A remains a hard fidelity gate; M2B remains separate.

### 6. Build prompts without an LLM

A versioned local template projects trusted tempo, meter, key, section, role,
tension, and tuning facts into bounded positive and negative prompt fields.
Unknown optional facts are represented explicitly, not hallucinated. Non-4/4
chunks include the actual meter and the configured negative four-on-the-floor
phrase. Prompt variants come from an allowlisted finite template expansion, not
from a network model.

Prompt identities include source/analysis identities, exact facts, template
version, variant index, and canonical text. This makes prompt generation cheap,
offline, cacheable, and independently reproducible.

### 7. Plan chunks in frames from structural bar timing

Chunk planning consumes verified bar boundaries plus `boundary_lvl`. It chooses
the longest provider-valid ranges, preferring the strongest eligible boundary
at a downbeat, with deterministic earliest-position tie-breaking. Overlap is
configured in bars but resolved to exact source-frame intervals. The final plan
must cover each source frame in order and remain within local/provider duration,
count, and overlap bounds.

Returned chunks must use the requested WAV contract. Reconstruction trims any
declared provider duration tolerance, applies an equal-power overlap only where
two transformed chunks meet, and records each operation. A one-chunk role has no
seam. An explicitly bypassed chunk copies its original bytes; it is not decoded
and rewritten merely to satisfy the graph.

Uniform-bar chunking and blind stereo downmix were rejected because they discard
planner structure and change evidence silently.

### 8. Use a persistent conservative budget ledger

Replace the orchestration-only counters for M3 with a canonical private ledger
that records configured limits, reservations, attempts, estimated charge,
verified no-charge evidence if any, and remaining capacity. A reservation is
durably staged before entering the guarded provider callback. Crash recovery
never assumes an uncertain call was free.

Search enumeration is canonical across role, chunk, prompt variant, strength,
and seed. Before each attempt, the scheduler checks whether its full conservative
estimate fits. If not, it stops. With an admitted candidate for every role it can
publish deterministic best-so-far; otherwise it retains failed diagnostics only.

Relying on provider account balance or after-call accounting was rejected because
it cannot enforce local limits or recover safely from ambiguous failures.

### 9. Define bounded lexicographic selection, not a score

For admitted candidates, construct a typed comparison vector from required
measured M2A metrics in canonical metric-name order. Each component retains its
declared comparison direction; no weights, normalization, sum, or scalar value
exists. Equal metric vectors compare lower conservative estimated cost, then
canonical candidate identity.

Selection is pure over a complete declared candidate set and independent of
arrival order. The receipt calls this `bounded_fidelity_lexicographic_v1`, not
“perceptual best.” A future M2B change may introduce a different selector but
cannot reinterpret old records.

First-pass selection was rejected because it makes output depend on scheduling.
Weighted M2A aggregation was rejected because `fidelity-v1` deliberately forbids
ranking and unsupported aesthetics cannot be smuggled into weights.

### 10. Separate cache ownership by stage

Use distinct cache envelopes for:

- prompt projection;
- endpoint response bytes and canonical attempt record;
- reconstructed candidate plus M2A report;
- selection over a declared candidate inventory.

Endpoint keys bind exact input chunk bytes, request, adapter implementation,
endpoint/model, mode, provider contract, and relevant runtime. They never bind a
credential. Replay and live identities cannot collide. A mock identity includes
fixture implementation and payload identity. Failed attempts may enter a
diagnostic cache namespace but never the production-success namespace.

Selection-policy changes may reuse validated endpoint/candidate bytes and
recompute selection. Provider/request changes invalidate endpoint and downstream
stages without invalidating native rendering. Restore validates complete exact
inventories; corruption is an error, not an automatic paid repair.

### 11. Extend the existing publication transaction

All dry-render evidence, source score, prompt/chunk records, attempts, candidate
reports, selected restyled stems, selection record, budget ledger projection,
cache observations, and expanded `audio.run.json` publish in one create-only
group after final exact-byte checks. Large provider bodies, credentials, private
cassettes, caches, and failed candidate audio stay outside public output.

Production validators and lightweight serialized validators remain separate and
cross-checked to prevent producer/verifier drift. Publication participants retain
rollback ownership until the shared final digest scan and commit decision.

Publishing candidates incrementally was rejected because a later failed role or
budget decision could leave a false partial success.

### 12. Keep CLI and profile activation explicit

Add one shipped M3 profile with prompts/restyle/scoring configured but restyle
still off unless the operator selects a mode. Extend `render-audio` with explicit
restyle mode, cassette path, external diagnostics destination, and paid-call
authorization; do not add credentials as CLI arguments. The direct score/verify
commands remain provider-free.

The `m2a` backend rejects enabled restyle before upstream import/invocation. Help,
verification, and default rendering remain lightweight and offline when the new
extra is absent.

## Risks / Trade-offs

- **Provider API, models, limits, or pricing change** → Version the adapter
  contract and configuration; reject unknown responses; require a declared
  conservative estimate and current optional live acceptance before claims.
- **VCR cassette leaks a credential or copyrighted/generated payload** → Filter
  before persistence, validate again before replay/commit, keep real cassettes and
  generated audio external by default, and use synthetic checked-in fixtures for
  routine CI where possible.
- **Candidate fidelity passes while sounding poor** → State that selection is
  bounded structural fidelity only; make no aesthetic or production claim; defer
  perceptual ranking to M2B.
- **M2A domains reject real provider output frequently** → Retain bounded failed
  diagnostics and unchanged floors; do not tune thresholds from one provider run.
- **Chunk seams alter rhythm or tuning** → Bind frame plans, score reconstructed
  full-role outputs, include seam corruption controls, and fail the candidate.
- **Crash after a paid call but before cache commit** → Conservatively retain the
  reservation/attempt journal externally; retry only by explicit policy and
  budget, never by assuming no charge.
- **Search space multiplies cost** → Validate finite products, use canonical
  budget-aware enumeration and optional successive reduction only when it cannot
  change the declared result set semantics.
- **Cross-platform provider bytes differ** → Claim only same-request provenance
  and validated local output; do not claim cross-platform PCM identity or native
  Windows provider certification.

## Migration Plan

1. Add typed dormant configuration and records while shipped defaults remain off.
2. Implement pure prompt, chunk, budget, selection, and validation contracts with
   synthetic tests.
3. Add mock adapter and complete native fixture E2E, including cache/publication
   failures, before any HTTP adapter is reachable.
4. Add the optional HTTPX/VCR.py extra and sanitized replay acceptance.
5. Add live adapter code behind explicit authorization; run optional local paid
   acceptance only with user-supplied credentials and external evidence storage.
6. Update M3 docs and Linear only after mock/replay acceptance and bounded live
   evidence or an explicitly recorded unavailable live lane.

Rollback is configuration-first: disable restyle and retain the existing native
render/M2A path. New cache namespaces and artifact schemas are versioned and can
be abandoned without migrating render caches. No old successful receipt is
reinterpreted as an M3 run.
