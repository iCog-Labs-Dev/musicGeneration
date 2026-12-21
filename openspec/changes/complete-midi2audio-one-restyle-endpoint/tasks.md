# Tasks

## 1. Typed M3 configuration and dependency boundary

- [x] 1.1 Add frozen typed configuration for restyle mode, Stable Audio endpoint/model contract, prompt/chunk/search/retry limits, budget, and selection policy; verify parser tests reject missing, contradictory, duplicate, non-finite, unknown, and out-of-range values before effects.
- [x] 1.2 Reconcile packaged and checkout defaults, add a disabled-by-default M3 profile, and verify installed-resource tests prove prompts/restyle remain off unless an explicit mode is selected.
- [x] 1.3 Add a narrow optional `audio-restyle` extra with compatible pinned HTTPX and VCR.py ranges, preserving lazy imports and core quarantine; verify clean core, `[audio]`, and `[audio-restyle]` installation/import tests.
- [x] 1.4 Define canonical effective-configuration serialization and identity, including provider-contract and price-estimate versions but excluding credentials; verify round-trip, stable-hash, malformed-input, and secret-absence tests.
- [x] 1.5 Document the profile, execution modes, dependency boundary, and paid-off-by-default behavior; verify every documented offline configuration parses from both checkout and installed-wheel resources.

## 2. Immutable prompt and chunk planning contracts

- [x] 2.1 Add frozen prompt fact, template, variant, and record models with canonical serialization; verify round-trip, bound, conflicting-fact, unsupported-role, and identity tests.
- [x] 2.2 Implement deterministic local prompt projection from trusted tempo, meter, key, section, role, tension, and tuning facts; verify golden tests include actual odd meter, configured four-on-the-floor negative text, explicit unknowns, and no network/model access.
- [x] 2.3 Add frozen frame-based chunk-plan models derived from verified bar timing and `boundary_lvl`; verify tests cover strongest-boundary preference, deterministic ties, exact ordered coverage, overlap conversion, one-chunk sources, and provider-duration bounds.
- [x] 2.4 Reject missing, conflicting, non-monotonic, out-of-stem, over-count, and otherwise infeasible structural plans before endpoint admission; verify no-effect tests observe zero budget, cache, staging, provider, and publication calls.
- [x] 2.5 Document prompt provenance and structural chunk semantics, including exact-frame overlap and bypass behavior; verify examples reproduce canonical fixture records.

## 3. Provider-neutral records and Stable Audio adapter

- [x] 3.1 Add immutable provider request, attempt, response, error, pricing, and result contracts plus an injectable endpoint protocol; verify canonical serialization, exhaustive error-class, finite-bound, and credential-exclusion tests.
- [x] 3.2 Implement explicit mock transport with deterministic synthetic WAV fixtures and no credential fallback; verify request-binding, malformed-response, silence, oversize, duration, channel, sample-rate, and content-type tests.
- [x] 3.3 Implement the allowlisted Stable Audio audio-to-audio multipart adapter with bounded prompt/source/model/duration/seed/strength fields, Bearer authorization, direct WAV response streaming, and no output creation before guarded invocation; verify HTTPX mock-transport contract tests against accepted requests and documented error statuses.
- [x] 3.4 Implement deterministic retry classification and scheduling outside the HTTP client, preserving a unique attempt identity and bounded sanitized diagnostics; verify only configured transport, rate-limit, and server failures retry within attempt and budget limits.
- [x] 3.5 Enforce live mode plus local credential plus per-command paid authorization before DNS or HTTP, and enforce replay no-network behavior; verify missing-prerequisite and unmatched-request tests observe no external or persistence effects.
- [x] 3.6 Document the versioned provider wire contract, mutable external limits, local error taxonomy, and bounded quality claims; verify examples use no real credential or generated media.

## 4. VCR.py replay and secret-safe evidence

- [x] 4.1 Add one shared VCR.py configuration with strict request matchers, no-record replay mode, allowlisted host, bounded bodies, and filters for authorization and configured secret fields; verify sanitized synthetic replay works without network or credentials.
- [x] 4.2 Add a cassette validator that rejects secrets, unexpected hosts/interactions, unmatched requests, unbounded bodies, and unsupported response forms; verify a corruption matrix fails before orchestration starts.
- [x] 4.3 Gate live cassette recording behind separate explicit operator authorization and an external destination; verify default CI, shipped profiles, and ordinary live mode cannot record or modify cassettes.
- [x] 4.4 Add repository secret scans covering cassettes, fixtures, diagnostics, caches, receipts, and logs; verify seeded authorization/query/body leaks are detected while approved synthetic fixtures pass.
- [x] 4.5 Document safe replay/recording procedure and evidence retention limits; verify the documented replay command succeeds offline and the recording command refuses absent explicit authorization.

## 5. Reconstruction and exact audio custody

- [x] 5.1 Add bounded returned-WAV validation using existing audio readers, binding format, frame horizon, duration tolerance, channels, sample rate, finite samples, activity, size, and digest to the request; verify malformed and adversarial fixture coverage.
- [x] 5.2 Implement deterministic frame-exact trimming and declared channel handling without silent downmix or resampling; verify golden PCM tests and rejection of undeclared conversions.
- [x] 5.3 Implement equal-power overlap reconstruction only at planned transformed seams and record every trim/join operation; verify seam math, final horizon, multi-chunk determinism, and reconstruction corruption tests.
- [x] 5.4 Implement sample-byte-identical bypass for chunks requiring no transformation and seam-free one-chunk reconstruction; verify byte comparison rather than decoded-sample approximation.
- [x] 5.5 Document reconstruction tolerances and custody guarantees; verify fixture manifests account for every source and output frame.

## 6. Admission ordering and conservative budget ledger

- [x] 6.1 Wire source material classification and exact tuning evidence into `evaluate_endpoint_admission` for every role/chunk; verify direct 12-EDO and controlled microtonal admission plus fail-closed MTS, MPE, event-only, unmeasured, incomplete, and below-floor cases.
- [x] 6.2 Extend the architecture rule so every public restyle adapter executes through `invoke_guarded_endpoint`, not merely importing it; verify architecture tests reject a bypassing fixture adapter.
- [x] 6.3 Add a canonical persistent private budget ledger for limits, reservations, attempts, conservative charges, verified no-charge evidence, and remaining capacity; verify round-trip, crash-recovery, tamper, and concurrent-reservation tests.
- [x] 6.4 Reserve the full call and estimated price before provider entry and conservatively retain ambiguous failed reservations; verify ordering probes observe admission → reservation → callback and no configured call/USD overrun.
- [x] 6.5 Verify denied admission, failed source evidence, invalid plans, and exhausted budget occur before endpoint-cache lookup/write, provider, staging, and publication effects using explicit spies and filesystem snapshots.
- [x] 6.6 Document provider-neutral admission and budget semantics, including why account balance and after-call accounting are insufficient; verify examples reproduce ledger totals.

## 7. Source gate and candidate scoring

- [x] 7.1 Refactor orchestration so the exact dry render passes compatible M2A source scoring privately before any restyle scheduling; verify failed, unsupported, incomplete, and no-activity reports make zero endpoint attempts.
- [x] 7.2 Bind original targets, source report, scorer implementation/runtime, material decision, prompt, chunk, and provider request identities into each candidate graph; verify identity changes invalidate only the appropriate downstream work.
- [x] 7.3 Score each complete reconstructed candidate with supported M2A metrics and the independent validator before eligibility; verify any failed, unsupported, unmeasured, not-applicable, low-coverage, or malformed metric blocks selection.
- [x] 7.4 Require controlled microtonal candidates to reuse exact original tone-window targets and unchanged tuning floor; verify shifted, missing, relabeled, and partial post-restyle tuning evidence fails closed.
- [x] 7.5 Keep failed candidate audio private and bounded while retaining canonical sanitized diagnostics; verify no failed payload appears in a success cache or public output inventory.
- [x] 7.6 Document that M2A metrics establish bounded fidelity admission only, not aesthetics, recognizability, mastering, or production quality; verify receipts and CLI text contain no broader claim.

## 8. Bounded search and deterministic selection

- [x] 8.1 Implement canonical finite enumeration across required roles/chunks, prompt variants, strengths, and seeds, with validated product limits; verify stable order and rejection of empty, duplicate, or excessive search spaces.
- [x] 8.2 Schedule every candidate through guarded admission and the persistent budget ledger, retaining deterministic admitted best-so-far on exhaustion; verify budget-limited success and bounded no-candidate failure fixtures.
- [x] 8.3 Implement `bounded_fidelity_lexicographic_v1` over canonical required metric-name order and declared directions, then lower reserved estimated cost and candidate identity; verify tie, direction, arrival-order, and stable-selection tests.
- [x] 8.4 Forbid weighted sums, scalar ranking fields, unsupported metrics, aesthetic labels, and first-completion selection; verify schema and adversarial report tests reject each form.
- [x] 8.5 Require an admitted selected result for every required role before run success; verify partial-role, all-failed, cancelled, and late-result cases cannot publish successful restyle output.
- [x] 8.6 Document the distinction between deterministic bounded selection and deferred M2B perceptual ranking; verify serialized policy names and user-facing summaries preserve that distinction.

## 9. Stage-owned caches and independent verification

- [x] 9.1 Add separate versioned cache envelopes for prompt projection, endpoint success, failed diagnostics, reconstructed candidate reports, and selection; verify exact bounded inventories and success/failure namespace separation.
- [x] 9.2 Bind endpoint cache keys to exact source chunk, request, adapter implementation, endpoint/model/contract, mode, runtime, and response while excluding credentials; verify mock, replay, and live entries cannot collide.
- [x] 9.3 Implement complete restore validation for manifests, requests, responses, audio, targets, reports, selection, sizes, digests, and identities; verify truncation, substitution, extras, symlinks, and malformed JSON fail without automatic live repair.
- [x] 9.4 Allow a compatible selection-policy change to reuse validated endpoint/candidate evidence while recomputing selection; verify provider/request changes invalidate endpoint and downstream stages but not native render cache.
- [x] 9.5 Add lightweight serialized validators independent from production producers and cross-check them on golden and corrupt fixtures; verify producer/verifier drift causes acceptance failure.
- [x] 9.6 Document cache custody, invalidation, replay/live separation, corruption handling, and private failed evidence; verify cache examples against actual manifests.

## 10. Native orchestration, CLI, and atomic publication

- [x] 10.1 Wire the native stage graph as render → source score → prompts/chunks → guarded restyle → candidate score → selection → publish, retaining private custody until all gates pass; verify order with a complete mock E2E trace.
- [x] 10.2 Extend `render-audio` with explicit mode, cassette path, external diagnostic destination, and `--allow-paid-restyle` controls while keeping credentials out of arguments; verify help/import/default-render tests remain offline without `[audio-restyle]`.
- [x] 10.3 Reject enabled restyle on the optional `m2a` bridge before bridge import/invocation and remove or correct any misleading `enable_restyle` behavior; verify bridge spies observe zero upstream, budget, cache, staging, and publication effects.
- [x] 10.4 Expand `audio.run.json` and canonical records to bind source scoring, prompts, chunks, attempts, selected candidates, budget, cache observations, and declared completion reason; verify bounded schema round-trip and offline verification.
- [x] 10.5 Publish selected stems and all required canonical evidence through one create-only multi-root transaction after exact-byte revalidation; verify destination conflicts, participant failure, mutation races, and final-scan failure roll back only transaction-owned files.
- [x] 10.6 Add a standalone verifier that checks output inventory, exact bytes, provenance, admission, metric reports, selection, budget, and cache observations without provider access or DSP rerun; verify success and one-field-at-a-time corruption fixtures.
- [x] 10.7 Document CLI activation, artifact schemas, native-only routing, failure behavior, and independent verification; verify every documented mock/replay command runs from a clean fixture workspace.

## 11. Offline acceptance and release evidence

- [x] 11.1 Add deterministic multi-role fixture E2E coverage for prompt projection, boundary-aware chunking, mock guarded calls, reconstruction, candidate scoring, bounded selection, cache reuse, and atomic publication with zero network or credentials.
- [x] 11.2 Add sanitized VCR.py replay acceptance for the provider wire contract and verify CI fails on unmatched requests rather than falling through to live HTTP.
- [x] 11.3 Add corruption and denial matrices spanning source evidence, tuning, structures, provider responses, cassettes, budgets, caches, scores, receipts, races, and rollback; verify every case leaves no false success publication.
- [x] 11.4 Add installed-wheel acceptance for the M3 profile, lazy CLI, mock/replay resources, and verifier; verify operation outside the checkout with no bridge, paid key, FluidSynth, GPU, or network.
- [x] 11.5 Update the audio roadmap, stages, next steps, testing, pipeline, publication/cache docs, ADR references, and M3 acceptance record with measured limits and explicit M2B exclusions; verify links and commands against delivered artifacts.
- [x] 11.6 Run architecture/render-package tests, the full unittest suite, M3 pytest acceptance, flake8, mypy, package build, secret scan, and strict OpenSpec validation; record exact commands/results and resolve all failures before completion.
- [x] 11.7 Reconcile MUS-37 only after all offline acceptance evidence passes, linking the bounded acceptance record and preserving MUS-29/M2B and later milestones as separate work; verify Linear status/description matches repository evidence without opening an organization PR.

## Workflow follow-up

- Run an optional live paid acceptance only after a separate user authorization supplies credentials, budget, evidence destination, and cassette-recording decision; absence of this authorization is not an offline implementation failure and must be recorded without a live-quality claim.
- Archive this OpenSpec change only after explicit user request and completed review; do not archive it automatically during apply.
- Do not open an upstream organization pull request unless the user separately asks for one.
