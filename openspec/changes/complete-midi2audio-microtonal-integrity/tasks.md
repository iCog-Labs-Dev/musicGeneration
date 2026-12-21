# Tasks

## 1. Deterministic Scala interchange

- [ ] 1.1 Add frozen, EDO-generic scale/interchange values under `aimusic.theory` and verify unit tests cover equality, ordering, finite/range invariants, and core-only imports.
- [ ] 1.2 Implement the bounded Scala parser with explicit input-size, count, syntax, ordering, period, and numeric validation; verify malformed and unsupported fixtures fail without a partial result.
- [ ] 1.3 Implement canonical Scala writing and add deterministic 12-EDO and 19-EDO fixtures; verify parse/write/parse semantic equality and byte-stable repeated output.
- [ ] 1.4 Document the supported Scala subset and its intentional formatting/compatibility limits; verify examples parse through the public helper and make no renderer-certification claim.

## 2. Reusable MTS bulk tuning

- [ ] 2.1 Extract immutable MTS bulk-dump values plus encode/decode/validation helpers from the private symbolic renderer logic; verify focused tests cover envelope, 7-bit fields, frequencies, device/program values, name encoding, and checksum.
- [ ] 2.2 Route symbolic MIDI export through the shared encoder and verify existing golden vectors plus representative 12-EDO and 19-EDO exports remain byte-for-byte unchanged.
- [ ] 2.3 Add corrupt, truncated, non-7-bit, out-of-range, non-finite, and bad-checksum cases; verify no invalid payload returns a trusted tuning table.
- [ ] 2.4 Retain explicit native-audio MTS rejection and add regression coverage proving no flattening, fallback, cache entry, or successful publication occurs for an uncertified renderer route.
- [ ] 2.5 Document the distinction between MTS interchange support and native renderer certification; verify audio capability tables continue to label MTS rendering unsupported.

## 3. Fail-closed endpoint admission

- [x] 3.1 Add frozen policy inputs and structured admission/denial results for 12-EDO, controlled microtonal, MTS, MPE/event-only, and unmeasured material; verify exhaustive unit tests assert stable reason codes.
- [x] 3.2 Consume effective `allow_microtonal_diffusion` at the central admission boundary; verify absent/false denies microtonal material while established 12-EDO material is not denied by this policy alone.
- [x] 3.3 Require complete controlled `TuningReport` coverage when microtonal diffusion is enabled; verify passing `reference-19` evidence admits and missing, partial, low-confidence, non-finite, out-of-range, or floor-failing evidence denies.
- [x] 3.4 Reuse the flattened 12-TET calibration control and event-only `multitrack-19` evidence; verify the flattened control fails and polyphonic frequency accuracy remains unmeasured rather than admitted.
- [x] 3.5 Add the guarded endpoint callback seam without activating a provider; verify mocks prove denial occurs before endpoint invocation, budget mutation, cache/staging writes, or publication, and admission permits only subsequent policy processing.
- [x] 3.6 Add an architecture regression preventing optional provider paths from bypassing the admission seam where statically enforceable; verify core modules retain lazy audio imports and the core dependency test passes.
- [x] 3.7 Document endpoint ordering, denial reasons, tuning-evidence requirements, and bounded claims in the audio pipeline/testing docs; verify no text claims paid restyle, general MPE/MTS, polyphonic f0, native Windows synthesis, or production quality.

## 4. Integration and milestone reconciliation

- [ ] 4.1 Run focused theory, MIDI export, tuning, orchestrator/admission, architecture, and RenderPackage tests; verify all pass without network access, paid endpoints, external assets, generated media, or secrets.
- [ ] 4.2 Run the core unit suite, flake8, mypy, and the asset-free Windows-compatible test selection; verify all configured quality gates pass and no suppression, skip, dependency, or claim boundary was weakened.
- [ ] 4.3 Reconcile `docs/audio-next-steps.md`, roadmap/decision references, and the MUS-29/MUS-35 Linear updates with the verified result; verify MUS-35 is closed only if every requirement passes and MUS-36 is identified as the next dependency.

## Workflow follow-up

- Review the completed evidence before starting or resuming MUS-36 offline scorer orchestration.
- Archive this change only after implementation review and all repository acceptance requirements are satisfied.
