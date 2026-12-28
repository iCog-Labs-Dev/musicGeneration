# Design

## Context

See `proposal.md` for motivation. The current native path preflights original and groove-transformed MIDI, recognizes channel-pitch, RPN/NRPN, MPE-zone, and MTS evidence, and certifies only a narrow channel-local RPN0/pitch-wheel subset. Controlled monophonic tuning checks enforce per-tone and aggregate floors, while review admission can require complete 19-EDO windows. These pieces are not yet a production endpoint gate.

Symbolic export already emits a byte-tested MTS bulk tuning dump from private logic in `aimusic/render/midi_render.py`. Native audio deliberately rejects MTS. `allow_microtonal_diffusion` is declared in configuration and documentation but has no runtime consumer, and the orchestrator currently stops after native rendering rather than invoking a restyle endpoint.

The design must preserve core installation weight, lazy optional-audio imports, EDO-generic behavior, immutable RenderPackage/input custody, deterministic outputs, and fail-closed publication. Existing `reference-19` and `multitrack-19` sources and the flattened calibration control provide bounded fixtures; they do not establish general polyphonic frequency accuracy.

## Goals / Non-Goals

**Goals:**

- Give Scala and MTS interchange one pure, reusable, bounded source of truth.
- Preserve existing symbolic MIDI output byte-for-byte while making MTS data independently decodable and validatable.
- Establish a single policy decision that every future optional endpoint must pass before effects begin.
- Compose existing tuning classification and controlled `TuningReport` evidence without weakening their floors or claim boundaries.
- Make denial reasons structured and testable so policy, tuning, and capability failures remain distinguishable.

**Non-Goals:**

- Implement or call a paid restyle service, activate the dormant restyle stage, or add credentials/network behavior.
- Certify FluidSynth MTS, general MPE, arbitrary imported MIDI, polyphonic f0, native Windows synthesis, or aesthetic/production quality.
- Expand the existing bounded channel-pitch renderer subset.
- Implement MUS-36 rhythm/note scorer orchestration, CLAP/FAD, mastering, or B4 host-conditioned planning.

## Decisions

### 1. Put interchange primitives on the symbolic side of the boundary

Add a small responsibility-named module under `aimusic/theory` for immutable scale/tuning values plus Scala and MTS conversion. `aimusic/render/midi_render.py` will delegate MTS byte construction to it. The module will use only the core language and existing core dependencies, so both symbolic export and optional audio can consume it without reversing the audio quarantine.

Scala parsing will accept only a documented bounded subset needed for deterministic EDO interchange: UTF-8 text, comments, a description, a declared positive pitch count, ordered positive intervals expressed as supported ratios or cents, and a positive final period. Parsing will enforce input-size, line-count, numeric-range, finiteness, and exact-count limits. Writing will emit one canonical representation with normalized comments, numeric formatting, line endings, and terminal newline.

MTS helpers will model the existing supported bulk-dump envelope and entries, validate all 7-bit fields and checksum, and expose deterministic encode/decode operations. Golden tests around the current 12/19-EDO exports prevent accidental wire changes.

**Alternatives considered:** Keep the private encoder in the renderer and duplicate validation in audio. Rejected because duplicate wire logic can drift. Place all helpers in `aimusic.audio`. Rejected because symbolic MIDI export must not depend on optional audio.

### 2. Separate tuning description from renderer certification

Successful Scala or MTS parsing establishes what tuning data says, not that a selected renderer reproduces it. Existing native tuning analysis remains authoritative for renderer admission. MTS stays an explicit unsupported native route until a separate change provides renderer-specific evidence and updates the capability contract.

**Alternatives considered:** Treat a valid MTS payload as renderable. Rejected because syntactic validity does not prove synthesizer behavior. Silently flatten or route MTS through channel pitch. Rejected because it changes musical intent and violates fail-closed claims.

### 3. Use a pure endpoint-admission decision before an effectful executor

Introduce one optional-audio admission function whose inputs are immutable effective policy, tuning classification/capability evidence, and an optional controlled tuning report. Its output is an immutable decision containing admitted/denied status plus stable reason codes and bounded evidence references. The function performs no network, budget, cache, filesystem, staging, or publication work.

An effectful endpoint invocation helper must obtain an admitted decision before it calls the supplied endpoint callback or creates any endpoint artifacts. This helper provides the integration seam and mockable ordering proof without enabling a real endpoint. Any future orchestrator restyle stage must use this helper rather than call an endpoint directly.

For established 12-EDO material, this policy adds no microtonal requirement. For microtonal material, absent or false `allow_microtonal_diffusion` denies. If true, the route must be in the supported measured subset and the report must cover every declared controlled target with finite, confident values meeting all existing floors. Event-only polyphonic evidence remains unmeasured and therefore cannot satisfy this gate.

**Alternatives considered:** Scatter checks across each provider adapter. Rejected because one adapter could bypass policy or mutate budget first. Run the endpoint and reject its output afterward. Rejected because money, data disclosure, caches, and other side effects have already occurred. Make the admission function run the scorer itself. Rejected because that couples policy to audio I/O and makes ordering harder to prove.

### 4. Treat budget/cache/publication order as an invariant

Endpoint execution order will be: derive immutable decision, require admission, then reserve budget and perform provider/cache/staging work under existing custody rules, and publish only after downstream validation. Denial tests will inject callbacks for endpoint, budget, cache, and publication operations and assert that none run.

This change will not invent provider retry semantics or a new persistent cache. It establishes only the mandatory precondition future endpoint implementations must compose with their own controls.

**Alternatives considered:** Reserve budget before admission to simplify accounting. Rejected because disabled or unsupported material must have zero budget mutation. Permit cache lookup before admission. Rejected because cache keys and metadata can disclose or persist denied material and make side-effect guarantees ambiguous.

### 5. Reuse bounded fixtures and preserve honest labels

Tests will reuse deterministic 12-EDO/19-EDO comparison sources, controlled tuning windows, and the flattened 12-TET counterexample. Scala fixtures will describe canonical 12-EDO and 19-EDO scales. MTS tests will cover current emitted bytes plus corruption and range failures. Endpoint tests use only local mocks; no paid calls or generated media enter version control.

Documentation and Linear evidence will distinguish syntax/interchange support, event-level renderer support, measured monophonic tuning, and unmeasured capabilities. MUS-35 can close only when all change requirements pass; MUS-36 then becomes the next milestone rather than being implemented in this change.

## Risks / Trade-offs

- **[Canonical Scala output may not preserve comments or source formatting]** → Define semantic round-trip, not textual round-trip, and document the intentionally narrow accepted subset.
- **[Moving MTS logic could alter established MIDI bytes]** → Keep golden byte/checksum tests around the old vectors and compare representative generated files before removing the private encoder.
- **[A future endpoint could bypass the helper]** → Centralize invocation at one seam, add architecture/import checks where practical, and document direct provider calls as prohibited.
- **[Controlled monophonic evidence may be mistaken for general tuning certification]** → Require explicit evidence kind/coverage and reject event-only, polyphonic, missing, or partial reports.
- **[Strict parsing rejects valid but uncommon Scala syntax]** → Return actionable unsupported-syntax reasons; broaden only through a later spec-backed change with fixtures.
- **[Configuration exists before a real endpoint does]** → Test the policy and guarded callback seam now, while leaving network behavior dormant and off by default.

## Migration Plan

1. Add interchange values and parsers with independent tests; no callers change.
2. Route symbolic MTS export through the new encoder and prove byte compatibility before deleting private duplication.
3. Add the pure admission decision and denial-reason contract.
4. Add the guarded local callback seam and ordering tests without enabling any network provider.
5. Reconcile roadmap/testing documentation and MUS-35 evidence after all focused and architecture suites pass.

Rollback is code-only: restore the prior private MTS encoder and remove the unused admission seam. No persisted schema, remote service, generated artifact, or user data migration is introduced.
