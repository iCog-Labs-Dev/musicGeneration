# Private restyle fidelity gates

`aimusic.audio.restyle_scoring` implements the task 7 APIs for the
[one-endpoint change](../openspec/changes/complete-midi2audio-one-restyle-endpoint/design.md).
These APIs do not wire the orchestrator stage graph, invoke a provider, create a
cache, or publish files. Task 10 owns those effects.

## Admission order

1. Capture the exact dry stem, original documents, renderer MIDI, and manifest.
   Supply the independently admitted source-track mapping and original tuning
   intents. `score_source` runs the existing M2A producer privately.
2. `SourceScore` validates the complete report with both `scoring.graph` and
   `scoring.serialized`, using the retained bytes and original targets. Every
   required metric and activity coverage must pass. Unsupported, unmeasured,
   not-applicable **required** metrics, incomplete evidence, or silent sources
   cannot produce a source admission record.
3. `continue_after_source_score` revalidates before entering the scheduling
   callback. Source failure therefore cannot reach endpoint, budget, cache,
   staging, or publication callbacks through this API.
4. `source_material_evidence` projects the exact admitted source into task 6's
   `SourceMaterialEvidence`. `chunk_identity` uses task 6's per-role identity.
   Task 6 still owns material admission and guarded endpoint invocation.
5. Build `CandidateGraph` with every planned chunk, prompt, request, and bound
   admitted decision. It checks canonical prompt projection, exact source chunk
   WAV bytes, complete source horizon, roles, and request/decision bindings.
6. `assess_candidate` scores **one complete reconstructed stem**, not individual
   endpoint chunks. It verifies the original targets, unchanged profile, exact
   PCM metadata, complete metrics, coverage, track identity, and the independent
   serialized report. Passing evidence alone exposes `success_payloads()`.

The gate permits legitimately non-required metrics to remain not applicable
(for example, percussion tuning). It never turns them into passing measurements.
Selection adapters must use the actual required metric vector; they must not
fabricate absent tuning values to satisfy a fixed-width selector.

## Identity and invalidation

The source record binds the original targets, dry report, profile, scorer source
identity, runtime identity, source-track mapping, intents, and captured inputs.
The candidate graph adds material, original tone windows, complete chunk plan,
prompts, provider requests, and request-bound admission decisions. Provider mode,
model, contract, seed, strength, source bytes and pricing enter through the
canonical provider request.

Changing a provider request changes the candidate graph and later scoring work,
not the native render or source-score identities. Changing a prompt or chunk plan
invalidates its dependent requests. Changing source targets, report, scorer or
runtime invalidates source admission and downstream graphs. Selection policy is
not part of source or candidate scoring identity; a compatible policy change can
reuse already verified candidate evidence. No scalar ranking is added.

Records are frozen and canonically serialized. `validate_private_record` compares
exact canonical bytes against a record independently reconstructed from retained
evidence. It rejects extra fields, duplicate keys, alternate whitespace, and
changed digests; a digest alone is not authentication.

## Controlled microtonal reuse

A controlled candidate reuses the admitted source's `ControlledTuningIntent` and
`ReferenceTargets`; callers cannot supply replacements to `assess_candidate`.
The post-restyle report must contain the same complete tone-window sequence,
note labels, intended frequencies, frame intervals, sample rate, checker settings
and profile floor. Required tuning remains required. Mean, per-tone, confidence,
range, coverage, and P95 checks remain conjunctive.

Shifted, missing, relabeled, partial, or rewritten tuning evidence fails closed.
A flattened 12-TET control is rejected against the original controlled targets.
MTS, MPE, event-only and otherwise unmeasured sources are not promoted by this API.

## Private failed evidence

Inputs are bounded to 66 entries and 512 MiB in aggregate. Reports, targets and
canonical records are bounded to 16 MiB each; plans are bounded to 256 chunks.
Failed audio retention defaults to **zero** bytes. A caller may explicitly retain
one whole failed payload up to 64 MiB. Larger failed payloads are discarded, not
truncated into misleading audio evidence. Successful audio remains private until
later selection and publication gates pass.

`CandidateAssessment` serializes digests, sizes, a closed diagnostic code, and
limitations—not audio, exception strings, or provider response text. Invalid
reports are not retained. Valid floor-failing reports may remain private.
`private_audio` and `private_report` are excluded from repr and receipt JSON.
Failed assessments have no selectable metrics and `success_payloads()` raises;
there is no failed-payload route to a success cache or public output inventory
through this API. A later diagnostic store must enforce its own aggregate
retention budget and remain outside public output.

## Claims and verification

M2A establishes **bounded fidelity admission only**. It does not establish
aesthetics, recognizability, mastering, production quality, or CLAP/FAD quality.
M2B perceptual ranking remains separate. Both receipt limitations and the
CLI-ready `candidate_summary` preserve that distinction; task 10 can use the
summary without adding a broader claim.

Focused offline checks (no network, credentials, generated media, or paid calls):

```bash
.venv/bin/python -m unittest tests.test_audio_restyle_scoring -v
.venv/bin/python -m flake8 aimusic/audio/restyle_scoring.py tests/test_audio_restyle_scoring.py
.venv/bin/python -m mypy aimusic/audio/restyle_scoring.py tests/test_audio_restyle_scoring.py
```

Related policy: [ADR-010](decisions/ADR-010-separate-microtonal-interchange-rendering-and-endpoint-admission.md).
