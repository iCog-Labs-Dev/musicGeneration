# Restyle cache custody (M3)

`aimusic/audio/restyle_cache.py` owns five immutable, versioned envelopes. It does
not call providers, reserve budget, perform new rendering/scorer analysis, or
publish a run. It revalidates supplied evidence and independently checks local
reconstruction arithmetic. The caller must pass source/material admission before
even looking up an endpoint entry. These caches are private evidence, not
successful run outputs.

| Stage | Namespace | Exact payload inventory (plus `restyle.cache.json`) |
|---|---|---|
| Prompt | `restyle-prompt-v1` | `prompt.json` |
| Endpoint success | `restyle-endpoint-{mode}-v1` | `request.json`, `result.json`, `source.wav`, `response.wav`, `wave.policy.json` |
| Failed diagnostic | `restyle-failed-{mode}-v1` | `request.json`, `result.json` |
| Candidate report | `restyle-candidate-{mode}-v1` | `candidate.wav`, `score.targets.json`, `score.report.json`, `source.report.json`, `endpoints.json`, `candidate.graph.json`, `source.gate.json`, `source.material.json`, `source.wav`, `chunk.plan.json`, `prompts.json`, `reconstruction.json`, `candidate.admission.json`, `candidate.metrics.json` |
| Selection | `restyle-selection-{mode}-v1` | `selection.json`, `policy.json`, `candidates.json` |

`mode` is exactly `mock`, `replay`, or `live`. Prompt projection is mode-neutral.
The envelope schemas are `aimusic.audio.restyle-{stage}-cache/1`, for example
`aimusic.audio.restyle-prompt-cache/1`. Entries live at
`<private-root>/<namespace>/<full-SHA256-key>/`. JSON uses sorted compact keys,
ASCII escaping, finite numbers and one trailing newline. Frozen records retain
immutable bytes/tuples, not mutable JSON dictionaries or paths to reread later.

## Identity and invalidation

The key hashes `aimusic.audio.restyle-cache-identity/1`: stage, mode and exact
stage-owned digest bindings. Every envelope also lists every payload's size and
SHA-256. No credential field, cache path, output path, or global configuration
projection is admitted.

Endpoint identity binds the complete request (including source chunk bytes,
prompt/chunk identity, endpoint/model/contract, seed, strength and price estimate),
the canonical result and response bytes, adapter implementation, runtime, and
frame-tolerance policy. The caller supplies a pinned `mode_evidence_sha256`:
mock fixture implementation/payload identity, validated replay cassette identity,
or live contract identity. There is no credential-derived identity. These are
**result-addressed keys**: a caller must retain the expected result identity for
lookup; there is no speculative request index or automatic provider callback.

Candidate identity binds exact original targets, passing source and reconstructed
reports, candidate WAV, **ordered** endpoint inventory, full candidate graph,
source-gate receipt, original dry WAV/material, prompts, structural plan,
reconstruction record, admitted assessment, required metric projection,
implementation and scorer runtime. `candidate_entry(..., graph=CandidateGraph,
reconstruction=ReconstructionRecord)` requires the actual records. A bare
`reconstruction_sha256` is no longer accepted: a caller-asserted digest cannot
prove that unrelated passing audio came from the declared endpoint responses.

Restore independently checks:

- the graph's exact source artifact/track, source-gate/report/target identities,
  unchanged profile, scorer, runtime and controlled tuning intent;
- canonical structural planning, ordered full-frame coverage and every prompt,
  per-chunk material decision, exact request/source slice, response and attempt;
- every trim, overlap, clipping count and final sample byte, by independent local
  reconstruction arithmetic (no provider, production join function or scorer DSP);
- source FLOAT32-to-provider-PCM16 conversion, when present, against the exact
  native sample bytes and the declared round-even/saturate conversion record;
- assessment and metric projection against the complete independently checked
  M2A reports.

Endpoint dependencies must be separately captured and supplied in plan order.
Candidates and their endpoint captures are required for selection. Restore never
recursively discovers a dependency by an untrusted path. These candidate graphs
require one transformed response per planned chunk; bypass stays in the dry-render
lane rather than inventing an endpoint-success entry.

The producer uses public `restyle_scoring.selection_evidence()` to persist the
required metric vector. The independent verifier derives it again from each bound
role/domain profile. Direct-12 lead/bass compare notes and rhythm, **not fabricated
zero tuning**; controlled lead/bass additionally require measured passing tuning.
Drums compare required rhythm only. Unsupported or unmeasured required metrics
cannot become selectable. Same-role candidates must bind the same source gate and
required metric names; different roles may have different supported vectors.

A compatible `SelectionCachePolicy` may reorder the supported metric-name universe
(`notes_f1`, `rhythm_f`, `tuning_cents_p95`), keeping each declared direction. A
role compares only its required subset in that order. It adds no metric, weighted
sum, scalar rank, or aesthetic claim. Changing only this order creates a new
selection key and reuses validated candidate/endpoint bytes without invoking the
public assessment converter, scorer DSP or provider again. Cost ties use the
conservative request estimate times attempt number, summed over successful
endpoint dependencies. This does not replace the private budget ledger or certify
actual provider charges.

Request/provider/adapter/mode/response changes invalidate endpoint and downstream
entries. No restyle field or source file is added to the native render identity,
so native rendering remains reusable. Failed or unsupported evidence never becomes
a passing candidate by changing a selection policy.

## Restore and create-only writes

`restore_entry(root, identity, dependencies=...)` returns `None` only when the key
is absent. Any existing incomplete/corrupt entry is an error. It rejects extras,
missing files, duplicate/noncanonical/malformed JSON, unknown fields, mismatched
sizes/digests/identities, substituted evidence, directories in place of files,
and symlinks in the entry, namespace or lexical parent path. Use a canonical
non-symlink private root. Bounded descriptor capture validates the bytes actually
read and recaptures them before returning immutable evidence.

| Changed evidence | Earliest invalidated stage |
|---|---|
| Source facts/template/variant | Prompt, then bound request/endpoint and downstream |
| Exact source chunk, request, model/contract, seed, strength, price, adapter, mode/cassette, response or tolerance | Endpoint and downstream |
| Source gate/targets/profile/scorer, plan, reconstruction, candidate/report or runtime | Candidate and downstream (request changes also invalidate endpoint) |
| Compatible metric precedence, reserved cost or completion reason | Selection only |
| Restyle-only configuration | Does not change the native render identity |

Bounds: 16 MiB per JSON record, 64 MiB per audio payload, 192 MiB per entry, 32
identity bindings, 128 endpoint dependencies per candidate, and 4096 candidates
per selection. Provider response/output remains PCM16; native source may be
normalized finite FLOAT32 only with exact recorded conversion. There is no silent
conversion, downmix, resampling, repair or network fallback. Independent
`restyle_cache_validation.py`, `restyle_cache_graph.py` and
`restyle_cache_reconstruction.py` check canonical records, reconstruct prompt text,
walk RIFF chunks, check reconstruction, verify M2A serialized reports without
scorer DSP, and recompute selection. They do not import the restyle producers.
Producer/verifier disagreement is rejection, not a warning.

`store_entry` verifies first, stages privately, claims a directory exclusively,
and uses the existing create-only publication transaction. An identical validated
concurrent winner can be reused; invalid existing files are never replaced.
Transaction-owned files roll back on error; unrelated files survive. A concurrent
reader can see an incomplete claim and fail closed. This is trusted-local custody,
not a signature, a remote-writer security boundary, a crash-atomic directory swap,
or a substitute for the eventual run-wide publication transaction.

An operator must explicitly investigate/remove a rejected entry before trying
again. Corruption never automatically makes a paid call. Interrupted scratch or
incomplete claims are not successful entries. There is no default live repair.

Failed entries retain only sanitized categorical error kind/status (including
non-retryable `invalid_response`; the independent taxonomy is tested against every
production kind) and canonical request/attempt identities. Free-text provider errors, failed audio, response bodies,
cassettes and credentials are not included. Do not copy private cache trees into
public run inventories. Any separately retained failed audio remains the caller's
bounded private diagnostic responsibility.

## Executable manifest example and checks

[`cache_manifest.example.json`](../tests/fixtures/audio_restyle/cache_manifest.example.json)
is the exact envelope produced by `example_prompt()` in
[`test_audio_restyle_cache.py`](../tests/test_audio_restyle_cache.py), with synthetic
source/analysis/implementation/runtime identities. Tests compare its exact bytes,
not a manually shortened or re-signed illustration. No generated audio is committed.

This offline checkout example uses a temporary private root, shows a miss, restores
an exact hit, then proves that corruption raises rather than repairing anything.
The test suite executes this block and compares the manifest fixture above.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from aimusic.audio.prompts import PromptFacts, PromptVariant, project_prompt
from aimusic.audio.restyle_cache import prompt_entry, restore_entry, store_entry

facts = PromptFacts("1" * 64, "2" * 64, "lead-0", "lead", 120, "7/8",
                    None, None, .3, "direct_12")
entry = prompt_entry(project_prompt(facts, variant=PromptVariant(0, "clear articulation")),
                     implementation_sha256="a" * 64, runtime_sha256="b" * 64)
with TemporaryDirectory() as temporary:
    root = Path(temporary).resolve() / "private-cache"
    assert restore_entry(root, entry.envelope.identity) is None
    assert not root.exists()
    path = store_entry(root, entry)
    assert restore_entry(root, entry.envelope.identity) == entry
    assert (path / "restyle.cache.json").read_bytes() == entry.envelope.canonical_bytes()
    (path / "prompt.json").write_bytes(b"truncated")
    try:
        restore_entry(root, entry.envelope.identity)
    except ValueError:
        assert (path / "prompt.json").read_bytes() == b"truncated"
    else:
        raise AssertionError("corruption must never be treated as a cache miss")
```

```bash
python -m unittest tests.test_audio_restyle_cache tests.test_audio_restyle_cache_reconstruction -v
python -m flake8 aimusic/audio/restyle_cache*.py tests/test_audio_restyle_cache*.py
python -m mypy aimusic/audio/restyle_cache*.py tests/test_audio_restyle_cache*.py
```

Related: [native renderer/cache contract](audio-renderer-cache.md),
[restyle configuration](audio-restyle-config.md),
[publication safety](audio-publication-safety.md). These checks establish bounded
custody/fidelity evidence, not perceptual ranking, aesthetics or production quality.


## Native orchestration custody (2026-12-21)

`restyle_stage.py` validates all source/plan/chunk admissions before any M3 lookup.
Immutable request-side pointers in `restyle-index-v1` resolve to response-bound
complete envelopes. An existing pointer whose target is missing or corrupt fails;
it is never treated as permission to repair through a provider call.

Fresh endpoint envelopes stay provisional in private memory. Their `response.wav`
becomes a success-cache file only after the complete reconstructed candidate
passes required M2A metrics and independent candidate-entry validation. Failed
candidates retain bounded digest-only assessments in `restyle-assessments-v1`;
failed provider results use the separate failed namespace. Exact sanitized
adapter results retained in `restyle-results-v1` bind durable retry reservations.
None of these private records is a successful run receipt.

The public `restyle.json` includes canonical cache documents and audio digests,
not raw provider responses. `restyle_run_cache.py` rederives each lookup binding
from the referenced envelope and binds source, request, report and selection
records to the independently verified run. Receipt verification does not prove
provider authenticity or the omitted response samples. Private cache restore
still checks those samples and reconstruction arithmetic. See [run verification](audio-restyle-orchestration.md#artifacts-and-trust-limits).
