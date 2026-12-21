# Offline audio fidelity scoring

`fidelity-v1` defines contracts for deterministic, offline, reference-aligned
admission, not general audio quality or musical taste. Implemented library scope:
frozen contracts/profile validation, canonical MIDI targets, bounded snapshots,
create-only publication helpers, deterministic rhythm/monophonic-note scorers,
complete graph admission/verification, and direct offline score/verify commands.
The direct commands and native post-render graph have focused, asset-free
synthetic acceptance; this is not broadly certified production quality. The
optional FluidSynth lane was refused before rendering because approved asset and
binding prerequisites were absent, so native FluidSynth scorer acceptance remains
`unmeasured`; see the [dated M2A record](audio-m2a-acceptance-2026-12-21.md).
Controlled tuning reuses `tuning_check`; it does not certify polyphonic f0. See
[audio configuration](audio-config-skeleton.md#offline-fidelity-scoring-profile)
for its disabled-by-default profile and support matrix.

## Direct reference requirements

Target derivation consumes the exact renderer-input MIDI bytes together with a
path, SHA-256 digest, byte size, and kind. Type 0 and type 1 PPQN MIDI are
supported. The reference must contain deterministically paired notes; ambiguous
overlap, unmatched notes, unreleased sustain, unsupported lifetime controls,
or contradictory tempo/tuning evidence is rejected. Candidate audio is not an
input to target derivation.

When the renderer-input MIDI differs from the admitted original, every step
must be connected by digest-bound transformation provenance. Target times come
from the final renderer-input MIDI—not from the pre-expressivization Score.

An admitted RenderPackage can prove more than a standalone MIDI file. Its
private snapshot binds and cross-checks `score.json`, `structure.json`,
`tuning.json`, `manifest.json`, the original MIDI, reconciliation evidence, and
optional BeatState bytes. Package roles are authoritative only while each
renderer source-track identity remains linked to the reconciled original track.

For imported MIDI, role mappings are explicit caller declarations. Track names,
programs, and caller labels do not manufacture Score provenance or controlled
tuning intent. Imported references therefore record those evidence limits even
when event-level channel pitch can be represented.

The generated sidecar uses schema `aimusic.audio-fidelity-targets/1` and binds:

- `renderer_input`, `original`, and ordered `transformations` identities;
- MIDI type and ticks per beat;
- per-note onset, release, sustain-expanded sounding end, track, role, drum key,
  and supported event-pitch state;
- source-track records and exact-tick onset groups; and
- explicit limitations.

Canonical bytes and their SHA-256 digest are independent of candidate audio.

## Metric states

The complete metric-state vocabulary is: `passed`, `failed`, `unmeasured`, and
`not_applicable`.

- `passed`: a supported finite measurement satisfies its declared hard floor.
- `failed`: a supported evaluation violates a hard floor or the complete controlled
  tuning gate; missing window measurements stay explicit rather than becoming zero error.
- `unmeasured`: the metric could not make a supported claim for this artifact.
- `not_applicable`: the metric does not apply to the declared artifact domain.

Required evidence that is absent, malformed, non-finite, `unmeasured`, or
`not_applicable` cannot be admitted. A weighted value never changes that
decision. A required `unmeasured` record is permitted only in a failed diagnostic
report; a required `not_applicable` record is invalid. `fidelity-v1` requires
`ranking: null` (no scalar ranking).

Report records check complete candidate coverage, input roles, all three metric
states, profile floors/directions, and nonnegative integer match counts. Count
ratios must agree within a fixed serialization tolerance of `1e-9`, independent
of configurable DSP epsilon. `FidelityReport.validate_bindings(request, targets)`
also checks the full request/profile/input identities, exact target bytes, and
target renderer-input identity and target internal relationships. Complete graph
reports additionally receive independent coverage, domain, matching and aggregate
validation. Local-byte verification and MIDI rederivation are available through
`validate_score_report(..., inputs=...)`; feature extraction is not repeated.

## Rhythm evidence means onset fidelity

The library rhythm metric compares independently detected candidate-audio onset times
with onset groups derived from the exact MIDI sent to the renderer. Matching is
one-to-one within the configured onset tolerance. Its precision, recall, and
F-score therefore answer only whether expected attacks occurred at the expected
times and whether unsupported extra attacks appeared.

The metric does **not** claim that groove feels good, timing is stylistically
appropriate, instruments are recognizable, a mix is balanced, or audio has
production/mastering quality. It does not measure CLAP similarity, FAD,
polyphonic transcription, or aesthetics. Silence and truncated media cannot be
promoted to passing evidence, and unsupported analysis remains explicitly
`unmeasured`.

The complete report binds the onset tolerance, numerical epsilon, analysis identity,
raw true-positive/false-positive/false-negative counts, hard floor, metric
state, and input digests. Those fields—not prose or a listening impression—are
the required rhythm-fidelity evidence, not a claim that integrated/native acceptance has passed.

## Complete graph admission and verification (library boundary)

`aimusic.audio.scoring.graph.produce_report` now combines the implemented rhythm,
monophonic-note and controlled-tuning evidence into the canonical
`score.report.json` graph. `ReferenceTargets.canonical_bytes()` supplies
`score.targets.json`; `validate_targets` rejects incomplete sidecars and
contradictory note, track, onset, pitch, provenance and timing relationships.
The producer takes immutable candidate bytes, an explicit admitted source-track
mapping, the full scoring request, independently derived targets, and optional
original tuning intents. The producer rederives targets from exact renderer MIDI
(use `reference_bytes` for transformed inputs), rejecting structurally plausible
but rewritten timings. It does not discover files, publish, cache, or invoke
orchestration. Direct commands wrap this producer; post-render integration is a
separate boundary.

`validate_score_report` reconstructs the request and checks exact canonical bytes,
all requested artifacts, source-track identities, target digest, scorer source
fingerprint, runtime and numerical settings, limitations, and role aggregation.
It recomputes onset matching, note matching/counts and all tuning checker gates
from recorded candidate evidence, **without extracting waveform features again**.
Passing `inputs` additionally checks exact local file bytes, rederives target
semantics from renderer MIDI and original provenance, and checks PCM metadata.
Without `inputs`, verification establishes internal graph consistency only; a
hash is not an authenticity signature. `expected_targets` can bind a separately
derived reference as well. Original controlled frequencies remain explicit
admitted source evidence, never estimates copied from the candidate waveform.

Admission is a conjunction, not a weighted quality score:

- Every artifact must cover its independent reference activity horizon. Pitched
  notes use sustain-expanded `sounding_end`; percussion uses onset plus the
  profile's onset tolerance, **not** drum note-off. Candidate duration plus the
  declared activity tolerance and numerical epsilon must reach that horizon.
  Optional renderer release tail is excluded.
- Every profile-required metric must pass. Unsupported relevant positive-weight
  evidence is required failed diagnostic evidence, not silently ignored or
  renormalized. Deliberately inapplicable drum pitch metrics remain excluded.
- Controlled tuning retains coverage, confidence, frequency range, per-tone,
  mean and P95 gates. A failing per-tone gate cannot be replaced by a passing
  scalar P95. Missing frequency observations can produce a valid `failed`
  diagnostic with a null P95, not invented zero error.
- Same-role raw counts are summed before precision/recall/F1; role and root
  admission still require every constituent artifact's admission. Mix note
  aggregation requires the complete digest-bound source-stem inventory; mix
  tuning remains `unmeasured`, never promoted from monophonic evidence.
- Ranking stays absent (`null` in the retained aggregate record). Cache status,
  timestamps and publication paths are not part of canonical scoring evidence,
  so repeated production and validated reload preserve identical report bytes.

The four metric states remain `passed`, `failed`, `unmeasured`, and
`not_applicable`. No graph result certifies CLAP/FAD, general polyphonic f0,
mastering, recognizability, aesthetic preference, or production quality.
`tests/test_audio_scoring_graph.py` includes real MIDI-derived positive fixtures,
a late truncation whose rhythm and note floors still pass, per-tone tuning
failure with passing P95, missing mix stems, and target/report/input tampering.

For executable direct command examples, stream/exit semantics, and the lightweight
verification boundary, see [direct scoring and verification](audio-scoring-cli.md).


## Native orchestration integration

Set `stages.scoring: true` only for an explicitly supported profile. Native
orchestration scores after successful rendering and before any run-wide
publication, using the same graph producer and independent validator as direct
scoring. Exact role-index/source-track identities and renderer receipts bind all
stems and the rough mix; canonical targets use renderer-input timing. Original
Score tuning intent remains independent of both that MIDI and the waveform.

Successful enabled runs add `score.targets.json`, `score.report.json`, and the
bounded `audio.run.json` receipt to the existing run/stem inventory. Required
failed or unmeasured evidence raises and publishes no admitted run; unlike the
direct diagnostic command, orchestration does not publish failed diagnostics.
Disabled runs import no scoring stage and retain their original inventory.

Scoring-only changes invalidate only scoring, not rendering. Warm reuse checks
the complete cache envelope, targets, report graph, native bindings and exact
local bytes before publication. Invalid cache evidence is an error rather than
an automatic repair. Current expanded profile and per-run cache status live in
the receipt, never cached `render.json`. See [cache ordering, migration and
rollback](audio-renderer-cache.md#native-post-render-scoring-cache).

Default positive tuning weight cannot turn unmeasured mix tuning into a pass;
unsupported domains require a deliberately compatible configuration, not silent
weight renormalization. Synthetic simple-render tests demonstrate integration
mechanics only. The approved same-machine FluidSynth cold/repeat/warm procedure
completed with deterministic `quality_failed` evidence and no admitted success.
Native Windows scorer acceptance remains `unmeasured`; simulated Windows handle
tests are not native certification. See the
[dated acceptance record](audio-m2a-acceptance-2026-12-21.md).
