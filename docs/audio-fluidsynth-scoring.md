# Optional FluidSynth scorer acceptance (OpenSpec 7.3)

**Procedure implemented; completion does not imply a passing quality gate.** The earlier
renderer/listening tests do not enable scoring and are not acceptance for
`complete-midi2audio-offline-fidelity-scorers` task 7.3. This separate procedure
leaves that lane unchanged. Providing prerequisites is not a promise that an
asset's timbre will pass the bounded note estimator.

## Exact command

Use a POSIX Python **3.11+** audio/dev environment, without `-O`. The installed
binding and native runtime must match the caller's already-approved manifest.
Use the [existing manifest contract](audio-testing.md#native-opt-in-manifest-contract-and-12-edo-evidence-2026-11-02),
including explicit license approval, pinned provenance, versions, and the actual
local SoundFont SHA-256. No approval is inferred from an old report or an asset
found on disk. No asset, library or model is downloaded by this procedure.

Set `PYTHON` to that environment's absolute Python executable, `MANIFEST` to the
approved local JSON file and `EVIDENCE_PARENT` to an **existing absolute directory
outside the checkout**. The procedure resolves this existing parent strictly
before creating the fresh root, and uses only the canonical path thereafter.
Thus macOS `/var/folders/...` resolves to `/private/var/folders/...` rather than
passing a symlink-containing spelling into publication. Existing external
aliases and `..` components are resolved once; a resolved checkout path (including
an alias into it), missing target, non-directory, or relative parent is rejected.
The printed/output root is canonical. This does not relax publication's own path
restrictions or provide a sandbox against concurrent hostile filesystem changes.
Then, from the checkout:

```sh
set -eu
: "${PYTHON:?Set the audio/dev Python executable}"
: "${MANIFEST:?Set the approved local FluidSynth manifest}"
: "${EVIDENCE_PARENT:?Set the existing external evidence directory}"
AIMUSIC_RUN_FLUIDSYNTH_SCORING=1 \
AIMUSIC_FLUIDSYNTH_MANIFEST="$MANIFEST" \
AIMUSIC_FLUIDSYNTH_ARTIFACTS="$EVIDENCE_PARENT" \
"$PYTHON" -m tests.fluidsynth_scoring_evidence
```

The equivalent opt-in test (not the older renderer lane) is:

```sh
AIMUSIC_RUN_FLUIDSYNTH_SCORING=1 \
AIMUSIC_FLUIDSYNTH_MANIFEST="$MANIFEST" \
AIMUSIC_FLUIDSYNTH_ARTIFACTS="$EVIDENCE_PARENT" \
"$PYTHON" -m pytest tests/test_audio_fluidsynth_scoring.py::FluidSynthScoringAcceptance -q -s
```

Only the native test skips when its flag is absent. The executable always
requires explicit opt-in. After opt-in, absent/mismatched manifest, approval,
asset hash, binding/native runtime, incompatible profile/domain, or failed gates
are **errors, never skips or simple-backend fallback**. Native Windows is not
admitted by this procedure. Preflight failure exits nonzero before creating an
evidence directory; later setup/runtime/procedure failures retain `summary.json`
with `status: failed` and `procedure_complete: false`. A verified quality-gate
failure instead continues through all three runs; it never becomes an admitted
public output.

The executable exits **0** only for `status: passed`; **2** means all three runs,
cache checks and comparisons completed with `status: quality_failed` and
`procedure_complete: true`; **1** means a setup/runtime/procedure error (or a
nondeterministic comparison). Exit 2 is retained negative quality evidence, not
an acceptance pass. With `set -e`, either nonzero result stops the shell command;
inspect the printed root's summary. The optional unittest also runs all three
cases before failing its final acceptance assertion for `quality_failed`.

## Fixed bounded workload and profile

- Project the **first bar** of `demo_sources fixture-12`, seed 11, onto only bass
  and lead. Preserve notes, ticks, channels, velocities and programs (33 and 81,
  zero-based); omit drums/comping. There are two bass notes and eight lead notes,
  on separate monophonic source tracks, plus the generated rough mix. The MIDI
  horizon is two seconds; the configured tail remains separate from activity.
- Use `listening` rendering, explicit `stages.scoring: true`, no fallback, no
  expressivization, prompts, restyle or mastering. The source is imported MIDI,
  not a reconciled Score or independent controlled-tuning intent.
- Use enabled **`fidelity-v1`**, max polyphony 1, weights rhythm **0.5**, notes
  **0.5**, tuning **0**. Keep default rhythm floor **0.85**, note F1 floor **0.70**,
  tuning P95 floor **15 cents**, and default tolerances unchanged.
- Tuning weight zero is a declared scope restriction, not a relaxed tuning
  floor: direct-12 imported bass/lead tuning is `not_applicable`; mix tuning
  stays `unmeasured`. A positive mix-tuning weight would make this workload
  incompatible. Notes remain required on the stems; mix notes are bound stem
  aggregation, **not** polyphonic transcription of the mix.

The procedure checks this setup before rendering, then performs **cold** in
`cache-a`, independent **cold-repeat** in `cache-b`, and **warm** in `cache-a` in
one process on one machine. It fails rather than adjusting floors/tolerances in
response to measured audio.

## Output and verification contract

After preflight stdout prints `Scorer evidence (local only): <external path>`.
The fresh `fluidsynth-scoring-*` directory retains:

- `asset.json`: approved manifest fields; `manifest.sha256`: digest of the exact
  supplied manifest bytes; `config.json`: actual requested settings;
  `source.mid`: the bounded deterministic reference.
- On passing admission, `cold/`, `cold-repeat/`, `warm/` contain original/isolated
  MIDI, WAVs, render manifest and role index, **`score.targets.json`**,
  **`score.report.json`**, and **`audio.run.json`**. Each failed admission leaves
  that public run directory empty. A completed `quality_failed` procedure creates
  no success receipt anywhere.
  `cache-a/` and `cache-b/` retain separate production render/scoring caches.
- `diagnostics/<run>/`: exact captured inputs, canonical targets/report and native
  render provenance, independently reverified against the supplied source. These
  are **unadmitted diagnostic snapshots**, not public successful runs. Cold and
  cold-repeat compute their reports independently. Warm successful production
  cache reuse creates no new diagnostic snapshot; warm failed-report reuse does
  retain a snapshot of the restored report and current inputs, without DSP.
- `cache-{a,b}/failed-scoring-diagnostics/<key>/`: a harness-only cache for **failed**
  reports, marked `admitted: false`, schema `aimusic.unadmitted-scoring-cache/1`.
  It is separate from the production `scoring/` cache and cannot publish a run.
  Its identity binds the request, targets, scorer/runtime, source-track mapping,
  tuning intents and every captured input digest. Exact inventory, envelope,
  canonical report, target semantics and current input bindings are validated on
  every restore. Corrupt entries abort rather than recompute or repair.
- `summary.json`: canonical JSON schema
  **`aimusic.fluidsynth-scoring-evidence/2`**. Top-level fields include `status`,
  `execution_kind`, `procedure_complete`, `limitations`, `profile`, `runtime`,
  `asset`, `source_sha256`, `runs`, and `comparisons`; procedure failures add
  `failure` with bounded exception type/message. Runtime records Python
  build/executable, OS/machine and queried native versions. Verified run entries
  record elapsed seconds, cache hit/miss maps, artifact digests (three on passed
  admission, targets/report only on failed admission), candidate digests, scorer
  source identity/numerical runtime, and per-artifact role/domain and metric
  `state`, `value`, `floor`, `required`, and `reason`. Each entry includes its
  `gate_state`, relative `evidence_directory` and a separate `scoring_cache`
  `{scope, hit, miss}` record. Scope is `production` on admitted runs or
  `unadmitted_diagnostic` on failed runs. Production counter maps remain unchanged:
  a failed scoring gate has **no successful production scoring hit/miss or entry**.
  Failed diagnostics still record their separately measured diagnostic scoring
  hit/miss. Unavailable measurements are not filled with invented values.

Each retained public or diagnostic snapshot binds its `source.mid`
**byte-for-byte to the separately supplied reference**, not a path selected by a report. With expression
disabled, those same external bytes are both original and renderer input.
Production `native_inputs.admit_render` revalidates the render envelope's complete
flag, version, key, fingerprint and output digests, exact isolated MIDI against
source-track events, WAV sidecar MIDI/audio/backend/code identities, role index,
and the stem/root render-manifest copies. Extra unbound stem entries and published
symlinks are rejected. Resigning an envelope cannot authorize substituted MIDI
or contradictory sidecar provenance.

The admitted mapping must contain exactly source tracks 1/bass and 2/lead. Targets
are independently derived from the supplied bytes and admitted roles; the complete
request is reconstructed from admitted candidate files and the configured profile,
not trusted report paths. The **independent serialized verifier** then checks the
report against that request, those expected targets and actual local bytes,
including PCM metadata. Report source-track bindings must equal the production-
admitted mapping. On passed admission the receipt is canonical, has the requested
stage/profile settings, and binds the independently admitted render identity plus
the verified target/report bytes. Failed diagnostics instead require its absence. Supplied asset/runtime and no-fallback checks still apply.
This is structural, matching and byte verification; it does not repeat waveform
feature extraction.

Procedure completion requires:

1. Cold and independent-repeat render/scoring **misses**; warm render/scoring
   **hits**. Render counters are always production counters. Scoring counters
   use the explicitly recorded scope: successful production cache or unadmitted
   diagnostic cache. Receipts agree with the runner only where admission passed.
2. Exact canonical target/report bytes (and thus digests) equal across all three
   runs; candidate digests equal on this machine.
3. If admission passed, cold receipt bytes equal and warm receipt equal **except**
   its intentionally different hit/miss maps. All receipt digests are recorded.
   If admission failed, receipts are absent; both receipt comparisons are JSON
   `null` (not applicable), not invented equal receipts.
4. All three gate states agree; every retained snapshot is reverified after the
   sequence. `procedure_complete` is true only after every required check.

`status: passed` additionally requires successful admission and all five
comparisons true: `targets_bytes_equal`, `report_bytes_equal`,
`candidate_bytes_equal`, `cold_receipt_bytes_equal`, `warm_receipt_semantics_equal`.
`status: quality_failed` requires three verified failed admissions, true target,
report and candidate comparisons, null receipt comparisons, and no public
success outputs. It exits 2 and preserves all measured failures; floors and
profile settings are unchanged.

Only the exact production quality-gate rejection following an independently
verified failed report is handled as bounded negative evidence. Missing inputs,
malformed diagnostics, cache tamper, runtime errors, unexpected publication, or
comparison failures abort with exit 1 and `status: failed`; partial prior runs
are not a completed procedure. Inspect `summary.json`; WAVs, diagnostic reports
or `procedure_complete: true` alone are not quality acceptance.

There is **no** cross-platform PCM claim, broader note/timbre guarantee,
controlled-tuning acceptance, native Windows evidence, CLAP/FAD, recognizability,
mastering, aesthetic or production-quality certification. Do not commit or
upload generated media, caches, private manifests or reports automatically.

## Asset-free harness regression

```sh
"$PYTHON" -m pytest tests/test_audio_fluidsynth_scoring.py -q
```

With the opt-in flag unset, the native case skips and no asset is opened or
retrieved. Contract tests use temporary, cleaned-up simple-backend data and
mocked prerequisites; they label their output `synthetic_contract_only`, not
native evidence. Tests cover setup refusal, manifest approval/hash/version
checks, unsupported domains, canonical output/candidate tampering, and retained
silent-render cold/repeat/warm failures with no admitted receipt, exact failed
warm-cache validation without DSP, cache tamper refusal and distinct exit codes.
Separate regressions corrupt published source MIDI, isolated MIDI, WAV sidecars, the render envelope and its
manifest copy (including envelope-resigned substitutions). Parent tests cover
portable canonicalization, external aliases, checkout-alias rejection, and the
standard unresolved macOS `/var` alias where available. They invoke actual
publication path admission but never execute a native asset.
