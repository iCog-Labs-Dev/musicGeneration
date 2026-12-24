# Verified renderer and cache boundary (C5 / C6 partial)

All contracts live in `aimusic.audio`; core imports and validate-only remain
asset-free. `render_role_stems` first builds a `StemRenderPlan`: isolated source
tracks, canonical roles (`comp` → `comping`), tuning requirements and **resolved**
renderers. Orchestration does this even on a warm cache lookup. There is no
hard-coded simple-render bypass.

## Renderer contract and failure policy

`audio/render/registry.py` defines frozen `RenderRequest`, `RenderResult`,
`RendererCapabilities`, `RendererBackend` and `ResolvedRenderer` records.

- Requests carry event-preserving isolated MIDI, effective tuning, sample rate,
  common duration/release-tail intent, output path, config and resolved asset.
- Providers probe resources without allocating a synth and return backend/code/
  native versions plus capabilities. Adapters classify only known resource-load
  failures as `MissingRendererResource`. FluidSynth DLL-load `OSError` is handled
  at import; arbitrary import defects and synthesis-time errors propagate.
- Routing uses `render.routing.<canonical-role>.default` or `.microtonal`, then
  the global backend for a missing route. Unknown backend names are errors.
- Only an explicit `allow_simple_fallback: true` permits selection-time fallback,
  and only if simple supports the request. `listening` forbids fallback.
- Execution never retries with a different renderer, even if a resource disappears
  after selection. Each result must be a regular WAV at the requested path with
  nonempty finite samples and the requested sample rate. Short outputs are padded
  to the common frame count; overlong outputs fail. Peak limiting precedes hashing.
- Application backend selection is separate: native is the default;
  `AIMUSIC_AUDIO_BACKEND=m2a` explicitly selects the optional bridge. Native defects
  never trigger bridge failover. Unknown environment values now fail clearly.

The lightweight default remains the **simple integer-pitch sine preview**.
Its capability is `direct_12`, not instrument/controller fidelity. Task **8.1**
adds `audio/render/tuning.py`: requirements use Score heights (`base + h*12/EDO`),
all applicable metadata layers and source channel events. A `direct_12` label
cannot override fractional base tuning, any nonzero bend, or nonstandard RPN
bend range/fine/coarse tuning. Integer base anchors remain on the 12-TET lattice.
A known integer-pitch Score subset can use direct-12; without Score evidence,
non-12 EDO metadata is conservatively gated.

Centered wheel resets and explicit defaults (2-semitone range, zero fine/coarse
offset) are neutral. **The former 48-semitone centered-wheel exception is removed.**
Nonstandard values require `channel_pitch`, even if later reset. RPN selection
is channel-local, null selection is a no-op, and unknown RPN/NRPN writes require
`unsupported`. Per-channel MPE exports require `channel_pitch`; explicit MPE zone
configuration requires the distinct `mpe` capability. MTS SysEx/metadata require
`mts`, while other SysEx requires `sysex`. Neither backend advertises zone `mpe`, `mts`, `sysex` or `unsupported`.
FluidSynth 2.6.2 now advertises only the proven `channel_pitch` subset below. Percussion stays drum-key based and is excluded from
pitched intent; global unverified SysEx is still gated.

Orchestration preflights original MIDI before groove, then checks expressive MIDI
again before render-cache lookup. Native admission also validates the exact
channel-pitch subset before groove/cache, and independently before native allocation.
Source-fixture original-Hz tests compare event reconstruction after groove/isolation
within one cent; this is not a general Score/imported-MIDI or audio-f0 certificate.

C6 tasks 7.1–7.3 add the [clean-room FluidSynth adapter](audio-fluidsynth.md),
optional pinned bindings, common horizon/fixed tail, aligned WAVs and attenuation-only
0.95 mix ceiling. Providers query versions without allocating a synth; fixed native
settings enter identity and are checked on creation. The opt-in native lane now
measures real 12-EDO and controlled 19-EDO output;
[results and limits](audio-testing.md) do not constitute human listening acceptance.

SoundFont selection reuses config precedence (`paths.soundfont`, then
`AIMUSIC_SOUNDFONT`; the resolver also supports explicit CLI input). An explicitly
invalid higher-precedence path is an error, not an excuse to choose another asset.
Asset **bytes**, never just a filename, enter identity. The exact resolved asset
is checked before and after each backend call, before cache publication, and
after warm restoration. Detected mutation aborts; it never publishes under the
old asset digest. These checks do not lock a SoundFont against a writer that
changes and restores it between checks. No SoundFont is needed for the default
preview.

## Interchange is not native capability

| Tuning data | Core interchange | Native MTS rendering |
|---|---|---|
| Scala subset | Supported symbolic interchange | Does not certify a renderer |
| MTS bulk tuning | Supported symbolic interchange | Unsupported |

The pure [Scala/MTS helpers](microtonal-interchange.md) validate descriptions,
not synthesis. Successful MTS decoding never changes `RendererCapabilities`.
MTS remains rejected without pitch flattening, channel-pitch substitution,
fallback rendering, cache entry or successful publication. Raw-MIDI preflight
now precedes even analysis-cache access; metadata-aware and post-groove checks
remain in place. `tests/test_audio_mts_rejection.py` exercises valid bulk dumps
against simple, portable and mocked FluidSynth with fallback both on and off.

## Identity and provenance

`render.json` at the run root (also in `stems/`) records:

- verified source/package and structure/tuning digests when a package is supplied;
- original and expressive MIDI digests and semantic planner/inferred analysis;
- normalized config/routes, fallback policy and duration/tail settings;
- each source identity/role and its `requested_backend`, `effective_backend`,
  `fallback_reason`, required tuning and capability/backend/code/native versions;
- SoundFont content digests, audio source-code digests and runtime identity;
- per-native-channel-pitch stem `tuning_evidence`: exact subset revision,
  source-track/channel/key/onset/wheel and reconstructed Hz. Stem WAV sidecars
  retain `required_tuning`, original tuning metadata, and the same event evidence.
  This data participates in the render fingerprint and verified warm restore.

The orchestrator copies original MIDI or all package payloads into private
scratch **before** parsing, package validation or reconciliation. It checks both
originals and snapshots at cache boundaries; detected mutation aborts before a
complete entry is published. A stem plan parses and hashes the same MIDI byte
buffer, and execution rejects a different input. No stage rereads user output
files as its input.

Runtime identities are stage-specific: analysis includes `mido`, `numpy`,
`pretty_midi` and `six`; expression includes `mido`, `pydantic`, `pydantic_core`,
validation support packages and `PyYAML`; rendering includes MIDI/audio dependency
versions plus each backend's declared native-library versions (including
`libsndfile` for simple). Missing optional transitive packages have an explicit
`not-installed` identity, not a newly required dependency.

Per-WAV `.json` files repeat the actual renderer/capability/asset identity,
`midi_sha256` and `output_sha256`, using relative output names. They also include
render settings, final aligned frame count and the applied peak-limiting gain. Application
backend provenance is separate from per-stem renderer provenance. Output/cache directory paths, config
source paths and SoundFont display paths are excluded from the fingerprint; equal
asset bytes at a new path can reuse a result. Upstream cache artifacts use their
final basenames, included in those stage identities, so sidecar `output_path`
and `diff_report` references resolve beside the sidecar on cold and warm runs.
No provenance serializes temporary `.pending-*` or run-scratch paths.
Legacy/canonical equivalent routes normalize to the same identity. No cross-platform byte-equality claim is made.

## Complete caches, safe restoration

Analysis, expression and render use full SHA-256 directory keys. Producers run in
unique `.pending-*` directories, never the final key directory. Every expected
artifact (including sidecars) must exist as a regular file; the exact output set
and digests are verified before `cache_manifest.json` is written **last** and the
entry directory is atomically renamed into place.

Reuse requires a complete manifest, matching fingerprint/key, exact expected
files and matching SHA-256 for **every** file. Old `_complete` markers, missing or
modified WAVs/sidecars, invalid manifests, and symlink entries are misses. A killed
process may leave a `.pending-*` scratch directory; it is never selected as a
cache hit and may be removed when no producers are running.

Warm copies retain the original bytes of WAVs and all provenance. Every stage
is copied into private scratch and reverified against the requested fingerprint
and every output digest before use. Substituting another valid entry also fails.
The run preflights all artifact names (including package reports and sidecars)
and pins both output directories before stage execution. All computation stays
outside the output tree; complete bundles publish exclusively through the same
pinned mechanism, with the stem cache manifest last. Existing files, symlinks
and hardlink/source aliases are refused, not overwritten; choose a fresh output
directory to rerun. Existing C4 safe-stem naming,
role index and `stems/rough_mix.wav` remain unchanged.

## Asset-free evidence

```bash
python -m pytest tests/test_audio_tuning.py tests/test_audio_registry.py tests/test_audio_orchestrator.py tests/test_audio_bridge.py tests/test_audio_stems.py tests/test_audio_stem_publication.py tests/test_audio_run_safety.py -q
```

Coverage includes canonical role overrides, forbidden tuning/fallback, missing
resources versus execution defects, resource availability changing before warm
lookup, each identity component, same-path SoundFont replacement, valid package
metadata changes with identical MIDI, corrupt/missing sidecars, process death,
invalid WAV results, run-wide output collision safety, byte-identical warm
restoration, MIDI/last-stem SoundFont/package mutation races, mixed package
snapshots, stable sidecar references and dependency-only invalidation.
These are contract/cache checks, **not** FluidSynth or audible tuning acceptance.

## Stage-identity migration (offline-scoring foundation)

The native cache envelope is now version **2**. Stage identities carry
`stage_identity_version: 2`; `render.json` uses **`aimusic.render/2`**, with an
**`aimusic.render-config/2`** effective-config projection. This is a deliberate
one-time cold-cache migration, not an attempt to preserve old global keys.
Existing version-1 cache directories are left alone but are not candidates.
Complete-envelope validation (exact inventory, key/fingerprint, every output
digest, regular files, private restore and input rechecks) remains mandatory.

`audio/stage_identity.py` declares code dependencies by stage. Shared routing
and asset-resolution definitions are hashed separately from the config loader's
scoring branch. `audio/spine.py` owns only analysis → expressivization → rendering;
post-render scoring executes in the orchestration wrapper, not that spine.
Do not add recursive `aimusic.audio` hashing: scorer, review, receipt and showcase
edits must not invalidate these upstream entries. When adding a render-owned
module or helper, add it to the declared dependency projection. The declaration
is deliberately conservative for shared snapshot/publication/source handling.

The new manifest retains:

- exact original-source/package/structure/tuning identities and exact MIDI consumed
  by stem planning (`expressive_midi_sha256`, even when transformation is disabled);
- semantic analysis, the enabled transformation's resolved groove spec/cleanup
  flag, original and renderer MIDI digests, and transformation diff digest;
- normalized render settings, resolved per-stem renderer/capability/runtime/asset
  identities, common duration, release tail, and render-owned code/runtime identity.

It excludes scoring enablement, profiles, floors and tolerances; budget, restyle,
search and mix/master settings; output/cache/asset display paths; and current
cache-hit/miss observations. Disabled groove settings are also absent because no
transformation consumed them. Changing only excluded settings leaves the render
manifest bytes and upstream cache keys unchanged. Changing a declared renderer,
asset, dependency, render setting, source or transformation identity still causes
render invalidation. There is no cross-platform PCM identity claim.

### Legacy readers and claim boundaries

`validate_render_manifest` distinguishes the old **schema-less full-config**
shape from `aimusic.render/2`; mixed or unknown shapes fail. Its
`allow_legacy=False` mode refuses old evidence. Review admission accepts old
manifests only with their original version-1 envelope and accepts migrated
manifests only with version 2. It never treats historical scoring settings as the
current invocation's settings. Review/showcase consumers understand the new
projection while retained legacy archives remain readable; rhythm/note scoring,
CLAP/FAD and other existing showcase exclusions do not acquire passing claims.

### Separate run receipt API

`audio/run_receipt.py` provides frozen `AudioRunReceipt`, `build_run_receipt`, and
an optional create-only `publish_run_receipt`. The receipt wire schema is
`aimusic.audio-run/1`, the filename is **`audio.run.json`**, and the maximum encoded
size is **64 KiB**. It binds current stage enablement and scoring configuration,
explicit statuses, cache counters, the render manifest digest/size, and optional
`score.targets.json` / `score.report.json` references. Configuration depth/count,
reference inventory and counters are bounded. A claimed passed scoring status
requires both score references; the receipt itself is not metric admission.

Enabled native scoring automatically stages the receipt after graph admission.
Receipts are not auto-published for disabled runs: their existing inventory is unchanged
(`*.analysis.json`, reconciliation/source files when applicable,
`*.expressive.mid` with sidecars when enabled, `render.json`, and `stems/*` with
its duplicate render manifest and cache envelope). Enabled runs add exactly
`score.targets.json`, `score.report.json`, and `audio.run.json` at the run root.
The receipt joins the run-wide create-only transaction after all gates; it is
never published early or placed in the render cache. Warm/cold render
bytes remain equal; current execution receipts may differ.

### Rollback and failure behavior

Disabling scoring leaves the migrated render cache reusable. It does not rewrite
or delete immutable old manifests, receipts or reports. Reverting to the old
cache implementation may reuse old version-1 entries; version-2 code never treats
those entries as migrated results. Publication collisions and detected input,
cache or output mutations still abort the existing transaction and preserve
unrelated files. Required failed or unmeasured scoring evidence aborts successful
run publication: diagnostic reports remain private and are not copied into an
admitted run. A failed run does not erase previously valid upstream caches.

### Transformation diff integrity through publication

The spine retains the exact transformation diff digest, size and file identity
used in `render.json`. Cache input checks reverify that retained identity before
lookup and publication, and after restoration. A retained `RenderEvidence`
record carries it to final run publication; it is not recaptured from potentially
changed bytes. While both root and stem transactions remain open, the publisher
rechecks the private diff, the published diff and both exact manifest copies.
Any mismatch rolls back newly published run files while preserving unrelated
files. A previously valid cache entry may survive a later run-publication failure;
it must still pass normal cache validation on reuse.


### Native post-render scoring cache

The implemented order is analysis → optional expressivization → successful
native stem rendering/restoration → optional scoring → run publication. Enabled
scoring without rendering is rejected before stage effects. The optional `m2a`
bridge rejects enabled scoring locally before upstream, budget, cache or output
effects; disabled bridge behavior is unchanged.

`scoring/stage.py` owns an independent version-2 stage identity: the exact full
request, canonical targets, source-track bindings, independently admitted Score
tuning intent, complete render-envelope digest, expanded profile, scorer sources,
scoring integration/receipt sources, runtime and numerical identities. Each entry
contains exactly `score.targets.json`, `score.report.json`, and
`cache_manifest.json`. Scoring settings/code do not enter analysis, expression or
render keys; enabling scoring, or changing a floor/tolerance/profile, reuses
identical render files. Current expanded scoring settings and per-run cache
observations belong in `audio.run.json`; hit/miss never alters canonical reports.

Native admission verifies the render envelope and exact role index. It checks
each isolated MIDI against its source-track projection and binds its WAV digest
through the renderer receipt's `midi_sha256`/`output_sha256`. The rough mix is
selected only by the role index's explicit generated-artifact reference. There
is no filename-based role inference or nearby-file discovery in scoring.
Package tuning frequencies come from original Score pitch heights plus admitted
EDO/base-tuning metadata, not from renderer MIDI frequencies or candidate audio.
Unsupported or ambiguous controlled evidence remains rejected.

Every native admission/scoring payload is captured with a bounded retained
file-identity read. Its actual collected size and digest must equal the retained
identity before it can become a reference, target, request or report input.
Admission and DSP consume that one immutable byte set, not later pathname reads.
Missing MIDI track-name events normalize to the renderer's empty-string name;
conflicting explicit names remain errors. Raw and imported unnamed MIDI have
cold/warm coverage.

Cold and privately restored warm reports use the same canonical producer and
independent graph validator, exact local candidate bytes, expected targets and
admitted source/intent mappings. Existing corrupt scoring envelopes or reports
are errors, not silent misses/repairs: remove the rejected entry explicitly before
retrying. A concurrent winner must pass those same checks. Legacy version-1
entries cannot enter the migrated scoring cache.

Candidate, renderer-input, transformation-diff, manifest, configuration and report
identities are rechecked through final publication while both run transactions
remain open. Public readback checks the transaction-owned file identity through
the retained POSIX descriptor or Windows handle, then hashes bounded bytes; an
identical-looking pathname decoy cannot replace that ownership. A create-only publication group retains both root and stem rollback ownership
through all participant precommit checks and commit-journal writes. Even a late
root failure rolls back newly owned artifacts in both directories, not unrelated
files. Cache transactions are outside this group. Existing trusted-local, non-crash-atomic and post-commit
cleanup/recovery limits in [publication safety](audio-publication-safety.md) still
apply. The receipt is evidence of checked status, not a perpetual integrity lock.

Integration evidence: `tests/test_audio_scoring_orchestration.py` runs synthetic
simple-backend cold/warm, invalidation, provenance, tamper, race, ordering and
rollback controls. `tests/test_audio_scoring_windows.py` executes the real Windows
workspace/coordinator through a simulated handle API. Neither is optional
FluidSynth acceptance nor a native Windows synthesis/publication certification.


Scoring output validation and publication now share one immutable captured
payload set. Both an existing entry and its private restored capture are validated
semantically using their exact targets/report bytes; no validator reopens a path
to choose different bytes. Restored output is written from that validated set,
and targets/report/receipt reads remain bound to their retained output identities
and expected sizes/digests. Re-signed noncanonical cache reports fail even if a
transient canonical replacement is visible to a later pathname read. Such a
failure publishes neither a success receipt nor a cache-hit run.

The run evidence also binds publicly emitted expressive MIDI and imported
`source.mid`, not just their private scoring inputs. Transaction-owned readback
compares their exact sizes/digests, catching same-inode edits during final
verification. These checks use the same POSIX and simulated Windows group rollback
controls as candidate and report verification; native Windows certification is
still a separate lane.


The generic run-publication group now retains expected sizes/digests for every
participant and rechecks all published bytes after participant preparation and
staged-link disposal, after commit-journal writes, and immediately before the
shared commit decision. Scoring evidence joins those repeated gates. This closes
the gap where root disposal could mutate an already checked stem, report or MIDI
in place. Publication attempts are retained before the syscall so caught
post-link/pre-journal interruptions still remove owned outputs.

POSIX rollback quarantines and classifies the actual occupant before deleting an
owned object. A raced competitor is restored without replacement or retained in
quarantine if another writer blocks restoration; replacement backups are also
restored without overwriting competitors. Windows uses retained-handle disposal.
These are trusted-local exception/recovery guarantees, not unrestricted-writer
atomicity or multi-directory crash recovery. Cache publication stays create-only
and outside the run group; generic publication dependencies remain declared in
stage identities.
