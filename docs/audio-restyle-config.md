# M3 restyle configuration

This is the configuration contract for [native M3 orchestration](audio-restyle-orchestration.md).
Loading a configuration never calls a provider, reads a credential, opens a
cassette, reserves budget, creates a cache, or publishes audio. Implementation
and review tasks are tracked in the
[OpenSpec change](../openspec/changes/complete-midi2audio-one-restyle-endpoint/tasks.md).
No live invocation or provider-quality acceptance is claimed here.

## Dormant profile and explicit modes

`load_audio_config("m3")` overlays packaged defaults with
[`m3.yaml`](../aimusic/audio/resources/m3.yaml). The checkout equivalent is
[`config/audio.m3.yaml`](../config/audio.m3.yaml); checkout and packaged default
files are identical. All shipped profiles leave **prompts and restyle off**.
MIDI-GPT and microtonal diffusion also remain off.

The loader's explicit `restyle_mode` keyword enables prompts, restyle and scoring
as one configuration transition. It does not authorize a paid invocation:

```python
from aimusic.audio.config import load_audio_config
from aimusic.audio.restyle_config import RestyleConfig

idle = load_audio_config("m3")
mock = load_audio_config("m3", restyle_mode="mock")
replay = load_audio_config("m3", restyle_mode="replay")
assert not idle.stages.prompts and not idle.stages.restyle
assert RestyleConfig.from_json(mock.restyle.canonical_bytes()) == mock.restyle
identity = mock.restyle.sha256
```

| Mode | Execution contract |
| --- | --- |
| `null` | Disabled; prompts/restyle must remain off. |
| `mock` | Deterministic in-process fixtures; no credential or network. |
| `replay` | Separately supplied validated cassette; no recording or network fallback. |
| `live` | Requires a local credential and separate per-command paid authorization before any DNS/HTTP or persistence effect. |

There is no automatic mode or missing-credential fallback. A live configuration
is **not** permission to spend. Credentials, paid-call authorization, cassette
locations and diagnostic destinations are execution inputs, not profile fields.
Cassette recording requires separate explicit operator authorization and an
external destination; it is not a CLI execution mode. The YAML examples below
demonstrate parsing; [runnable mock/replay commands](audio-restyle-orchestration.md#reproducible-offline-workspace)
also supply a compatible fixture, explicit mode and replay cassette.

## Offline YAML examples

Each YAML block is a complete **overlay**, not a replacement for packaged
settings. Save a block to a file and pass its `Path` to `load_audio_config`.

Dormant, with the same one-candidate bounds as the `m3` profile:

```yaml
stages: {prompts: false, restyle: false, scoring: false}
restyle: {mode: null}
search: {strength_grid: [0.7], prompt_variants: [0], seeds: [11], max_candidates: 1}
budget: {max_endpoint_calls: 8, max_usd_estimate: 1.0}
```

Explicit mock configuration:

```yaml
stages: {prompts: true, restyle: true, scoring: true}
restyle: {mode: mock}
search: {strength_grid: [0.7], prompt_variants: [0], seeds: [11], max_candidates: 1}
budget: {max_endpoint_calls: 8, max_usd_estimate: 1.0}
```

Explicit replay configuration (cassette validation occurs at execution, not
while parsing):

```yaml
stages: {prompts: true, restyle: true, scoring: true}
restyle: {mode: replay}
search: {strength_grid: [0.7], prompt_variants: [0], seeds: [11], max_candidates: 1}
budget: {max_endpoint_calls: 8, max_usd_estimate: 1.0}
```

Enabled restyle requires analysis, render, prompts and compatible `fidelity-v1`
scoring. Unsupported metrics, unknown M3 fields, missing effective fields,
non-finite numbers, duplicate/empty search values, inconsistent stages and
out-of-bound values fail before effects. YAML overlays may inherit required
fields; serialized effective records may not.

## Bounded contract and identity

`AudioConfig.restyle` is a frozen `RestyleConfig` with frozen provider, prompt,
chunk, search, retry, budget and selection records. Its closed
`aimusic.restyle-config/1` projection serializes as sorted compact UTF-8 JSON,
with finite numbers and one trailing newline. SHA-256 identifies those exact
bytes. Input JSON is limited to 65,536 bytes; duplicate object keys are rejected.
The identity binds mode, template, provider contract, local price-estimate
version, scorer settings, microtonal policy and selection order. It excludes
credentials, raw unrelated configuration and local execution paths. Existing
render-owned identities remain separate; this does not invalidate render caches.

The supported configuration pins the synchronous Stable Audio 2 A2A route and
`stable-audio-2.5`, **not** the newer asynchronous Stable Audio 3 route:

- Endpoint: `https://api.stability.ai/v2beta/audio/stable-audio-2/audio-to-audio`.
- Local provider-contract version: `stable-audio-2-a2a/2026-12-21`; WAV only.
- Source/chunk duration: 6–190 seconds. At most 128 chunks; overlap 0–8 bars,
  resolved to frames by the structural planner. No implicit resampling/downmix.
- Positive plus negative prompt limits sum to at most 10,000 characters.
- At most 16 strengths, 8 prompt variants and 32 explicit nonzero seeds;
  their product must fit `max_candidates` (maximum 4,096). This is per-role
  search configuration, not permission to execute every role/chunk product.
- At most 5 attempts, exactly one bounded delay per possible retry; only
  transport, rate-limit and server errors can be configured retryable.
- At most 10,000 calls and USD 1,000 estimated budget. Zero budget is valid and
  does not imply free provider access. Execution must reserve before each call.
- `local-estimate/1` declares 8 credits and USD 0.10 per attempt as a **local
  estimate**, not a current price quote or account balance. An operator must
  review estimates before separately authorizing live use.
- Selection is `bounded_fidelity_lexicographic_v1`: canonical metric-name order
  (`notes_f1`, `rhythm_f`, `tuning_cents_p95`), higher/higher/lower directions.
  No weights or scalar/aesthetic ranking are configured for selection. M2A
  scoring weights remain admission configuration, never a combined rank.

Provider fields and limits were checked against the
[Stable Audio 2 A2A reference](https://docs.stability.ai/api-reference/stable-audio-2/audio-to-audio).
External models, limits and prices can change; the versioned local contract is
not a promise of permanent service compatibility. Tuning floors and unsupported
MTS/MPE domains are unchanged. These settings establish no aesthetic, mastering,
production-quality or M2B perceptual claim.

## Optional dependency boundary

Configuration needs only `[audio]` (the pure record module uses the standard
library). `pip install -e ".[audio-restyle]"` adds `[audio]` plus the narrow tested
ranges `httpx>=0.29.0,<0.30` and `vcrpy>=8.2.0,<8.3`. No bridge, heavyweight model,
HTTP client or replay library is imported by core, CLI help, or configuration
loading. The tested installed versions were HTTPX 0.29.0 and VCR.py 8.2.1.
The ranges follow the [HTTPX release notes](https://github.com/encode/httpx/blob/master/CHANGELOG.md)
and [VCR.py compatibility notes](https://github.com/kevin1024/vcrpy/blob/master/docs/installation.rst).

Verification (no live credentials, external renderer assets or paid provider access):

```bash
python -m pytest tests/test_audio_restyle_config.py tests/test_audio_restyle_install.py tests/test_audio_wheel.py tests/test_architecture.py -q
```

The wheel tests build/install offline outside the checkout, supply only named
installed dependency distributions, and run isolated imports. Install
`.[audio-restyle,dev]` to exercise the optional dependency lane; core/audio
lanes do not require it. All YAML examples above are parsed in checkout and
isolated installed-wheel tests. The wheel also executes the native mock/replay
CLI and standalone verifier against a synthetic RenderPackage outside the checkout,
with socket access forbidden.
