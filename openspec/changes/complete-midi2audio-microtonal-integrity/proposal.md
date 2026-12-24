# Proposal

## Why

The native audio path can demonstrate a narrow, measured 19-EDO channel-pitch subset, but MUS-35 remains incomplete: scale interchange is absent, MTS logic is not reusable, and no runtime boundary prevents unsupported microtonal material from reaching a future diffusion endpoint. Completing this integrity boundary now preserves the fail-closed dependency order before the offline-scorer and paid-restyle milestones advance.

## What Changes

- Add pure, deterministic Scala scale parsing and writing for EDO-generic tuning interchange, including canonical 12-EDO and 19-EDO fixtures and strict malformed-input rejection.
- Extract reusable MTS bulk-tuning encode, decode, and validation helpers while preserving the MIDI bytes currently emitted by symbolic export.
- Keep native MTS audio rendering explicitly unsupported unless a renderer path is independently certified.
- Add one side-effect-free microtonal endpoint-admission boundary that consumes `allow_microtonal_diffusion` before any endpoint invocation, budget mutation, cache write, or publication.
- Require complete passing controlled tuning evidence before explicitly enabled microtonal material may cross that boundary; reject missing, partial, unmeasured, non-finite, or failed evidence.
- Preserve the current bounded claim: controlled monophonic evidence is measurable, while polyphonic frequency accuracy, arbitrary MPE/MTS rendering, and production quality remain unmeasured.
- Update MIDI-to-audio roadmap and testing documentation so MUS-35 completion and the MUS-36 dependency are accurately represented.

## Capabilities

### New Capabilities
- `audio-microtonal-integrity`: Defines deterministic scale/tuning interchange and fail-closed admission of microtonal material before optional audio endpoints.

### Modified Capabilities
- None.

## Impact

- Affects optional audio tuning analysis, endpoint orchestration seams, configuration consumption, and related tests under `aimusic.audio`.
- Refactors symbolic MTS generation behind reusable pure helpers without changing exported MIDI bytes or adding core dependencies.
- Adds no paid endpoint, network access, generated media, SoundFont, model weight, or credential to the repository.
- Maintains lazy audio imports, RenderPackage custody, explicit RNG behavior, EDO-generic symbolic behavior, and the existing core dependency boundary.
- Updates MUS-29/MUS-35 roadmap evidence; MUS-36 remains gated until these requirements pass.
