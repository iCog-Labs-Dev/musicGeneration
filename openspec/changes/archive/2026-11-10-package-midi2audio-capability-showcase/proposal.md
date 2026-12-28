# Proposal

## Why

The MIDI-to-audio pipeline has multiple implemented rendering, input, timing, stem, and tuning paths, but no single portable artifact demonstrates their current boundaries and records enough provenance to reproduce and verify every included sound. A transparent capability showcase is needed now so implemented behavior can be evaluated without waiting for native Windows evidence, human-review findings, or unimplemented generative milestones.

## What Changes

- Add a deterministic command that builds a bounded capability showcase from explicit local inputs and publishes one verified, create-only ZIP plus its SHA-256 digest.
- Cover the implemented native simple and FluidSynth renderers, RenderPackage and imported-MIDI inputs, groove modes, role stems, click and rough mix, and bounded 12-EDO and 19-EDO tuning examples.
- Include an optional pinned `m2a` bridge example when that dependency is installed; record its absence explicitly rather than substituting another path.
- Package exact commands and effective configuration, source and output identities, runtime/backend/SoundFont provenance, per-file hashes, admission evidence, limitations, and a readable index without embedding the SoundFont or private review data.
- Verify archive structure, member integrity, declared coverage, and supported claims before publication.
- Keep Windows evidence, blinded review, automatic quality scorers, restyle, mastering, paid services, MTS/general-MPE support, and production-quality claims out of scope.

## Capabilities

### New Capabilities

- `audio-capability-showcase`: Build and verify a transparent, provenance-rich archive that demonstrates every declared currently supported MIDI-to-audio capability without overstating unsupported behavior.

### Modified Capabilities

None.

## Impact

- Adds an optional-audio CLI/module for showcase generation and independent verification, plus bounded fixtures, tests, and operator documentation.
- Reuses RenderPackage/import validation, native orchestration, tuning admission, and sealed-archive safety while defining a separate non-blinded archive schema.
- Requires an explicit license-approved SoundFont for FluidSynth examples; records its identity and digest but never packages the asset.
- Does not change the symbolic core dependency set, the RenderPackage contract, default backend selection, or existing review archives.
