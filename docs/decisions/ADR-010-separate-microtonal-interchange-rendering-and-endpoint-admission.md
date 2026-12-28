# ADR-010: Separate microtonal interchange, renderer certification, and endpoint admission

## Status
Accepted

## Date
2026-12-21

## Context

Symbolic MIDI export already emitted MTS bulk tuning, while native audio
deliberately rejected MTS. Controlled monophonic 19-EDO reports measured a
bounded renderer route, but polyphonic channel-pitch evidence established MIDI
events rather than output frequencies. The optional endpoint configuration also
declared `allow_microtonal_diffusion` without a central runtime consumer.

Treating valid Scala or MTS data as renderer evidence would conflate syntax with
audible behavior. Scattering diffusion checks across future providers would let
an adapter spend budget or persist denied material before discovering that its
tuning route was unsupported.

## Decision

- Keep bounded Scala and MTS values, parsing, writing, encoding, and decoding on
  the symbolic side under `aimusic.theory`; symbolic MIDI export delegates to
  that reusable contract.
- Interchange validity describes tuning data only. Native MTS remains
  unsupported until the exact renderer route obtains separate capability and
  controlled tuning evidence. No silent flattening or channel-pitch substitution
  is allowed.
- Every future optional endpoint uses one pure, immutable admission decision and
  the guarded callback seam. Ordering is: derive decision, require admission,
  reserve budget, invoke provider/cache/staging work, then publish only after
  downstream validation.
- Missing or false `allow_microtonal_diffusion` denies microtonal material.
  Enabling it only permits consideration. Controlled material must match every
  original `ToneWindow` and sample rate and pass finite, in-range, confidence,
  per-tone, mean, and P95 floors.
- Event-only MPE/channel-pitch, MTS, partial, rewritten-target, and otherwise
  unmeasured evidence cannot satisfy this gate. Established 12-EDO is not denied
  by the microtonal policy alone.

## Alternatives considered

- **Treat valid MTS as renderable** — rejected because wire validity does not
  establish synthesizer behavior.
- **Flatten or translate unsupported MTS** — rejected because it changes musical
  intent and could be presented as successful microtonal output.
- **Put interchange helpers under `aimusic.audio`** — rejected because symbolic
  export must remain usable without optional audio dependencies.
- **Let each provider implement its own gate** — rejected because one provider
  could bypass policy or mutate budget/cache state first.
- **Invoke first and validate the result afterward** — rejected because money,
  data disclosure, and externally visible artifacts are already side effects.

## Consequences

- Scala and MTS round trips are deterministic and available to core installs,
  while established MIDI exports remain byte-compatible.
- Native MTS fails before analysis-cache writes, fallback, or publication.
- Provider integration has a mandatory local seam but no provider, credentials,
  paid call, retry policy, or persistent endpoint cache is activated here.
- Claims remain bounded to controlled monophonic evidence. This decision does
  not certify general MPE/MTS audio, polyphonic f0, native Windows synthesis, or
  production quality.
- MUS-36 offline scorer orchestration remains the next dependency before MUS-37
  endpoint work.
