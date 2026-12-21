# ADR-003: Phased hybrid — native aimusic.audio + optional m2a bridge

## Status
Accepted

## Date
2026-08-20

## Context
M1–M3 already landed in this repo. Upstream needs reviewable PRs without
discarding that work or living forever on a submodule.

## Decision
1. Harden pipeline here (`m2a`).
2. Port into `aimusic.audio` for product PRs.
3. Optional bridge (`AIMUSIC_AUDIO_BACKEND=m2a` / `[audio-bridge]`) during port.
4. Native path is product source of truth after parity.
5. Prefer developing product on a **fork** of musicGeneration; keep this repo as R&D/docs/tags.

## Alternatives considered
- Git submodule — rejected
- Fork-only rewrite discarding m2a — rejected
- Permanent polyrepo with no upstream audio — rejected as end state

## Consequences
Tag releases (`v0.1.0`); avoid dual-maintaining identical modules; document
handoff in HANDOFF_TO_FORK.md.


## 2026-12-21 — Native M3 integration clarification

The opening context describes the historical R&D source, not prior product M3
acceptance. `aimusic.audio` is now the native product path for the one-endpoint
M3 implementation. Enabled restyle on the optional bridge is rejected before
upstream import/invocation. This avoids dual paid-routing behavior and keeps the
source gate, conservative ledger, cache custody and publication contract in one
implementation. Bridged restyle parity is not claimed.

M3 uses the existing create-only multi-root publication transaction. Endpoint
response bodies remain provisional until reconstructed candidate admission;
source scoring and every plan/admission finish before public roots are created.
The trade-off is private memory/capture work and stricter unsupported-input
rejection in exchange for one auditable success boundary. See [orchestration](../audio-restyle-orchestration.md)
and [offline evidence](../audio-m3-acceptance-2026-12-21.md). M2B and B4 remain separate.
