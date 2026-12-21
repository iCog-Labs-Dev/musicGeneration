# ADR-009: Trust Windows audio and listening evidence only through fail-closed gates

## Status
Accepted

## Date
2026-12-01

## Context
The audio evidence workflow has two trust boundaries that cannot be replaced by
successful local rendering alone.

First, native Windows acceptance must exercise the installed wheel under a real
standard-user token. Fork PR #5 showed that the original hosted bootstrap failed
before tests ran because `CreateProcessWithLogonW` limits its command line to
1,024 characters. A later PR #6 run reached the tests and exposed a stale
hard-link count from reused `DirEntry.stat()` metadata. Elevated execution,
broader skips, and mocked-only coverage would have hidden rather than resolved
these failures.

Second, opaque reviewer stimulus IDs did not by themselves preserve blinding.
Canonical and blinded comparison presentations were deterministic full-clip,
gain-one encodings of some of the same WAV sources. Their public SHA-256 digests
therefore formed a condition oracle: a reviewer could match a canonical digest
to a pair member and recover its role without the private blind map.

These failures concern the integrity of evidence, not renderer quality. The
remaining native-renderer and human-review work still requires approved assets,
an approved environment, and genuine reviewer findings.

## Decision
- Hosted Windows acceptance requires the complete asset-free installed-wheel job
  to run under a non-administrator, non-elevated standard-user token. The
  bootstrap uses a short fixed argument list plus create-only launcher and
  payload files inside its restricted scratch tree, preserving collision refusal,
  owned rollback, and explicit recovery behavior.
- Windows hard-link custody checks refresh path metadata with `os.stat()` after
  link creation instead of trusting cached directory-enumeration metadata.
- Reviewer preparation uses declared gain-one excerpts: canonical references use
  the first half of each admitted clip, aligned blinded-pair members use the
  second half, and role stems retain the full clip. Pair members must have equal
  frame counts so presentation bounds cannot reveal pair orientation.
- A shared reviewer-inventory validator rejects any exact media-digest overlap
  from canonical or role panels into parity, timing, or tuning pairs. It is
  enforced before `ReviewBundle.public_projection()`, while parsing and
  validating assignments, and again through archive assembly and verification.
  Internally consistent metadata cannot bypass the check.
- The blinding guarantee is deliberately limited to deterministic whole-file
  digest recovery from the reviewer-visible inventory. Audible or other
  content-derived musical inference is outside this guarantee and must not be
  described as prevented.
- Failures remain failures. The workflow must not substitute elevation, broad
  skips, writable file sharing, overwrite-capable publication, or path-based
  publication fallbacks to obtain a passing result.

## Alternatives considered
- Run the Windows suite elevated or omit unavailable standard-user cases —
  rejected because this would not test the publication and custody boundary used
  by ordinary users.
- Keep the long encoded PowerShell command — rejected because the documented
  `CreateProcessWithLogonW` limit prevents the child process from starting.
- Randomize filenames, opaque IDs, or panel order — rejected because identical
  media bytes still have identical digests.
- Add random ancillary WAV metadata — rejected because reviewer presentations
  intentionally strip ancillary metadata; blinding must not depend on mutable
  non-audio fields that leave the audio payload unchanged.
- Apply only a fixed gain transform — rejected as a stronger blinding claim
  because a reviewer can reproduce a known transform and compare the result.
- Require all fourteen media digests to be unique — rejected because equal media
  within one blinded pair can be legitimate; only cross-panel reference-to-pair
  aliases create this oracle.
- Claim protection against audible content inference — rejected because the
  delivered audio remains available to reviewers and the workflow has not
  established such a guarantee.

## Consequences
- Windows CI is longer and maintains create-only bootstrap artifacts, but it now
  exercises the installed wheel at the intended privilege boundary.
- Canonical and comparison presentations no longer contain the same time range.
  This changes the listening material intentionally and is recorded in each
  presentation's sample bounds; source renders remain immutable.
- Legacy or manually constructed bundles with reference-to-pair digest aliases
  fail closed at public projection or assignment validation and must be
  regenerated rather than silently repaired.
- Regression tests cover complete reviewer-visible digest inventory recovery,
  forged internally consistent assignment/bundle records, pair alignment,
  immutable source media, collision refusal, and archive verification.
- OpenSpec tasks 8.0a and 8.0b are complete. Tasks 8.1–8.5 remain open and must
  not be represented in Linear or other issue tracking as completed evidence.

## Verification recorded at acceptance
- Commit `00aad543a3ce1d5bde5b4616ca99000706b6ebc2` passed fork PR #6 hosted run
  `46649906393`, including `Windows audio (asset-free wheel)` job
  `142650987037`, without elevation or broadened skips.
- Commit `0017ef7` added digest-separated presentations, the shared fail-closed
  validator, regressions, documentation, and OpenSpec task 8.0b completion.
- Fork PR #6 run `46667283405` passed lint, typecheck, core tests, ML tests, and
  the Windows asset-free installed-wheel job at that revision.
- Strict OpenSpec validation, focused review preparation/blinding/archive/page
  suites, architecture tests, flake8, and mypy passed locally. A broad local
  discovery run was not accepted as clean evidence because the host lacked
  Gradio, exposed an editable checkout, used a CP1251 console, and intermittently
  denied execution of the WindowsApps PowerShell alias; the hosted PR run is the
  authoritative cross-platform result.

Detailed command output and evidence limitations remain in
`openspec/changes/harden-windows-audio-and-expand-listening-evidence/implementation-notes.md`.
