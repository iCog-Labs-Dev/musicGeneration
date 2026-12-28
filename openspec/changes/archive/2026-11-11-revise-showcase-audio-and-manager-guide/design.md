# Design

## Context

See `proposal.md` for motivation. The current archive-v2 README deterministically projects every render, output, evidence item, source, and several complete canonical JSON values. Verification regenerates those exact bytes, so changing the projection without versioning would invalidate already published v2 archives.

The native matrix currently has ten fixed conditions. Most 12-EDO conditions use `fixture-12`; package/import conditions use an explicit RenderPackage; the two 19-EDO conditions use separate fixtures; and the flattened control derives from `reference-19`. Current fixture schema `/2` does not define a shared temperament-neutral composition. SoundFonts and generated acceptance assets must remain external.

## Goals / Non-Goals

**Goals:**
- Define one abstract eight-bar composition whose scale degrees and non-pitch events produce the controlled 12-EDO and 19-EDO material.
- Refresh every fixed-condition audio output under a new source and matrix revision.
- Produce a deterministic manager-oriented README that remains complete at summary level and delegates technical detail to canonical records.
- Preserve strict offline verification for prior archives.

**Non-Goals:**
- Claim that one temperament, renderer, groove treatment, or SoundFont sounds better.
- Make the package/imported conditions part of the controlled tuning pair; they continue to demonstrate those input routes.
- Add MTS, general MPE, polyphonic-frequency certification, paid rendering, restyle, or mastering.
- Embed or redistribute a SoundFont or generated acceptance media in git.

## Decisions

### 1. Generate paired fixtures from a temperament-neutral score

Define an immutable logical score in scale degrees, roles, onset/duration ticks, velocities, tempo, meter, and form. Use an eight-bar I–IV–V–I progression repeated twice and a documented lead degree sequence. Map the seven major-scale degrees to `(0, 2, 4, 5, 7, 9, 11)` steps in 12-EDO and `(0, 3, 6, 8, 11, 14, 17)` steps in 19-EDO.

`fixture-12` and `multitrack-19` become full-arrangement projections of that same logical score. `reference-19` becomes the monophonic lead projection used for frequency windows, and the corresponding 12-EDO lead stem provides the listening comparator. Drums retain ordinary percussion notes and are excluded from temperament mapping. The source schema advances to `/3`; intent records include stable logical note IDs, scale degrees, temperament mapping, and a shared composition identity so tests can compare semantics rather than MIDI key numbers.

This keeps the established public source names and matrix roles while making the comparison explicit. A separate new pair of fixtures was rejected because it would enlarge the archive and leave the existing examples musically unrelated.

### 2. Keep the negative control derived from the 19-EDO reference

The flattened control continues to copy `reference-19` byte-level note timing, channels, keys, velocities, and ordering while zeroing pitch-wheel values. Its targets remain the original 19-EDO frequencies. This isolates tuning control and preserves the meaning of failure.

Retargeting the control to 12-EDO was rejected because it would turn a deliberate negative control into a valid 12-EDO render.

### 3. Version the readable archive contract

Emit archive schema `/3` for the new README and retain dedicated read-only verification paths for v1 HTML and v2 Markdown. Advance the canonical showcase schema only if structured condition-explanation fields are added; prior graph decoders remain version-specific and immutable.

Reusing v2 was rejected because the verifier regenerates README bytes and would make existing v2 archives unverifiable. Rewriting sealed archives is not allowed.

### 4. Store concise condition explanations as structured presentation data

Extend each fixed condition's canonical presentation metadata with bounded `demonstrates` and `included_because` text. Derive “how rendered,” result, and principal limitation from existing source, render, evidence, status, and limitation records. Validate field length, condition coverage, and controlled vocabulary at the canonical boundary.

The README renders one compact section or table row per fixed condition with five labelled fields and primary audio/evidence links. It does not project raw configuration, runtime, backend, observation, identity, or hash objects; those remain in linked `showcase.json`, evidence files, and `manifest.json`.

Hard-coded prose only in the page renderer was rejected because the rationale would not be bound to the canonical capability record. Free-form authored report files were rejected because they would weaken deterministic verification and safety.

### 5. Treat 1,500 words as the testable 2–3 page proxy

Markdown pagination varies by viewer, so verification enforces a maximum of 1,500 whitespace-delimited words and no serialized JSON object/array blocks. The guide uses this order:

1. purpose and claim boundary;
2. prerequisites checklist, including SoundFont and FluidSynth explanations;
3. verify/extract/listen steps;
4. the 12-EDO versus 19-EDO comparison method;
5. one concise summary per condition;
6. evidence-state legend and links to canonical technical records.

The projector continues escaping untrusted values and permits only declared relative archive links. A literal page count was rejected because fonts, margins, viewers, and print settings make it nondeterministic.

### 6. Refresh the complete matrix in one acceptance run

Bump the matrix recipe revision and reject mixed source revisions. Generate a fresh caller-supplied 12-EDO RenderPackage, all native conditions, optional bridge status, evidence, and archive. Acceptance compares required output hashes with the prior documented archive to prove no audio payload was carried forward, then independently verifies the new digest and records bounded metrics.

The package/imported examples remain separate because they prove real RenderPackage and inferred-MIDI routes. They are freshly generated but are not used to infer temperament differences.

## Risks / Trade-offs

- **[Risk] The 19-EDO scale mapping may sound unfamiliar even with equivalent degrees.** → Label the comparison as structural equivalence, document both step maps, and make no preference claim.
- **[Risk] A 1,500-word README can become dense.** → Use a fixed information hierarchy, short controlled explanations, and canonical-record links instead of hashes or JSON dumps.
- **[Risk] Schema `/3` increases compatibility code.** → Freeze v1/v2 renderers and fixtures with digest tests; route verification by declared schema before projection checks.
- **[Risk] New fixture bytes invalidate many exact tests and acceptance digests.** → Bump source/matrix versions explicitly and update semantic, determinism, archive, and documentation assertions together.
- **[Risk] Hash inequality alone does not prove a meaningful refresh.** → Also require the new source revision, composition identity, matrix revision, fresh destinations, and complete independent acceptance evidence.
- **[Risk] GeneralUser GS voicing can obscure tuning differences.** → Keep the controlled monophonic lead and objective tuning windows alongside the full-arrangement comparison.

## Migration Plan

1. Add source-v3 logical-score generation and semantic equivalence tests without changing published archive defaults.
2. Update matrix capture, canonical presentation metadata, README-v3 projection, and strict validators.
3. Add archive-v3 assembly/verification while retaining pinned v1/v2 verification fixtures.
4. Update operator documentation and eliminate stale source-v1 descriptions.
5. Run core, architecture, lint, type, archive, tuning, and native FluidSynth checks.
6. Generate the complete showcase in a fresh external workspace with the approved asset, independently verify it, and update bounded acceptance facts and digest.

Rollback consists of stopping v3 publication and retaining v1/v2 read-only verification. No existing archive or main specification is rewritten during rollback.
