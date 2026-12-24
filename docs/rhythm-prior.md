# Rhythm prior (meter, accent and groove aware)

A genre-specific prior that scores a bar by how its accents, groove and
cross-instrument alignment fit the meter. It replaces "count the drum hits" with
"where do the hits fall, who plays them together, and what came before".

Package: `aimusic/rhythm/` (numpy + mido only, no JAX). The older count prior
and `ml/midi_ingest.py` are untouched.

## What it learns

One shared bar-feature function feeds both the MIDI annotator and the arranger,
so training and scoring see the same view of a bar.

| Factor | Conditioned on |
| --- | --- |
| accent | meter, written grouping, previous accent (or meter change) |
| groove | meter, accent, previous groove |
| align (bass-kick lock, shared hits, anticipation) | meter, groove, accent |
| comp (offbeat comping) | meter, groove |
| riff (riff lock, gap response; only when a riff is present) | meter, groove |
| groove marginal | meter, previous groove |

Each factor uses Witten-Bell backoff to a uniform base, so sparse contexts fall
back to shorter ones. Written grouping (for example 3+2) is stored separately
from the performed accent; `grouping_match` records whether they agree.

Genres: `fusion_jazz` (4/4, 5/4) and `progressive_rock` (7/8, 5/4, 4/4 plus meter
transitions). Fusion is limited to 4/4 and 5/4 because the arranger
vocabulary only supports those widths.

## Workflow

```
python -m aimusic.rhythm.cli manifest-template --midi-dir MIDI --output manifest.json
# edit manifest.json: set genre, song_id (alternate versions share one), confirmed: true
python -m aimusic.rhythm.cli train    --midi-dir MIDI --manifest manifest.json --output bundles/fusion_jazz --genre fusion_jazz
python -m aimusic.rhythm.cli evaluate --midi-dir MIDI --manifest manifest.json --bundle bundles/fusion_jazz --report report.md
```

- Unconfirmed entries are rejected; files missing from the manifest fail closed.
- The split is by song (deterministic, sha256-ranked), so versions and excerpts
  never straddle train and test. `evaluate` refuses a manifest that no longer
  reproduces the bundle's recorded split (exit code 2).
- Training refuses corpora that do not cover the genre's meters.

## Bundle

`rhythm_bundle.json` plus `rhythm/{spec.json, counts.json.gz, split_manifest.json,
training_spec.json, coverage.json, metrics.json}`. Versioned, checksummed, gzip
is reproducible (same input gives identical bytes). It records the split, meter
coverage, vocabulary and training configuration.

## Using it when generating

```
python -m aimusic.app.cli generate --arrangement fusion-prog --joint-rhythm \
    --rhythm-prior bundles/fusion_jazz --rhythm-weight 1.0 ...
```

The prior only re-weights options the authored chart and meter map already
allow, so those stay fixed. Weight 0 changes nothing. The report lands in the
run manifest under `config.joint_rhythm.rhythm_prior`.
Supported arrangements: `fusion-prog` (fusion_jazz bundle) and `progressive-rock`
(progressive_rock bundle); a genre mismatch is refused.

## Evaluation protocol

`evaluate` compares the new prior with the current JAX count prior trained on the
same train files, on held-out songs, per genre and meter:

- minimal pairs: accent (hits shifted half a pulse), alignment (bass only
  shifted), groove (replaced by another bar of the same song). Reported as
  accuracy and, for the current prior, tie rate.
- held-out negative log-likelihood, with and without context.

Caveat: results on `aimusic/rhythm/synthetic.py` corpora only test the
machinery. Quality claims need numbers from the real corpus.

## Listening pairs

```
python scripts/rhythm_listening_pairs.py --fusion B1 --prog B2 --out OUT \
    --generate-arg --rough-mix
```

Renders same-seed pairs (with and without the prior) for prog, fusion 4/4 and
fusion 5/4. The report lists bars changed per role, example edits, and checks
that meter map, bar count and non-bass/drum tracks are identical. Audio needs
FluidSynth on the machine running it.
