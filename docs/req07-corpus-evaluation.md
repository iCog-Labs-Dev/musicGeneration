# REQ-07 corpus training, extensions, and evaluation report

This report documents corpus preparation, training, offline held-out evaluation, matched-seed Method A graph ablations, and checkpoint selection for the `symbolic_mlp` neural transition prior on the `prog_rock_jazz_fusion_v1.0` MIDI corpus.

All machine-readable metrics and artifact hashes live in [req07-corpus-evaluation.json](req07-corpus-evaluation.json). Reproducible split definitions live in [req07-corpus-splits.json](req07-corpus-splits.json).

## 1. Corpus preparation and splits

We audited all 300 Standard MIDI Files in `prog_rock_jazz_fusion_v1.0` (150 `jazz_fusion`, 150 `progressive_rock`) alongside `evaluation_completed.xlsx` using `python -m aimusic.ml.corpus`.

### Exclusions (8 of 300 files)

| File | Reason |
| --- | --- |
| `jazz_Steely Dan - Rikki Dont Lose That Number.mid` | Flagged `broken file` in `evaluation_completed.xlsx` |
| `jazz_Bob James - Orpheus.mid` | Flagged `does not match the reference` |
| `jazz_Santana - Songs of Freedom.mid` | Flagged `does not match the reference` |
| `jazz_Spyro Gyra - Swamp Thing.mid` | Flagged `does not match the reference` |
| `prog_Guns N Roses - Yesterdays.mid` | Flagged `does not match the reference` |
| `prog_Jethro Tull - Rainbow Blues.mid` | `mido` parse error (`Could not decode key with 2 flats and mode 255`) |
| `prog_Peter Gabriel - Solsbury Hill.mid` | `mido` parse error (`data byte must be in range 0..127`) |
| `prog_Genesis - Riding The Scree.mid` | Zero transitions in the target meter vocabulary |

### Split summary (seed 42, grouped by canonical composition)

We grouped alternate arrangements (such as `Spain.mid` and `Spain.2.mid`, or `Yesterday.mid` and `Yesterday.8.mid`; 34 multi-arrangement compositions across 255 unique titles) into the same split and enforced zero SHA-256 content overlap across splits. No separate Prior On listening suite file list was present in `prog_rock_jazz_fusion_v1.0.zip`; `build_reproducible_splits` supports `--reserve` so any future listening suite is pinned to `heldout` and excluded from training and validation.

| Split | Files | Jazz/Fusion | Progressive Rock | Transitions (12-EDO) |
| --- | ---: | ---: | ---: | ---: |
| `train` | 222 | 113 | 109 | 110,294 |
| `val` | 37 | 18 | 19 | 18,938 |
| `heldout` | 33 | 15 | 18 | 14,157 |
| **Total** | **292** | **146** | **146** | **143,389** |

### Preprocessing and spot-checks

The corpus vocabulary uses `allowed_meters=("4/4", "5/4", "7/4", "3/4", "2/4", "6/4", "7/8", "6/8", "12/8")` (keeping IDs `0`, `1`, `2` identical to default `StyleConfig()`) and `groove_families=("straight", "syncopated")`.

Spot-checks on representative files confirmed meter, key, and chord extraction:
- `jazz_Chick Corea - Spain.mid`: 120 BPM, `4/4`, 1,030 annotated pulses; opening beats infer `Dmaj`, `Bmaj`, `G7`, `Bmin`.
- `jazz_Dave Brubeck - Take Five.2.mid`: `5/4` meter detected cleanly across 465 annotated pulses.
- `prog_Pink Floyd - Money.mid`: `7/4` and `4/4` meter transitions detected across 680 annotated pulses.
- `prog_Yes - Awaken.mid`: multi-meter changes (`4/4`, `3/4`, `5/4`, `7/8`) preserved across 1,568 annotated pulses.

For 19-EDO, `aimusic/ml/midi_ingest.py` decodes both per-channel MPE pitch bends (with RPN 0,0 sensitivity, including `+/-48` semitone exports from `midi_render.py`) and MTS Bulk Tuning Dump SysEx payloads anchored at `base_tuning=60.0`. `aimusic/ml/retune_19edo.py` converts all 292 split files into MTS-tuned 19-EDO MIDIs covering all 19 pitch classes, including split sharp/flat enharmonics on shared integer MIDI keys.

## 2. Offline held-out likelihood results

All six corpus models share identical training hyperparameters (`hidden_width=64`, `batch_size=512`, `epochs=25`, `learning_rate=0.01`, `seed=17`, mini-batch Adam with sparse row lookup; genre-conditioned models use `genre_dropout=0.15`).

### Reference checkpoint vs corpus baseline (shared `{4/4, 5/4, 7/4}` held-out subset, 12,791 transitions)

| Model | Uniform NLL | Held-out NLL | Perplexity / stream | Delta vs uniform | Entropy reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| `symbolic_mlp_v1` (builtin, 132 synthetic tx) | 15.6390 | 23.1308 | 18.02 | -7.4918 | -47.91% |
| `corpus_12edo_o1` (corpus baseline) | 17.2766 | 8.0776 | 2.74 | +9.1990 | +53.25% |

The 132-transition synthetic checkpoint overfits its hand-authored templates and scores worse than a uniform prior on real MIDI. Training on the corpus cuts held-out NLL by 15.05 nats per transition.

### Full corpus ablation matrix (18,938 validation / 14,157 held-out transitions)

Uniform NLL is `17.2766` for 12-EDO (12 keys, 48 chords, 9 meters, 12 beat positions) and `18.1955` for 19-EDO (19 keys, 76 chords). Comparing entropy reduction over each model's own uniform baseline accounts for the +0.919 nat vocabulary difference.

| Model | EDO | Order | Genre cond. | Val NLL | Held-out NLL | Entropy red. | Jazz NLL | Prog NLL | Uncond. NLL |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `NullPrior` (12-EDO uniform ref) | 12 | 1 | No | 17.2766 | 17.2766 | 0.00% | 17.2766 | 17.2766 | - |
| `corpus_12edo_o1` (baseline) | 12 | 1 | No | 7.9462 | 8.1686 | 52.72% | 8.3203 | 8.0671 | - |
| `corpus_12edo_o2` | 12 | 2 | No | 7.6148 | 8.0667 | 53.31% | 8.2510 | 7.9434 | - |
| `corpus_12edo_o1_genre` | 12 | 1 | Yes | 7.8437 | 8.1496 | 52.83% | 8.3555 | 8.0117 | 8.1607 |
| `corpus_12edo_o2_genre` | 12 | 2 | Yes | **7.6039** | 8.0717 | 53.28% | **8.2337** | 7.9633 | 8.0838 |
| `NullPrior` (19-EDO uniform ref) | 19 | 1 | No | 18.1955 | 18.1955 | 0.00% | 18.1955 | 18.1955 | - |
| `corpus_19edo_o1` | 19 | 1 | No | 8.4539 | 8.7938 | 51.67% | 8.8339 | 8.7669 | - |
| `corpus_19edo_o2_genre` | 19 | 2 | Yes | **8.2621** | **8.6933** | **52.22%** | **8.8004** | **8.6217** | 8.6912 |

### What each extension contributes (vetted per `principle-explain-the-number`)

1. **Longer history (`order=2` vs `order=1`):** Produces the largest single gain, reducing validation NLL by 0.331 nats (`7.9462 -> 7.6148`) and held-out NLL by 0.102 nats (`8.1686 -> 8.0667`) across both genres. In 19-EDO, order-2 + genre reduces held-out NLL by 0.101 nats (`8.7938 -> 8.6933`).
2. **Genre conditioning:** At order-1, genre conditioning improves validation NLL by 0.103 nats (`7.9462 -> 7.8437`) and held-out NLL by 0.019 nats (`8.1686 -> 8.1496`). At order-2, `corpus_12edo_o2_genre` achieves the best validation NLL (`7.6039`) and the best Jazz/Fusion held-out NLL (`8.2337`).
3. **Unconditioned fallback calibration:** With 15% genre dropout during training, omitting the genre at inference time (`genre=None`) stays within 0.012 nats of conditioned scoring (`8.0838` vs `8.0717` in 12-EDO; `8.6912` vs `8.6933` in 19-EDO) and still beats the order-1 baseline.
4. **What limits further NLL reduction:** The factorized 8-stream architecture predicts each stream independently given history, and MIDI annotation uses beat-level chord-template heuristics without sustain carry-over on quarter-note meters.

## 3. Matched-seed Method A graph ablations and listening comparisons

We ran matched-seed Method A generations across seeds `(7, 11, 23)` at 16 beats (`k_max=48`, `d_max=8`, `proposal_budget=128`, `prior_guided_proposals=True`) and exported prior-on vs prior-off MIDI pairs for seed 7. Every run converged (`all_converged=True`).

| Model / Condition | Unique chords | Chord change rate | Tension MAE | Retained edges |
| --- | ---: | ---: | ---: | ---: |
| `NullPrior` (12-EDO, order 1) | 2.00 | 0.0833 | 0.3281 | 1116.7 |
| `corpus_12edo_o1` (prior on) | 3.67 | 0.2500 | 0.3529 | 1273.7 |
| `corpus_12edo_o1_genre` (`jazz_fusion`) | 3.00 | 0.2500 | 0.3368 | 1293.0 |
| `corpus_12edo_o1_genre` (`progressive_rock`) | 3.67 | 0.3542 | 0.3500 | 1278.7 |
| `corpus_12edo_o1_genre` (`unconditioned`) | 3.33 | 0.2292 | 0.3706 | 1242.7 |
| `NullPrior` (12-EDO, order 2) | 1.33 | 0.0208 | 0.3321 | 511.0 |
| `corpus_12edo_o2` (prior on) | 2.33 | 0.1250 | 0.3715 | 605.0 |
| `corpus_12edo_o2_genre` (`jazz_fusion`) | 2.33 | 0.1042 | 0.3514 | 632.7 |
| `corpus_12edo_o2_genre` (`progressive_rock`) | 2.33 | 0.2292 | 0.3610 | 572.3 |
| `corpus_12edo_o2_genre` (`unconditioned`) | 2.67 | 0.2083 | 0.3556 | 612.0 |
| `corpus_19edo_o1` (19-EDO, prior on) | 3.33 | 0.2292 | 0.3696 | 1325.0 |
| `corpus_19edo_o2_genre` (19-EDO, `jazz_fusion`) | 2.33 | 0.1042 | 0.3695 | 610.7 |
| `corpus_19edo_o2_genre` (19-EDO, `progressive_rock`) | 2.67 | 0.2292 | 0.3817 | 621.7 |

### Structural and listening findings

- **Prior-off vs prior-on:** With `NullPrior`, 16-beat paths stall on static tonic pedals (`Cmaj` held for 6 to 16 beats; chord change rate `0.021` to `0.083`). Turning on the corpus-trained prior raises chord change rates 3x to 10x (`0.125` to `0.354`) and introduces secondary dominants and modal shifts (`D7 -> Cmaj`, `C7 -> C#maj`, `Cmin -> C7 -> Cmaj`) while preserving 100% bridge convergence.
- **Genre differentiation:** Passing `jazz_fusion` vs `progressive_rock` produces distinct harmonic motion and graph edge counts on identical seeds (`0.104` vs `0.229` chord change rate at order-2; `0.250` vs `0.354` at order-1).
- **19-EDO rendering:** Both 19-EDO checkpoints complete 16-beat Method A runs and render MTS-tuned 19-EDO MIDI files with distinct microtonal pitch heights and 100% convergence.

## 4. Checkpoint selection

We retain `aimusic/ml/resources/symbolic_mlp_v1` unchanged for backward compatibility with existing REQ-07 reference tests, and ship two compact corpus-trained checkpoints under `aimusic/ml/resources/`:

1. **Primary 12-EDO checkpoint:** `aimusic/ml/resources/corpus_12edo_o2_genre` (`weights.npz` = 75 KB; SHA-256 recorded in its `manifest.json`). Selected because it achieved the lowest validation NLL (`7.6039`), best Jazz/Fusion held-out NLL (`8.2337`), near-best overall held-out NLL (`8.0717`, 53.28% entropy reduction), calibrated `<unconditioned>` fallback (`8.0838`), and full support for order-2 histories and genre conditioning.
2. **19-EDO checkpoint:** `aimusic/ml/resources/corpus_19edo_o2_genre` (`weights.npz` = 100 KB). Selected because it achieved the lowest validation (`8.2621`) and held-out (`8.6933`, 52.22% entropy reduction) NLL in 19-EDO while supporting order-2 histories and genre conditioning.

### Reproduce

```bash
# 1. Audit corpus and generate splits
python -m aimusic.ml.corpus --midi-dir <MIDI_DIR> --xlsx <XLSX> --output docs/req07-corpus-splits.json --seed 42

# 2. Train primary 12-EDO order-2 genre-conditioned checkpoint
python -m aimusic.ml.symbolic_training --output artifacts/corpus_12edo_o2_genre \
  --midi-dir <MIDI_DIR> --split-manifest docs/req07-corpus-splits.json \
  --edo 12 --memory-order 2 --genre-conditioned --epochs 25 --hidden-width 64 --batch-size 512 --seed 17

# 3. Generate with the packaged corpus checkpoint
python -m aimusic.app.cli generate --prior-bundle aimusic/ml/resources/corpus_12edo_o2_genre \
  --prior-genre jazz_fusion --beats 16 --seed 7 --out outputs
```
