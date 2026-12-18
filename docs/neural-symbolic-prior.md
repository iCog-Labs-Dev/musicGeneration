# Neural symbolic transition priors

The main model is the 12-EDO order-1 checkpoint trained for 24 epochs on
the progressive-rock and jazz/fusion corpus. It predicts the next beat's
meter, position, boundary, key, chord, role, head and groove from the
current beat. The four packaged checkpoints are independently loadable.

| Bundle | History | Use |
| --- | --- | --- |
| `main_model` | 1 | Default for compatible 12-EDO generation. |
| `prog_rock_jazz_fusion_order2_epoch24` | 2 | Unconditioned 12-EDO alternative for comparing memory orders. |
| `corpus_12edo_o2_genre` | 2 | Genre control and nine meters in 12-EDO. |
| `corpus_19edo_o2_genre` | 2 | Genre control and nine meters in 19-EDO. |

The aliases `builtin` and `prog_rock_jazz_fusion_v1_epoch24` both resolve
to `main_model`. The public order-2 alias loads `resources/model_order2_history`.
Passing `--no-prior` keeps the selected vocabulary and disables learned scores.
The planner restricts groove proposals to the requested families.

The synthetic reference bundle and the epoch-12 checkpoint have been retired.
Their previously recorded metrics below describe the original experiments.

## Progressive rock and jazz/fusion checkpoint

To generate with the main model and evaluate it on its training archive's
held-out partition:

```bash
python -m aimusic.app.cli generate --seed 11 --beats 4 --out outputs
python -m aimusic.ml.evaluate_prior --bundle main_model --midi-zip prog_rock_jazz_fusion_v1.0.zip --output evaluation.json
```

The continuation uses shuffled batches of 256 and seed 29. The manifest
records the cumulative epoch count, stage settings, parent checkpoint hash,
archive hash, split version, and MIDI grid version. The earlier checkpoint
used the previous MIDI grid. The [epoch-24 evaluation](prog-rock-jazz-fusion-epoch24-evaluation.json)
rescores its parent alongside the continued model and NullPrior on the
updated grid. The continuation used 105,013 training transitions from 237
files. On 19,002 held-out transitions from 41 files, mean negative log
likelihood per transition went from 8.00415 at epoch 12 to 8.00281 at epoch
24. The uniform NullPrior reference scored
15.63895. Across the three matched four-beat runs, mean tension error rose
from 0.2496 to 0.2730 and chord-change rate fell from 0.167 to 0.083.
All nine reported graph solves converged.

### Second-order history

The 12-EDO bundle `prog_rock_jazz_fusion_order2_epoch24` uses two
consecutive annotated beats to predict the next beat. Training inserts a
beginning-of-sequence token at a song start or after a gap. Both orders
therefore see the same targets. The model uses 8,826 parameters with two
input positions and 5,914 with one. Both models have 32 hidden units. The
generic generation CLI reads the history order from the verified bundle.

To reproduce the two-stage schedule in fresh directories, run the commands
below. Repeat with `--memory-order 1` and distinct output and resume paths
for the matched control. The first stage uses seed 17 and the second uses
seed 29. The extra input position starts at zero, so both orders start with
the same transition probabilities.

```bash
python -m aimusic.ml.symbolic_training --midi-zip prog_rock_jazz_fusion_v1.0.zip --memory-order 2 --epochs 12 --output order2_epoch12
python -m aimusic.ml.symbolic_training --midi-zip prog_rock_jazz_fusion_v1.0.zip --memory-order 2 --epochs 12 --learning-rate 0.05 --resume order2_epoch12 --output order2_epoch24
python -m aimusic.ml.evaluate_prior --midi-zip prog_rock_jazz_fusion_v1.0.zip --bundle order2_epoch24 --compare-bundle order1_epoch24 --compare-bundle main_model --output memory-order-evaluation.json
```

On the current MIDI grid, all models were scored on the same 19,002 held-out
transitions from 41 files (24 progressive rock and 17 jazz/fusion). The matched
order-1 control used the same parser, examples, seeds and optimizer schedule as
order 2 throughout training. The original order-1 model used an earlier parser
for epochs 1 through 12.

| Checkpoint at epoch 24 | Overall NLL | Progressive rock NLL | Jazz/fusion NLL | Mean graph tension MAE |
| --- | ---: | ---: | ---: | ---: |
| Original order 1 | 8.0028 | 7.8310 | 8.2896 | 0.2730 |
| Matched order 1 | 8.0050 | 7.8327 | 8.2925 | 0.2421 |
| Order 2 | 7.5723 | 7.4678 | 7.7469 | 0.3134 |

Lower values indicate better predictions or closer adherence to the requested
tension curve. Order 2 reduced mean NLL by 0.433 nats per transition against
the matched order-1 control and improved all 41 individual files. Resampling
the 40 normalized titles as paired groups 10,000 times gave a 95% percentile
interval of 0.328 to 0.542 for this reduction. The graph comparison used
four-beat MAP paths at seeds 7, 11 and 23, with the same graph budgets and
each checkpoint's required history. Mean chord-change rates were 0.083 for
original order 1, 0.333 for matched order 1, and 0.167 for order 2. All solves
converged. The graph metrics describe these short runs. The [full evaluation](prog-rock-jazz-fusion-memory-order-evaluation.json)
includes the neutral baseline, per-file likelihoods, artifact hashes, actual
graph sizes and endpoint adjustments.

### Original 12-epoch run

The trainer assigns whole MIDI files to partitions before building examples.
It hashes normalized song titles into five buckets and reserves one for
evaluation. Covers with the same normalized title and numbered versions stay
together. Identical MIDI content in both partitions raises an error. Training
uses seed 17 and shuffled batches of 256. Each example consists of two
consecutive annotated beats in one file. The targets come from the project's
12-EDO MIDI annotation heuristics. Empty harmonic beats and meters outside
the tokenizer are skipped. The human ratings in the archive are unused.

The [corpus evaluation](prog-rock-jazz-fusion-evaluation.json) records each
file's partition, digest, usable transition count and any exclusion. It gives
held-out log likelihood, per-stream perplexity, chord paths, retained graph
sizes, and tension error under matched seeds.
The neutral baseline uses a uniform likelihood for evaluation and its
constant score for graph construction.

Of the 300 archive members containing MIDI, 237 contributed 104,924 training
transitions and 41 contributed 18,989 held-out transitions. Two files had
invalid MIDI events and 20 yielded no consecutive annotated beats. Graph
values below are averages across seeds 7, 11, and 23 at four beats.

| Prior | Held-out NLL per transition | Chord change rate | Tension MAE | Retained edges |
| --- | ---: | ---: | ---: | ---: |
| NullPrior | 15.639 | 0.083 | 0.335 | 916.3 |
| Corpus-trained neural prior | 8.074 | 0.167 | 0.316 | 1026.0 |

## Optional genre-conditioned bundles

Select `corpus_12edo_o2_genre` or `corpus_19edo_o2_genre` for a two-beat
model with explicit genre conditioning. For example:

```bash
python -m aimusic.app.cli generate --prior-bundle corpus_19edo_o2_genre --edo 19 --prior-genre jazz_fusion --beats 16 --seed 7 --out outputs
```

The two bundles also support `progressive_rock` and unconditioned scoring.
Their training vocabulary includes nine meters. The 19-EDO training files
are deterministic retunings of the original MIDI corpus. These checkpoints
use a different split from the ZIP-trained order comparison above. See the
[genre and tuning evaluation](req07-corpus-evaluation.md) for results on
their own validation and held-out files.

## Generate and inspect

```bash
python -m aimusic.app.cli generate --prior-bundle main_model --seed 7 --beats 4 --out outputs
```

Use a verified directory or another packaged alias to override the main
model. The default applies to compatible 12-EDO generation in 4/4, 5/4
and 7/4 with straight or syncopated grooves. The progressive-rock preset
has a separate 7/8-aware selection path. Use `--no-prior` for an explicitly
neutral run. To request a neutral fallback
for a missing bundle or optional runtime, pass `--prior-on-unavailable neutral`.
Artifact corruption and model incompatibility produce a preflight error.
The run manifest records the selected mode. Trained neural runs also record
model family, model and manifest versions, SHA-256 hashes for the manifest,
checkpoint and vocabulary, backend, device, dtype, effective batch size,
cache size and the unavailable-artifact policy.

`--prior-device cpu` selects the supported inference device.
`--prior-dtype float32|float64`, `--prior-batch-size`, and
`--prior-cache-size` control neural inference. A zero cache size disables
score caching. Python callers can use `load_trained_neural_prior` and
`InferenceConfig` from `aimusic.ml.inference`, then pass the prior to
`run_method_a`. The existing version-1 JAX count bundle remains supported
through the same public loader. It uses its JAX runtime and retains the
existing count workflow.

Manifest schema 2 describes the checkpoint and tokenizer, their hashes, EDO,
exact context length, factorization mode, stream order, and native batch
limit. The loader verifies the bytes before loading checkpoint arrays,
compares the token identities against the planner vocabulary, and limits
artifact sizes, batch size, and cache memory. A matching vocabulary subset
can reuse the trained token IDs. This checkpoint declares 12-EDO and order
1. The model architecture also accepts longer history from compatible
artifacts with explicit BOS padding and a corresponding planner config.
Section metadata, time, and terminal hints can accompany a query, while
this checkpoint consumes only the musical history. The proposed target is
used to gather output probabilities. Masked target streams contribute zero.

## Train and evaluate a fresh reference prior

```bash
python -m aimusic.ml.symbolic_training --output reference_bundle
python -m aimusic.ml.evaluate_prior --bundle ./reference_bundle --reference-split --output evaluation.json
```

Pass `--midi-dir` to training to fit the same model on annotated MIDI
transitions. For an offline corpus evaluation, supply separate
`--train-dir` and `--heldout-dir` directories to the evaluator. It checks for
identical MIDI files across the two directories and reports transition counts
for both splits. The neural checkpoint must have been trained without the
held-out corpus. The reference evaluation uses distinct progression templates
for training and held-out data. Their transpositions can share individual
chord transitions. The evaluator runs the trained prior and NullPrior with the same generation settings.

Historical results for the retired synthetic checkpoint use 96 held-out transitions and four-beat runs with the
same seeds (7, 11, 23) and graph budgets per prior. Tension MAE measures
realized path tension against the requested arc.

| Prior | Held-out NLL per transition | Chord change rate | Tension MAE | Mean retained edges |
| --- | ---: | ---: | ---: | ---: |
| NullPrior | 15.639 | 0.083 | 0.335 | 916.3 |
| Trained neural prior | 1.651 | 0.583 | 0.259 | 970.3 |

NullPrior contributes a neutral constant in the graph. The likelihood
column uses a uniform reference distribution for it. The [reference JSON report](req07-reference-evaluation.json) also
provides chord identities, key change rates, graph size, bridge convergence,
and endpoint adjustments for each run. These figures describe the reference
corpus and the matched-seed ablation.
