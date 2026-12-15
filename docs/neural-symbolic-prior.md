# REQ-07 neural symbolic prior

The packaged `symbolic_mlp` v1 checkpoint is a trained neural transition
model. Its hidden layer uses tanh and its eight factorized output heads
produce normalized log probabilities for meter, beat position, boundary,
key, chord, role, head, and groove. The checkpoint was trained on 132
transitions from original symbolic progressions transposed across 12 keys.
It serves as a reproducible reference checkpoint. Corpus-scale quality is
outside the evidence provided by this small training set.

## Generate and inspect

```bash
python -m aimusic.app.cli generate --prior-bundle builtin --seed 7 --beats 4 --out outputs
```

Use a verified directory in place of `builtin` for a local checkpoint. The
default run uses the algorithmic neutral prior. To request a neutral fallback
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

## Reproduce and evaluate

```bash
python -m aimusic.ml.symbolic_training --output reference_bundle
python -m aimusic.ml.evaluate_prior --bundle builtin --output evaluation.json
```

Pass `--midi-dir` to training to fit the same model on annotated MIDI
transitions. For an offline corpus evaluation, supply separate
`--train-dir` and `--heldout-dir` directories to the evaluator. It checks for
identical MIDI files across the two directories and reports transition counts
for both splits. The neural checkpoint must have been trained without the
held-out corpus. The reference evaluation uses distinct progression templates
for training and held-out data. Their transpositions can share individual
chord transitions. The graph ablation compares the trained prior with
NullPrior using the same generation settings.

Reference results use 96 held-out transitions and four-beat runs with the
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
