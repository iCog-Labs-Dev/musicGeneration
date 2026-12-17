"""Reproduce the bundled neural checkpoint or train it on annotated MIDI."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from aimusic.core.config import StyleConfig
from aimusic.core.core_types import BeatState
from aimusic.core.vocab import Vocabularies, build_default_vocabularies
from aimusic.ml.bundle import save_vocabularies_json
from aimusic.ml.dataset import build_transition_examples, load_corpus_transitions, vocab_sizes_from_vocabularies

from aimusic.ml.inference import checkpoint_digest, load_trained_neural_prior
from aimusic.ml.midi_ingest import METER_GRID
from aimusic.ml.midi_archive import SPLIT_VERSION, load_archive
from aimusic.ml.symbolic_mlp import ARTIFACT_VERSION, MODEL_FAMILY, MODEL_VERSION, SymbolicMLP, stream_offsets
from aimusic.scoring.priors import STRUCTURAL_STREAM_NAMES, NeuralPrior, PriorQuery, StructuralEventTokens

# Each template is an entire passage. The holdout templates are never fit.
_TRAIN = (
    ((0, "maj"), (5, "maj"), (7, "7"), (0, "maj")),
    ((0, "maj"), (9, "min"), (2, "min"), (7, "7"), (0, "maj")),
    ((0, "maj"), (4, "min"), (5, "maj"), (7, "7"), (0, "maj")),
)
_HOLDOUT = (
    ((0, "maj"), (2, "min"), (5, "maj"), (7, "7"), (0, "maj")),
    ((0, "maj"), (5, "maj"), (9, "min"), (7, "7"), (0, "maj")),
)


def reference_examples(vocabs: Vocabularies, *, held_out: bool = False) -> tuple[PriorQuery, ...]:
    """Original transposed symbolic passages with disjoint train/holdout templates."""
    templates = _HOLDOUT if held_out else _TRAIN
    edo = len(vocabs.keys)
    chords = {(item.root_pc, item.quality): item.id for item in vocabs.chords}
    meter = vocabs.meters.token_for_label("4/4").id
    groove = next(token.id for token in vocabs.grooves if token.family == "straight")
    head = vocabs.heads.token_for_label("root").id
    queries: list[PriorQuery] = []
    for tonic in range(edo):
        for template in templates:
            states = []
            for pos, (interval, quality) in enumerate(template):
                role = "cad" if pos == len(template) - 1 else ("prep" if quality == "7" else "hold")
                boundary = 2 if role == "cad" else 0
                states.append(BeatState(
                    meter, pos % 4, boundary, tonic,
                    chords[((tonic + interval) % edo, quality)],
                    vocabs.roles.token_for_label(role).id, head, groove,
                ))
            queries.extend(build_transition_examples(states))
    return tuple(queries)


def train_symbolic_mlp(
    examples: tuple[PriorQuery, ...],
    vocabularies: Vocabularies,
    *,
    seed: int = 17,
    epochs: int = 300,
    learning_rate: float = 0.25,
) -> dict[str, np.ndarray]:
    """Fit full-batch cross-entropy by backpropagation on factorized next-token heads."""
    if not examples or type(epochs) is not int or epochs < 1:
        raise ValueError("Training requires examples and a positive integer epoch count.")
    return fit_token_pairs(token_pairs(examples), vocabularies, seed=seed, epochs=epochs, learning_rate=learning_rate)


def token_pairs(examples: tuple[PriorQuery, ...]) -> np.ndarray:
    return np.asarray([
        (StructuralEventTokens.from_state(q.prev_state).as_tuple(), StructuralEventTokens.from_state(q.next_state).as_tuple())
        for q in examples
    ], dtype=np.int32)


def fit_token_pairs(
    pairs: np.ndarray, vocabularies: Vocabularies, *, seed: int, epochs: int, batch_size: int | None = None,
    initial_model: SymbolicMLP | None = None, learning_rate: float = 0.25,
) -> dict[str, np.ndarray]:
    """Train the eight next-token heads, allocating dense activations only for the batch."""
    sizes = tuple(vocab_sizes_from_vocabularies(vocabularies).values())
    if pairs.ndim != 3 or pairs.shape[1] not in (2, 3) or pairs.shape[2] != len(sizes) or not len(pairs):
        raise ValueError("Expected nonempty source/target token pairs.")
    order = pairs.shape[1] - 1
    if (pairs.dtype.kind not in "iu" or np.any(pairs[:, -2:] < 0) or np.any(pairs >= sizes)
            or np.any((pairs[:, 0] < 0).any(axis=1) & ~(pairs[:, 0] == -1).all(axis=1))):
        raise ValueError("Training example contains a token outside the vocabulary.")
    if epochs < 1 or (batch_size is not None and batch_size < 1):
        raise ValueError("Epoch count and batch size must be positive.")
    offsets = stream_offsets(sizes)
    width = sum(sizes) + 1
    rng = np.random.default_rng(seed)
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    if initial_model is None:
        hidden_width = 32
        input_weights = rng.normal(0, 0.15, (width, hidden_width))
        input_bias = np.zeros(hidden_width)
        output_weights = rng.normal(0, 0.15, (hidden_width, sum(sizes)))
        output_bias = np.zeros(sum(sizes))
        if order > 1:
            # Start both orders with identical predictions and identical shuffle RNG state.
            input_weights = np.vstack((np.zeros_like(input_weights), input_weights))
    else:
        if initial_model.sizes != sizes or initial_model.context_length != order:
            raise ValueError("Resume requires matching vocabulary sizes and history order.")
        parameters = initial_model.training_parameters()
        input_weights = parameters["input_weights"]
        input_bias = parameters["input_bias"]
        output_weights = parameters["output_weights"]
        output_bias = parameters["output_bias"]
    cuts = np.cumsum(sizes)[:-1]
    size = batch_size or len(pairs)
    for _ in range(epochs):
        permutation = rng.permutation(len(pairs)) if batch_size else np.arange(len(pairs))
        for start in range(0, len(pairs), size):
            batch = pairs[permutation[start:start + size]]
            rows = np.arange(len(batch))[:, None]
            inputs = np.zeros((len(batch), order * width))
            inputs[rows, (order - 1) * width + offsets + batch[:, -2]] = 1.0
            if order == 2:
                present = batch[:, 0, 0] >= 0
                inputs[rows[present], offsets + batch[present, 0]] = 1.0
                inputs[~present, width - 1] = 1.0
            targets = offsets + batch[:, -1]
            rate = learning_rate / len(batch)
            hidden = np.tanh(inputs @ input_weights + input_bias)
            derivative = hidden @ output_weights + output_bias
            for head in np.split(derivative, cuts, axis=1):
                head -= head.max(axis=1, keepdims=True)
                np.exp(head, out=head)
                head /= head.sum(axis=1, keepdims=True)
            derivative[rows, targets] -= 1
            hidden_derivative = (derivative @ output_weights.T) * (1 - hidden**2)
            output_weights -= rate * (hidden.T @ derivative)
            output_bias -= rate * derivative.sum(axis=0)
            input_weights -= rate * (inputs.T @ hidden_derivative)
            input_bias -= rate * hidden_derivative.sum(axis=0)
    return {
        "input_weights": input_weights.astype("float32"),
        "input_bias": input_bias.astype("float32"),
        "output_weights": output_weights.astype("float32"),
        "output_bias": output_bias.astype("float32"),
    }


def write_bundle(
    output: Path, *, midi_dir: Path | None = None, midi_zip: Path | None = None, epochs: int = 300,
    resume: str | Path | None = None, learning_rate: float = 0.25, memory_order: int = 1,
) -> None:
    style = StyleConfig()
    vocabularies = build_default_vocabularies(style, edo=12)
    metadata = []
    seed = 17
    completed = 0
    if memory_order not in (1, 2) or (memory_order == 2 and midi_zip is None):
        raise ValueError("Use --midi-zip for order-2 training.")
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_bytes()).get("memory_order") != memory_order:
        raise ValueError("Choose a separate output directory for a different memory order.")
    if midi_zip is None and resume is not None:
        raise ValueError("Archive checkpoint continuation requires --midi-zip.")
    if midi_zip is not None:
        if midi_dir is not None:
            raise ValueError("Choose one MIDI input.")
        corpus = load_archive(midi_zip, vocabularies, memory_order=memory_order)
        batch_size = 256
        parent_model = None
        if resume is not None:
            prior = load_trained_neural_prior(resume, vocabularies=vocabularies, edo=12, memory_order=memory_order)
            if not isinstance(prior, NeuralPrior) or not isinstance(prior.model, SymbolicMLP) or prior.manifest is None:
                raise ValueError("Resume requires a verified symbolic MLP checkpoint.")
            parent = dict(prior.manifest.metadata)
            if parent.get("archive_sha256") != corpus.archive_sha256 or parent.get("split") != SPLIT_VERSION:
                raise ValueError("Resume requires the original MIDI archive and song partition.")
            parent_epochs = parent.get("epochs", "")
            if not parent_epochs.isascii() or not parent_epochs.isdecimal() or int(parent_epochs) < 1:
                raise ValueError("Parent checkpoint must declare positive completed epochs.")
            completed = int(parent_epochs)
            parent_model = prior.model
            seed += completed
            metadata.extend([
                ["parent_checkpoint_sha256", checkpoint_digest(prior)],
                ["parent_epochs", str(completed)],
            ])
        weights = fit_token_pairs(corpus.training, vocabularies, seed=seed, epochs=epochs,
                                  batch_size=batch_size, initial_model=parent_model, learning_rate=learning_rate)
        count = len(corpus.training)
        source = midi_zip.name
        metadata.extend([
            ["archive_sha256", corpus.archive_sha256], ["split", SPLIT_VERSION],
            ["training_batch_size", str(batch_size)], ["learning_rate", str(learning_rate)],
            ["meter_grid", METER_GRID], ["stage_epochs", str(epochs)],
        ])
    else:
        examples = (
            reference_examples(vocabularies)
            if midi_dir is None else load_corpus_transitions(midi_dir, style, edo=12)
        )
        weights = train_symbolic_mlp(examples, vocabularies, epochs=epochs, learning_rate=learning_rate)
        if learning_rate != 0.25:
            metadata.append(["learning_rate", str(learning_rate)])
        count = len(examples)
        source = "original_symbolic_reference" if midi_dir is None else "user_midi"
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = output / "vocabularies.json"
    checkpoint = output / "weights.npz"
    save_vocabularies_json(tokenizer, vocabularies, style)
    np.savez_compressed(
        checkpoint, input_weights=weights["input_weights"],
        input_bias=weights["input_bias"], output_weights=weights["output_weights"],
        output_bias=weights["output_bias"],
    )
    manifest = {
        "manifest_version": ARTIFACT_VERSION,
        "model_family": MODEL_FAMILY,
        "model_version": MODEL_VERSION,
        "factorization_mode": "factorized",
        "token_streams": list(STRUCTURAL_STREAM_NAMES),
        "checkpoint_path": checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "tokenizer_path": tokenizer.name,
        "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        "expected_edo": 12,
        "memory_order": memory_order,
        "supports_batch_scoring": True,
        "max_batch_size": 128,
        "metadata": [
            ["training_source", source],
            ["training_transitions", str(count)],
            ["seed", str(seed)],
            ["epochs", str(completed + epochs)],
            *metadata,
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--midi-dir", type=Path)
    inputs.add_argument("--midi-zip", type=Path)
    parser.add_argument("--epochs", type=int, default=300, help="Epochs to run in this training stage.")
    parser.add_argument("--memory-order", type=int, choices=(1, 2), default=1)
    parser.add_argument("--resume", help="Start from a verified archive-trained bundle.")
    parser.add_argument("--learning-rate", type=float, default=0.25)
    args = parser.parse_args()
    write_bundle(args.output, midi_dir=args.midi_dir, midi_zip=args.midi_zip, epochs=args.epochs,
                 resume=args.resume, learning_rate=args.learning_rate, memory_order=args.memory_order)


if __name__ == "__main__":
    main()
