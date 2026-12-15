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
from aimusic.ml.symbolic_mlp import ARTIFACT_VERSION, MODEL_FAMILY, MODEL_VERSION, stream_offsets
from aimusic.scoring.priors import STRUCTURAL_STREAM_NAMES, PriorQuery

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
) -> dict[str, np.ndarray]:
    """Fit full-batch cross-entropy by backpropagation on factorized next-token heads."""
    if not examples or type(epochs) is not int or epochs < 1:
        raise ValueError("Training requires examples and a positive integer epoch count.")
    sizes = tuple(vocab_sizes_from_vocabularies(vocabularies).values())
    offsets = stream_offsets(sizes)
    inputs = np.zeros((len(examples), sum(sizes) + 1))
    targets = np.empty((len(examples), len(sizes)), dtype=int)
    for row, example in enumerate(examples):
        query = example.tokenize()
        source, target = query.prev_event.as_tuple(), query.next_event.as_tuple()
        if any(not 0 <= token < size for tokens in (source, target) for token, size in zip(tokens, sizes)):
            raise ValueError("Training example contains a token outside the vocabulary.")
        inputs[row, offsets + source] = 1.0
        targets[row] = offsets + target

    rng = np.random.default_rng(seed)
    hidden_width = 32
    input_weights = rng.normal(0, 0.15, (inputs.shape[1], hidden_width))
    input_bias = np.zeros(hidden_width)
    output_weights = rng.normal(0, 0.15, (hidden_width, sum(sizes)))
    output_bias = np.zeros(sum(sizes))
    rows = np.arange(len(examples))[:, None]
    cuts = np.cumsum(sizes)[:-1]
    rate = 0.25 / len(examples)
    for _ in range(epochs):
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


def write_bundle(output: Path, *, midi_dir: Path | None = None, epochs: int = 300) -> None:
    style = StyleConfig()
    vocabularies = build_default_vocabularies(style, edo=12)
    examples = (
        reference_examples(vocabularies)
        if midi_dir is None else load_corpus_transitions(midi_dir, style, edo=12)
    )
    weights = train_symbolic_mlp(examples, vocabularies, epochs=epochs)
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
        "memory_order": 1,
        "supports_batch_scoring": True,
        "max_batch_size": 128,
        "metadata": [
            ["training_source", "original_symbolic_reference" if midi_dir is None else "user_midi"],
            ["training_transitions", str(len(examples))],
            ["seed", "17"],
            ["epochs", str(epochs)],
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--midi-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()
    write_bundle(args.output, midi_dir=args.midi_dir, epochs=args.epochs)


if __name__ == "__main__":
    main()
