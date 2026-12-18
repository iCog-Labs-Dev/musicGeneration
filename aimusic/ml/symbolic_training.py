"""Reproduce the bundled neural checkpoint or train it on annotated MIDI."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from aimusic.core.config import StyleConfig
from aimusic.core.core_types import BeatState
from aimusic.core.vocab import Vocabularies, build_default_vocabularies
from aimusic.ml.bundle import save_vocabularies_json
from aimusic.ml.corpus import CORPUS_GENRES, CORPUS_STYLE_CONFIG, load_split_manifest, verify_source_midi
from aimusic.ml.dataset import (
    build_transition_examples,
    corpus_file_examples,
    load_corpus_transitions,
    vocab_sizes_from_vocabularies,
)
from aimusic.ml.inference import checkpoint_digest, load_trained_neural_prior
from aimusic.ml.midi_archive import SPLIT_VERSION, load_archive
from aimusic.ml.midi_ingest import METER_GRID
from aimusic.ml.symbolic_mlp import (
    ARTIFACT_VERSION,
    MAX_CONTEXT,
    MODEL_FAMILY,
    MODEL_VERSION,
    SymbolicMLP,
    stream_offsets,
)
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


def reference_examples(
    vocabs: Vocabularies,
    *,
    held_out: bool = False,
    history_len: int = 1,
) -> tuple[PriorQuery, ...]:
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
            queries.extend(build_transition_examples(states, history_len=history_len))
    return tuple(queries)


def load_split_transitions(
    midi_dir: Path,
    split_manifest_path: Path,
    split_name: str,
    vocabularies: Vocabularies,
    *,
    edo: int = 12,
    history_len: int = 1,
    use_genre: bool = False,
    genre_filter: str | None = None,
) -> tuple[PriorQuery, ...]:
    """Load transition queries for one named split ('train', 'val', 'heldout') from a split manifest."""
    manifest = load_split_manifest(split_manifest_path)
    filenames = manifest["splits"][split_name]
    files_meta = manifest.get("files", {})
    queries: list[PriorQuery] = []
    for filename in filenames:
        file_genre = files_meta.get(filename, {}).get("genre")
        if genre_filter is not None and file_genre != genre_filter:
            continue
        path = midi_dir / filename
        if edo == 12:
            verify_source_midi(path, files_meta.get(filename, {}).get("sha256"))
        _, file_queries = corpus_file_examples(
            path,
            vocabularies,
            edo=edo,
            history_len=history_len,
            genre=file_genre if use_genre else None,
        )
        queries.extend(file_queries)
    return tuple(queries)


def _encode_example_rows(
    examples: Sequence[PriorQuery],
    sizes: tuple[int, ...],
    offsets: np.ndarray,
    *,
    memory_order: int = 1,
    genres: tuple[str, ...] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode examples as sparse active input row indices, optional genre indices, and targets."""
    n_examples = len(examples)
    input_width = sum(sizes) + 1
    max_active = memory_order * len(sizes)
    row_indices = np.full((n_examples, max_active), -1, dtype=np.int32)
    genre_indices = np.full(n_examples, -1, dtype=np.int32)
    targets = np.empty((n_examples, len(sizes)), dtype=np.int32)
    genre_map = {name: i for i, name in enumerate(genres)}
    uncond_idx = len(genres)

    for idx, example in enumerate(examples):
        query = example.tokenize()
        target = query.next_event.as_tuple()
        if any(not 0 <= tok < size for tok, size in zip(target, sizes)):
            raise ValueError("Training example contains a target token outside the vocabulary.")
        targets[idx] = offsets + target

        history_events = tuple(
            query.history_tokens.event_at(i).as_tuple()
            for i in range(len(query.history_tokens))
        )
        current = query.prev_event.as_tuple()
        if not history_events and not query.bos_padding and memory_order == 1:
            padded: tuple[tuple[int, ...], ...] = (current,)
        else:
            if (
                not history_events
                or history_events[-1] != current
                or len(history_events) + query.bos_padding != memory_order
            ):
                raise ValueError(
                    f"Training example expects a source-ending history of length {memory_order}, "
                    f"including BOS (got history={len(history_events)}, bos={query.bos_padding})."
                )
            padded = ((),) * query.bos_padding + history_events

        col = 0
        for pos, event in enumerate(padded):
            base = pos * input_width
            if not event:
                row_indices[idx, col] = base + input_width - 1
                col += 1
            else:
                for offset, tok, size in zip(offsets, event, sizes):
                    if not 0 <= tok < size:
                        raise ValueError("Training example contains a history token outside the vocabulary.")
                    row_indices[idx, col] = base + int(offset) + tok
                    col += 1

        if genres:
            genre_val = None
            for k, v in query.metadata:
                if k == "genre":
                    genre_val = v
                    break
            if genre_val is None:
                genre_indices[idx] = uncond_idx
            elif genre_val in genre_map:
                genre_indices[idx] = genre_map[genre_val]
            else:
                raise ValueError(f"Training example has unknown genre {genre_val!r}; expected {genres}.")

    return row_indices, genre_indices, targets


def train_symbolic_mlp(
    examples: Sequence[PriorQuery],
    vocabularies: Vocabularies,
    *,
    seed: int = 17,
    epochs: int = 60,
    hidden_width: int = 64,
    batch_size: int = 256,
    learning_rate: float = 0.01,
    memory_order: int = 1,
    genres: tuple[str, ...] = (),
    genre_dropout: float = 0.15,
) -> dict[str, np.ndarray]:
    """Fit factorized next-token cross-entropy with sparse-lookup mini-batch Adam."""
    if not examples or type(epochs) is not int or epochs < 1:
        raise ValueError("Training requires examples and a positive integer epoch count.")
    if type(hidden_width) is not int or not 1 <= hidden_width <= 128:
        raise ValueError("hidden_width must be an integer in [1, 128].")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if isinstance(learning_rate, bool) or not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be a positive finite float.")
    if type(memory_order) is not int or not 1 <= memory_order <= MAX_CONTEXT:
        raise ValueError(f"memory_order must be an integer in [1, {MAX_CONTEXT}].")
    if not 0.0 <= genre_dropout < 1.0:
        raise ValueError("genre_dropout must be in [0.0, 1.0).")
    seen_genres: set[str] = set()
    for idx, name in enumerate(genres):
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"genres[{idx}] must not be empty.")
        if name in seen_genres:
            raise ValueError("genres must not contain duplicates.")
        seen_genres.add(name)

    sizes = tuple(vocab_sizes_from_vocabularies(vocabularies).values())
    offsets = stream_offsets(sizes)
    input_width = sum(sizes) + 1
    genre_offset = memory_order * input_width
    extra_genre_rows = (len(genres) + 1) if genres else 0
    total_input_rows = genre_offset + extra_genre_rows
    total_outputs = sum(sizes)
    cuts = np.cumsum(sizes)[:-1]

    row_indices, genre_indices, targets = _encode_example_rows(
        examples, sizes, offsets, memory_order=memory_order, genres=genres,
    )
    n_examples = len(examples)
    uncond_row = genre_offset + len(genres)

    rng = np.random.default_rng(seed)
    params = {
        "input_weights": rng.normal(0.0, 0.15, (total_input_rows, hidden_width)).astype(np.float64),
        "input_bias": np.zeros(hidden_width, dtype=np.float64),
        "output_weights": rng.normal(0.0, 0.15, (hidden_width, total_outputs)).astype(np.float64),
        "output_bias": np.zeros(total_outputs, dtype=np.float64),
    }
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    order = np.arange(n_examples)

    for _ in range(epochs):
        rng.shuffle(order)
        for start in range(0, n_examples, batch_size):
            batch_ids = order[start : start + batch_size]
            bsz = len(batch_ids)
            b_rows = row_indices[batch_ids]
            b_targets = targets[batch_ids]
            valid_mask = b_rows >= 0
            safe_rows = np.where(valid_mask, b_rows, 0)

            # Sparse embedding sum: matches SymbolicMLP._compute_distribution exactly.
            gathered = params["input_weights"][safe_rows] * valid_mask[:, :, None]
            pre_hidden = gathered.sum(axis=1) + params["input_bias"]

            b_genre_rows: np.ndarray | None = None
            if genres:
                raw_g = genre_indices[batch_ids]
                b_genre_rows = genre_offset + raw_g
                if genre_dropout > 0.0:
                    drop = rng.random(bsz) < genre_dropout
                    b_genre_rows = np.where(drop, uncond_row, b_genre_rows)
                pre_hidden = pre_hidden + params["input_weights"][b_genre_rows]

            hidden = np.tanh(pre_hidden)
            logits = hidden @ params["output_weights"] + params["output_bias"]

            probs = logits.copy()
            for head in np.split(probs, cuts, axis=1):
                head -= head.max(axis=1, keepdims=True)
                np.exp(head, out=head)
                head /= head.sum(axis=1, keepdims=True)

            d_logits = probs
            d_logits[np.arange(bsz)[:, None], b_targets] -= 1.0
            d_logits /= float(bsz)

            g_output_weights = hidden.T @ d_logits
            g_output_bias = d_logits.sum(axis=0)
            d_hidden = (d_logits @ params["output_weights"].T) * (1.0 - hidden * hidden)
            g_input_bias = d_hidden.sum(axis=0)

            g_input_weights = np.zeros_like(params["input_weights"])
            valid_pos = np.nonzero(valid_mask)
            np.add.at(g_input_weights, b_rows[valid_pos], d_hidden[valid_pos[0]])
            if b_genre_rows is not None:
                np.add.at(g_input_weights, b_genre_rows, d_hidden)

            grads = {
                "input_weights": g_input_weights,
                "input_bias": g_input_bias,
                "output_weights": g_output_weights,
                "output_bias": g_output_bias,
            }
            step += 1
            b1_corr = 1.0 - beta1**step
            b2_corr = 1.0 - beta2**step
            for name, grad in grads.items():
                m[name] = beta1 * m[name] + (1.0 - beta1) * grad
                v[name] = beta2 * v[name] + (1.0 - beta2) * (grad * grad)
                m_hat = m[name] / b1_corr
                v_hat = v[name] / b2_corr
                params[name] -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)

    return {name: val.astype(np.float32) for name, val in params.items()}


def token_pairs(examples: Sequence[PriorQuery]) -> np.ndarray:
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


def write_bundle_from_examples(
    output: Path,
    examples: Sequence[PriorQuery],
    *,
    vocabularies: Vocabularies,
    style_config: StyleConfig,
    edo: int = 12,
    memory_order: int = 1,
    genres: tuple[str, ...] = (),
    genre_dropout: float = 0.15,
    epochs: int = 60,
    hidden_width: int = 64,
    batch_size: int = 256,
    learning_rate: float = 0.01,
    seed: int = 17,
    source_label: str = "custom_examples",
    extra_metadata: Sequence[tuple[str, str]] = (),
) -> dict[str, object]:
    """Train on explicit transition examples and write a verified v2 bundle."""
    weights = train_symbolic_mlp(
        examples,
        vocabularies,
        seed=seed,
        epochs=epochs,
        hidden_width=hidden_width,
        batch_size=batch_size,
        learning_rate=learning_rate,
        memory_order=memory_order,
        genres=genres,
        genre_dropout=genre_dropout,
    )
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = output / "vocabularies.json"
    checkpoint = output / "weights.npz"
    save_vocabularies_json(tokenizer, vocabularies, style_config)
    np.savez_compressed(
        checkpoint,
        input_weights=weights["input_weights"],
        input_bias=weights["input_bias"],
        output_weights=weights["output_weights"],
        output_bias=weights["output_bias"],
    )

    meter_labels = {token.label: token.id for token in vocabularies.meters}
    odd_meter_id = meter_labels.get("7/8")
    odd_transitions = (
        sum(q.prev_state.meter_id == q.next_state.meter_id == odd_meter_id for q in examples)
        if odd_meter_id is not None else 0
    )

    metadata_pairs: list[list[str]] = [
        ["training_source", source_label],
        ["training_transitions", str(len(examples))],
        ["seed", str(seed)],
        ["epochs", str(epochs)],
        ["hidden_width", str(hidden_width)],
        ["batch_size", str(batch_size)],
        ["learning_rate", str(learning_rate)],
        ["meter_grid", METER_GRID],
        ["7/8_transitions", str(odd_transitions)],
    ]
    if genres:
        metadata_pairs.append(["genre_dropout", str(genre_dropout)])
    for k, v in extra_metadata:
        metadata_pairs.append([k, v])

    manifest: dict[str, object] = {
        "manifest_version": ARTIFACT_VERSION,
        "model_family": MODEL_FAMILY,
        "model_version": MODEL_VERSION,
        "factorization_mode": "factorized",
        "token_streams": list(STRUCTURAL_STREAM_NAMES),
        "checkpoint_path": checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "tokenizer_path": tokenizer.name,
        "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        "expected_edo": edo,
        "memory_order": memory_order,
        "supports_batch_scoring": True,
        "max_batch_size": 128,
        "metadata": metadata_pairs,
    }
    if genres:
        manifest["genres"] = list(genres)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def write_bundle(
    output: Path,
    *,
    midi_dir: Path | None = None,
    midi_zip: Path | None = None,
    resume: str | Path | None = None,
    split_manifest: Path | None = None,
    split_name: str = "train",
    style_config: StyleConfig | None = None,
    edo: int = 12,
    memory_order: int = 1,
    genre_conditioned: bool = False,
    genres: tuple[str, ...] | None = None,
    genre_dropout: float = 0.15,
    epochs: int | None = None,
    hidden_width: int | None = None,
    batch_size: int = 256,
    learning_rate: float | None = None,
    seed: int = 17,
) -> dict[str, object]:
    """Train a symbolic_mlp checkpoint and write a verified v2 artifact bundle."""
    if epochs is None:
        epochs = 300 if midi_zip is not None else 60
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_bytes()).get("memory_order") != memory_order:
        raise ValueError("Choose a separate output directory for a different memory order.")
    if midi_zip is None and resume is not None:
        raise ValueError("Archive checkpoint continuation requires --midi-zip.")
    if midi_zip is not None:
        if edo != 12 or genre_conditioned or genres or hidden_width not in (None, 32):
            raise ValueError("ZIP checkpoints use 12-EDO, 32 hidden units and unconditioned history. "
                             "Use an extracted MIDI directory and split manifest for other models.")
        if midi_dir is not None or split_manifest is not None:
            raise ValueError("Choose one MIDI input.")
        if memory_order not in (1, 2):
            raise ValueError("Archive training supports memory_order 1 or 2.")
        style = style_config if style_config is not None else StyleConfig()
        vocabularies = build_default_vocabularies(style, edo=edo)
        corpus = load_archive(midi_zip, vocabularies, memory_order=memory_order)
        lr = 0.25 if learning_rate is None else learning_rate
        completed = 0
        archive_seed = seed
        parent_model = None
        metadata: list[list[str]] = []
        if resume is not None:
            prior = load_trained_neural_prior(resume, vocabularies=vocabularies, edo=edo, memory_order=memory_order)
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
            archive_seed += completed
            metadata.extend([
                ["parent_checkpoint_sha256", checkpoint_digest(prior)],
                ["parent_epochs", str(completed)],
            ])
        weights = fit_token_pairs(
            corpus.training, vocabularies, seed=archive_seed, epochs=epochs,
            batch_size=batch_size, initial_model=parent_model, learning_rate=lr,
        )
        metadata.extend([
            ["archive_sha256", corpus.archive_sha256],
            ["split", SPLIT_VERSION],
            ["training_batch_size", str(batch_size)],
            ["learning_rate", str(lr)],
            ["meter_grid", METER_GRID],
            ["stage_epochs", str(epochs)],
        ])
        output.mkdir(parents=True, exist_ok=True)
        tokenizer = output / "vocabularies.json"
        checkpoint = output / "weights.npz"
        save_vocabularies_json(tokenizer, vocabularies, style)
        np.savez_compressed(
            checkpoint,
            input_weights=weights["input_weights"],
            input_bias=weights["input_bias"],
            output_weights=weights["output_weights"],
            output_bias=weights["output_bias"],
        )
        manifest: dict[str, object] = {
            "manifest_version": ARTIFACT_VERSION,
            "model_family": MODEL_FAMILY,
            "model_version": MODEL_VERSION,
            "factorization_mode": "factorized",
            "token_streams": list(STRUCTURAL_STREAM_NAMES),
            "checkpoint_path": checkpoint.name,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "tokenizer_path": tokenizer.name,
            "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
            "expected_edo": edo,
            "memory_order": memory_order,
            "supports_batch_scoring": True,
            "max_batch_size": 128,
            "metadata": [
                ["training_source", midi_zip.name],
                ["training_transitions", str(len(corpus.training))],
                ["seed", str(archive_seed)],
                ["epochs", str(completed + epochs)],
                *metadata,
            ],
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        return manifest

    style = style_config if style_config is not None else (
        CORPUS_STYLE_CONFIG if (midi_dir is not None and split_manifest is not None) else StyleConfig()
    )
    vocabularies = build_default_vocabularies(style, edo=edo)
    resolved_genres = (
        tuple(genres) if genres is not None else (CORPUS_GENRES if genre_conditioned else ())
    )
    extra_meta: list[tuple[str, str]] = []
    if split_manifest is not None:
        if midi_dir is None:
            raise ValueError("split_manifest requires midi_dir.")
        examples = load_split_transitions(
            midi_dir, split_manifest, split_name, vocabularies,
            edo=edo, history_len=memory_order, use_genre=bool(resolved_genres),
        )
        source_label = f"corpus_split:{split_name}"
        split_sha = hashlib.sha256(split_manifest.read_bytes()).hexdigest()
        extra_meta.extend([("dataset_split_file", split_manifest.name), ("dataset_split_sha256", split_sha)])
    elif midi_dir is not None:
        examples = load_corpus_transitions(
            midi_dir, style, edo=edo, history_len=memory_order, progress=False,
        )
        source_label = "user_midi"
    else:
        examples = reference_examples(vocabularies, history_len=memory_order)
        source_label = "original_symbolic_reference"

    return write_bundle_from_examples(
        output,
        examples,
        vocabularies=vocabularies,
        style_config=style,
        edo=edo,
        memory_order=memory_order,
        genres=resolved_genres,
        genre_dropout=genre_dropout,
        epochs=epochs,
        hidden_width=64 if hidden_width is None else hidden_width,
        batch_size=batch_size,
        learning_rate=0.01 if learning_rate is None else learning_rate,
        seed=seed,
        source_label=source_label,
        extra_metadata=extra_meta,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--midi-dir", type=Path)
    inputs.add_argument("--midi-zip", type=Path)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--split-name", default="train")
    parser.add_argument("--resume", help="Start from a verified archive-trained bundle.")
    parser.add_argument("--edo", type=int, default=12)
    parser.add_argument("--memory-order", type=int, default=1)
    parser.add_argument("--genre-conditioned", action="store_true")
    parser.add_argument("--genre-dropout", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, help="Defaults to 300 for ZIP training and 60 otherwise.")
    parser.add_argument("--hidden-width", type=int, help="Defaults to 32 for ZIP training and 64 otherwise.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    write_bundle(
        args.output,
        midi_dir=args.midi_dir,
        midi_zip=args.midi_zip,
        resume=args.resume,
        split_manifest=args.split_manifest,
        split_name=args.split_name,
        edo=args.edo,
        memory_order=args.memory_order,
        genre_conditioned=args.genre_conditioned,
        genre_dropout=args.genre_dropout,
        epochs=args.epochs,
        hidden_width=args.hidden_width,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
