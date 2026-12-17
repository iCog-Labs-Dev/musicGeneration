"""Offline held-out likelihood and matched-seed Method A prior ablation."""
from __future__ import annotations

import argparse
import hashlib
import json
from math import exp, log
from pathlib import Path
from statistics import mean

import numpy as np

from aimusic.core.core_types import BeatState
from aimusic.core.config import SBConfig, StyleConfig
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import build_default_vocabularies
from aimusic.ml.dataset import load_corpus_transitions, vocab_sizes_from_vocabularies
from aimusic.ml.inference import checkpoint_digest, describe_prior, load_trained_neural_prior
from aimusic.ml.midi_archive import SPLIT_VERSION, load_archive
from aimusic.ml.ngram import NGramPrior
from aimusic.ml.symbolic_mlp import MODEL_FAMILY
from aimusic.ml.symbolic_training import reference_examples, token_pairs
from aimusic.planning.plans import MethodAPlanResult, MethodARunConfig, run_method_a
from aimusic.scoring.priors import NeuralPrior, NullPrior, Prior, PriorContext, PriorQuery, prior_logps
from aimusic.scoring.tension import compare_tension_curves, realized_tension_curve, target_tension_curve


def archive_queries(windows: np.ndarray, times: np.ndarray, order: int) -> tuple[PriorQuery, ...]:
    if order not in (1, 2) or windows.shape[1] < order + 1:
        raise ValueError("The archive windows must include the model's full history.")
    queries = []
    for window, time in zip(windows, times, strict=True):
        current, target = (BeatState(*map(int, row)) for row in window[-2:])
        context = None
        if order == 2:
            bos = int(window[-3, 0] == -1)
            history = (current,) if bos else (BeatState(*map(int, window[-3])), current)
            context = PriorContext(history=history, bos_padding=bos, memory_order=order)
        queries.append(PriorQuery(current, target, int(time), context))
    return tuple(queries)


def _held_out_scores(
    prior: Prior, examples: tuple[PriorQuery, ...], *, uniform_logp: float | None = None,
    files: tuple[dict, ...] = (),
) -> dict:
    scores = (
        prior_logps(prior, examples)
        if uniform_logp is None else (uniform_logp,) * len(examples)
    )
    per_file = {}
    offset = 0
    for record in files:
        count = record["transitions"]
        per_file[record["file"]] = -sum(scores[offset:offset + count]) / count
        offset += count
    if files and offset != len(scores):
        raise ValueError("Held-out file boundaries differ from the scored transitions.")
    log_likelihood = sum(scores)
    nll = -log_likelihood / len(examples)
    return {
        **({"nll_by_file": per_file} if files else {}),
        "log_likelihood": log_likelihood,
        "mean_nll_per_transition": nll,
        "perplexity_per_stream": exp(nll / len(examples[0].target_streams)),
    }


def _graph_metrics(prior: Prior, seeds: tuple[int, ...], beats: int, edo: int, memory_order: int) -> list[dict]:
    style = StyleConfig(allowed_meters=("4/4",), groove_families=("straight",))
    result_rows = []
    for seed in seeds:
        config = MethodARunConfig(
            total_beats=beats, seed=seed, style_config=style, edo=edo,
            sb_config=SBConfig(
                horizon_t=beats, k_max=64, d_max=8, proposal_budget=128,
                memory_order=memory_order,
            ),
        )
        result, _ = run_method_a(config, key=RNGKey(seed), prior=prior)
        assert isinstance(result, MethodAPlanResult)
        path = result.path
        sections = result.endpoints.sections
        tension = compare_tension_curves(
            target_tension_curve(sections),
            realized_tension_curve(path, result.vocabularies, edo),
            sections,
        )
        result_rows.append({
            "seed": seed,
            "chord_path": [result.vocabularies.chords.token_for_id(state.chord_id).label for state in path],
            "unique_chords": len({state.chord_id for state in path}),
            "chord_change_rate": mean(a.chord_id != b.chord_id for a, b in zip(path, path[1:])),
            "key_change_rate": mean(a.key_id != b.key_id for a, b in zip(path, path[1:])),
            "tension_mae": tension.mean_absolute_error,
            "retained_nodes": sum(len(layer.states) for layer in result.graph.layers),
            "retained_edges": sum(len(edges) for edges in result.graph.edges_by_time),
            "bridge_converged": result.diagnostics.bridge_converged,
            "endpoint_modifications": result.diagnostics.endpoint_modifications,
        })
    return result_rows


def _corpus_hashes(directory: Path) -> set[bytes]:
    return {
        hashlib.sha256(file.read_bytes()).digest()
        for file in directory.rglob("*")
        if file.is_file() and file.suffix.lower() in {".mid", ".midi"}
    }


def evaluate(
    bundle: str | Path = "builtin",
    *,
    midi_zip: Path | None = None,
    parent_bundle: str | Path | None = None,
    comparison_bundles: tuple[str, ...] = (),
    train_dir: Path | None = None,
    heldout_dir: Path | None = None,
    seeds: tuple[int, ...] = (7, 11, 23),
    beats: int = 4,
) -> dict:
    if not seeds or beats < 2:
        raise ValueError("Evaluation requires seeds and at least two beats.")
    if (train_dir is None) != (heldout_dir is None):
        raise ValueError("Pass both train_dir and heldout_dir, or use the built-in reference split.")
    model = load_trained_neural_prior(bundle)
    if not isinstance(model, NeuralPrior) or model.manifest is None or model.manifest.model_family != MODEL_FAMILY:
        raise ValueError("Evaluation requires a trained symbolic_mlp bundle.")
    edo = model.manifest.expected_edo
    assert edo is not None
    memory_order = model.manifest.memory_order or 1
    style = StyleConfig()
    vocabularies = build_default_vocabularies(style, edo=edo)
    training_metadata = dict(model.manifest.metadata)
    corpus_details: dict[str, object] = {}
    files: tuple[dict, ...] = ()
    queries_by_order: dict[int, tuple[PriorQuery, ...]] = {}
    if comparison_bundles and midi_zip is None:
        raise ValueError("Use --midi-zip for a matched memory-order comparison.")
    if midi_zip is not None:
        if train_dir is not None:
            raise ValueError("Choose the archive split or MIDI directories.")
        corpus = load_archive(midi_zip, vocabularies, memory_order=2 if comparison_bundles else memory_order)
        if (training_metadata.get("archive_sha256") != corpus.archive_sha256
                or training_metadata.get("split") != SPLIT_VERSION):
            raise ValueError("Evaluation archive or split differs from the checkpoint training manifest.")
        train_pairs = corpus.training[:, -2:]
        held_out = archive_queries(corpus.heldout, corpus.heldout_times, memory_order)
        queries_by_order[memory_order] = held_out
        files = tuple(f for f in corpus.files if f["split"] == "heldout" and f["transitions"])
        corpus_name = midi_zip.name
        corpus_details = {"archive_sha256": corpus.archive_sha256, "split": SPLIT_VERSION, "files": corpus.files}
    else:
        if "archive_sha256" in training_metadata:
            raise ValueError("Pass --midi-zip with the archive used to train this checkpoint.")
        if train_dir is None:
            training = reference_examples(vocabularies)
            held_out = reference_examples(vocabularies, held_out=True)
            corpus_name = "original_symbolic_reference"
        else:
            assert heldout_dir is not None
            if train_dir.resolve() == heldout_dir.resolve() or _corpus_hashes(train_dir) & _corpus_hashes(heldout_dir):
                raise ValueError("Training and held-out MIDI corpora must not share files or identical content.")
            training = load_corpus_transitions(train_dir, style, edo=edo, progress=False)
            held_out = load_corpus_transitions(heldout_dir, style, edo=edo, progress=False)
            corpus_name = "user_midi"
        train_pairs = token_pairs(training)
    if not held_out:
        raise ValueError("Held-out corpus contains no transitions.")
    if midi_zip is None and memory_order != 1:
        raise ValueError("The bundled evaluation corpus adapter supplies order-1 histories.")
    neutral = NullPrior()
    uniform_score = -sum(log(size) for size in vocab_sizes_from_vocabularies(vocabularies).values())
    bigram = NGramPrior.fit(train_pairs, vocab_sizes_from_vocabularies(vocabularies))
    models: tuple[tuple[str, Prior], ...] = (("null", neutral), ("ngram", bigram), ("neural", model))
    if parent_bundle is not None:
        parent = load_trained_neural_prior(parent_bundle, vocabularies=vocabularies, edo=edo, memory_order=memory_order)
        if not isinstance(parent, NeuralPrior) or checkpoint_digest(parent) != training_metadata.get("parent_checkpoint_sha256"):
            raise ValueError("The comparison checkpoint must match the training manifest's parent digest.")
        models += (("parent_neural", parent),)
        corpus_details["parent_prior"] = describe_prior(parent)
    graph_orders = {name: memory_order for name, _ in models}
    for bundle_name in comparison_bundles:
        other = load_trained_neural_prior(bundle_name, vocabularies=vocabularies, edo=edo)
        if not isinstance(other, NeuralPrior) or other.manifest is None:
            raise ValueError(f"Invalid comparison bundle {bundle_name}.")
        metadata = dict(other.manifest.metadata)
        if metadata.get("archive_sha256") != corpus.archive_sha256 or metadata.get("split") != SPLIT_VERSION:
            raise ValueError(f"Comparison bundle {bundle_name} used a different archive or split.")
        name = Path(bundle_name).name
        order = other.manifest.memory_order or 1
        if name in graph_orders:
            raise ValueError(f"Duplicate comparison name {name}.")
        graph_orders[name] = order
        if order not in queries_by_order:
            queries_by_order[order] = archive_queries(corpus.heldout, corpus.heldout_times, order)
        models += ((name, other),)
    return {
        "corpus": corpus_name,
        **corpus_details,
        "ngram_likelihood": "factorized order-1 transition counts with add-one smoothing on the training split",
        "training_transitions": len(train_pairs),
        "held_out_transitions": len(held_out),
        "seeds": seeds,
        "beats": beats,
        "neural_prior": describe_prior(model),
        "null_likelihood": "uniform reference; graph prior uses a constant neutral score",
        "models": {
            name: {
                "graph_memory_order": graph_orders[name],
                **({"prior": describe_prior(prior)} if isinstance(prior, NeuralPrior) else {}),
                "held_out": _held_out_scores(
                    prior, queries_by_order.get(graph_orders[name], held_out), files=files,
                    uniform_logp=uniform_score if name == "null" else None,
                ),
                "graph_runs": _graph_metrics(prior, seeds, beats, edo, graph_orders[name]),
            }
            for name, prior in models
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", default="builtin")
    parser.add_argument("--parent-bundle", help="Compare the recorded parent on identical examples and graph settings.")
    parser.add_argument("--compare-bundle", action="append", default=[])
    parser.add_argument("--midi-zip", type=Path)
    parser.add_argument("--train-dir", type=Path)
    parser.add_argument("--heldout-dir", type=Path)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--beats", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = evaluate(
            args.bundle, comparison_bundles=tuple(args.compare_bundle), midi_zip=args.midi_zip, parent_bundle=args.parent_bundle, train_dir=args.train_dir, heldout_dir=args.heldout_dir,
            seeds=tuple(args.seed or (7, 11, 23)), beats=args.beats,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output is None:
        print(payload)
    else:
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
