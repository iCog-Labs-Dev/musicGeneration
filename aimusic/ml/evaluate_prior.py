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
from aimusic.core.vocab import Vocabularies, build_default_vocabularies
from aimusic.ml.dataset import corpus_file_examples, vocab_sizes_from_vocabularies
from aimusic.ml.inference import checkpoint_digest, describe_prior, load_trained_neural_prior
from aimusic.ml.midi_archive import SPLIT_VERSION, load_archive
from aimusic.ml.symbolic_mlp import MODEL_FAMILY
from aimusic.ml.symbolic_training import load_split_transitions, reference_examples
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
    prior: Prior,
    examples: tuple[PriorQuery, ...],
    *,
    uniform_nll: float | None = None,
    uniform_logp: float | None = None,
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
    extra: dict[str, float] = {}
    if uniform_nll is not None:
        improvement = uniform_nll - nll
        extra["nll_improvement_over_uniform"] = improvement
        extra["entropy_reduction_pct"] = (100.0 * improvement / uniform_nll) if uniform_nll > 0 else 0.0
    return {
        **({"nll_by_file": per_file} if files else {}),
        "log_likelihood": log_likelihood,
        "mean_nll_per_transition": nll,
        "perplexity_per_stream": exp(nll / len(examples[0].target_streams)),
        **extra,
    }


def _graph_metrics(
    prior: Prior,
    seeds: tuple[int, ...],
    beats: int,
    edo: int,
    memory_order: int,
    vocabularies: Vocabularies | None = None,
    genre: str | None = None,
) -> list[dict]:
    style = StyleConfig(allowed_meters=("4/4",), groove_families=("straight",))
    result_rows = []
    for seed in seeds:
        config = MethodARunConfig(
            total_beats=beats, seed=seed, style_config=style, edo=edo,
            genre=genre,
            sb_config=SBConfig(
                horizon_t=beats, k_max=64, d_max=8, proposal_budget=128,
                memory_order=memory_order,
            ),
        )
        result, _ = run_method_a(config, key=RNGKey(seed), prior=prior, vocabularies=vocabularies)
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


def _load_dir_with_vocab(
    directory: Path, vocabularies: Vocabularies, *, edo: int, history_len: int,
) -> tuple[PriorQuery, ...]:
    files = sorted(directory.glob("**/*.mid")) + sorted(directory.glob("**/*.midi"))
    queries: list[PriorQuery] = []
    for path in files:
        _, ex = corpus_file_examples(path, vocabularies, edo=edo, history_len=history_len)
        queries.extend(ex)
    return tuple(queries)


def evaluate(
    bundle: str | Path = "builtin",
    *,
    midi_zip: Path | None = None,
    reference_split: bool = False,
    parent_bundle: str | Path | None = None,
    comparison_bundles: tuple[str, ...] = (),
    train_dir: Path | None = None,
    heldout_dir: Path | None = None,
    midi_dir: Path | None = None,
    split_manifest: Path | None = None,
    eval_split: str = "heldout",
    genre: str | None = None,
    seeds: tuple[int, ...] = (7, 11, 23),
    beats: int = 4,
) -> dict:
    if not seeds or beats < 2:
        raise ValueError("Evaluation requires seeds and at least two beats.")
    if (midi_dir is None) != (split_manifest is None):
        raise ValueError("Pass both --midi-dir and --split-manifest.")
    if (train_dir is None) != (heldout_dir is None):
        raise ValueError("Pass both --train-dir and --heldout-dir.")
    if sum((midi_zip is not None, split_manifest is not None, train_dir is not None, reference_split)) != 1:
        raise ValueError("Choose one evaluation source: --midi-zip, --split-manifest with --midi-dir, "
                         "--train-dir with --heldout-dir, or --reference-split for a reference-trained bundle.")
    model = load_trained_neural_prior(bundle)
    if not isinstance(model, NeuralPrior) or model.manifest is None or model.manifest.model_family != MODEL_FAMILY:
        raise ValueError("Evaluation requires a trained symbolic_mlp bundle.")
    edo = model.manifest.expected_edo
    assert edo is not None
    memory_order = model.manifest.memory_order or 1
    style = StyleConfig()
    vocabularies = model.expected_vocabularies or build_default_vocabularies(style, edo=edo)
    training_metadata = dict(model.manifest.metadata)
    expected_split = training_metadata.get("dataset_split_sha256")
    if expected_split:
        if split_manifest is None and train_dir is None:
            raise ValueError("Pass --split-manifest and --midi-dir for this corpus-trained checkpoint.")
        if split_manifest is not None:
            # Existing split manifests were published from both LF and CRLF checkouts.
            normalized = split_manifest.read_bytes().replace(b"\r\n", b"\n")
            hashes = {hashlib.sha256(data).hexdigest() for data in (normalized, normalized.replace(b"\n", b"\r\n"))}
            if expected_split not in hashes:
                raise ValueError("Evaluation split SHA-256 differs from the checkpoint training manifest.")
    corpus_details: dict[str, object] = {}
    files: tuple[dict, ...] = ()
    queries_by_order: dict[int, tuple[PriorQuery, ...]] = {}
    use_genre = bool(model.manifest.genres)
    if comparison_bundles and midi_zip is None:
        raise ValueError("Use --midi-zip for a matched memory-order comparison.")
    if split_manifest is not None:
        assert midi_dir is not None
        training = load_split_transitions(
            midi_dir, split_manifest, "train", vocabularies,
            edo=edo, history_len=memory_order, use_genre=use_genre,
        )
        held_out = load_split_transitions(
            midi_dir, split_manifest, eval_split, vocabularies,
            edo=edo, history_len=memory_order, use_genre=use_genre,
        )
        training_count = len(training)
        queries_by_order[memory_order] = held_out
        corpus_name = f"corpus_split:{eval_split}"
    elif midi_zip is not None:
        corpus = load_archive(midi_zip, vocabularies, memory_order=2 if comparison_bundles else memory_order)
        if (training_metadata.get("archive_sha256") != corpus.archive_sha256
                or training_metadata.get("split") != SPLIT_VERSION):
            raise ValueError("Evaluation archive or split differs from the checkpoint training manifest.")
        training_count = len(corpus.training)
        held_out = archive_queries(corpus.heldout, corpus.heldout_times, memory_order)
        queries_by_order[memory_order] = held_out
        files = tuple(f for f in corpus.files if f["split"] == "heldout" and f["transitions"])
        corpus_name = midi_zip.name
        corpus_details = {"archive_sha256": corpus.archive_sha256, "split": SPLIT_VERSION, "files": corpus.files}
    else:
        if "archive_sha256" in training_metadata:
            raise ValueError("Pass --midi-zip with the archive used to train this checkpoint.")
        if reference_split:
            if training_metadata.get("training_source") != "original_symbolic_reference":
                raise ValueError("--reference-split requires a reference-trained bundle.")
            training = reference_examples(vocabularies, history_len=memory_order)
            held_out = reference_examples(vocabularies, held_out=True, history_len=memory_order)
            corpus_name = "original_symbolic_reference"
        else:
            assert train_dir is not None and heldout_dir is not None
            if train_dir.resolve() == heldout_dir.resolve() or _corpus_hashes(train_dir) & _corpus_hashes(heldout_dir):
                raise ValueError("Training and held-out MIDI corpora must not share files or identical content.")
            training = _load_dir_with_vocab(train_dir, vocabularies, edo=edo, history_len=memory_order)
            held_out = _load_dir_with_vocab(heldout_dir, vocabularies, edo=edo, history_len=memory_order)
            corpus_name = "user_midi"
        training_count = len(training)
        queries_by_order[memory_order] = held_out
    if not held_out:
        raise ValueError("Held-out corpus contains no transitions.")
    uniform_score = -sum(log(size) for size in vocab_sizes_from_vocabularies(vocabularies).values())
    uniform_nll = -uniform_score
    models: tuple[tuple[str, Prior], ...] = (("null", NullPrior()), ("neural", model))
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
        "edo": edo,
        "memory_order": memory_order,
        **corpus_details,
        "training_transitions": training_count,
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
                    prior, queries_by_order.get(graph_orders[name], held_out),
                    uniform_nll=uniform_nll,
                    files=files,
                    uniform_logp=uniform_score if name == "null" else None,
                ),
                "graph_runs": _graph_metrics(
                    prior, seeds, beats, edo, graph_orders[name],
                    vocabularies=vocabularies, genre=genre,
                ),
            }
            for name, prior in models
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", default="builtin")
    parser.add_argument("--parent-bundle", help="Compare the recorded parent on identical examples and graph settings.")
    parser.add_argument("--compare-bundle", action="append", default=[])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--midi-zip", type=Path, help="Original training archive for main_model (the default bundle).")
    source.add_argument("--train-dir", type=Path, help="Training MIDI directory, paired with --heldout-dir.")
    parser.add_argument("--heldout-dir", type=Path)
    parser.add_argument("--midi-dir", type=Path)
    source.add_argument("--split-manifest", type=Path, help="Corpus partition manifest, paired with --midi-dir.")
    source.add_argument("--reference-split", action="store_true", help="Use the split for a reference-trained bundle.")
    parser.add_argument("--eval-split", default="heldout")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--beats", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = evaluate(
            args.bundle,
            comparison_bundles=tuple(args.compare_bundle),
            midi_zip=args.midi_zip,
            reference_split=args.reference_split,
            parent_bundle=args.parent_bundle,
            train_dir=args.train_dir,
            heldout_dir=args.heldout_dir,
            midi_dir=args.midi_dir,
            split_manifest=args.split_manifest,
            eval_split=args.eval_split,
            seeds=tuple(args.seed or (7, 11, 23)),
            beats=args.beats,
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
