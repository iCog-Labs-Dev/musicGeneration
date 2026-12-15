"""Offline held-out likelihood and matched-seed Method A prior ablation."""
from __future__ import annotations

import argparse
import hashlib
import json
from math import exp, log
from pathlib import Path
from statistics import mean

from aimusic.core.config import SBConfig, StyleConfig
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import build_default_vocabularies
from aimusic.ml.dataset import load_corpus_transitions, vocab_sizes_from_vocabularies
from aimusic.ml.inference import describe_prior, load_trained_neural_prior
from aimusic.ml.symbolic_mlp import MODEL_FAMILY
from aimusic.ml.symbolic_training import reference_examples
from aimusic.planning.plans import MethodAPlanResult, MethodARunConfig, run_method_a
from aimusic.scoring.priors import NeuralPrior, NullPrior, Prior, PriorQuery, prior_logps
from aimusic.scoring.tension import compare_tension_curves, realized_tension_curve, target_tension_curve


def _held_out_scores(
    prior: Prior, examples: tuple[PriorQuery, ...], *, uniform_logp: float | None = None,
) -> dict[str, float]:
    scores = (
        prior_logps(prior, examples)
        if uniform_logp is None else (uniform_logp,) * len(examples)
    )
    log_likelihood = sum(scores)
    nll = -log_likelihood / len(examples)
    return {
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
        if file.is_file() and file.suffix in {".mid", ".midi"}
    }


def evaluate(
    bundle: str | Path = "builtin",
    *,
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
    if train_dir is None:
        training = reference_examples(vocabularies)
        held_out = reference_examples(vocabularies, held_out=True)
    else:
        assert heldout_dir is not None
        if train_dir.resolve() == heldout_dir.resolve() or _corpus_hashes(train_dir) & _corpus_hashes(heldout_dir):
            raise ValueError("Training and held-out MIDI corpora must not share files or identical content.")
        training = load_corpus_transitions(train_dir, style, edo=edo, progress=False)
        held_out = load_corpus_transitions(heldout_dir, style, edo=edo, progress=False)
    if not held_out:
        raise ValueError("Held-out corpus contains no transitions.")
    if memory_order != 1:
        raise ValueError("The bundled evaluation corpus adapter supplies order-1 histories.")
    neutral = NullPrior()
    uniform_score = -sum(log(size) for size in vocab_sizes_from_vocabularies(vocabularies).values())
    models = (("null", neutral), ("neural", model))
    return {
        "corpus": "original_symbolic_reference" if train_dir is None else "user_midi",
        "training_transitions": len(training),
        "held_out_transitions": len(held_out),
        "seeds": seeds,
        "beats": beats,
        "neural_prior": describe_prior(model),
        "null_likelihood": "uniform reference; graph prior uses a constant neutral score",
        "models": {
            name: {
                "held_out": _held_out_scores(
                    prior, held_out, uniform_logp=uniform_score if name == "null" else None,
                ),
                "graph_runs": _graph_metrics(prior, seeds, beats, edo, memory_order),
            }
            for name, prior in models
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", default="builtin")
    parser.add_argument("--train-dir", type=Path)
    parser.add_argument("--heldout-dir", type=Path)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--beats", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = evaluate(
            args.bundle, train_dir=args.train_dir, heldout_dir=args.heldout_dir,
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
