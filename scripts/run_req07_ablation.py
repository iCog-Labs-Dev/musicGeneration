"""Run the full REQ-07 offline held-out evaluation, matched-seed graph ablations, and MIDI listening comparisons."""
from __future__ import annotations

import argparse
import hashlib
import json
from math import exp, log
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

from aimusic.core.config import DecodeConfig, EDOConfig, MicrotonalRendering, SBConfig, StyleConfig
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import build_default_vocabularies
from aimusic.decode import decode_path_to_score
from aimusic.ml.corpus import CORPUS_GENRES, CORPUS_STYLE_CONFIG, load_split_manifest, spot_check_file
from aimusic.ml.dataset import vocab_sizes_from_vocabularies
from aimusic.ml.inference import describe_prior, load_trained_neural_prior
from aimusic.ml.symbolic_training import load_split_transitions
from aimusic.planning.plans import MethodAPlanResult, MethodARunConfig, run_method_a
from aimusic.render.midi_render import render_midi
from aimusic.scoring.priors import NeuralPrior, NullPrior, Prior, PriorQuery, prior_logps
from aimusic.scoring.tension import compare_tension_curves, realized_tension_curve, target_tension_curve
from aimusic.theory.edo import EDO


def _score_examples(prior: Prior, examples: tuple[PriorQuery, ...], uniform_nll: float) -> dict[str, Any]:
    if not examples:
        return {"count": 0}
    scores = prior_logps(prior, examples)
    ll = sum(scores)
    nll = -ll / len(examples)
    delta = uniform_nll - nll
    return {
        "count": len(examples),
        "log_likelihood": round(ll, 4),
        "mean_nll": round(nll, 4),
        "perplexity_per_stream": round(exp(nll / len(examples[0].target_streams)), 4),
        "uniform_nll": round(uniform_nll, 4),
        "nll_improvement_over_uniform": round(delta, 4),
        "entropy_reduction_pct": round(100.0 * delta / uniform_nll, 2) if uniform_nll > 0 else 0.0,
    }


def _run_graph_ablation(
    prior: Prior,
    *,
    seeds: tuple[int, ...],
    beats: int,
    edo: int,
    memory_order: int,
    vocabularies,
    genre: str | None = None,
    midi_out_dir: Path | None = None,
    label: str = "",
) -> dict[str, Any]:
    style = StyleConfig(allowed_meters=("4/4",), groove_families=("straight",))
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        cfg = MethodARunConfig(
            total_beats=beats,
            seed=seed,
            style_config=style,
            edo=edo,
            genre=genre,
            sb_config=SBConfig(
                horizon_t=beats, k_max=48, d_max=8, proposal_budget=128,
                prior_guided_proposals=True, memory_order=memory_order,
            ),
        )
        res, next_key = run_method_a(cfg, key=RNGKey(seed), prior=prior, vocabularies=vocabularies)
        assert isinstance(res, MethodAPlanResult)
        path = res.path
        sections = res.endpoints.sections
        tension = compare_tension_curves(
            target_tension_curve(sections),
            realized_tension_curve(path, res.vocabularies, edo),
            sections,
        )
        chords = [res.vocabularies.chords.token_for_id(s.chord_id).label for s in path]
        row = {
            "seed": seed,
            "unique_chords": len(set(chords)),
            "chord_change_rate": round(mean(a.chord_id != b.chord_id for a, b in zip(path, path[1:])), 4),
            "key_change_rate": round(mean(a.key_id != b.key_id for a, b in zip(path, path[1:])), 4),
            "tension_mae": round(tension.mean_absolute_error, 4),
            "retained_nodes": sum(len(layer.states) for layer in res.graph.layers),
            "retained_edges": sum(len(edges) for edges in res.graph.edges_by_time),
            "bridge_converged": res.diagnostics.bridge_converged,
            "endpoint_modifications": list(res.diagnostics.endpoint_modifications),
            "chord_preview": chords[:8],
        }
        if midi_out_dir is not None and seed == seeds[0]:
            midi_out_dir.mkdir(parents=True, exist_ok=True)
            score, _ = decode_path_to_score(
                path, decode_config=DecodeConfig(), vocabularies=res.vocabularies,
                edo=edo, key=next_key, sections=sections,
            )
            edo_obj = EDO(EDOConfig(
                n=edo, base_tuning=0.0,
                microtonal_rendering_method=MicrotonalRendering.MTS if edo != 12 else MicrotonalRendering.MPE,
            ))
            midi_path = midi_out_dir / f"{label}_seed{seed}.mid"
            render_midi(score, edo_obj, str(midi_path))
            row["midi_file"] = str(midi_path)
            row["note_events"] = len(score.note_events)
        rows.append(row)

    return {
        "mean_unique_chords": round(mean(r["unique_chords"] for r in rows), 2),
        "mean_chord_change_rate": round(mean(r["chord_change_rate"] for r in rows), 4),
        "mean_key_change_rate": round(mean(r["key_change_rate"] for r in rows), 4),
        "mean_tension_mae": round(mean(r["tension_mae"] for r in rows), 4),
        "mean_retained_edges": round(mean(r["retained_edges"] for r in rows), 1),
        "all_converged": all(r["bridge_converged"] for r in rows),
        "runs": rows,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_split_source_hashes(
    midi_dir: Path, split_manifest: dict[str, Any], splits: Sequence[str] = ("val", "heldout"),
) -> dict[str, str]:
    """Verify source MIDI SHA-256 digests against the split manifest and fail on drift."""
    files_meta = split_manifest.get("files", {})
    verified: dict[str, str] = {}
    for split_name in splits:
        for filename in split_manifest["splits"][split_name]:
            expected = files_meta.get(filename, {}).get("sha256")
            if not expected:
                raise ValueError(f"Split manifest missing expected sha256 for {filename!r}.")
            path = midi_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"Source MIDI missing for split {split_name!r}: {path}")
            actual = _sha256_file(path)
            if actual != expected:
                raise ValueError(
                    f"Source MIDI hash mismatch for {filename!r}: expected {expected}, got {actual}."
                )
            verified[filename] = actual
    return verified


def _record_retuned_hashes(
    midi_19_dir: Path, split_manifest: dict[str, Any], splits: Sequence[str] = ("val", "heldout"),
) -> dict[str, str]:
    """Record SHA-256 digests for retuned 19-EDO MIDI files separately from source hashes."""
    recorded: dict[str, str] = {}
    for split_name in splits:
        for filename in split_manifest["splits"][split_name]:
            path = midi_19_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"Retuned 19-EDO MIDI missing for split {split_name!r}: {path}")
            recorded[filename] = _sha256_file(path)
    return recorded


def main(argv: Sequence[str] | None = None) -> None:
    repo = Path(__file__).resolve().parents[1]
    ws = repo.parent
    parser = argparse.ArgumentParser(description="Run reproducible REQ-07 corpus evaluation and ablations.")
    parser.add_argument(
        "--midi-dir", type=Path, default=ws / "corpus_data" / "prog_rock_jazz_fusion_v1.0" / "MIDI",
        help="Directory containing source 12-EDO MIDI files.",
    )
    parser.add_argument(
        "--midi-19-dir", type=Path, default=ws / "corpus_data" / "midi_19edo",
        help="Directory containing MTS-retuned 19-EDO MIDI files.",
    )
    parser.add_argument(
        "--split-manifest", type=Path, default=repo / "docs" / "req07-corpus-splits.json",
        help="Path to the reproducible split manifest JSON.",
    )
    parser.add_argument(
        "--artifacts-dir", type=Path, default=ws / "artifacts",
        help="Directory containing trained REQ-07 checkpoint bundles.",
    )
    parser.add_argument(
        "--output", "--out-json", dest="output", type=Path, default=repo / "docs" / "req07-corpus-evaluation.json",
        help="Output path for the evaluation JSON report.",
    )
    parser.add_argument(
        "--listening-dir", type=Path, default=None,
        help="Optional output directory for prior-on/prior-off MIDI listening comparisons.",
    )
    parser.add_argument("--seed", type=int, action="append", dest="seeds")
    parser.add_argument("--beats", type=int, default=16)
    args = parser.parse_args(argv)

    midi_12: Path = args.midi_dir
    midi_19: Path = args.midi_19_dir
    splits: Path = args.split_manifest
    artifacts: Path = args.artifacts_dir
    out_path: Path = args.output
    listening_dir: Path | None = args.listening_dir

    seeds = tuple(args.seeds) if args.seeds else (7, 11, 23)
    beats = args.beats

    specs = [
        ("corpus_12edo_o1", artifacts / "corpus_12edo_o1", midi_12, 12, 1, False),
        ("corpus_12edo_o2", artifacts / "corpus_12edo_o2", midi_12, 12, 2, False),
        ("corpus_12edo_o1_genre", artifacts / "corpus_12edo_o1_genre", midi_12, 12, 1, True),
        ("corpus_12edo_o2_genre", artifacts / "corpus_12edo_o2_genre", midi_12, 12, 2, True),
        ("corpus_19edo_o1", artifacts / "corpus_19edo_o1", midi_19, 19, 1, False),
        ("corpus_19edo_o2_genre", artifacts / "corpus_19edo_o2_genre", midi_19, 19, 2, True),
    ]

    # Fail closed before running or writing a full-comparison report if any requested checkpoint is missing.
    missing = [
        f"{name} ({bundle_dir / 'manifest.json'})"
        for name, bundle_dir, _, _, _, _ in specs
        if not (bundle_dir / "manifest.json").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing requested checkpoint bundle(s); refusing to write incomplete comparison report: "
            + ", ".join(missing)
        )

    split_manifest = load_split_manifest(splits)
    source_hashes = _verify_split_source_hashes(midi_12, split_manifest, splits=("val", "heldout"))
    retuned_hashes = _record_retuned_hashes(midi_19, split_manifest, splits=("val", "heldout"))

    results: dict[str, Any] = {
        "splits_file": splits.name,
        "splits_sha256": _sha256_file(splits),
        "splits_counts": split_manifest["counts"],
        "verified_source_midi_sha256": source_hashes,
        "retuned_19edo_midi_sha256": retuned_hashes,
        "graph_ablation_config": {"seeds": list(seeds), "beats": beats},
        "models": {},
        "shared_subset_vs_builtin": {},
        "spot_checks": [],
    }

    # Spot-checks on representative corpus files
    v12 = build_default_vocabularies(CORPUS_STYLE_CONFIG, edo=12)
    for fn in (
        "jazz_Chick Corea - Spain.mid",
        "jazz_Dave Brubeck - Take Five.2.mid",
        "prog_Pink Floyd - Money.mid",
        "prog_Yes - Awaken.mid",
    ):
        p = midi_12 / fn
        if p.is_file():
            results["spot_checks"].append(spot_check_file(p, v12, edo=12, max_beats=6))

    # Evaluate each trained checkpoint
    for name, bundle_dir, mdir, edo, order, use_genre in specs:
        print(f"Evaluating {name}...")
        prior = load_trained_neural_prior(bundle_dir)
        assert isinstance(prior, NeuralPrior) and prior.expected_vocabularies is not None
        vocabs = prior.expected_vocabularies
        uniform_nll = sum(log(s) for s in vocab_sizes_from_vocabularies(vocabs).values())

        val_ex = load_split_transitions(mdir, splits, "val", vocabs, edo=edo, history_len=order, use_genre=use_genre)
        held_ex = load_split_transitions(mdir, splits, "heldout", vocabs, edo=edo, history_len=order, use_genre=use_genre)

        entry: dict[str, Any] = {
            "edo": edo,
            "memory_order": order,
            "genre_conditioned": use_genre,
            "prior_details": describe_prior(prior),
            "val": _score_examples(prior, val_ex, uniform_nll),
            "heldout": _score_examples(prior, held_ex, uniform_nll),
            "by_genre": {},
        }

        for g in CORPUS_GENRES:
            g_ex = load_split_transitions(
                mdir, splits, "heldout", vocabs, edo=edo, history_len=order, use_genre=use_genre, genre_filter=g,
            )
            entry["by_genre"][g] = _score_examples(prior, g_ex, uniform_nll)
        if use_genre:
            uncond_ex = load_split_transitions(
                mdir, splits, "heldout", vocabs, edo=edo, history_len=order, use_genre=False,
            )
            entry["heldout_unconditioned"] = _score_examples(prior, uncond_ex, uniform_nll)

        # Matched-seed Method A graph ablations (prior-on vs prior-off)
        if use_genre:
            entry["graph_ablation"] = {
                "null_prior": _run_graph_ablation(
                    NullPrior(), seeds=seeds, beats=beats, edo=edo, memory_order=order,
                    vocabularies=vocabs, midi_out_dir=listening_dir, label=f"{name}_null",
                ),
                "jazz_fusion": _run_graph_ablation(
                    prior, seeds=seeds, beats=beats, edo=edo, memory_order=order,
                    vocabularies=vocabs, genre="jazz_fusion", midi_out_dir=listening_dir, label=f"{name}_jazz",
                ),
                "progressive_rock": _run_graph_ablation(
                    prior, seeds=seeds, beats=beats, edo=edo, memory_order=order,
                    vocabularies=vocabs, genre="progressive_rock", midi_out_dir=listening_dir, label=f"{name}_prog",
                ),
                "unconditioned": _run_graph_ablation(
                    prior, seeds=seeds, beats=beats, edo=edo, memory_order=order,
                    vocabularies=vocabs, genre=None, midi_out_dir=listening_dir, label=f"{name}_uncond",
                ),
            }
        else:
            entry["graph_ablation"] = {
                "null_prior": _run_graph_ablation(
                    NullPrior(), seeds=seeds, beats=beats, edo=edo, memory_order=order,
                    vocabularies=vocabs, midi_out_dir=listening_dir, label=f"{name}_null",
                ),
                "neural_prior": _run_graph_ablation(
                    prior, seeds=seeds, beats=beats, edo=edo, memory_order=order,
                    vocabularies=vocabs, midi_out_dir=listening_dir, label=f"{name}_on",
                ),
            }
        results["models"][name] = entry

    # Fair apples-to-apples comparison vs builtin symbolic_mlp_v1 on shared {4/4, 5/4, 7/4} subset
    builtin = load_trained_neural_prior("builtin")
    assert isinstance(builtin, NeuralPrior) and builtin.expected_vocabularies is not None
    v_builtin = builtin.expected_vocabularies
    u_builtin = sum(log(s) for s in vocab_sizes_from_vocabularies(v_builtin).values())
    shared_held = load_split_transitions(midi_12, splits, "heldout", v_builtin, edo=12, history_len=1)
    results["shared_subset_vs_builtin"]["builtin_symbolic_mlp_v1"] = _score_examples(builtin, shared_held, u_builtin)
    c_o1 = load_trained_neural_prior(artifacts / "corpus_12edo_o1")
    assert isinstance(c_o1, NeuralPrior) and c_o1.expected_vocabularies is not None
    u_c12 = sum(log(s) for s in vocab_sizes_from_vocabularies(c_o1.expected_vocabularies).values())
    results["shared_subset_vs_builtin"]["corpus_12edo_o1_on_shared_subset"] = _score_examples(
        c_o1, shared_held, u_c12,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote full ablation results to {out_path}")


if __name__ == "__main__":
    main()
