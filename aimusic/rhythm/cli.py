"""Command line for the genre rhythm priors (no JAX needed except for ``--legacy``).

    python -m aimusic.rhythm.cli manifest-template --midi-dir DIR --genre fusion_jazz --out manifest.json
    python -m aimusic.rhythm.cli train    --midi-dir DIR --manifest manifest.json --output BUNDLE
    python -m aimusic.rhythm.cli evaluate --midi-dir DIR --manifest manifest.json --bundle BUNDLE
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from aimusic.rhythm.bundle import load_rhythm_bundle, update_metrics
from aimusic.rhythm.corpus import (
    CorpusError, assign_splits, load_manifest, split_entries, write_manifest_template,
)
from aimusic.rhythm.evaluate import LegacyScorer, evaluate_heldout, render_markdown
from aimusic.rhythm.genre import CoverageError, genre_config
from aimusic.rhythm.train import train_genre_prior

EVALUATED_SPLITS = ("validation", "test")


def _legacy(root: Path, entries: Any, config: Any, enabled: bool) -> Optional[LegacyScorer]:
    if not enabled:
        return None
    try:
        return LegacyScorer(root, entries, config)
    except ImportError:
        print("Note: JAX is not installed, so the current prior was not evaluated "
              "(pip install -e '.[ml]').", file=sys.stderr)
        return None


def _evaluate(root: Path, config: Any, model: Any, by_split: Dict[str, Any], enabled: bool,
              bundle: Path, report: Optional[str]) -> None:
    legacy = _legacy(root, by_split["train"], config, enabled)
    results = {split: evaluate_heldout(model, config, root, by_split[split], legacy)
               for split in EVALUATED_SPLITS}
    update_metrics(bundle, {"results": results, "current_prior_trained_on_same_split": legacy is not None})
    text = render_markdown(results)
    if report:
        Path(report).write_text(text, encoding="utf-8")
    print(text)


def _train(args: argparse.Namespace) -> int:
    summary, model, _, by_split = train_genre_prior(
        args.midi_dir, args.manifest, args.output, genre=args.genre, split_seed=args.split_seed)
    print(f"Trained {summary.genre} rhythm prior at {summary.bundle_dir}: "
          f"{summary.train_examples} training bars; files {summary.files}; songs {summary.songs}")
    for a, b, similarity in summary.near_duplicates:
        print(f"Warning: possible undeclared alternate versions across splits: {a} ~ {b} ({similarity})",
              file=sys.stderr)
    if not args.skip_evaluation:
        _evaluate(Path(args.midi_dir), genre_config(summary.genre), model, by_split,
                  not args.no_legacy, summary.bundle_dir, args.report)
    return 0


def _evaluate_command(args: argparse.Namespace) -> int:
    bundle = load_rhythm_bundle(args.bundle)
    config = genre_config(bundle.genre)
    manifest = load_manifest(args.manifest)
    splits = assign_splits((e.song_id for e in manifest.entries), config.split_fractions,
                           int(bundle.split_manifest["seed"]))
    if splits != bundle.split_manifest["songs"]:
        raise CorpusError("This manifest no longer reproduces the bundle's recorded split.")
    _evaluate(Path(args.midi_dir), config, bundle.model, split_entries(manifest.entries, splits),
              not args.no_legacy, bundle.path, args.report)
    return 0


def _template(args: argparse.Namespace) -> int:
    count = write_manifest_template(args.midi_dir, args.genre, args.out)
    print(f"Wrote {count} unconfirmed entries to {args.out}. Review each song_id (alternate versions "
          "and excerpts must share one), then set \"confirmed\": true.")
    return 0


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate genre rhythm priors.")
    sub = parser.add_subparsers(dest="command", required=True)

    template = sub.add_parser("manifest-template", help="Write a manifest to review and confirm")
    template.add_argument("--midi-dir", required=True)
    template.add_argument("--genre", required=True, choices=("fusion_jazz", "progressive_rock"))
    template.add_argument("--out", required=True)
    template.set_defaults(func=_template)

    train = sub.add_parser("train", help="Train one genre prior and write its bundle")
    train.add_argument("--midi-dir", required=True)
    train.add_argument("--manifest", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--genre", choices=("fusion_jazz", "progressive_rock"), default=None)
    train.add_argument("--split-seed", type=int, default=None)
    train.add_argument("--skip-evaluation", action="store_true")
    train.add_argument("--no-legacy", action="store_true", help="Skip the current-prior comparison")
    train.add_argument("--report", default=None, help="Write the comparison as Markdown")
    train.set_defaults(func=_train)

    evaluate = sub.add_parser("evaluate", help="Re-run the held-out comparison for a bundle")
    evaluate.add_argument("--midi-dir", required=True)
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--bundle", required=True)
    evaluate.add_argument("--no-legacy", action="store_true")
    evaluate.add_argument("--report", default=None)
    evaluate.set_defaults(func=_evaluate_command)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (CorpusError, CoverageError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

