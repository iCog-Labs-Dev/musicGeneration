#!/usr/bin/env python
"""Render same-seed listening pairs with and without a genre rhythm prior.

For each case the chart, meter map, form, instruments and seed are identical;
the only difference is ``--rhythm-prior``. The report records which learned
choices reached the MIDI (bar by bar, per instrument) and whether audio was
produced, and checks that nothing outside bass and drums changed.

    python scripts/rhythm_listening_pairs.py --fusion BUNDLE --prog BUNDLE --out OUT \
        [--seed 42] [--weight 3.0] [--generate-arg --rough-mix]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import mido

from aimusic.rhythm.midi_events import parse_midi_events
from aimusic.rhythm.roles import RoleConfig

CASES = {
    "progressive_rock": [("prog", ["--arrangement", "progressive-rock"])],
    "fusion_jazz": [("fusion_4-4", ["--arrangement", "fusion-prog", "--beats", "128", "--tempo-bpm", "100",
                                    "--sample-path"]),
                    ("fusion_5-4", ["--arrangement", "fusion-prog", "--fusion-development", "--meter", "5/4",
                                    "--sample-path"])],
}
RHYTHM_ROLES = ("kick", "snare", "hats", "bass")
FIXED_ARGS = ["--joint-rhythm", "--groove-mode", "autonomous"]


def generate(extra: Sequence[str], out: Path, seed: int, prior: str | None, weight: float,
             passthrough: Sequence[str]) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "aimusic.app.cli", "generate", "--seed", str(seed),
               *extra, *FIXED_ARGS, *passthrough, "--out", str(out)]
    if prior:
        command += ["--rhythm-prior", prior, "--rhythm-weight", str(weight)]
    env = dict(os.environ, JAX_PLATFORMS=os.environ.get("JAX_PLATFORMS", "cpu"))
    done = subprocess.run(command, capture_output=True, text=True, env=env)
    if done.returncode != 0:
        raise RuntimeError(f"generate failed ({' '.join(command)}):\n{done.stderr[-2000:]}")
    return out


def midi_of(folder: Path) -> Path:
    files = sorted(folder.glob("*.mid"))
    if len(files) != 1:
        raise RuntimeError(f"expected one MIDI file in {folder}, found {len(files)}")
    return files[0]


def other_tracks(path: Path) -> Dict[str, List[tuple]]:
    """Notes of every track except bass and drums, for the 'nothing else moved' check."""
    result: Dict[str, List[tuple]] = {}
    midi = mido.MidiFile(str(path))
    for track in midi.tracks:
        name = next((m.name for m in track if m.type == "track_name"), "")
        if name.lower() in ("bass", "drums"):
            continue
        tick, notes = 0, []
        for message in track:
            tick += message.time
            if message.type == "note_on" and message.velocity > 0:
                notes.append((tick, message.note, message.velocity))
        result[name] = notes
    return result


def per_bar(path: Path, genre: str) -> Dict[int, Dict[str, frozenset]]:
    grid = parse_midi_events(path, RoleConfig.for_genre(genre))
    bars: Dict[int, Dict[str, frozenset]] = {}
    for bar in grid.bars:
        bars[bar.bar_index] = {role: frozenset(e.slot for e in bar.events if e.role == role)
                               for role in RHYTHM_ROLES}
    return bars


def meter_map(path: Path, genre: str) -> List[str]:
    return [bar.meter for bar in parse_midi_events(path, RoleConfig.for_genre(genre)).bars]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def audio_files(folder: Path) -> List[Path]:
    return sorted(folder.rglob("rough_mix.wav"))


def compare(genre: str, name: str, base: Path, learned: Path) -> Dict[str, Any]:
    a, b = midi_of(base), midi_of(learned)
    bars_a, bars_b = per_bar(a, genre), per_bar(b, genre)
    changed: Dict[str, int] = {role: 0 for role in RHYTHM_ROLES}
    examples = []
    for index in sorted(set(bars_a) & set(bars_b)):
        diffs = {role: (sorted(bars_a[index][role]), sorted(bars_b[index][role]))
                 for role in RHYTHM_ROLES if bars_a[index][role] != bars_b[index][role]}
        for role in diffs:
            changed[role] += 1
        if diffs and len(examples) < 6:
            examples.append({"bar": index + 1, **{r: {"without": x, "with": y} for r, (x, y) in diffs.items()}})
    rows = []
    for folder, label in ((base, "without"), (learned, "with")):
        manifest = next(folder.glob("*_manifest.json"))
        data = json.loads(manifest.read_text())
        rows.append((label, data.get("config", {}).get("joint_rhythm", {})))
    learned_bars = rows[1][1].get("bars", [])
    audio = {"without": [str(p) for p in audio_files(base)], "with": [str(p) for p in audio_files(learned)]}
    return {
        "case": name, "genre": genre, "midi": {"without": a.name, "with": b.name},
        "same_bar_count": len(bars_a) == len(bars_b),
        "same_meter_map": meter_map(a, genre) == meter_map(b, genre),
        "other_tracks_identical": other_tracks(a) == other_tracks(b),
        "bars": len(bars_a),
        "bars_changed_by_role": changed,
        "midi_identical": sha(a) == sha(b),
        "examples": examples,
        "rhythm_prior": rows[1][1].get("rhythm_prior"),
        "learned_groove_phrases": (rows[1][1].get("groove_plan") or {}).get("phrases", [])[:8],
        "baseline_groove_phrases": (rows[0][1].get("groove_plan") or {}).get("phrases", [])[:8],
        "mean_prior_logp_per_bar_with": (sum(r["rhythm"]["logp"] for r in learned_bars if "rhythm" in r)
                                         / max(1, sum(1 for r in learned_bars if "rhythm" in r))),
        "audio": audio,
        "audio_note": ("rendered" if audio["with"] and audio["without"] else
                       "not rendered in this run; pass --generate-arg --rough-mix on a machine with the "
                       "audio extra and FluidSynth. Audio is rendered from this same MIDI."),
    }


def markdown(report: Sequence[Dict[str, Any]]) -> str:
    lines = ["# Same-seed listening pairs", ""]
    for item in report:
        lines += [f"## {item['case']} ({item['genre']})", "",
                  f"- chart, meter map and instruments fixed: meter map same = {item['same_meter_map']}, "
                  f"bar count same = {item['same_bar_count']}, non-rhythm tracks identical = "
                  f"{item['other_tracks_identical']}",
                  f"- bars: {item['bars']}; bars changed per instrument: {item['bars_changed_by_role']}",
                  f"- MIDI identical: {item['midi_identical']}",
                  f"- mean prior log-probability per scored bar (with prior): "
                  f"{item['mean_prior_logp_per_bar_with']:.3f}",
                  f"- audio: {item['audio_note']}", "", "Examples (slots are sixteenths in the bar):", ""]
        for example in item["examples"]:
            lines.append(f"- bar {example['bar']}: " + "; ".join(
                f"{r} {v['without']} -> {v['with']}" for r, v in example.items() if r != "bar"))
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fusion", help="fusion_jazz rhythm prior bundle")
    parser.add_argument("--prog", help="progressive_rock rhythm prior bundle")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight", type=float, default=3.0)
    parser.add_argument("--generate-arg", action="append", default=[],
                        help="extra argument for both generate runs (repeatable)")
    args = parser.parse_args()
    bundles = {"fusion_jazz": args.fusion, "progressive_rock": args.prog}
    out = Path(args.out)
    report = []
    for genre, bundle in bundles.items():
        if not bundle:
            continue
        for name, extra in CASES[genre]:
            base = generate(extra, out / name / "without_prior", args.seed, None, args.weight, args.generate_arg)
            learned = generate(extra, out / name / "with_prior", args.seed, bundle, args.weight, args.generate_arg)
            report.append(compare(genre, name, base, learned))
            print(f"{name}: bars changed {report[-1]['bars_changed_by_role']}", flush=True)
    (out / "pairs_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "pairs_report.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
