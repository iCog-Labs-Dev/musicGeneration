"""Contracts for the bar-level harmonic bridge and its handoff to Method A."""
from dataclasses import replace
from itertools import groupby
import json
import sys

import pytest

from aimusic.app import cli, generation
from aimusic.core.core_types import ScoreSection
from aimusic.core.rng import RNGKey
from aimusic.planning.harmonic_form import FUSION, PROG, plan_harmony
from aimusic.planning.performance import performance_form
from aimusic.progressive_rock import PROG_FORMS, compose_progressive_rock


@pytest.mark.parametrize("genre,sections,library,tonic", [
    ("fusion-prog", (ScoreSection("Head", 5, 4, 16), ScoreSection("Solo", 5, 4, 14),
                     ScoreSection("Tag", 5, 4, 1)), FUSION, "Cmaj9#11"),
    ("progressive-rock", PROG_FORMS[574], PROG, "Em"),
])
def test_seeded_plan_preserves_sections_and_realizes_complete_phrases(genre, sections, library, tonic):
    form = performance_form(genre, sections, .5)
    widths = tuple(s.numerator for s in sections for _ in range(s.bars))
    chords, report = plan_harmony(form, iter(widths), RNGKey(73))
    assert (chords, report) == plan_harmony(form, widths, RNGKey(73))
    assert chords != plan_harmony(form, widths, RNGKey(74))[0]
    assert report["bars"] == len(widths) and report["iterations"] > 0
    assert len(chords) == len(form.pulses)
    assert all(c.label == tonic for c in chords[-widths[-1]:])
    assert len({row["family"] for row in report["phrases"]}) > 2
    bar = offset = 0
    for row in report["phrases"]:
        assert row["bar"] == bar + 1 and row["bars"] == len(row["chords"])
        if row["family"] != "resolution":
            shape = [k for k, _ in groupby(row["chords"])]
            assert any(p.family == row["family"] and p.tonic == row["tonic"]
                       and p.symbols.split() == shape for p in library)
        for label in row["chords"]:
            end = offset + widths[bar]
            assert all(c.label == label for c in chords[offset:end])
            assert all(p.section == row["section"] for p in form.pulses[offset:end])
            bar += 1
            offset = end
    assert offset == len(chords)


@pytest.mark.parametrize("genre", ["progressive-rock", "fusion-prog"])
def test_arc_changes_chart_at_fixed_seed_and_handles_short_sections(genre):
    sections = tuple(ScoreSection(str(i), 4, 4, i) for i in range(1, 10))
    form = performance_form(genre, sections, .5)
    widths = [4] * 45

    def chart(tension, energy):
        changed = replace(form, pulses=tuple(replace(p, tension=tension, energy=energy) for p in form.pulses))
        return plan_harmony(changed, widths, RNGKey(73))[0]

    assert chart(.1, .5) != chart(.9, .5)
    assert chart(.5, .1) != chart(.5, .9)
    with pytest.raises(ValueError, match="cover"):
        plan_harmony(form, widths[:-1], RNGKey(73))
    with pytest.raises(ValueError, match="bar lines"):
        plan_harmony(form, [5, 3] + widths[2:], RNGKey(73))


def test_incompatible_overrides_fail_before_generation(monkeypatch):
    with pytest.raises(ValueError, match="bridge performance"):
        compose_progressive_rock(RNGKey(73), harmony_mode="autonomous", bridge_performance=False)
    monkeypatch.setattr(sys, "argv", ["aimusic", "generate", "--arrangement", "fusion-prog",
                                     "--harmony", "cm7-vamp", "--harmony-mode", "autonomous"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_autonomous_cli_exports_realized_chords(monkeypatch, tmp_path):
    monkeypatch.setattr(generation, "_genre_settings", lambda genre: None)
    monkeypatch.setattr(sys, "argv", ["aimusic", "generate", "--arrangement", "fusion-prog",
                                     "--harmony-mode", "autonomous", "--no-prior", "--beats", "20",
                                     "--seed", "73", "--no-rough-mix", "--out", str(tmp_path)])
    cli.main()
    data = json.loads(next(tmp_path.glob("*_manifest.json")).read_text())
    assert data["config"]["harmony"] == "autonomous"
    phrases = data["config"]["harmonic_plan"]["phrases"]
    realized = [label for row in phrases for label in row["chords"] for _ in range(4)]
    timeline = data["structure"]["chord_timeline"]
    assert realized == [row["label"] for row in timeline for _ in range(int(row["end_time"] - row["start_time"]))]
