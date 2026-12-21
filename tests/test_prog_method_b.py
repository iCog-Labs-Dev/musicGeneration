"""Progressive-rock arrangement and drum invariants across both structural methods."""

from collections import Counter
from dataclasses import replace
from itertools import accumulate

import pytest

from aimusic.core.core_types import NoteEvent, Score, ScoreSection
from aimusic.core.rng import RNGKey
from aimusic.drum_humanizer import humanize_drums
from aimusic.planning.endpoint_feasibility import EndpointMode
from aimusic.planning.genre_timing import genre_midpoint
from aimusic.progressive_rock import PROG_FORMS, PROG_HARMONY, SECTIONS, compose_progressive_rock


@pytest.mark.parametrize("quarters, pulses, midpoint", [(174, 244, 131), (254, 352, 185), (574, 784, 401)])
def test_prog_form_midpoints(quarters, pulses, midpoint):
    sections = PROG_FORMS[quarters]
    assert sum(s.numerator * s.bars for s in sections) == pulses
    assert sum(s.bar_ticks(480) * s.bars for s in sections) == quarters * 480
    assert genre_midpoint(sections, None) == midpoint


@pytest.fixture
def short_form(monkeypatch):
    sections = tuple(replace(s, bars=2 if s.name == "Riff reprise" else 1) for s in SECTIONS)
    quarters = sum(s.bar_ticks(480) * s.bars for s in sections) // 480
    monkeypatch.setitem(PROG_FORMS, quarters, sections)
    return quarters


@pytest.mark.parametrize("method,mode,rhythm,fills", [
    ("a", "fixed", "locked", "current"),
    ("b", "autonomous", "responsive", "autonomous"),
    ("b", "fixed", "responsive", "current"),
])
def test_prog_drum_pass_preserves_the_planned_ensemble(short_form, method, mode, rhythm, fills):
    key = RNGKey(73)

    def render(amount):
        return compose_progressive_rock(
            key, form_beats=short_form, method=method, drum_humanize=amount,
            strict_phrase_grid=(mode == "autonomous"),
            endpoint_mode=EndpointMode.SINGLETON if mode == "autonomous" else EndpointMode.DISTRIBUTION,
            harmony_name=PROG_HARMONY, harmony_mode=mode, rhythm_mode=rhythm,
            ensemble_groove=True, motif_lead=True, fill_mode=fills, groove_mode=fills,
        )

    raw, played = render(0), render(.6)
    assert played.plan.run_config.style_config.strict_phrase_grid == (mode == "autonomous")
    assert raw.path == played.path
    assert [n for n in raw.score if n.track != "drums"] == [n for n in played.score if n.track != "drums"]
    windows = () if fills == "current" else tuple(played.rhythm_report["fill_plan"]["windows"])
    expected = humanize_drums(raw.score, key, .6, progressive_rock=True, windows=windows)
    assert (played.score, played.drum_humanize_report) == expected
    assert played.score != raw.score
    assert played.comping_report and played.performance_report
    pulses = played.performance_report["pulses"]
    assert len(pulses) == len(played.path) - 1
    assert sum(p["drum_attacks"] for p in pulses) == sum(n.track == "drums" for n in played.score)
    assert len(played.score.sections) == 6
    if method == "b":
        assert len(played.plan.solutions) == 2
        assert all(solution.trace.converged for solution in played.plan.solutions)
        assert played.plan.section_results[0].path[-1] == played.plan.section_results[1].path[0]
        if mode == "autonomous":
            assert played.harmonic_plan and played.rhythm_report["groove_plan"]
            assert played.path[0] == played.path[-1]
    else:
        assert played.solution.trace.converged


@pytest.mark.parametrize("amount", [0, .35, .60, .85, 1])
def test_prog_humanization_respects_meter_retriggers_and_breaks(amount):
    sections = (ScoreSection("riff", 7, 8, 1), ScoreSection("bridge", 5, 4, 1), ScoreSection("end", 4, 4, 1))
    starts = list(accumulate((s.bar_ticks(480) for s in sections), initial=0))
    notes = [NoteEvent(0, 120, 48, .8, track="guitar")]
    for t in (0, 120, 240, 480, 720, 960, 1680, 1800, 1803, 4080):
        notes.append(NoteEvent(t, t + 3, 36, .85, track="drums"))
    for t in (0, 240, 480, 720, 960, 1199, 1680, 4079, 4080):
        notes.append(NoteEvent(t, t + 1, 42, .55, track="drums"))
    score = Score(tuple(notes), 480, 120, sections)
    options = dict(progressive_rock=True, windows=({"bar": 1, "start": 1200, "end": 1680},))
    result, report = humanize_drums(score, RNGKey(73), amount, **options)
    assert (result, report) == humanize_drums(score, RNGKey(73), amount, **options)
    if not amount:
        assert result is score
        return
    assert Counter(n.h for n in result) == Counter(n.h for n in score)
    assert all(0 < n.v <= 1 for n in result)
    assert all(not 1200 <= n.ton < 1680 for n in result if n.track == "drums")
    for start, end in zip(starts, starts[1:]):
        assert sum(start <= n.ton < end for n in result) == sum(start <= n.ton < end for n in score)
    kicks = [n for n in result if n.h == 36]
    assert all(a.toff <= b.ton for a, b in zip(kicks, kicks[1:]))
    assert {0, 480, 960, 1680, 4080} <= {n.ton for n in kicks}
    assert report["voices"]["kick"]["max_abs_shift_ms"] <= 2.1


@pytest.mark.parametrize("method,fills", [("a", "current"), ("b", "autonomous")])
def test_cli_keeps_composer_drum_timing(monkeypatch, tmp_path, short_form, method, fills):
    """A second export-time pass would invalidate both the MIDI pocket and the pulse audit."""
    import json
    import sys
    from aimusic.app import cli

    composed = []

    def capture(*args, **kwargs):
        result = compose_progressive_rock(*args, **kwargs)
        composed.append(result)
        return result

    monkeypatch.setattr(cli, "_genre_settings", lambda genre: None)
    monkeypatch.setattr(cli, "compose_progressive_rock", capture)
    monkeypatch.setattr(sys, "argv", [
        "aimusic", "generate", "--arrangement", "progressive-rock", "--method", method,
        "--beats", str(short_form), "--seed", "73", "--drum-humanize", "0.85",
        "--no-rough-mix", "--no-prior", "--out", str(tmp_path),
        "--prog-rhythm", "responsive", "--fill-mode", fills, "--harmony", PROG_HARMONY,
    ])
    cli.main()
    (direct,) = composed
    config = json.loads(next(tmp_path.glob("*_manifest.json")).read_text())["config"]
    exported = json.loads(next(tmp_path.glob("*_score.json")).read_text())
    assert config["drum_humanize"] == direct.drum_humanize_report
    assert config["drum_humanize"]["profile"] == "progressive-rock"
    assert exported == direct.score.to_dict()
