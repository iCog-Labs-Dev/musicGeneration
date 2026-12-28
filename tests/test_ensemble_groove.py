"""Groove-first arrangement choices and their realization."""
from dataclasses import replace
from itertools import accumulate
import json
import sys

import pytest

from aimusic.app import cli, generation
from aimusic.core.rng import RNGKey
from aimusic.harmony import harmony_pulses
from aimusic.planning.bridge_comping import bridge_comping
from aimusic.planning.fusion_lead_form import FusionLeadSection
from aimusic.planning.performance import performance_form
from tests.test_joint_rhythm import setup_band


@pytest.mark.parametrize("genre,chart", [("fusion-prog", "rhythm-changes"), ("progressive-rock", "prog-e-minor")])
def test_sustained_lower_keys_and_separate_stabs(genre, chart):
    score, path, vocab, form = setup_band(genre)
    form = replace(form, ensemble_groove=True)
    harmony = harmony_pulses(chart, (s.numerator for s in score.sections for _ in range(s.bars)))
    ids = {(c.root_pc, c.quality): c.id for c in vocab.chords}
    path = tuple(replace(s, chord_id=ids[h.bridge_chord]) for s, h in zip(path, harmony)) + path[-1:]
    result, report = bridge_comping(score, path, vocab, form, harmony, RNGKey(73))
    keys = [n for n in result.note_events if n.track == "comping"]
    assert [n for n in result.note_events if n.track != "comping"] == [
        n for n in score.note_events if n.track != "comping"]
    ticks = list(accumulate((p.ticks for p in form.pulses), initial=0))
    spans = report["spans"]
    ends = [s["pulse"] for s in spans[1:]] + [len(harmony)]
    assert any(len(s["attacks"]) > 1 and s["sustained"] for s in spans)
    for row, end in zip(spans, ends, strict=True):
        start, stop = ticks[row["pulse"]], ticks[end]
        local = [n for n in keys if start <= n.ton < stop]
        assert all(n.toff <= stop for n in local)
        for pitch in row["sustained"]:
            held = [n for n in local if n.h == pitch]
            assert len(held) == 1
            assert held[0].toff - held[0].ton >= .9 * (stop - start)
            assert all(abs(n.h-pitch) > 1 for n in result.note_events
                       if n.track == "lead" and n.ton < stop and n.toff > start)
        for pitch in set(row["pitches"]) - set(row["sustained"]):
            assert len([n for n in local if n.h == pitch]) == len(row["attacks"])
    for pitch in {n.h for n in keys}:
        line = [n for n in keys if n.h == pitch]
        assert all(a.toff <= b.ton for a, b in zip(line, line[1:]))


def test_prog_replies_reset_at_section_boundaries_and_leave_a_bar_clear():
    score, *_ = setup_band("progressive-rock")
    form = performance_form("progressive-rock", score.sections, .45, ensemble_groove=True)
    offset = 0
    for segment in score.sections:
        for bar in range(4):
            pulses = form.pulses[offset:offset+segment.numerator]
            active = [i for i, p in enumerate(pulses) if p.density]
            assert active == ([] if bar == 3 else [1, 5] if segment.denominator == 8 else [1, 3])
            assert sum(p.limit for p in pulses if p.density) <= 3
            offset += segment.numerator
    muted = performance_form("progressive-rock", score.sections, 0., ensemble_groove=True)
    assert not any(p.density for p in muted.pulses)


def test_fusion_preserves_user_lead_form():
    score, *_ = setup_band("fusion-prog")
    hooks = (FusionLeadSection("Hook", 8, .5), FusionLeadSection("Final chord", 1, 0.))
    form = performance_form("fusion-prog", score.sections, .45, lead_form=hooks)
    groove = performance_form("fusion-prog", score.sections, .45, lead_form=hooks, ensemble_groove=True)
    assert groove.pulses == form.pulses


def test_ensemble_switch_enables_keyboard_and_funk_in_fusion(monkeypatch, tmp_path):
    monkeypatch.setattr(generation, "_genre_settings", lambda genre: None)
    monkeypatch.setattr(sys, "argv", ["aimusic", "generate", "--arrangement", "fusion-prog", "--ensemble-groove",
                                     "--beats", "12", "--seed", "73", "--no-prior", "--no-rough-mix",
                                     "--out", str(tmp_path)])
    cli.main()
    config = json.loads(next(tmp_path.glob("*_manifest.json")).read_text())["config"]
    assert config["ensemble_groove"] and config["joint_rhythm"]["funk"]
    assert any(s["sustained"] for s in config["bridge_comping"]["spans"])


@pytest.mark.parametrize("beats", (4, 5))
def test_fusion_flow_is_seeded_with_interleaved_layers_and_no_solo(beats):
    from aimusic.core.core_types import ScoreSection
    segments = (ScoreSection("Groove", beats, 4, 80), ScoreSection("Final chord", beats, 4, 1))

    def build(seed, density=.45):
        return performance_form("fusion-prog", segments, density, ensemble_groove=True, key=RNGKey(seed))

    form = build(73)
    assert form == build(73) and form != build(74)
    assert not any(p.density for p in build(73, 0.).pulses)
    bars = [form.pulses[i:i+beats] for i in range(0, len(form.pulses), beats)]
    assert bars[0][0].lead_level == bars[-2][0].lead_level == 0
    assert 0 < bars[0][0].keys_level < bars[4][0].keys_level < bars[20][0].keys_level == 1
    assert bars[-1][0].keys_level == 1 and not any(p.density for p in bars[-1])
    assert {p.hook for p in form.pulses} == {"", "scoop", "lift"}
    run = 0
    for bar in bars:
        active = [p for p in bar if p.density]
        run = run + 1 if active else 0
        assert run <= 2
        assert not active or [p.limit for p in active] == [2, 1]


def test_fusion_flow_cli_no_solo_sections(monkeypatch, tmp_path):
    monkeypatch.setattr(generation, "_genre_settings", lambda genre: None)
    monkeypatch.setattr(sys, "argv", ["aimusic", "generate", "--arrangement", "fusion-prog",
                                     "--ensemble-groove", "--fusion-finale", "--beats", "48",
                                     "--seed", "73", "--no-prior", "--no-rough-mix", "--out", str(tmp_path)])
    cli.main()
    c = json.loads(next(tmp_path.glob("*_manifest.json")).read_text())["config"]
    assert c["fusion_flow"] and c["performance"]["exact_pulses"] == 48
    assert {p["section"] for p in c["performance"]["pulses"]} == {"Groove", "Final chord"}
    assert c["performance"]["pulses"][-1]["actual"] == 0


def test_minor_i_iv_v_keeps_minor_dominant_and_tonic(monkeypatch, tmp_path):
    monkeypatch.setattr(generation, "_genre_settings", lambda genre: None)
    monkeypatch.setattr(sys, "argv", [
        "aimusic", "generate", "--arrangement", "fusion-prog", "--ensemble-groove",
        "--fusion-finale", "--beats", "20", "--harmony", "minor-i-iv-v",
        "--seed", "73", "--no-prior", "--no-rough-mix", "--out", str(tmp_path),
    ])
    cli.main()
    config = json.loads(next(tmp_path.glob("*_manifest.json")).read_text())["config"]
    assert config["final_chord"] == "Cm9"
    assert [s["chord"] for s in config["bridge_comping"]["spans"]] == ["Cm9", "Cm9", "Fm9", "Gm7", "Cm9"]
    score = json.loads(next(tmp_path.glob("*_score.json")).read_text())
    for bar, root in enumerate((0, 0, 5, 7, 0)):
        notes = [n for n in score["note_events"] if n["ton"] // (4*score["ticks_per_beat"]) == bar]
        assert next(n["h"] for n in notes if n["track"] == "bass") % 12 == root
        assert {(n["h"]-root) % 12 for n in notes if n["track"] == "comping"} <= {0, 2, 3, 7, 10}
