import json
import sys
from collections import Counter
from dataclasses import replace

import mido
import pytest

from aimusic.app import cli, generation
from aimusic.core.core_types import NoteEvent, Score, ScoreSection
from aimusic.core.rng import RNGKey
from aimusic.drum_humanizer import humanize_drums, update_drum_audit


def drum(t, pitch, velocity=90, duration=60):
    return NoteEvent(t, t + duration, pitch, velocity/127, track="drums")


def test_consistent_pocket_and_replay():
    notes = [NoteEvent(0, 480, 45, .8, track="bass")]
    for beat in range(64):
        t = 480*beat
        notes.extend([drum(t,42,80),drum(t+240,42,62),drum(t+11,36,110),
                      drum(t+5,38,102),drum(t+360,38,36)])
    score = Score(tuple(notes), 480, 118)
    result, report = humanize_drums(score, RNGKey(91), .85)
    assert (result, report) == humanize_drums(score, RNGKey(91), .85)
    assert result != humanize_drums(score, RNGKey(92), .85)[0]
    assert humanize_drums(score, RNGKey(91), 0)[0] is score
    assert [n for n in result if n.track != "drums"] == notes[:1]
    assert Counter(n.h for n in result) == Counter(n.h for n in score)
    voices = report["voices"]
    assert voices["kick"]["max_abs_shift_ms"] < 6
    assert 3 < voices["snare"]["mean_shift_ms"] < 10
    assert voices["ghost"]["velocity_range"][1] < 60
    hats = [n for n in result if n.h == 42]
    assert len({n.ton % 240 for n in hats}) > 8
    assert sum(n.v for n in hats[::2]) > sum(n.v for n in hats[1::2])


def test_meter_changes_retriggers_and_mutes():
    sections = (ScoreSection("riff",7,8,1),ScoreSection("tag",5,4,1))
    score = Score((drum(0,42), drum(1675,38,100,5), drum(1680,38,95,3),
                   drum(1683,38,88,5), drum(4078,42,80,2)),480,118,sections)
    result, _ = humanize_drums(score,RNGKey(2),1)
    assert result.sections == sections
    snares = [n for n in result if n.h == 38]
    assert snares[0].ton < 1680 <= snares[1].ton
    assert all(a.toff <= b.ton for a,b in zip(snares,snares[1:]))
    assert result.note_events[-1].toff <= 4080
    pulses = [{} for _ in range(12)]
    update_drum_audit(result,pulses)
    assert sum(p["drum_attacks"] for p in pulses[:7]) == 2
    assert sum(p["drum_attacks"] for p in pulses[7:]) == 3
    silent = replace(score,note_events=())
    assert humanize_drums(silent,RNGKey(1),1)[0] == silent


@pytest.mark.parametrize("amount", [-1, 1.1, float("nan")])
def test_reject_invalid_amount(amount):
    with pytest.raises(ValueError):
        humanize_drums(Score(), RNGKey(91), amount)


def test_cli_exports_humanized_drums_only(tmp_path, monkeypatch):
    monkeypatch.setattr(generation, "_genre_settings", lambda genre: None)
    def run(amount):
        out = tmp_path / str(amount)
        monkeypatch.setattr(sys, "argv", ["aimusic","generate","--arrangement","fusion-prog",
            "--beats","16","--seed","91","--no-prior","--no-rough-mix","--ensemble-groove",
            "--out",str(out), *([] if amount is None else ["--drum-humanize",str(amount)])])
        cli.main()
        config = json.loads(next(out.glob("*_manifest.json")).read_text())["config"]
        return config, {t.name:t for t in mido.MidiFile(next(out.glob("*.mid"))).tracks}
    a, before = run(0)
    b, after = run(.85)
    default, default_tracks = run(None)
    assert default["drum_humanize"] == b["drum_humanize"]
    assert default_tracks == after
    assert "drum_humanize" not in a and b["drum_humanize"]["amount"] == .85
    assert a["joint_rhythm"] == b["joint_rhythm"]
    assert before.pop("drums") != after.pop("drums")
    assert before == after
