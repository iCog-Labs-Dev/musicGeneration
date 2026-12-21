import pytest

from aimusic.core.rng import RNGKey
from aimusic.performance import audit_performance, realize_performance
from aimusic.planning.bridge_comping import _groove_figure, bridge_comping
from aimusic.planning.joint_rhythm import joint_rhythm
from aimusic.planning.performance import CELLS, PlayingState
from aimusic.planning.phrases import plan_phrases, riff_notes, transform
from tests.test_joint_rhythm import setup_band


def test_motif_transformations_keep_head_and_limits():
    cell = CELLS["fourths"]
    assert transform(cell, "repeat", 3) == cell
    assert transform(cell, "invert", 3).intervals == (0, -5, -10)
    assert transform(cell, "delay", 3).onsets == (0, .625, .75)
    assert transform(cell, "compress", 2).onsets == (0, .1875)
    assert transform(cell, "fragment", 3).intervals == (0, 5)
    with pytest.raises(ValueError):
        transform(cell, "unknown", 2)


@pytest.mark.parametrize("width", [7, 8, 10])
def test_riff_in_meter(width):
    base = riff_notes("pedal", "repeat", width)
    for operation in ("delay", "compress", "invert", "fragment"):
        notes = riff_notes("pedal", operation, width)
        assert notes != base and notes[0] == 0
        assert all(0 <= slot < width and degree in (0, 1, 2) for slot, degree in notes.items())


@pytest.mark.parametrize("genre,edo", [("fusion-prog", 12), ("fusion-prog", 19), ("progressive-rock", 12)])
def test_phrases_reach_score_and_respect_rests(genre, edo):
    score, path, vocab, form = setup_band(genre, edo)
    path = tuple(PlayingState(**vars(s), motif="space" if i % 3 == 0 else "lift")
                 for i, s in enumerate(path))
    key = RNGKey(73)
    planned = plan_phrases(path, form, vocab, key)
    assert planned == plan_phrases(path, form, vocab, key)
    assert planned != plan_phrases(path, form, vocab, RNGKey(74))
    assert sum(p.phrase_bars for p in planned.pulses) == sum(s.bars for s in score.sections)
    for i, p in enumerate(planned.pulses):
        assert p.cell is not None and len(p.cell.onsets) <= p.limit
        assert bool(p.cell.onsets) == (i % 3 != 0)
        if p.entry:
            assert p.phrase_bars
        assert bool(p.riff) == (genre == "progressive-rock")
    lead = realize_performance(score, path, vocab, planned, (), edo)
    report = audit_performance(lead, path, vocab, planned, (), edo)
    assert report["exact_pulses"] == len(form.pulses)
    assert report["rests"] == report["preserved_rests"]
    band, rhythm = joint_rhythm(lead, path, vocab, planned, (), key, edo=edo, groove_mode="autonomous")
    complete, keys = bridge_comping(band, path, vocab, planned, (), key, edo=edo, groove_plan=rhythm["groove_plan"])
    assert all(span["pattern"] and span["function"] for span in keys["spans"])
    assert keys["spans"][-1]["rhythm"] == "resolution"
    assert [n for n in complete.note_events if n.track == "lead"] == [n for n in lead.note_events if n.track == "lead"]


def test_keyboard_figure_responds_to_family_and_backing():
    for prog in (False, True):
        straight = _groove_figure(14, prog, "", False, False)
        assert straight != _groove_figure(14, prog, "", True, False)
        assert straight != _groove_figure(14, prog, "half-time", False, False)
        assert not _groove_figure(4, prog, "", True, False)
