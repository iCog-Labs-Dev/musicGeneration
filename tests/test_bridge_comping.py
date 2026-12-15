from dataclasses import replace

import pytest

from aimusic.core.rng import RNGKey
from aimusic.harmony import harmony_pulses
from aimusic.planning.bridge_comping import bridge_comping, _motion, _local, Comp
from aimusic.planning.joint_rhythm import joint_rhythm
from tests.test_joint_rhythm import setup_band


@pytest.mark.parametrize("genre,chart,edo", [
    ("fusion-prog", "fusion-development", 12),
    ("fusion-prog", "rhythm-changes", 19),
    ("progressive-rock", "prog-e-minor", 12),
])
def test_comping_preserves_ensemble_and_chart(genre, chart, edo):
    score, path, vocab, form = setup_band(genre, edo)
    harmony = harmony_pulses(chart, (s.numerator for s in score.sections for _ in range(s.bars)))
    ids = {(c.root_pc, c.quality): c.id for c in vocab.chords}
    path = tuple(replace(s, chord_id=ids[h.bridge_chord_in(edo)]) for s, h in zip(path, harmony)) + path[-1:]
    score, _ = joint_rhythm(score, path, vocab, form, harmony, RNGKey(73), edo=edo)
    def run(seed):
        return bridge_comping(score, path, vocab, form, harmony, RNGKey(seed), edo=edo)
    b, report = run(73)
    assert run(73) == (b, report)
    assert run(74)[1] != report
    assert [n for n in b.note_events if n.track != "comping"] == [
        n for n in score.note_events if n.track != "comping"]
    spans = report["spans"]
    expected = [i for i, h in enumerate(harmony) if path[i].beat_in_bar == 0 or h != harmony[i-1]]
    assert [r["pulse"] for r in spans] == expected
    assert spans[-1]["rhythm"] == "resolution"
    assert len({r["voicing"] for r in spans}) > 1
    keys = [n for n in b.note_events if n.track == "comping"]
    for row, stop in zip(spans, expected[1:]+[len(harmony)]):
        i = row["pulse"]
        h = harmony[i]
        assert row["chord"] == h.label
        root = h.bridge_chord_in(edo)[0]
        assert {(p-root) % edo for p in row["pitches"]} <= {round(v*edo/12) % edo for v in h.intervals}
        start = sum(p.ticks for p in form.pulses[:i])
        end = sum(p.ticks for p in form.pulses[:stop])
        notes = [n for n in keys if start <= n.ton < end]
        assert len(notes) == len(row["attacks"]) * len(row["pitches"])
        assert all(n.toff <= end for n in notes)
    for pitch in {n.h for n in keys}:
        line = [n for n in keys if n.h == pitch]
        assert all(a.toff <= b.ton for a, b in zip(line, line[1:]))


def test_keyboard_rest_and_mute():
    score, path, vocab, form = setup_band("progressive-rock")
    muted = replace(score, note_events=tuple(n for n in score.note_events if n.track != "comping"))
    assert bridge_comping(muted, path, vocab, form, (), RNGKey(73))[0] == muted
    delayed = replace(score, note_events=tuple(
        replace(n, ton=3364, toff=3500) if n.track == "comping" else n for n in score.note_events))
    result, _ = bridge_comping(delayed, path, vocab, form, (), RNGKey(73))
    assert min(n.ton for n in result.note_events if n.track == "comping") == 3364


def test_comping_prefers_smooth_motion_and_leaves_lead_space():
    score, path, _, _ = setup_band("fusion-prog")
    cell = Comp(**vars(path[0]), voicing="shell", pitches=(52, 58, 72), rhythm="hold", attacks=((0, 4),))
    assert _motion(cell.pitches, (53, 59, 72), 12) < _motion(cell.pitches, (60, 68, 76), 12)
    lead = [n for n in score.note_events if n.track == "lead"]
    assert _local(cell, lead, .5, .5, False, 120, 12) < _local(cell, [], .5, .5, False, 120, 12)
