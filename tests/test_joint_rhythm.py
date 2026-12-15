from dataclasses import replace

import pytest

from aimusic.core.config import StyleConfig
from aimusic.core.core_types import BeatState, NoteEvent, Score, ScoreSection
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import build_default_vocabularies
from aimusic.planning.joint_rhythm import _bars, _candidates, _score, joint_rhythm
from aimusic.planning.performance import performance_form


def setup_band(genre, edo=12):
    sections = ((ScoreSection("Vamp", 5, 4, 8), ScoreSection("Final chord", 5, 4, 1))
                if genre == "fusion-prog" else
                (ScoreSection("Main riff", 7, 8, 4), ScoreSection("Chorus", 4, 4, 4),
                 ScoreSection("Bridge", 5, 4, 4)))
    vocab = build_default_vocabularies(StyleConfig(allowed_meters=("7/8", "4/4", "5/4")), edo=edo)
    form = performance_form(genre, sections, .45)
    path = []
    for s in sections:
        meter = vocab.meters.token_for_label(f"{s.numerator}/{s.denominator}").id
        path.extend(BeatState(meter, i % s.numerator, 2, 0, int(i == 1), 0, 0, 0)
                    for i in range(s.bars*s.numerator))
    notes = tuple(NoteEvent(i*100, i*100+90, h, .7, track=t)
                  for i, (t, h) in enumerate([("bass", 36), ("drums", 36), ("lead", 72),
                                               ("comping", 64), ("guitar", 49)]))
    return Score(notes, 480, 118, sections), tuple(path+[path[-1]]), vocab, form


@pytest.mark.parametrize("genre,edo", [("progressive-rock", 12), ("fusion-prog", 12), ("fusion-prog", 19)])
def test_joint_rhythm_matches_grid_and_preserves_other_tracks(genre, edo):
    score, path, vocab, form = setup_band(genre, edo)
    def run(seed):
        return joint_rhythm(score, path, vocab, form, (), RNGKey(seed), edo=edo)
    result, report = run(73)
    assert (result, report) == run(73)
    assert run(74)[1]["bars"] != report["bars"]
    assert [n for n in result.note_events if n.track not in ("bass", "drums")] == list(score.note_events[2:])
    bass = [n for n in result.note_events if n.track == "bass"]
    assert all(x.toff <= y.ton for x, y in zip(bass, bass[1:]))
    kicks = [n for n in result.note_events if n.track == "drums" and n.h == 36]
    assert report["bars"][-1]["bass"] == "resolve"
    for bar, row in zip(_bars(score, path, vocab, form, ()), report["bars"], strict=True):
        for notes, name in ((bass, "bass_slots"), (kicks, "kick_slots")):
            attacks = tuple((n.ton-bar.tick)//120 for n in notes if bar.tick <= n.ton < bar.tick+bar.width*120)
            assert attacks == row[name]
            assert bar.tonic_tag or set(bar.anchors) <= set(attacks)
    assert (4 if genre == "fusion-prog" else 2) in report["bars"][0]["shared"]


def test_pair_scores_depend_on_interaction_and_lead_space():
    score, path, vocab, form = setup_band("fusion-prog")
    bar = next(_bars(score, path, vocab, form, ()))
    options = {(p.bass, p.kit): p for p in _candidates(bar, path[0], False)}
    def cost(b, k, lead):
        return _score(replace(bar, lead=lead), options[b, k], path[0])
    # A nonzero cross-difference rules out independent bass and kit scores.
    assert cost("lock", "drive", 0) - cost("lock", "push", 0) != pytest.approx(
        cost("reply", "drive", 0) - cost("reply", "push", 0))
    assert cost("climb", "pocket", 0) > cost("climb", "pocket", 1)
    assert not any(k == "fill" for _, k in options)


def test_muting_and_incomplete_bars():
    score, path, vocab, form = setup_band("fusion-prog")
    score = replace(score, note_events=score.note_events[1:])
    result, _ = joint_rhythm(score, path, vocab, form, (), RNGKey(73))
    assert not any(n.track == "bass" for n in result.note_events)
    with pytest.raises(ValueError, match="complete bars"):
        joint_rhythm(score, path[:-1], vocab, replace(form, pulses=form.pulses[:-1]), (), RNGKey(73))


@pytest.mark.parametrize("beats", [4, 5])
def test_funk_backbeat_and_closed_eighths_survive_fills(beats):
    score, _, vocab, _ = setup_band("fusion-prog")
    sections = (ScoreSection("Pocket", beats, 4, 12), ScoreSection("Final chord", beats, 4, 1))
    form = performance_form("fusion-prog", sections, .45)
    meter = vocab.meters.token_for_label(f"{beats}/4").id
    path = tuple(BeatState(meter, i % beats, 2, 0, 0, 0, 0, 0) for i in range(13*beats+1))
    result, report = joint_rhythm(replace(score, sections=sections), path, vocab, form, (), RNGKey(73),
                                  funk=True, pocket_ms=12.)
    assert report["funk"]
    drums = [n for n in result.note_events if n.track == "drums"]
    for bar in range(12):
        start = bar * beats * 480
        hits = [n for n in drums if start <= n.ton < start + beats * 480]
        assert [n.ton-start for n in hits if n.h == 42] == list(range(0, beats*480, 240))
        assert [n.ton-start for n in hits if n.h == 38 and n.v > .6] == [485, 1445]
        assert not any(n.h in (37, 46, 51) for n in hits)
        kicks = {round((n.ton-start)/120) for n in hits if n.h == 36 and n.v > .65}
        assert {0, 8} <= kicks and (beats == 4 or max(kicks) >= 16)
    assert {n.h for n in drums if n.ton >= 12*beats*480} == {36, 49}
