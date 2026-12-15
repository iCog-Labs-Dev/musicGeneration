from collections import defaultdict

from aimusic.core.core_types import NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.harmony import harmony_pulses
from aimusic.planning.fusion_development import (
    FUSION_FINALE_CHORD, FUSION_FINALE_FORM, develop_fusion_bass, develop_fusion_comping,
    develop_fusion_lead, resolve_fusion_finale,
)
from aimusic.planning.fusion_lead_form import schedule_lead_form


def test_development_chart_and_lead_phrases():
    harmony = harmony_pulses("fusion-development", (4,) * 17)
    assert [chord.label for chord in harmony[::4]][12:] == [
        "Fm9", "Bb13", "Ebmaj9#11", "G7alt", "C7#11",
    ]
    result = develop_fusion_lead(Score((), 480, 118.0), harmony, RNGKey(42))
    by_bar = defaultdict(list)
    for note in result.note_events:
        by_bar[note.ton // 1920].append(note)
    rhythms = {tuple(note.ton % 1920 for note in bar) for bar in by_bar.values()}
    velocities = {round(note.v * 127) for note in result.note_events}
    assert len(rhythms) >= 4 and len(velocities) >= 15
    assert min(velocities) >= 65 and max(velocities) <= 120
    assert any(note.pitch_curve and 720 <= note.toff - note.ton <= 1440 for note in result.note_events)
    assert all(a.toff <= b.ton for a, b in zip(result.note_events, result.note_events[1:]))


def test_developed_bass_and_comping_leave_other_parts_intact():
    bass = tuple(NoteEvent(1920 * bar + offset, 1920 * bar + offset + 85, 36, .8, track="bass")
                 for bar in range(3) for offset in (10, 610, 1210, 1570, 1810))
    keyboard = tuple(NoteEvent(1920 * bar + offset, 1920 * bar + offset + 110, h, .7, track="comping")
                     for bar in range(3) for offset in (4, 484, 964, 1444) for h in (52, 58, 62, 66, 69))
    backing = (
        NoteEvent(10, 110, 36, .8, track="drums"),
        NoteEvent(2200, 3200, 72, .8, track="lead"),
    )
    score = Score(tuple(sorted((*bass, *keyboard, *backing), key=lambda n: (n.ton, n.track, n.h))), 480, 100.0)
    chords = harmony_pulses("fusion-development", (4,) * 3)
    developed = develop_fusion_bass(score, chords, RNGKey(42), 12)
    developed = develop_fusion_comping(developed, chords, RNGKey(42))
    assert [n for n in developed.note_events if n.track in {"drums", "lead"}] == list(backing)
    bass_notes = [n for n in developed.note_events if n.track == "bass"]
    assert any(45 <= n.h <= 55 and n.toff - n.ton >= 480 and n.pitch_curve for n in bass_notes)
    assert any(35 <= round(n.v * 127) <= 55 for n in bass_notes)
    assert any(n.ton == 3840 - 120 + 10 and n.h % 12 == 0 for n in bass_notes)
    assert all(left.toff <= right.ton for left, right in zip(bass_notes, bass_notes[1:]))
    assert all(not (n.ton < 3200 and n.toff > 2200) for n in bass_notes if n.pitch_curve)
    comping = [n for n in developed.note_events if n.track == "comping"]
    assert any(720 <= n.toff - n.ton <= 960 for n in comping)
    assert {n.h for n in comping if n.ton == 1924} == {54, 57, 61, 62}


def test_fusion_finale_has_late_peak_shells_and_rolled_tonic():
    active = schedule_lead_form(FUSION_FINALE_FORM)
    assert sum(bar in active for bar in range(64, 80)) > sum(bar in active for bar in range(32, 56))
    chords = harmony_pulses("fusion-development", (5,) * 17, final_chord=FUSION_FINALE_CHORD)
    assert [chord.label for chord in chords[::5]][-2:] == ["G7alt", "Cmaj9#11"]
    start = 16 * 2400
    score = Score((
        NoteEvent(0, 110, 52, .7, track="comping"),
        NoteEvent(0, 110, 66, .7, track="comping"),
        NoteEvent(start - 10, start + 40, 79, .7, track="lead"),
        NoteEvent(start, start + 240, 48, .8, track="bass"),
        NoteEvent(start, start + 75, 42, .6, track="drums"),
    ), 480, 118.0)
    shaped = develop_fusion_comping(score, chords, RNGKey(42), beats_per_bar=5, three_note_shells=True)
    assert {n.h % 12 for n in shaped.note_events if n.ton == 0} == {4, 10, 2}
    resolved = resolve_fusion_finale(shaped, beats_per_bar=5, bars=17, pocket_ms=12)
    ending = [note for note in resolved.note_events if note.ton >= start]
    chord = [note for note in ending if note.track == "comping"]
    assert {note.h % 12 for note in chord} == {0, 2, 4, 6, 7, 11}
    assert len({note.ton for note in chord}) == 6
    assert all(note.toff == 17 * 2400 for note in chord)
    assert any(note.track == "drums" and note.h == 49 and note.ton == start for note in ending)
    assert next(note for note in resolved.note_events if note.track == "lead").toff == start


def test_density_path_reproducible_and_respects_endpoints():
    import pytest
    from aimusic.core.config import StyleConfig
    from aimusic.core.core_types import BeatState
    from aimusic.core.vocab import build_default_vocabularies
    from aimusic.planning.fusion_density import plan_lead_density
    from aimusic.planning.fusion_lead_form import FusionLeadSection

    vocab = build_default_vocabularies(StyleConfig(groove_families=("straight", "syncopated")))
    active = schedule_lead_form((FusionLeadSection("Solo", 8, 1, max_phrase_bars=8),))
    def sample(total, groove="straight_16ths"):
        path = tuple(BeatState(0, i % 4, 0, 0, 0, 0, vocab.heads.token_for_label("root").id,
                               vocab.grooves.token_for_label(groove if i < 16 else "straight_16ths").id)
                     for i in range(33))
        return plan_lead_density(path, vocab, active, 4, total, RNGKey(73))

    assert sample(45) == sample(45)
    assert sample(45) != sample(45, "syncopated_16ths")
    assert sample(45) != sample(45, "straight_8ths")
    for total in (16, 45, 104):
        assert sum(sample(total).values()) == total
    with pytest.raises(ValueError):
        sample(105)
