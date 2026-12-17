from aimusic.core.config import DecodeConfig, StyleConfig
from aimusic.core.core_types import BeatState
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import build_default_vocabularies
from aimusic.fusion_prog import arrange_fusion_prog


def test_five_four_groove_labels_realize_distinct_cymbal_cells_and_keep_kick_anchors():
    vocab = build_default_vocabularies(
        StyleConfig(allowed_meters=("5/4",), groove_families=("straight", "syncopated"))
    )
    meter = vocab.meters.token_for_label("5/4").id
    chord = next(token.id for token in vocab.chords if token.root_pc == 0 and token.quality == "7")
    head = vocab.heads.token_for_label("root").id
    cells = {
        "straight_8ths": {0, 2},
        "straight_16ths": {0, 1, 2, 3},
        "syncopated_8ths": {2},
        "syncopated_16ths": {1, 2, 3},
    }
    backing = []
    for label, expected in cells.items():
        groove = vocab.grooves.token_for_label(label).id
        path = tuple(BeatState(meter, beat % 5, 0, 0, chord, 0, head, groove) for beat in range(6))
        result = arrange_fusion_prog(
            path, vocab, key=RNGKey(42), tempo_bpm=118, decode_config=DecodeConfig(),
            expressive_drums=True, beats_per_bar=5, bass_kick_mode="counterpoint",
            pocket_ms=12, distinct_grooves=True,
        )
        notes = result.score.note_events
        cymbals = {note.ton // 120 for note in notes if note.track == "drums"
                   and note.h in (42, 46, 51, 53) and note.ton < 480}
        assert cymbals == expected
        kicks = {note.ton for note in notes if note.track == "drums" and note.h == 36}
        assert kicks == {11, 1451}
        backing.append(tuple((n.track, n.ton, n.h) for n in notes if n.track in ("bass", "comping")))
    assert len(set(backing)) == len(cells)
