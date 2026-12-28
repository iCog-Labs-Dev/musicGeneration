import json
import sys

import mido
import numpy as np
import pytest
import soundfile as sf

from aimusic.app import cli, generation
from aimusic.audio.render import woodwinds
from aimusic.audio.render.headless_r import build_backend
from aimusic.audio.render.registry import MissingRendererResource
from aimusic.core.woodwinds import TRIO


def test_major_chart_and_trio_midi(tmp_path, monkeypatch):
    monkeypatch.setattr(generation, "_genre_settings", lambda genre: None)
    monkeypatch.setattr(sys, "argv", [
        "aimusic", "generate", "--arrangement", "fusion-prog", "--ensemble-groove",
        "--fusion-finale", "--beats", "36", "--harmony", "major-ii-v-i", "--lead-density", "1",
        "--seed", "91", "--no-prior", "--no-rough-mix", "--out", str(tmp_path),
    ])
    cli.main()
    c = json.loads(next(tmp_path.glob("*_manifest.json")).read_text())["config"]
    assert c["final_chord"] == "Cmaj7"
    assert [s["chord"] for s in c["bridge_comping"]["spans"]] == ["Dm7","G7","Cmaj7","Cmaj7"]*2 + ["Cmaj7"]
    original = {t.name:t for t in mido.MidiFile(next(tmp_path.glob("*.mid"))).tracks}
    doubled = {t.name:t for t in mido.MidiFile(next((tmp_path/"woodwinds").glob("*.mid"))).tracks}
    for track in ("comping", "bass", "drums"):
        assert original[track] == doubled[track]
    assert "lead" not in doubled
    lead = [m for m in original["lead"] if m.type == "note_on"]
    assert lead
    channels = set()
    for w in TRIO:
        tr = doubled[w.name]
        assert [m.note for m in tr if m.type == "note_on"] == [n.note+w.transpose for n in lead]
        assert next(m.program for m in tr if m.type == "program_change") == w.program
        channels.add(next(m.channel for m in tr if m.type == "note_on"))
    assert len(channels) == 3 and 9 not in channels


def test_winds_sample_playback_and_release(tmp_path):
    sample = tmp_path/"tone.wav"
    sf.write(sample, np.sin(2*np.pi*440*np.arange(44100)/44100), 44100)
    banks = [{69+w.transpose:(69+w.transpose,sample)} for w in TRIO]
    events = [(bytes([144,69,95]),.1),(bytes([224,0,80]),.2),(bytes([128,69,0]),.35)]
    y = woodwinds.render(events, 44100, banks)
    assert np.isfinite(y).all() and np.all(y[:4410]==0) and np.all(y[22050:]==0)
    assert np.all(np.std(y[5000:15000],axis=0)>.1)
    with pytest.raises(ValueError, match="monophonic"):
        woodwinds.render([events[0],*events],44100,banks)


def test_missing_woodwinds_use_normal_resource_failure(tmp_path):
    palette = tmp_path/"palette.json"
    palette.write_text(json.dumps({"lead":{"woodwinds":"absent","woodwind_samples":"samples"}}))
    with pytest.raises(MissingRendererResource):
        build_backend({"headless_palette":str(palette)}, "lead")
