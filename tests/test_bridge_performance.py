"""End-to-end contracts for the shared performance layer."""
from dataclasses import replace

import pytest

from aimusic.core.config import SBConfig, StyleConfig
from aimusic.core.core_types import BeatState, NoteEvent, Score, ScoreSection
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import build_default_vocabularies
from aimusic.performance import audit_performance, realize_performance
from aimusic.planning.fusion_lead_form import FusionLeadSection
from aimusic.planning.performance import MOTIFS, PlayingState, performance_form
from aimusic.planning.plans import MethodARunConfig, TransitionDiagnostic, run_method_a
from aimusic.planning.sections import PlanningSection
from aimusic.progressive_rock import SECTIONS, _guide_motif


@pytest.mark.parametrize("genre", MOTIFS)
def test_primary_bridge_selects_performance_and_preserves_endpoint_support(genre):
    form = performance_form(genre, (ScoreSection("Solo", 4, 4, 3),), .65)
    config = MethodARunConfig(total_beats=12, seed=73, use_sampling=True, sections=form.sections(),
                              style_config=StyleConfig(allowed_meters=("4/4",)),
                              sb_config=SBConfig(horizon_t=12, k_max=8, proposal_budget=32))
    def plan(performance):
        return run_method_a(config, performance=performance, key=RNGKey(73))[0]

    result = plan(form)
    assert result.path == plan(form).path
    assert result.sb_solution.trace.converged
    assert result.graph.layers[0] == result.endpoints.pi0.layer
    assert result.graph.layers[-1] == result.endpoints.piT.layer
    alternatives = {s.motif for layer in result.graph.layers[1:-1] for s in layer}
    assert {"anchor", "space"} < alternatives <= {"anchor", "space", *MOTIFS[genre]}
    diagnostics = result.diagnostics.transition_diagnostics
    assert any(d.performance_contribution for d in diagnostics)
    for row in diagnostics:
        restored = TransitionDiagnostic.from_dict(row.to_dict())
        assert restored.verify_decomposition() and restored.target_state == row.target_state
    score = realize_performance(Score((), 480, 118), result.path, result.vocabularies, form, ())
    report = audit_performance(score, result.path, result.vocabularies, form, ())
    assert report["heads"] == report["matched_heads"] > 0
    assert report["exact_pulses"] == 12
    silent = replace(form, pulses=tuple(replace(p, density=0.) for p in form.pulses))
    muted = plan(silent)
    assert not realize_performance(score, muted.path, muted.vocabularies, silent, ()).note_events
    assert all(s.motif == "space" for s in muted.path[1:-1])


@pytest.mark.parametrize("genre,motif,edo", [("fusion-prog", "fourths", 12),
                                             ("fusion-prog", "enclosure", 19),
                                             ("progressive-rock", "sequence", 12)])
def test_pitch_targets_silent_pulses_and_auditor_detects_drift(genre, motif, edo):
    vocab = build_default_vocabularies(StyleConfig(), edo=edo)
    form = performance_form(genre, (ScoreSection("Head", 4, 4, 1),), .6)
    state = BeatState(0, 0, 0, 0, 0, 0, vocab.heads.token_for_label("third").id, 0)
    path = (state, PlayingState(**vars(state), motif=motif),
            PlayingState(**vars(state), motif="space"),
            replace(state, head_id=vocab.heads.token_for_label("rest").id), state)
    score = realize_performance(Score((), 480, 110), path, vocab, form, (), edo)
    assert len(score.note_events) == 4
    assert all(n.toff <= 960 for n in score.note_events)
    assert all(a.toff <= b.ton for a, b in zip(score.note_events, score.note_events[1:]))
    assert audit_performance(score, path, vocab, form, (), edo)["exact_pulses"] == 4
    first, *other = score.note_events
    changed = replace(score, note_events=(replace(first, h=first.h+1), *other, NoteEvent(960, 980, 60, .8, track="lead")))
    audit = audit_performance(changed, path, vocab, form, (), edo)
    assert audit["matched_heads"] == 1 and audit["preserved_rests"] == 1
    assert audit["exact_pulses"] == 2


def test_section_arcs_drive_dynamics_and_keep_native_meter():
    form = performance_form("progressive-rock", SECTIONS, .5)
    guide = _guide_motif(form, SECTIONS, True)
    assert {"build", "resolve"} <= {p.phrasing for p in guide.pulses}
    flat = replace(form, pulses=tuple(replace(p, tension=.5) for p in form.pulses))
    assert all(p.phrasing == "hold" for p in _guide_motif(flat, SECTIONS, True).pulses)
    assert [i for i, p in enumerate(form.pulses) if p.entry] == [0, 28, 84, 116, 156, 212]
    assert sum(p.ticks for p in form.pulses) == 174 * 480
    assert form.pulses[83].ticks == 240 and form.pulses[84].ticks == 480
    vocab = build_default_vocabularies(StyleConfig())
    state = BeatState(0, 0, 0, 0, 0, 0, vocab.heads.token_for_label("root").id, 0)
    for genre in MOTIFS:
        arc = PlanningSection("Lift", 0, 4, 3, (0., 1.), target_groove_energy_arc=(0., 1.))
        shape = performance_form(genre, (ScoreSection("Lift", 4, 4, 1),), .6, targets=(arc,))
        drums = tuple(NoteEvent(t, t + 80, 36, .6, track="drums") for t in (0, 1440))
        score = realize_performance(Score(drums, 480, 110), (state,) * 5, vocab, shape, ())
        for track in ("lead", "drums"):
            notes = [n for n in score.note_events if n.track == track]
            assert notes[0].v < notes[-1].v


def test_fusion_form_limits_are_planned_before_decoding():
    sections = (FusionLeadSection("Intro", 1, 0), FusionLeadSection("Head", 3, 1., max_notes_per_bar=3))
    form = performance_form("fusion-prog", tuple(ScoreSection(s.name, 5, 4, s.bars) for s in sections),
                            .45, lead_form=sections)
    assert all(not p.density for p in form.pulses[:5] + form.pulses[15:])
    assert sum(p.limit for p in form.pulses[5:10]) == 3
    assert [s.start_time for s in form.sections()] == [0, 5]


@pytest.mark.parametrize("genre", MOTIFS)
def test_section_preferences_change_candidate_odds_before_sampling(genre):
    from aimusic.planning.performance import _choices, _transition

    vocab = build_default_vocabularies(StyleConfig(groove_families=("straight", "syncopated")))
    state = BeatState(0, 1, 0, 0, 0, vocab.roles.token_for_label("hold").id,
                      vocab.heads.token_for_label("root").id,
                      vocab.grooves.token_for_label("syncopated_16ths").id)
    pulse = performance_form(genre, (ScoreSection("Lift", 4, 4, 1),), .5).pulses[1]
    def candidates(**changes):
        return dict(_choices(state, replace(pulse, **changes), genre, vocab))

    quiet = candidates(energy=.1, density=.2, tension=.1)
    peak = candidates(energy=.9, density=.8, tension=.95)
    assert peak["space"] < quiet["space"]
    assert MOTIFS[genre][-1] in peak
    for control in ("energy", "density", "tension"):
        assert candidates(**{control: .1}) != candidates(**{control: .9})
    assert _transition("space", "anchor", pulse, False) != _transition("anchor", "anchor", pulse, False)
    rest = replace(state, head_id=vocab.heads.token_for_label("rest").id)
    assert _choices(rest, pulse, genre, vocab) == (("space", 0.),)
