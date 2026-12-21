"""Method B must treat its internal boundary as one playable pulse."""
from dataclasses import fields, replace

import pytest

from aimusic.core.config import PlanConfig, PlanMethod, SBConfig, StyleConfig
from aimusic.core.core_types import BeatState, Score, ScoreSection
from aimusic.core.rng import RNGKey
from aimusic.performance import audit_performance, realize_performance
from aimusic.planning.performance import (
    PlayingState, _choices, _transition, expand_performance, motif_for, performance_form,
)
from aimusic.planning.plans import EndpointMode, MethodBRunConfig, run_method_b


@pytest.mark.parametrize("sample", [True, False])
@pytest.mark.parametrize("active", [True, False])
def test_midpoint_motif_is_scored_and_decoded_once(sample, active):
    genre = "fusion-prog" if active else "progressive-rock"
    form = performance_form(genre, (ScoreSection("Solo", 4, 4, 2),), .75)
    pulses = list(form.pulses)
    # Opposite gestures on the two halves detect accidental phase resets.
    pulses[0] = replace(pulses[0], density=0. if active else .8)
    pulses[1] = replace(pulses[1], density=0.)
    pulses[4] = replace(pulses[4], density=.8 if active else 0.)
    form = replace(form, pulses=tuple(pulses))
    config = MethodBRunConfig(
        seed=73, total_beats=8, use_sampling=sample,
        endpoint_mode=EndpointMode.DISTRIBUTION if active else EndpointMode.SINGLETON,
        plan_config=PlanConfig(method=PlanMethod.METHOD_B, loop_midpoint=4),
        style_config=StyleConfig(allowed_meters=("4/4",), groove_families=("straight",)),
        sb_config=SBConfig(horizon_t=8, k_max=12, proposal_budget=32),
    )
    result, _ = run_method_b(config, key=RNGKey(73), performance=form)
    left, right = result.section_results
    path, vocab = result.path, result.vocabularies
    assert left.end_mass.effective.layer.states == right.start_mass.effective.layer.states
    assert left.end_mass.effective.probabilities == right.start_mass.effective.probabilities
    assert left.path[-1] == right.path[0] == path[4]
    assert len(path) == 9
    assert not isinstance(path[4], PlayingState)
    assert not isinstance(path[-1], PlayingState)
    assert all(isinstance(s, PlayingState) for s in path[1:4] + path[5:8])
    assert any(s.motif == "anchor" for s in right.graph.layers[1])
    assert all(s.motif == "space" for s in left.graph.layers[1])

    rows = result.diagnostics.transition_diagnostics
    for i in (4, 5):
        state = path[i]
        pulse = form.pulses[i]
        motif = motif_for(state, pulse, vocab)
        previous = motif_for(path[i - 1], form.pulses[i - 1], vocab)
        base = BeatState(**{f.name: getattr(state, f.name) for f in fields(BeatState)})
        charge = dict(_choices(base, pulse, genre, vocab))[motif]
        expected = charge + _transition(previous, motif, pulse, path[i - 1].chord_id != state.chord_id)
        assert rows[i - 1].performance_contribution == pytest.approx(expected)
        assert rows[i - 1].verify_decomposition()
    assert rows[-1].performance_contribution == 0
    score = realize_performance(Score((), 480, 118), path, vocab, form, ())
    audit = audit_performance(score, path, vocab, form, ())
    assert audit["exact_pulses"] == 8
    assert audit["pulses"][4]["motif"] == ("anchor" if active else "space")
    assert sum(n.ton == 4 * 480 for n in score.note_events) == int(active)
    assert all(n.toff <= 8 * 480 for n in score.note_events)
    with pytest.raises(ValueError, match="outside"):
        expand_performance(right.graph, form, vocab, offset=5)
    with pytest.raises(ValueError, match="disagree"):
        expand_performance(left.graph, form, vocab)
