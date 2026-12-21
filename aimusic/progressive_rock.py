"""Seeded progressive-rock form with eighth-note-aware meter changes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from statistics import mean

from aimusic.core.config import PlanConfig, PlanMethod, PriorWeights, SBConfig, StyleConfig
from aimusic.core.core_types import BeatState, NoteEvent, Score, ScoreSection
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import SEVEN_EIGHT_ACCENTS, Vocabularies, build_default_vocabularies
from aimusic.performance import audit_performance, realize_performance
from aimusic.planning.performance import Performance, performance_form
from aimusic.planning.joint_rhythm import joint_rhythm as plan_joint_rhythm
from aimusic.decode import head_pitch_class
from aimusic.harmony import HarmonyChord, harmony_pulses
from aimusic.planning.endpoint_feasibility import EndpointMode
from aimusic.planning.plans import (
    MethodAPlanResult, MethodARunConfig, MethodBRunConfig, SectionWisePlanResult,
    TransitionDiagnostic, run_method_a, run_method_b,
)
from aimusic.planning.sb import SBSolution
from aimusic.planning.sections import PlanningSection
from aimusic.render import TrackInstrumentConfig
from aimusic.scoring.priors import Prior


DEFAULT_TEMPO = 110.0
FORM_BEATS = 174
EXTENDED_FORM_BEATS = 254
LONG_FORM_BEATS = 574
PROG_RHYTHM_MODES = ("locked", "responsive")
PROG_HARMONY = "prog-e-minor"
TICKS = 480
EIGHTH = TICKS // 2
SECTIONS = (
    ScoreSection("Intro", 7, 8, 4),
    ScoreSection("Main riff", 7, 8, 8),
    ScoreSection("Chorus", 4, 4, 8),
    ScoreSection("Bridge", 5, 4, 8),
    ScoreSection("Riff reprise", 7, 8, 8),
    ScoreSection("Final chorus", 4, 4, 8),
)
EXTENDED_SECTIONS = (SECTIONS[0], *(replace(section, bars=12) for section in SECTIONS[1:]))
LONG_SECTIONS = (SECTIONS[0], *(replace(section, bars=28) for section in SECTIONS[1:]))
PROG_FORMS = {FORM_BEATS: SECTIONS, EXTENDED_FORM_BEATS: EXTENDED_SECTIONS, LONG_FORM_BEATS: LONG_SECTIONS}
CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7, 11),
    "min": (0, 3, 7, 12),
    "7": (0, 4, 7, 10),
    "dim": (0, 3, 6, 9),
}
MIX = {
    "bass": TrackInstrumentConfig(program=34, volume=103, pan=64),
    "guitar": TrackInstrumentConfig(program=29, volume=95, pan=39),
    "comping": TrackInstrumentConfig(program=16, volume=85, pan=84),
    "lead": TrackInstrumentConfig(program=80, volume=88, pan=73),
    "drums": TrackInstrumentConfig(is_drum=True, volume=105, pan=64),
}


def _closest(pc: int, anchor: int, low: int, high: int) -> int:
    return min((p for p in range(low, high + 1) if p % 12 == pc % 12),
               key=lambda pitch: (abs(pitch - anchor), pitch))


METERS = ("4/4", "5/4", "7/8")
RIFF_ACCENTS = frozenset(SEVEN_EIGHT_ACCENTS)


def _guitar_variation(section: str, bar: int, syncopated: bool) -> tuple[int, ...]:
    """Return a four-bar riff phrase on the 2+2+3 accent grid."""
    patterns = (
        (0, 2, 4, 6),
        (0, 1, 2, 4, 5) if syncopated else (0, 2, 3, 4),
        (0, 2, 4, 5) if syncopated else (0, 2, 4),
        (0, 2, 3, 4) if section == "Riff reprise" else (0, 2, 4, 5, 6),
    )
    return patterns[bar % len(patterns)]


def _lead_motif(
    section: str, bar: int, riff: list[int], last_bar: bool,
) -> tuple[tuple[int, float, int, bool], ...]:
    """Return onset, length, contour pitch, and chord-tone requirement."""
    phrase_bar = bar % 4
    if last_bar:
        return ((0, 2.6, 71, True), (3, 1.3, 67, True), (5, 3, 64, True))
    if section == "Intro":
        return ()
    if section in {"Main riff", "Riff reprise"}:
        if phrase_bar in (0, 2):
            return ()
        gaps = [slot for slot in (1, 3, 5, 6) if slot not in riff]
        return tuple(
            (slot, .85, pitch, index == 0 or phrase_bar == 3)
            for index, (slot, pitch) in enumerate(zip(gaps, (67, 71)))
        )
    if section == "Bridge":
        return (
            ((3, 2.6, 64, True), (6, 2.7, 67, True)),
            (),
            ((2, 2.5, 67, True), (5, 1.5, 69, False), (7, 2.5, 71, True)),
            ((0, 4.5, 69, True),),
        )[phrase_bar]
    return (
        ((0, 2.7, 67, True), (3, 1.5, 69, False), (5, 2.6, 71, True)),
        ((0, 3.6, 74, True), (5, 2.7, 71, True)),
        ((0, 2.7, 67, True), (3, 2.5, 69, False), (6, 1.8, 71, True)),
        ((0, 2.5, 69, True), (3, 1.5, 67, True), (5, 2.8, 64, True)),
    )[phrase_bar]


def _conditioned_riff(
    section: str, bar: int, syncopated: bool, arrivals: dict[int, TransitionDiagnostic], offset: int,
) -> set[int]:
    window = {slot: arrivals[offset + slot] for slot in range(7) if offset + slot in arrivals}
    energy = {
        slot: (0.6 * row.realized_groove_energy + 0.4 * row.target_groove_energy)
        for slot, row in window.items()
        if row.realized_groove_energy is not None and row.target_groove_energy is not None
    }
    if not energy:
        return set(_guitar_variation(section, bar, syncopated))
    activity = mean(energy.values())
    riff = set(_guitar_variation(section, bar, activity >= .70))
    pickups = set((1, 3, 5, 6))
    if activity < .55:
        riff -= pickups
    elif activity >= .82:
        available = (pickups & energy.keys()) - riff
        if available:
            riff.add(max(available, key=lambda slot: (energy[slot], slot)))
    return riff


def _conditioned_lead_answer(
    motif: tuple[tuple[int, float, int, bool], ...], riff: list[int],
    arrivals: dict[int, TransitionDiagnostic], offset: int,
) -> tuple[tuple[int, float, int, bool], ...]:
    if not motif:
        return motif
    gaps = [slot for slot in (1, 3, 5, 6) if slot not in riff and offset + slot in arrivals]
    # Keep the contour and choose the available slots closest to the tension arc.
    ranked = sorted(gaps, key=lambda slot: (abs(arrivals[offset + slot].tension_deviation), slot))
    slots = sorted(ranked[:len(motif)])
    return tuple(
        (slot, duration, pitch, chord_tone)
        for slot, (_, duration, pitch, chord_tone) in zip(slots, motif)
    )


def _lead_phrase_variant(
    arrivals: dict[int, TransitionDiagnostic], offset: int, bar_pulses: int,
) -> str:
    previous = [arrivals[i] for i in range(max(1, offset - bar_pulses), offset) if i in arrivals]
    following = [
        arrivals[i] for i in range(offset + bar_pulses, offset + 2 * bar_pulses) if i in arrivals
    ]
    current = [arrivals[i] for i in range(offset, offset + bar_pulses) if i in arrivals]
    if not current:
        return "hold"
    # The broad target arc controls direction, with the selected path supplying local variation.
    def tension(window: list[TransitionDiagnostic]) -> float:
        return mean(0.75 * row.target_tension + 0.25 * row.realized_tension for row in window)

    slope = tension(following or current) - tension(previous or current)
    if slope > .026:
        return "build"
    if slope < -.026:
        return "resolve"
    return "hold"


def _phrase_timing(
    motif: tuple[tuple[int, float, int, bool], ...], variant: str,
    riff: list[int], width: int, odd: bool,
) -> tuple[tuple[float, float, int], ...]:
    """Realize the same ordered pitches with different attacks, lengths, and dynamics."""
    count = len(motif)
    slots = [float(note[0]) for note in motif]
    if odd:
        gaps = [float(slot) for slot in (1, 3, 5, 6) if slot not in riff]
        if variant == "build":
            slots = gaps[:count]
        elif variant == "resolve":
            slots = gaps[-count:]
    elif variant == "build":
        slots = [max(0, slot - .25) for slot in slots]
    elif variant == "resolve":
        slots = [slot + .375 for slot in slots]

    events = []
    for i, (slot, (_, length, _, _)) in enumerate(zip(slots, motif, strict=True)):
        last = i == count - 1
        if variant == "build":
            duration = length * (.83 if last else .64)
            velocity = (95 if last else 85) + i * 3
        elif variant == "resolve":
            duration = length * (1.72 if last else .90)
            velocity = 89 - i * 5
        else:
            duration = length * 1.28
            velocity = 88 if i == 0 else 81
        limit = slots[i + 1] if not last else width
        if odd:
            limit = min(limit, next((attack for attack in riff if attack > slot), width))
        events.append((slot, min(duration, limit - slot - .025), velocity))
    return tuple(events)


def _guide_motif(form: Performance, sections: tuple[ScoreSection, ...], phrasing: bool) -> Performance:
    """Prefer the old motif's answer slots without overriding a bridge rest or pitch."""
    pulses = list(form.pulses)
    start = 0
    for section in sections:
        slots = 8 // section.denominator
        for bar in range(section.bars):
            stop = start + section.numerator
            riff = list(_guitar_variation(section.name, bar, False))
            closing = section.name == "Final chorus" and bar == section.bars - 1
            reference = _lead_motif(section.name, bar, riff, closing)
            accents = {slot // slots for slot, *_ in reference}
            slope = pulses[stop - 1].tension - pulses[start].tension
            variant = "build" if slope > .025 else "resolve" if slope < -.025 else "hold"
            for j in range(start, stop):
                pulse = pulses[j]
                bias = .85 if j - start in accents else -.5
                pulses[j] = replace(pulse, accent=pulse.accent + bias,
                                    phrasing=variant if phrasing else "hold")
            start = stop
    return replace(form, pulses=tuple(pulses))


@dataclass(frozen=True)
class ProgressiveRockResult:
    score: Score
    path: tuple[BeatState, ...]
    plan: MethodAPlanResult | SectionWisePlanResult
    vocabularies: Vocabularies
    harmony_labels: tuple[str, ...] = ()
    transition_diagnostics: tuple[TransitionDiagnostic, ...] = ()
    lead_phrasing: tuple[tuple[int, str], ...] = ()
    performance_report: dict | None = None
    rhythm_report: dict | None = None
    comping_report: dict | None = None
    harmonic_plan: dict | None = None
    drum_humanize_report: dict | None = None

    @property
    def solution(self) -> SBSolution:
        """Preserve Method A's single-solve API without hiding either Method B leg."""
        if not isinstance(self.plan, MethodAPlanResult):
            raise ValueError("Method B has two solutions. Use plan.solutions.")
        return self.plan.sb_solution


def compose_progressive_rock(
    key: RNGKey, *, tempo_bpm: float = DEFAULT_TEMPO,
    muted: frozenset[str] = frozenset(),
    vocabularies: Vocabularies | None = None, prior: Prior | None = None,
    sample_path: bool = True, strict_phrase_grid: bool = False,
    method: str = "a", loop_midpoint: int | None = None,
    endpoint_mode: EndpointMode = EndpointMode.DISTRIBUTION,
    drum_humanize: float | None = None,
    harmony_name: str | None = None,
    form_beats: int = FORM_BEATS,
    rhythm_mode: str | None = None,
    motif_lead: bool = False,
    tension_phrasing: bool | None = None,
    section_targets: tuple[PlanningSection, ...] | None = None,
    prior_weights: PriorWeights = PriorWeights(),
    bridge_performance: bool = True, lead_density: float = .45, joint_rhythm: bool | None = None,
    bridge_comping: bool = False, harmony_mode: str = "fixed", ensemble_groove: bool = False,
    groove_mode: str = "current", fill_mode: str = "current", fill_humanize: float = 0.,
) -> ProgressiveRockResult:
    if method not in ("a", "b"):
        raise ValueError("Unsupported progressive-rock method.")
    if loop_midpoint is not None and method != "b":
        raise ValueError("A loop midpoint requires Method B.")
    if drum_humanize is not None and fill_humanize and drum_humanize != fill_humanize:
        raise ValueError("Specify one progressive-rock drum humanization amount.")
    amount = fill_humanize if drum_humanize is None else drum_humanize
    if not 0 <= amount <= 1:
        raise ValueError("Drum humanization must be between 0 and 1.")
    if joint_rhythm is None:
        joint_rhythm = bridge_performance and rhythm_mode != "locked"
    if fill_mode != "current" and (not joint_rhythm or fill_mode != "autonomous"):
        raise ValueError("Autonomous fills require joint rhythm and a valid fill mode.")
    if groove_mode != "current" and (not joint_rhythm or groove_mode != "autonomous"):
        raise ValueError("Autonomous grooves require joint rhythm and a valid groove mode.")
    bridge_comping = bridge_comping or ensemble_groove or groove_mode == "autonomous"
    if bridge_comping and not bridge_performance:
        raise ValueError("Bridge comping requires bridge performance.")
    if joint_rhythm and (not bridge_performance or rhythm_mode == "locked"):
        raise ValueError("Joint rhythm needs bridge performance and an unlocked rhythm section.")
    if form_beats not in PROG_FORMS:
        raise ValueError("Unsupported progressive-rock form length.")
    if rhythm_mode is not None and rhythm_mode not in PROG_RHYTHM_MODES:
        raise ValueError("Unsupported progressive-rock rhythm mode.")
    if harmony_mode not in ("fixed", "autonomous"):
        raise ValueError("Unsupported harmony mode.")
    if harmony_mode == "autonomous" and (not bridge_performance or harmony_name not in (None, PROG_HARMONY)):
        raise ValueError("Autonomous harmony requires bridge performance without a custom chart.")
    if harmony_mode == "fixed" and motif_lead and harmony_name != PROG_HARMONY:
        raise ValueError("The progressive-rock lead motif requires the prog-e-minor chart.")
    if tension_phrasing is None:
        tension_phrasing = motif_lead and section_targets is not None
    if tension_phrasing and (not motif_lead or section_targets is None):
        raise ValueError("Tension phrasing requires the prog-rock lead motif and a section target file.")
    sections = PROG_FORMS[form_beats]
    dynamics = key.derive("progressive-rock.dynamics").generator()
    style = StyleConfig(allowed_meters=METERS, groove_families=("straight", "syncopated"),
                        strict_phrase_grid=strict_phrase_grid)
    vocab = vocabularies or build_default_vocabularies(style, edo=12)
    form = tuple((f"{section.numerator}/{section.denominator}",
                  section.numerator * section.bars) for section in sections)
    pulses = sum(length for _, length in form)
    if section_targets is not None:
        offset = 0
        expected = []
        for segment, (_, length) in zip(sections, form, strict=True):
            expected.append((segment.name, offset, offset + length))
            offset += length
        actual = [(section.name, section.start_time, section.end_time) for section in section_targets]
        if actual != expected:
            raise ValueError("Progressive-rock section targets must match the preset's names and native pulse ranges.")
        for target_section, (meter_label, _) in zip(section_targets, form, strict=True):
            if target_section.allowed_meters is not None and meter_label not in target_section.allowed_meters:
                raise ValueError(f"Section '{target_section.name}' must allow its chart meter {meter_label}.")
    elif not bridge_performance and (prior_weights.lambda_target_tension or prior_weights.lambda_groove_energy):
        raise ValueError("Progressive-rock target weights require a section target file.")
    performance = performance_form(
        "progressive-rock", sections, 0. if "lead" in muted else lead_density,
        targets=section_targets, ticks=TICKS, ensemble_groove=ensemble_groove,
    ) if bridge_performance else None
    if performance and motif_lead:
        performance = _guide_motif(performance, sections, tension_phrasing)
    widths = (section.numerator for section in sections for _ in range(section.bars))
    harmonic_plan = None
    if harmony_mode == "autonomous":
        from aimusic.planning.harmonic_form import plan_harmony
        assert performance is not None
        harmony, harmonic_plan = plan_harmony(performance, widths, key)
    else:
        harmony = harmony_pulses(harmony_name, widths, final_chord="Em" if harmony_name == PROG_HARMONY else None)
    targets = section_targets or (performance.sections() if performance else None)
    chord_form = tuple(chord.bridge_chord for chord in harmony)
    bridge_key = key.derive("progressive-rock.bridge")
    solver = SBConfig(
        horizon_t=pulses, k_max=24, proposal_budget=96,
        diverse_grooves=groove_mode == "autonomous", phrase_grooves=groove_mode == "autonomous",
    )
    plan: MethodAPlanResult | SectionWisePlanResult
    if method == "b":
        from aimusic.planning.genre_timing import genre_midpoint
        plan, _ = run_method_b(
            MethodBRunConfig(
                total_beats=pulses, seed=key.seed, use_sampling=sample_path, style_config=style,
                sb_config=solver, prior_weights=prior_weights, endpoint_mode=endpoint_mode,
                plan_config=PlanConfig(method=PlanMethod.METHOD_B,
                                       loop_midpoint=genre_midpoint(sections, loop_midpoint)),
            ),
            key=bridge_key, prior=prior, vocabularies=vocab, meter_form=form,
            performance=performance, harmony_form=chord_form, section_targets=targets,
        )
    else:
        plan, _ = run_method_a(
            MethodARunConfig(
                total_beats=pulses, seed=key.seed, use_sampling=sample_path, style_config=style,
                sb_config=solver, prior_weights=prior_weights, endpoint_mode=endpoint_mode, sections=targets,
            ),
            key=bridge_key, prior=prior, vocabularies=vocab, meter_form=form,
            performance=performance, harmony_form=chord_form,
        )
    path = plan.path
    if performance and groove_mode == "autonomous":
        from aimusic.planning.phrases import plan_phrases
        performance = plan_phrases(path, performance, vocab, key)
    diagnostics = plan.diagnostics.transition_diagnostics if section_targets is not None or performance else ()
    arrivals = {row.arrival_time: row for row in diagnostics}
    notes: list[NoteEvent] = []
    lead_phrasing: list[tuple[int, str]] = []
    tick = pulse_offset = 0
    bar_number = 1
    bass_anchor, lead_anchor = 39, 75

    for segment in sections:
        section, meter = segment.name, (segment.numerator, segment.denominator)
        pulse_slots = 8 // segment.denominator
        width = segment.numerator * pulse_slots
        chorus = section in {"Chorus", "Final chorus"}
        odd = meter == (7, 8)
        bridge = meter == (5, 4)

        for bar in range(segment.bars):
            last_bar = section == "Final chorus" and bar == segment.bars - 1
            straight = (0, 2, 4, 6) if odd else (0, 3, 6, 8) if bridge else (0, 3, 4, 6)
            sync = (0, 2, 4, 5) if odd else (0, 3, 6, 9) if bridge else (0, 3, 4, 7)

            def state_at(slot: int) -> BeatState:
                return path[pulse_offset + slot // pulse_slots]

            def is_syncopated(slot: int) -> bool:
                return vocab.grooves.token_for_id(state_at(slot).groove_id).family == "syncopated"

            def chart_chord_at(slot: int) -> HarmonyChord:
                return harmony[pulse_offset + slot // pulse_slots]

            chord_changes = {slot for slot in range(pulse_slots, width, pulse_slots)
                             if (chart_chord_at(slot - 1) != chart_chord_at(slot) if harmony else
                                 state_at(slot - 1).chord_id != state_at(slot).chord_id)}
            riff = sorted({slot for slot in set(straight + sync)
                           if slot in (sync if is_syncopated(slot) else straight)} | chord_changes)
            varied = odd and rhythm_mode is not None
            if varied:
                syncopated = is_syncopated(4)
                variation = (_conditioned_riff(section, bar, syncopated, arrivals, pulse_offset)
                             if prior_weights.lambda_groove_energy
                             else set(_guitar_variation(section, bar, syncopated)))
                riff = sorted(variation | chord_changes)
            degrees = {}
            if performance and performance.pulses[pulse_offset].riff:
                from aimusic.planning.phrases import riff_notes
                idea = performance.pulses[pulse_offset]
                degrees = riff_notes(idea.riff, idea.transformation, width)
                riff = sorted(set(degrees) | chord_changes)
            responsive = varied and rhythm_mode == "responsive"
            shared_accents = RIFF_ACCENTS | chord_changes
            answer_slot = riff[-1] + 1 if responsive and riff[-1] < width - 1 else None

            def hit(
                track: str, pitch: int, slot: float, length: float, velocity: int, delay: int = 0,
            ) -> None:
                if track in muted:
                    return
                start = tick + round(slot * EIGHTH) + delay
                end = min(tick + width * EIGHTH, start + round(length * EIGHTH))
                notes.append(NoteEvent(start, end, pitch, min(120, max(22, velocity)) / 127, track=track))

            for index, slot in enumerate(riff):
                accent = slot == 0
                group_accent = odd and slot in SEVEN_EIGHT_ACCENTS and not accent
                chord = vocab.chords.token_for_id(state_at(slot).chord_id)
                intervals = CHORD_INTERVALS[chord.quality]
                interval = 0
                if slot not in chord_changes and slot == (4 if odd else 6):
                    interval = intervals[2]
                elif odd and slot not in chord_changes and slot in (5, 6) and bar % 4 != 3:
                    interval = intervals[1]
                if degrees:
                    interval = 0 if slot in chord_changes else intervals[degrees[slot]]
                space = (riff[index + 1] if index + 1 < len(riff) else width) - slot
                pitch_class = chord.root_pc + interval
                bass_anchor = _closest(pitch_class, bass_anchor, 28, 48)
                bass_velocity = (104 if accent else 96 if group_accent else 86) + dynamics.randint(-3, 3)
                if not responsive or slot in shared_accents:
                    hit("bass", bass_anchor, slot, min(space, 1.32 if accent else .72), bass_velocity)
                    hit("drums", 36, slot, .28, 112 if accent else 102 if group_accent else 90)
                guitar = _closest(pitch_class, 52, 43, 63)
                hit("guitar", guitar, slot, min(space, 1.50 if accent else .69),
                    101 if accent else 94 if group_accent else 86)
                if accent or (chorus and slot == 4):
                    fifth = _closest(chord.root_pc + intervals[2], guitar + 7, guitar + 1, guitar + 12)
                    hit("guitar", fifth, slot, min(space, 1.36 if accent else .68), 89)

            if answer_slot is not None:
                # Answer the guitar's last accent in the 3-eighth group if it leaves space.
                phrase_end = bar % 4 == 3
                chord = vocab.chords.token_for_id(state_at(answer_slot).chord_id)
                interval = 7 if phrase_end else 0
                pitch = _closest(chord.root_pc + interval, bass_anchor + 9, 35, 55)
                hit("bass", pitch, answer_slot, .78, 82 if phrase_end else 73)
                hit("drums", 47 if phrase_end else 36, answer_slot, .31, 89 if phrase_end else 80)
            backbeat = (2, 5) if odd else (2, 7) if bridge else (2, 6)
            if responsive and 5 in riff:
                backbeat = (2, 6)
            for slot in backbeat:
                hit("drums", 38, slot, .32, 110, delay=5)
            pulse = performance.pulses[pulse_offset] if performance else None
            for slot in range(width):
                if slot % 2 == 1 and section == "Intro" and bar < 2:
                    continue
                ride = pulse.energy >= .7 if pulse else chorus
                cymbal = 51 if ride else 46 if slot == width - 1 else 42
                cymbal_velocity = (73 if slot % 2 == 0 else 56) + dynamics.randint(-4, 4)
                if responsive and slot in RIFF_ACCENTS:
                    cymbal_velocity += 10
                hit("drums", cymbal, slot, .28, cymbal_velocity)
            if bar == 0 or last_bar:
                hit("drums", 49, 0, 1.5, 92)
            if performance:
                end = performance.pulses[pulse_offset + segment.numerator - 1]
                fill = end.ending or (end.energy >= .75 and state_at(width - 1).boundary_lvl >= 2)
            else:
                fill = bar % 4 == 3
            if fill and not last_bar:
                if answer_slot != width - 2:
                    hit("drums", 47, width - 2, .33, 79)
                hit("drums", 45, width - 1, .33, 94, delay=18)

            organ_slots: tuple[int, ...]
            if chorus or bridge:
                organ_slots = (0, 4) if chorus else (0, 6)
            elif section == "Intro" and bar < 2:
                organ_slots = ()
            else:
                organ_slots = (1,)
            attacks = sorted(set(organ_slots) | chord_changes) if organ_slots else []
            for index, slot in enumerate(attacks):
                chord = vocab.chords.token_for_id(state_at(slot).chord_id)
                intervals = chart_chord_at(slot).intervals if harmony else CHORD_INTERVALS[chord.quality]
                voicing = sorted({_closest(chord.root_pc + interval, 64, 56, 75)
                                  for interval in intervals})
                space = (attacks[index + 1] if index + 1 < len(attacks) else width) - slot
                for voice, pitch in enumerate(voicing):
                    hit("comping", pitch, slot, min(space, 3.4 if chorus or bridge else 1.35),
                        78 - voice * 3, delay=4)

            lead_pattern: tuple[tuple[int, float], ...]
            if section == "Intro" and bar < 3:
                lead_pattern = ()
            elif last_bar:
                lead_pattern = ((0, 2), (3, 1), (4, 3.6))
            elif odd:
                lead_pattern = ((1, .85), (2, 1.55), (4, .7), (5, 1.5))
            elif bridge:
                lead_pattern = ((0, 2.6), (3, 1.4), (5, .85), (6, 2.7))
            else:
                lead_pattern = ((0, 2.5), (3, 1.6), (5, .8), (6, 1.7))
            for index, (slot, duration) in enumerate(lead_pattern):
                state = state_at(slot)
                if vocab.heads.token_for_id(state.head_id).label == "rest":
                    continue
                arc = 76 if chorus or bridge else 72
                pc = (chart_chord_at(slot).lead_pitch_class(state, vocab) if harmony
                      else head_pitch_class(state, vocab, 12))
                pitch = _closest(pc, arc if index == 0 and bar % 4 == 0 else lead_anchor, 66, 88)
                # Preserve the shared dynamics stream so switching the lead leaves the backing identical.
                velocity = (94 if index == 0 else 84) + dynamics.randint(-4, 4)
                if not motif_lead and not performance:
                    hit("lead", pitch, slot, duration, velocity)
                lead_anchor = pitch
            if performance and tension_phrasing:
                lead_phrasing.append((bar_number, performance.pulses[pulse_offset].phrasing))
            if motif_lead and not performance:
                motif = _lead_motif(section, bar, riff, last_bar)
                if odd and prior_weights.lambda_target_tension:
                    motif = _conditioned_lead_answer(motif, riff, arrivals, pulse_offset)
                timing: tuple[tuple[float, float, int], ...] = tuple(
                    (slot, duration, 90 if index == 0 else 81)
                    for index, (slot, duration, _, _) in enumerate(motif)
                )
                if tension_phrasing and motif and not last_bar:
                    variant = _lead_phrase_variant(arrivals, pulse_offset, segment.numerator)
                    timing = _phrase_timing(motif, variant, riff, width, odd)
                    lead_phrasing.append((bar_number, variant))
                for (slot, _, contour, chord_tone), (onset, duration, velocity) in zip(motif, timing, strict=True):
                    lead_chord = chart_chord_at(slot)
                    chord_pcs = {(lead_chord.root_pc + interval) % 12 for interval in lead_chord.intervals}
                    # E minor pentatonic between accented chord tones.
                    pcs = chord_pcs if chord_tone else {4, 7, 9, 11, 2}
                    head = lead_chord.lead_pitch_class(state_at(slot), vocab)
                    pitch = min(
                        (note for note in range(64, 77) if note % 12 in pcs),
                        key=lambda note: (abs(note - contour), note % 12 != head, note),
                    )
                    hit("lead", pitch, onset, duration, velocity)
            tick += width * EIGHTH
            pulse_offset += meter[0]
            bar_number += 1

    score = Score(tuple(sorted(notes, key=lambda note: (note.ton, note.track, note.h))),
                  TICKS, tempo_bpm, sections)
    report = rhythm_report = comping_report = None
    if performance:
        score = realize_performance(score, path, vocab, performance, harmony)
        if joint_rhythm:
            score, rhythm_report = plan_joint_rhythm(
                score, path, vocab, performance, harmony, key, groove_mode=groove_mode,
                fill_mode=fill_mode)
        if bridge_comping:
            from aimusic.planning.bridge_comping import bridge_comping as plan_keys
            score, comping_report = plan_keys(
                score, path, vocab, performance, harmony, key,
                groove_plan=(rhythm_report or {}).get("groove_plan"))
    # Apply timing once after comping, so drift never changes voicings or groove choices.
    human_report = None
    if amount:
        from aimusic.drum_humanizer import humanize_drums
        fills = rhythm_report.get("fill_plan") if rhythm_report else None
        windows = () if not fills else tuple(fills["windows"])
        if fills:
            # The fill planner ran at zero strength. Report only the actual final pass.
            fills.pop("humanize", None)
            fills.pop("fill_touch", None)
        score, human_report = humanize_drums(score, key, amount, progressive_rock=True, windows=windows)
    if performance:
        report = audit_performance(score, path, vocab, performance, harmony)
    return ProgressiveRockResult(
        score, path, plan, vocab, tuple(chord.label for chord in harmony), diagnostics,
        tuple(lead_phrasing), report, rhythm_report, comping_report, harmonic_plan, human_report,
    )
