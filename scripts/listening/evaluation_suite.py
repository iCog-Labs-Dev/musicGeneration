"""Generate the reviewer suite against the current musicGeneration checkout."""
import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path
from random import Random

import mido
from aimusic.core.config import EDOConfig, SBConfig, StyleConfig
from aimusic.core.core_types import BeatState, Edge, EndpointDistribution, Layer, NoteEvent, Score, ScoreSection
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import build_default_vocabularies
from aimusic.fusion_prog import fusion_track_mix
from aimusic.fusion_drums import contour_fusion_drums
from aimusic.harmony import HARMONY_CHARTS, harmony_pulses
from aimusic.planning.graph import GraphDiagnostics, SparseGraph
from aimusic.planning.sb import build_sb_problem, sample_bridge_path, solve_sb
from aimusic.progressive_rock import MIX
from aimusic.render import render_midi
from aimusic.scoring.priors import NullPrior, PriorQuery, PriorContext, calculate_transition_log_weights
from aimusic.scoring.projected_prior import ProjectedCountPrior
from aimusic.scoring.gttm_features import TransitionWindow
from aimusic.theory.edo import EDO
from .evaluation_genres import PROG_CHARTS, prog_harmony, fusion_drum_form

OUT = Path('outputs/listening-evaluation').resolve()
PRIOR_DIR = OUT / 'prior-on' / 'trained-bundle'
METERS = ('3/4', '4/4', '5/4', '6/4', '7/4', '7/8')
FORMS = tuple((m,) for m in METERS) + (('7/8', '4/4', '5/4', '7/8', '4/4', '5/4'),)
BPM = 100
TPQ = 480


@lru_cache(maxsize=1)
def trained_prior():
    from aimusic.ml.bundle import load_vocabularies_json
    from aimusic.ml.inference import load_trained_neural_prior

    _, _, trained_vocab = load_vocabularies_json(PRIOR_DIR / 'vocabularies.json')
    return load_trained_neural_prior(str(PRIOR_DIR)), trained_vocab


def bridge(bars, chords, vocab, edo, seed, prior):
    chord_ids = {(c.root_pc, c.quality): c.id for c in vocab.chords}
    key_id = vocab.chords.token_for_id(chord_ids[chords[0].bridge_chord_in(edo)]).root_pc
    key_id = next(k.id for k in vocab.keys if k.root_pc == key_id)
    hold, change = (vocab.roles.token_for_label(x).id for x in ('hold', 'change'))
    heads = [vocab.heads.token_for_label(x).id for x in ('root', 'third', 'fifth')]
    grooves = [vocab.grooves.token_for_label(x).id for x in ('straight_8ths', 'syncopated_8ths')]
    layers = []
    old = None
    for meter, _, section_start in bars:
        token = vocab.meters.token_for_label(meter)
        for pulse in range(token.beats_per_bar):
            i = len(layers)
            chord_id = chord_ids[chords[i].bridge_chord_in(edo)]
            lvl = 3 if section_start and pulse == 0 else int(pulse in token.strong_beats)
            states = tuple(BeatState(token.id,pulse,lvl,key_id,chord_id,change if chord_id != old else hold,h,g)
                           for g in grooves for h in heads)
            layers.append(Layer(i, states if i else states[:1]))
            old = chord_id
    terminal = layers[-1].states[0]
    layers.append(Layer(len(layers), (terminal,)))
    queries, windows = [], []
    for i, (left, right) in enumerate(zip(layers, layers[1:])):
        continuation = layers[i+2].states[0] if i+2 < len(layers) else None
        for a in left.states:
            context = PriorContext(history=(a,), future_hints=(terminal,))
            for b in right.states:
                if b.beat_in_bar and i < len(layers)-2 and a.groove_id != b.groove_id:
                    continue
                queries.append(PriorQuery(a,b,i,context))
                windows.append(TransitionWindow(left_state=a,right_state=continuation))
    scores = calculate_transition_log_weights(queries, prior=prior, windows=windows, edo=edo,
                                               vocabularies=vocab, meters=vocab.meters.id_map)
    edges = [[] for _ in layers[:-1]]
    for q, weight in zip(queries,scores):
        edges[q.time_index].append(Edge(q.time_index,q.prev_state,q.next_state,weight))
    graph = SparseGraph(tuple(layers),tuple(map(tuple,edges)),GraphDiagnostics(tuple(len(l.states) for l in layers),()))
    problem = build_sb_problem(graph,EndpointDistribution(layers[0],(1.0,)),EndpointDistribution(layers[-1],(1.0,)),
                               SBConfig(horizon_t=len(layers)-1))
    sol = solve_sb(problem).require_converged()
    result,_ = sample_bridge_path(sol.to_bridge(),RNGKey(seed))
    return result.path, sol.trace.iterations


def generate(task, *, min_quarter_notes=208):
    genre, edo, chart, index, section_meters, prior_on = task
    run = run_id(task)
    seed = 4200 + index
    rng = Random(seed)
    length = len(section_meters)
    bar_counts = [4]*length if length > 1 else [0]
    def quarter(m):
        n,d = map(int,m.split('/'))
        return n*4/d
    while sum(quarter(m)*n for m,n in zip(section_meters,bar_counts)) < min_quarter_notes:
        slot = min(range(length),key=lambda i:bar_counts[i])
        bar_counts[slot] += 1
    sections = tuple(ScoreSection(f'Section {i+1} ({meter})',*map(int,meter.split('/')),count)
                     for i,(meter,count) in enumerate(zip(section_meters,bar_counts)))
    bars = [(meter, j, j==0) for meter,count in zip(section_meters,bar_counts) for j in range(count)]
    vocab = build_default_vocabularies(StyleConfig(allowed_meters=tuple(dict.fromkeys(section_meters)),
                         groove_families=('straight','syncopated')),edo=edo)
    rock = genre == 'Progressive rock'
    widths = [int(m.split('/')[0]) for m,_,_ in bars]
    chords = prog_harmony(chart,widths) if rock else harmony_pulses(chart,widths)
    prior = ProjectedCountPrior(trained_prior()[0], vocab, trained_prior()[1]) if prior_on else NullPrior()
    path, iterations = bridge(bars,chords,vocab,edo,seed,prior)
    scale = lambda n: round(n*edo/12)
    def pitch(pc, center):
        anchor = scale(center)
        return anchor + ((pc-anchor+edo//2)%edo-edo//2)
    notes, tick, offset = [],0,0
    for bar,(meter,_,first) in enumerate(bars):
        num,den = map(int,meter.split('/'))
        unit = TPQ*4//den
        for pulse in range(num):
            state, chord = path[offset+pulse],chords[offset+pulse]
            sync = vocab.grooves.token_for_id(state.groove_id).family == 'syncopated'
            root = chord.bridge_chord_in(edo)[0]
            new_chord = offset+pulse == 0 or chords[offset+pulse-1] != chord
            start = tick+pulse*unit
            strong = pulse in ((0,2,4) if meter=='7/8' else (0,(num+1)//2))
            def hit(track,n,phase,span,velocity):
                when = start+round(unit*phase)
                end = min(start+unit,when+round(unit*span))
                notes.append(NoteEvent(when,end,n,min(120,max(24,velocity))/127,track=track))
            kick = strong or new_chord or (sync and pulse%2==1)
            if kick:
                phase = .5 if sync and not (strong or new_chord) else 0
                hit('drums',36,phase,.18,102 if strong else 83)
                hit('bass',pitch(root if new_chord or strong else root+scale(chord.fifth),39),phase,.46,96)
                if rock:
                    hit('guitar',pitch(root,52),phase,.42,99 if strong else 82)
                    if strong:
                        hit('guitar',pitch(root+scale(chord.fifth),59),phase,.40,83)
            if pulse in {1,num-1}:
                hit('drums',38,.02,.22,103)
            for phase in (0,.5) if den==4 else (0,):
                hit('drums',51 if rock and bar%16>=8 else 42,phase,.19,75 if phase==0 else 55)
            if first and pulse==0:
                hit('drums',49,0,.65,85)
            if bar%4==3 and pulse==num-1:
                hit('drums',45,.55,.27,87)
            if new_chord or (rock and strong) or (not rock and pulse%2==(1 if sync else 0)):
                for i,pc in enumerate(dict.fromkeys((root+scale(n))%edo for n in chord.intervals)):
                    hit('comping',pitch(pc,62),0 if new_chord or rock else .48,.40,83-i*4)
            if pulse in {0,(num+1)//2,num-1} and (bar%4!=3 or pulse==0):
                if rock:
                    head = vocab.heads.token_for_id(state.head_id).label
                    interval = {'root':0,'third':chord.intervals[1],'fifth':chord.fifth}[head]
                    pc = root+scale(interval)
                else:
                    pc = chord.lead_pitch_class(state,vocab,edo)
                hit('lead',pitch(pc,75 if bar%8>=4 else 71),.17 if pulse and sync else 0,.67,89+rng.randint(-4,4))
        tick += num*unit
        offset += num
    score = Score(tuple(sorted(notes,key=lambda n:(n.ton,n.track,n.h))),TPQ,BPM,sections)
    if not rock:
        key = RNGKey(seed)
        score = (contour_fusion_drums(score,path[:-1],vocab,key=key,edo=edo) if section_meters==('4/4',)
                 else fusion_drum_form(score,bars,chords,path,vocab,key,edo))
    mix = MIX if rock else {k:replace(v,program_changes=(),expression=())
                           for k,v in fusion_track_mix(len(bars)).items()}
    dest = OUT/'prior-on' if prior_on else OUT
    midi = dest/'midi'/f'{run}.mid'
    audio = dest/'audio'/f'{run}.mp3'
    render_midi(score,EDO(EDOConfig(n=edo,base_tuning=0)),str(midi),track_instruments=mix)
    loaded = mido.MidiFile(midi)
    assert loaded.length >= 120 and any(m.type=='note_on' and m.velocity for t in loaded.tracks for m in t)
    meters = tuple(dict.fromkeys(f'{m.numerator}/{m.denominator}' for m in loaded.tracks[0] if m.type=='time_signature'))
    assert meters == tuple(dict.fromkeys(section_meters))
    if edo==19:
        assert any(m.type=='pitchwheel' and m.pitch for t in loaded.tracks for m in t)
    with tempfile.TemporaryDirectory() as temp:
        wav = Path(temp)/'review.wav'
        synth = subprocess.run(['timidity','-Ow','-o',str(wav),str(midi)],capture_output=True,text=True,check=True)
        if 'will not be heard' in synth.stdout+synth.stderr:
            raise RuntimeError(synth.stdout+synth.stderr)
        subprocess.run(['lame','--silent','-V','4',str(wav),str(audio)],check=True)
    details = subprocess.check_output(['afinfo',str(audio)],text=True)
    audio_seconds = float(next(line.split()[2] for line in details.splitlines() if 'estimated duration:' in line))
    assert audio_seconds >= 120
    return dict(run=run,genre=genre,edo=edo,chart=chart,seed=seed,bpm=BPM,bars=len(bars),
                form=' / '.join(f'{m} × {n}' for m,n in zip(section_meters,bar_counts)),
                meters='/'.join(meters) if len(meters)==1 else ', '.join(meters), mode='Mixed' if length>1 else meters[0],
                midi_seconds=loaded.length,audio_seconds=audio_seconds,iterations=iterations,
                chart_text=(PROG_CHARTS if rock else HARMONY_CHARTS)[chart],
                midi=str(midi.relative_to(OUT)),audio=str(audio.relative_to(OUT)))


def validate_chord_catalogs(fusion_charts, prog_charts):
    fusion_progressions = {tuple(chart.split()) for chart in fusion_charts.values()}
    prog_progressions = {tuple(chart.split()) for chart in prog_charts.values()}
    if fusion_charts.keys() & prog_charts.keys() or fusion_progressions & prog_progressions:
        raise ValueError('The jazz chord charts are reserved for jazz fusion.')


def configure_paths(output, bundle):
    global OUT, PRIOR_DIR
    OUT, PRIOR_DIR = output, bundle


def matrix_tasks(matrix, prior_on):
    catalogs = (
        ('Jazz fusion', HARMONY_CHARTS, 'tritone-sub-ii-v', 1),
        ('Progressive rock', PROG_CHARTS, 'phrygian-riff', 13),
    )
    for genre, catalog, retained_chart, retained_index in catalogs:
        charts = list(catalog)
        if matrix == 'balanced':
            index = charts.index(retained_chart)
            charts[index], charts[retained_index] = charts[retained_index], charts[index]
        for index, chart in enumerate(charts):
            tunings = (12, 19)
            if matrix == 'balanced':
                tuning = 12 if (index % 2 == 1) == (genre == 'Jazz fusion') else 19
                tunings = (tuning,)
            for edo in tunings:
                yield genre, edo, chart, index + 1, FORMS[index % len(FORMS)], prior_on


def run_id(task):
    genre, edo, _, index, _, _ = task
    prefix = 'JF' if genre == 'Jazz fusion' else 'PR'
    return f'{prefix}-{edo}-{index:02d}'


def main():
    validate_chord_catalogs(HARMONY_CHARTS, PROG_CHARTS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior-on', action='store_true')
    parser.add_argument('--matrix', choices=('full', 'balanced'), default='full')
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--prior-bundle', type=Path)
    parser.add_argument('--edo', type=int, choices=(12, 19))
    parser.add_argument('--run-id', action='append', help='Limit rendering to one or more run IDs')
    parser.add_argument('--vst3-dir', type=Path, help='Directory containing jazz-fusion.json and progressive-rock.json')
    args = parser.parse_args()
    output = args.out.resolve()
    bundle = args.prior_bundle or output / 'prior-on' / 'trained-bundle'
    if args.prior_on and not (bundle / 'manifest.json').is_file():
        parser.error(f'Prior bundle not found at {bundle}; supply --prior-bundle.')
    configure_paths(output, bundle.resolve())
    tasks = [
        task for task in matrix_tasks(args.matrix, args.prior_on)
        if (args.edo is None or args.edo == task[1])
        and (args.run_id is None or run_id(task) in args.run_id)
    ]
    if not tasks or (args.run_id and set(args.run_id) != {run_id(task) for task in tasks}):
        parser.error('Selected run IDs must exist in the chosen matrix and EDO.')
    dest = output / 'prior-on' if args.prior_on else output
    for name in ('audio', 'midi'):
        (dest / name).mkdir(parents=True, exist_ok=True)
    runs_file = dest / 'runs.json'
    generate_run = partial(generate, min_quarter_notes=304 if args.matrix == 'balanced' else 208)
    with ProcessPoolExecutor(
        max_workers=min(len(tasks), 4 if args.prior_on else 6),
        initializer=configure_paths,
        initargs=(OUT, PRIOR_DIR),
    ) as pool:
        runs = []
        for row in pool.map(generate_run, tasks):
            runs.append(row)
            print(row['run'], round(row['audio_seconds'], 1), flush=True)
    runs_file.write_text(json.dumps(runs, indent=2) + '\n')
    if args.vst3_dir:
        for row in runs:
            genre = row['genre'].lower().replace(' ', '-')
            preview = dest / 'audio-vst3' / f"{row['run']}.mp3"
            subprocess.run([
                sys.executable, '-m', 'aimusic.audio.vst3_preview',
                str(output / row['midi']), str(args.vst3_dir / f'{genre}.json'),
                str(preview), '--reference', str(output / row['audio']),
            ], check=True)
            row['vst3_audio'] = str(preview.relative_to(output))
        runs_file.write_text(json.dumps(runs, indent=2) + '\n')


if __name__ == '__main__':
    main()
