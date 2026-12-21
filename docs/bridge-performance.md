# Bridge performance in fusion and progressive rock

Both genres use Method A by default. Method B joins two solves. Both methods choose the structural path,
lead entrances, rests, local note counts and short motifs. The arranger voices
the backing, chooses octaves, applies the pocket and plays the selected cells.
The chart and meter map remain constraints when supplied.

## Reproduce a comparison

Run these from the repository root. Local genre prior settings apply as usual.
Use a separate output directory and add `--no-bridge-performance` for a legacy
control. The graph changes, so even with a fixed seed the backing can change.

```sh
python -m aimusic.app.cli generate --arrangement fusion-prog --fusion-finale \
  --meter 5/4 --fusion-groove-detail --sample-path --seed 73 --no-rough-mix --out outputs/fusion

python -m aimusic.app.cli generate --arrangement progressive-rock --harmony prog-e-minor \
  --prog-rhythm responsive --prog-motif-lead --seed 73 --no-rough-mix --out outputs/prog
```

## What is planned

1. The existing proposal stage and GTTM and prior scores operate on the eight
   structural tokens. No retraining or vocabulary migration is required.
2. Before endpoint feasibility checks, each retained interior candidate gets
   up to three alternatives. These are silence, an anchor and a context-compatible
   ornament. A structural rest or excluded pulse permits only silence. Opening
   and terminal marginals are left to the existing endpoint policy. The first
   pulse uses the opening head or silence. The terminal state is unsounded.
3. The expanded edge receives the original log weight plus a performance term
   for attack likelihood, accent, articulation and motif continuity. The
   prior has no learned motif logits. The preferences and interval shapes here
   are authored. Structural K and D limits apply before expansion, so memory
   and solve time can increase. Each retained structural edge can expand to
   nine edges.
4. Each sounding cell starts on its chart-aware melodic head. Subsequent
   intervals are relative to that head, in semitones scaled to the chosen EDO.
   Every cell fits within one native pulse. Successive cells form phrases.
   An anchor may be silent when the solver chooses space. The exported
   structural head still records the pitch candidate for that pulse.

| Genre | Alternative | Fractional pulse onsets | Intervals |
|---|---|---|---|
| Fusion | Scoop | 0, 3/4 | 0, −2 |
| Fusion | Fourths | 0, 1/4, 1/2 | 0, 5, 10 |
| Fusion | Enclosure | 0, 1/3, 2/3 | 0, 1, −1 |
| Prog | Pedal | 0, 1/2 | 0, 7 |
| Prog | Answer | 0, 1/2 | 0, −5 |
| Prog | Sequence | 0, 1/2, 3/4 | 0, 3, 7 |

## Controls and limits

- `--lead-density` in [0, 1] steers attack likelihood. Zero mutes the lead.
  It does not guarantee an exact count. Use sampling to hear alternatives.
- A fusion lead form supplies eligible windows and hard ceilings. Activity,
  phrase length and minimum gaps restrict the eligible bars. Note and sounding
  ceilings are divided across pulses before solving. The bridge can leave
  eligible pulses silent. No post-solve thinning is needed.
- Section timing uses quarter notes in fusion and native meter pulses in prog.
  `--sections-file` can supply tension, groove energy and density targets.
  A section density replaces the global preference within eligible pulses.
  Default curves follow the preset sections. Energy affects ensemble dynamics,
  kit choice within the drum track and fills. Tension affects lead register,
  articulation and the relative weight of ornaments.
- `--lambda-target-tension` and `--lambda-groove-energy` weight the existing
  structural penalties independently. Zeroing them preserves the performance
  preferences. `--prog-motif-lead` adds the original riff-answer timing as a
  preference. The selected head and silence decisions take precedence.
- Explicit pentatonic and scale demonstrations, the exact-count
  `--fusion-lead-note-target` experiment and separate per-section solves
  retain their earlier paths. `--melodic-rules` invokes a separate fragment
  solver and can override the planned lead. The audit reports that divergence.
  The existing EDO limits of each preset still apply.

## Reading a run

Run `python -m aimusic.app.cli inspect path/to/manifest.json` for the totals.
Look under `config.performance` in the manifest. Compare planned and actual
attacks, matched sounding heads, preserved rests, exact pulses and extra attacks.
The pulse records identify the motif, target pitch class, section, tension,
energy, density, groove, drum activity and backing root attacks. An exact pulse
has the planned lead pitches and onsets without spill across its boundaries.
A missing bass root can be deliberate. The audit does not test whether every
voicing is desirable, or how an audio instrument actually sounds.

The transition diagnostics expose `performance_contribution` when nonzero.
The value is additive in log space and included in decomposition checks.
The audit compares the final symbolic score before MIDI quantization and audio.

## Joint bass and drums

Both commands above enable the conditional bass and drum bridge by default.
Use `--no-joint-rhythm` for the arranger control. Explicit locking or disabling
the performance bridge turns off automatic joint rhythm. Use the same seed,
sampling mode, prior bundle, form, instrument profile and chart. Explicitly
locked bass and kick modes and legacy performance overrides are incompatible.

The primary bridge runs once per generation. The rhythm solver keeps its path
and the realized lead, guitar and comping fixed. It scores paired bass and
kit candidates per bar, with metric anchors, chord changes, lead occupancy,
guitar attacks, cadence roles, groove and section targets. Successive pairs
receive continuity and repetition terms. A dedicated RNG stream samples the
path toward a closing resolution. The existing trained prior contributes
through the frozen structure. It has no new bass or drum output head.

`config.joint_rhythm.bars` records the selected figures, zero-based sixteenth
slots and shared attacks before applying the pocket delay. The renderer
determines register, articulation, kit voices and dynamics. The lead audit
and drum activity measurements use the finished score.

## Keyboard voicings and comping

Run either example above without extra flags for A. For B add
`--bridge-comping` and select a different output directory. Both versions
keep the joint rhythm bridge. This option requires bridge performance.
A muted keyboard stays muted. The original opening bars of keyboard silence
are preserved.

The keyboard solver conditions on the completed structural and rhythm paths.
It splits at bar lines and within-bar chord changes. Each layer combines a
set of voiced chords with possible attack patterns. Fusion offers shells,
inversions, extended voicings and upper structures. Prog offers open fifths,
power chords, inversions and spread voicings. Only pitches from the supplied
chart are used for keyboard notes. The last layer lands on a sustained chord.

Candidate scores use the register and duration of overlapping lead notes,
bass and kick placement, guitar attacks, energy and tension. Transition scores
favor smooth voice leading and penalize exact repeats. These are authored
preferences. The trained prior still scores the upstream structural states.
A separate random stream keeps the other parts unchanged.

See `config.bridge_comping.spans` in the run manifest for the chosen pitches,
rhythm names and attack pairs. Each pair gives the offset and length in
sixteenths from the indicated zero-based native pulse. The score adds a
four-tick keyboard delay and a short roll on the final chord.

## Autonomous harmony

Use `--harmony-mode autonomous` with either genre performance bridge. The
default `fixed` preserves the existing chart behavior, including the existing
fallback when no chart is supplied. For an A/B, run the commands above twice
with separate output directories. Keep the chart preset, prior, form, tempo,
instruments and seed identical and add the autonomous flag only to B.
`--fusion-finale` and `--harmony prog-e-minor` still select their usual
arrangement settings, but B replaces the chart itself. Other named charts,
independent section solves and specialist melody overrides are rejected.
Without a supplied length or form, autonomous fusion runs for 16 bars.

The bar-level Schrödinger bridge in `aimusic/planning/harmonic_form.py`
chooses a sequence of complete progression cells before Method A runs.
Fusion includes ii–V–I in C and E-flat, I–IV–V, a secondary dominant
turnaround, backdoor and tritone substitutions, and Dorian and Lydian
dominant vamps. Prog uses a separate E-minor-centered library including
power chords, modal riffs, relative major and a minor dominant cadence.
Cells usually last four or eight bars. Shorter or uneven sections permit
other lengths up to eight bars so a cell never crosses a section boundary.
The last bar is reserved for Cmaj9#11 in fusion or Em in prog.

The bridge compares authored chord tensions against the mean section
target for each bar. Energy favors changes at high values and holds at low
values. The transition score rewards descending fifths and semitone motion,
and penalizes repeated families, unchanged chords at phrase joins and
unresolved dominants. Each branch subtracts the log of its option count
to compensate for the greater number of paths through short phrases.
Sampling uses the dedicated `harmonic.form` seed stream. Every bar's chord
is expanded to its native meter pulses and constrains Method A, including
the existing trained prior. No progression model is trained here. Changing
the chart can change the downstream lead, riff and rhythm decisions.

Read `config.harmonic_plan.phrases` in the manifest for the one-based start
bar, span, section, progression family, local tonic and per-bar chord symbols.
The structural chord timeline reports the realized chart in quarter-note
time. A local tonic labels the selected cell and does not force a key token.

## Groove-led ensemble

Add `--ensemble-groove` to both sides of a chart comparison. This opts into
bridge comping and favors voicings with up to two quiet sustained lower
voices. The remaining voices still articulate the selected syncopated hits.
Sustains end inside the chord span, omit pitches within a semitone of the
sounding lead, and leave the rolled final resolution intact. Look for
`config.ensemble_groove` and `config.bridge_comping.spans[].sustained`
in the manifest. Pitches use the score's EDO.

In prog, the performance bridge gets two response windows in each of the
first three bars of a four-bar group. These fall on pulses 2 and 6 in 7/8
and beats 2 and 4 in quarter-note meters, counting from 1. The first can
carry a two-note motif and the second a single note. The fourth bar leaves
the riff clear. The cycle restarts at each section. Existing mutes remain
in force and the bridge can choose more rests.

Fusion keeps the supplied lead form. For a hook-led arrangement, pass
`--fusion-lead-form` with recurring short active sections and gaps. When
joint rhythm is enabled, fusion also uses the funk backbeat in this mode.

The funk kit keeps closed hi-hat eighths through fills and a full snare
on beats 2 and 4 in 4/4 and 5/4. Kick and bass share beats 1 and 3 plus
chord changes. The joint bridge chooses syncopations around those anchors.
In 5/4 the fifth beat carries a kick pickup. A dedicated final chord keeps
only the kick and crash. The manifest records `config.joint_rhythm.funk`
and the chosen bass and kick slots, indexed in sixteenths from zero.

### Fusion melody over the groove

With `--ensemble-groove` and no explicit lead form, the fusion performance
bridge works across the groove without dedicated solo sections. With
`--fusion-finale`, the default is 80 groove bars and one tonic hit.
`--beats` sets the total length including that hit. For example, use
`--beats 612 --meter 4/4` for 152 groove bars and one closing bar.

The independent `fusion.flow` seed stream proposes one- or two-bar calls
with variable gaps. A call offers a rising fourth or a descending scoop
followed by a single-note response. The bridge can choose a simpler anchor
or silence at either opportunity. Groove subdivision, energy, chord changes
and lead density influence the choice. At most three lead attacks are
available per bar. Rhythm and keyboard bridges then hear the realized lead.

The lower Rhodes voices come forward first, followed by the upper attacks
and then the synth. The order reverses near the end before the tonic hit.
This uses note velocity, register and rests with the existing instruments.
The rhythm section continues throughout. Explicit `--fusion-lead-form`
schedules retain their own activity, budgets and phrasing.

Inspect `config.fusion_flow` and `config.performance.pulses` for the
offered hook, chosen motif, lead and keyboard levels, and realized attacks.

### Drum humanization

Fusion-prog defaults to 0.85. Other arrangements default to zero.
Use `--drum-humanize 0` for exact grid comparisons. Values through 1 scale both timing and velocity.
The local fusion audio profile uses the Neo Soul kit and Analog Flute
with Aryan Glade layered at −16 dB. The lead gain is +3.26 dB.
The seed determines the performance independently of the bridge RNG.
Use the same seed, form, prior and instruments when comparing settings.

This pass runs after the ensemble is arranged, before score and MIDI export.
It retains the kit pattern, including existing ghost notes and fills. The
kick stays close to the bass, backbeats sit a little later, and the hats
alternate stronger downstrokes with lighter, later returning eighths.
The kit shares small correlated changes in timing and force. Hits stay
within their original bars, including across progressive-rock meter changes.

The manifest keeps the original planned slots in `config.joint_rhythm`.
`config.drum_humanize.voices` reports hit counts, mean and maximum absolute
timing changes in milliseconds and velocity ranges by voice. Performance
pulse counts and peak velocities reflect the rendered score. For isolated
comparisons leave additional audio expressivization disabled.

### Autonomous groove phrases

Add `--groove-mode autonomous` to a fusion or
progressive-rock generation with unlocked rhythm. The default `current`
retains the original joint planner. Autonomous mode requires the performance
and joint rhythm bridges. It also enables two structural planning options
in both genre presets for Methods A and B. The resulting path can affect
the lead and the backing.

* `SBConfig.diverse_grooves` protects the top half of each ranked beam.
  Within the remaining slots, the best candidates for missing families
  take priority, followed by missing subdivisions. This runs at the source
  and layer cuts within the existing limits. Endpoint reserves, section
  constraints and start lineage protections still take precedence.
* `SBConfig.phrase_grooves` keeps the usual GTTM continuity scores inside
  a phrase. At phrase or section downbeats and every four bars, a repeat
  scores 0 and a change scores +1. The meter schedule supplies the arrival
  bar when available. The trained prior and boundary legality still apply.

Both flags default to false for direct solver configurations. Structural
labels describe a preference. A switch need not change the arranged pattern.

The groove solver samples phrases over the realized lead, meter, section
targets and prog riff. It offers 2, 4 and 8 bars with short remainders at
boundaries. Each section or meter change starts a fresh choice. The last
bar retains the original landing. Transition costs use weighted Jaccard
distance across kick, bass, snare and timekeeper grids, with greater
contrast preferred at section entries. Pattern weights are authored.

Fusion uses 4/4 and 5/4. Prog also supports 7/8. Bass and kick slots are
required alongside meter and harmony anchors, and the joint planner adds
variations. Fills can replace the last three snare and timekeeper slots.
See config.joint_rhythm.groove_plan.phrases for the sampled spans and
config.joint_rhythm.bars for bass and kick slots before humanization.
The keyboard bridge can respond to changes in the rhythm tracks.

### Motif and phrase planning

For either genre, `--groove-mode autonomous` also enables a phrase bridge
and the keyboard bridge. This works with both Methods A and B. The default
`current` path keeps the previous performance behavior.

The phrase graph uses a layer per native bar, with a split at an explicit
section entry. A state contains an idea and its remaining length. A new
idea may last two or four bars, with shorter or three-bar spans to fit the
form. Continuation edges hold that idea until its last bar. Section and
meter changes reopen the choice. Entry, energy, tension, syncopation,
cadence and the preceding idea contribute to scoring. Sampling uses the
dedicated `ensemble.phrases` RNG stream.

Each idea combines a named interval and onset cell with a function (call,
answer, build or resolve) and a transformation (repeat, invert, compress,
delay or fragment). Structural rests, the first pitch of an attack and
per-pulse note limits remain binding. For example, a three-note cell under
a two-note cap plays only its first two notes. A phrase can include bars
of silence. The trained prior scores the upstream structural path. The
phrase vocabulary and transition preferences are authored.

Prog ideas also choose a pedal, climb or answer riff. The renderer adapts
its eighth-note positions to the meter, maps degrees onto the current
chord and anchors chart changes. The rhythm planner receives the resulting
guitar attacks. Both keyboard planners use the selected rhythm pattern,
structural syncopation, phrase function and sounding ensemble to score
chord figures and voicings. The final span retains its resolution.

The manifest records phrase starts as zero-based pulses in
`config.performance.phrases`. Compare them with `config.performance.pulses`
for the realized ornaments and audit results, and with
`config.bridge_comping.spans` for the keyboard decisions. The motif label
in `beatstates.jsonl` describes the original structural performance choice
before the phrase transformation.

### Autonomous drum fills and breaks

Add `--fill-mode autonomous` to either genre with joint rhythm enabled.
The default `current` keeps the previous drum track. This option works
with either groove mode. Use `--drum-humanize 0.85` for the Tizita study.

After joint bass and kit selection, a separate seeded bridge chooses
whether to keep each bar or replace its ending. It scores the upcoming
groove and meter, section boundaries, lead activity, energy and tension.
The state remembers the most recent figure and up to three clear bars.
The final landing stays intact. Breaks affect drums only. The shared
figures include pickups, tom runs, linear figures, dropouts and stops.
Fusion adds ghost strokes and sextuplets. Prog adds double kick and
available riff accents. Longer figures span six sixteenths in 7/8 or
eight in 4/4 and 5/4.

Inspect `config.joint_rhythm.fill_plan.windows` for bar numbers, tick
ranges and MIDI pitches (zero means rest). Joint kick slots describe
the underlying groove before replacements. The base groove retains its
original humanizer stream and the insertions use a separate stream.
The base timing report includes replaced strokes. The fill timing report
is under `fill_plan.fill_touch`.

## Method B in both genres

The commands below use the workspace prior bundles when configured. To select an installed
bundle explicitly, add `--prior-bundle PATH`. Check `config.prior_type` for `trained`.
With no configured bundle, the genre planner can run without trained scores.

```sh
python -m aimusic.app.cli generate --method b --arrangement fusion-prog \
  --fusion-finale --meter 5/4 --fusion-groove-detail --beats 40 --sample-path \
  --harmony-mode autonomous --ensemble-groove --groove-mode autonomous \
  --fill-mode autonomous --seed 73 --no-rough-mix --out outputs/fusion-b

python -m aimusic.app.cli generate --method b --arrangement progressive-rock \
  --prog-rhythm responsive --prog-motif-lead --drum-humanize 0.60 --sample-path \
  --harmony-mode autonomous --ensemble-groove --groove-mode autonomous \
  --fill-mode autonomous --seed 73 --no-rough-mix --out outputs/prog-b
```

To hold harmony fixed, replace `--harmony-mode autonomous` with `--harmony major-ii-v-i`
for fusion or `--harmony prog-e-minor` for prog. Use `--no-sample-path` for joint MAP.
A supplied section target file describes the musical sections across both solver legs.
The lead, joint rhythm, fills and comping are realized on the joined timeline.
The shared midpoint carries an anchor or rest. Its incoming transition is scored once.
The final boundary returns to the opening meter without an extra sounding beat.

The default `--endpoint-mode distribution` matches the two outer distributions. A sampled
path may end on a different member of the starting support. Use `--endpoint-mode singleton`
for an exact structural return. Infeasible requests fail with leg diagnostics.

### Timing and drums

The genre midpoint defaults to the internal downbeat closest to half the total playing
time, preferring the earlier bar in a tie. Override it with `--loop-midpoint` in native
pulses from zero. Each 7/8 bar counts seven pulses. The standard prog form takes
174 quarter notes and 244 pulses. Its cut is at bar 24, pulse 131, after 89 quarter notes.
Check `config.loop_midpoint` for the actual pulse, bar, tick and time in seconds.
The solver results and join are under `sb_stats.sections` and `sb_stats.joins`.

Prog drum humanization defaults to zero. Set `--drum-humanize` from 0 to 1 for seeded
timing and velocity changes after comping. The prog profile follows the 2+2+3 eighth
grouping, keeps downbeats and accented kicks anchored, and respects fill windows.
The CLI and composer share this pass. Fusion keeps its existing 0.85 default.
On prog results, use `arrangement.plan.solutions` for both legs. The legacy
`arrangement.solution` property remains available for Method A.
