# Groove annotation experiment · seed 73

Both presets use 12-EDO, 120 BPM, the trained factorized count prior, 96 proposals and 8 retained neighbors. Fusion uses the 5/4 development chart and drum humanization 0.85. Progressive rock uses the mixed-meter E minor chart and 0.60. Each comparison holds method, seed, chart, meter map, instrument assignments and humanization constant. The archive pairs multitrack MIDI files. Playback sounds depend on the player.

## Realized variety

Each cell compares the previous generation with the new one. A family change moves between straight and syncopated. Grid counts measure distinct combinations of bass, kick, snare and cymbal onsets rounded to sixteenths. Distance is the mean Jaccard distance between consecutive grids of the same bar length. As in the previous benchmark the ending bar is excluded from grid statistics. Entropy measures the spread of planned groove labels in bits. Greater variety alone does not establish a listening preference.

| Run | Label changes | Family changes | Syncopated pulses | Entropy | Pattern changes | Grids | Distance | Motifs | Comp rhythms |
|---|---|---|---|---|---|---|---|---|---|
| Fusion A | 14 → 9 | 7 → 1 | 14 → 5 | 1.1849 → 0.3546 | 13 → 11 | 36 → 42 | 0.22977 → 0.26411 | 5 → 5 | 8 → 8 |
| Fusion B | 13 → 11 | 8 → 2 | 20 → 3 | 1.2057 → 0.28 | 11 → 11 | 41 → 43 | 0.24839 → 0.2645 | 4 → 5 | 8 → 8 |
| Prog A | 11 → 31 | 6 → 1 | 14 → 7 | 0.5672 → 0.4199 | 20 → 15 | 75 → 73 | 0.24024 → 0.24367 | 4 → 4 | 6 → 6 |
| Prog B | 12 → 37 | 5 → 3 | 11 → 4 | 0.7111 → 0.422 | 18 → 15 | 70 → 73 | 0.24336 → 0.23702 | 4 → 3 | 6 → 6 |

## Top-eight recall

Fixed probes rescore identical eligible pools from the earlier benchmark with the log-probability difference between groove tables. Live probes use the newly sampled paths. Each compares the bounded selection with the eight highest exhaustive scores at that source, before and after local groove reservation. These are first-pass decisions, excluding forced endpoints and Method B midpoints. Graph-wide pruning and listening quality are separate questions.

### Before groove reservation

| Run | Probes | Fixed old | Fixed retrained | Live retrained | Live regret | Live diversity |
|---|---|---|---|---|---|---|
| Fusion A | 359 | 99.930% | 99.930% | 100.000% | 0.0 | 0.393951 |
| Fusion B | 358 | 100.000% | 100.000% | 100.000% | 0.0 | 0.393117 |
| Prog A | 783 | 100.000% | 100.000% | 100.000% | 0.0 | 0.394481 |
| Prog B | 782 | 100.000% | 100.000% | 100.000% | 0.0 | 0.392537 |
| Fusion | 717 | 99.965% | 99.965% | 100.000% | 0.0 | 0.393535 |
| Prog | 1565 | 100.000% | 100.000% | 100.000% | 0.0 | 0.39351 |
| Combined | 2282 | 99.989% | 99.989% | 100.000% | 0.0 | 0.393518 |

### After groove reservation

| Run | Probes | Fixed old | Fixed retrained | Live retrained | Live regret | Live diversity |
|---|---|---|---|---|---|---|
| Fusion A | 359 | 91.469% | 92.897% | 91.957% | 0.133143 | 0.396916 |
| Fusion B | 358 | 91.760% | 92.528% | 92.074% | 0.134623 | 0.396149 |
| Prog A | 783 | 90.773% | 91.635% | 91.283% | 0.166149 | 0.399088 |
| Prog B | 782 | 90.537% | 91.464% | 91.129% | 0.167376 | 0.39757 |
| Fusion | 717 | 91.614% | 92.713% | 92.015% | 0.133882 | 0.396533 |
| Prog | 1565 | 90.655% | 91.549% | 91.206% | 0.166763 | 0.39833 |
| Combined | 2282 | 90.956% | 91.915% | 91.460% | 0.156432 | 0.397765 |

Live post-reservation recall on downbeats was 86.414% and on chord changes was 87.800%. Regret is the mean top-eight score loss. Diversity is the average fraction of differing boundary, key, role, head and groove fields between pairs of retained candidates.

## Training and controls

Both models use the same mixed MIDI corpus with preset-specific meter vocabularies. Of 300 files, Rainbow Blues and Solsbury Hill were rejected by the MIDI parser. The new annotator uses peak channel-10 velocity per sixteenth. A weak attack of at least 55 and at least 12 velocity units above its anchor indicates syncopation. The 7/8 meter uses 2+2+3 grouping. Empty windows default to straight eighths. These are heuristics, without hand-labeled validation. Meter and groove remain separate transition tables.

Fusion yielded 136,610 transitions versus 136,555 in the legacy checkpoint. We used only the retrained groove table with the seven original non-groove tables for the controlled run. Prog yielded 125,577 transitions including 2,846 within 7/8. All non-groove tables matched exactly. The new groove tables have 19,900 and 18,697 syncopated sixteenth destinations respectively, up from zero in both. Original defaults were left in place.

### Where syncopated sixteenths disappear

| Run | Straight sources | Sync 8 eligible | Sync 16 eligible |
|---|---|---|---|
| Fusion A | 354 | 141 | 0 |
| Fusion B | 355 | 141 | 0 |
| Prog A | 776 | 344 | 0 |
| Prog B | 778 | 344 | 0 |

Eligibility here means at least one candidate of the given label survived legality and finite-score checks in the exhaustive local generator. In aimusic/planning/candidates.py, propose_groove_ids includes only the first groove from a different family by default. This makes the eighth-note label the gateway into syncopation. The planner can offer both subdivisions once it is already in that family. The recall reference uses this same generator, so high recall can coexist with incomplete vocabulary coverage. The next controlled experiment should offer both subdivisions at legal family changes, then remeasure recall against that expanded reference at 96 proposals.

| Run | Version | Straight 8 | Straight 16 | Sync 8 | Sync 16 |
|---|---|---|---|---|---|
| Fusion A | Previous | 197 | 149 | 14 | 0 |
| Fusion A | Retrained | 340 | 15 | 5 | 0 |
| Fusion B | Previous | 215 | 125 | 20 | 0 |
| Fusion B | Retrained | 345 | 12 | 3 | 0 |
| Prog A | Previous | 69 | 701 | 12 | 2 |
| Prog A | Retrained | 726 | 51 | 0 | 7 |
| Prog B | Previous | 114 | 659 | 9 | 2 |
| Prog B | Retrained | 724 | 56 | 2 | 2 |
