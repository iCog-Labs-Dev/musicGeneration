# Seed 73 experiments

Start with the [groove retraining report](retrain73/Report.md) and the [eight paired MIDI files](retrain73/midi/). Across the four new paths, the 96-proposal search recovered all eight highest-scoring eligible candidates on average before diversity selection. After reserving groove alternatives, recall was 91.46%. All four runs cleared 90% overall. Downbeats and chord changes fell below that threshold. The planner rarely changed groove families, even after training examples covered all four labels.

## Study sequence

| Study | Evidence |
|---|---|
| Historical requirements review | [Quarterly assessment](q2-audit/Report.md) and 19-EDO export probes |
| Candidate enumeration | [Search experiment](search73/README.md) and [dashboard](search73/Comparison.html) |
| Groove persistence | [Prior, GTTM, endpoint and arranger comparisons](groove-persistence/Groove.html) |
| Phrase continuity | [Groove metrics](groove73/comparison.csv) and [phrase and comping changes](phrase73/results.csv) |
| Proposal budget | [Recall study](recall73/Recall.html) and [reference results](recall73/reference.csv) |
| Groove annotations | [Fixed and live comparisons](retrain73/summary.csv), [MIDI metrics](retrain73/live.csv) and [candidate availability](retrain73/access.csv) |

Open the HTML files locally. The [bridge notes](bridge-performance.md) and [budget decision record](ADR-005-candidate-proposal-budget.md) describe the experimental feature checkout based on 82b8869. Earlier reports reflect the code at the time of each study. The audit probe scripts require the original local run manifests and feature checkout.

## Replay the latest measurements

Run this command from the repository root with Python 3.11 or later. It uses the standard library and checks all sample counts, recall and score regret against the saved summary.

```sh
python3 experiments/seed-73/retrain73/replay.py
```

Each line in `retrain73/probes.jsonl.gz` stores the run tag, sample type, source index, downbeat and chord-change flags, source groove ID and eligible pool. Each candidate stores membership in the bounded search, boundary, key, role, head, groove and first-pass score. Fixed probes use the previous scores and the difference in smoothed groove log probabilities. Live probes already contain the new scores. Groove IDs 0–3 represent straight eighths, straight sixteenths, syncopated eighths and syncopated sixteenths in that order.

The tags fa and fb identify fusion Methods A and B. The tags pa and pb identify progressive rock Methods A and B. Compare previous and retrained files within each tag. [Settings](retrain73/midi/settings.json) record the shared controls. The controlled fusion comparison replaced only the groove table. The other seven prog tables matched after retraining.

The archive supports replay of stored candidate decisions and MIDI inspection. Fresh model training and generation require the separate feature implementation, source MIDI corpus and prior bundles. Large audio renders and machine-specific plugin assets are excluded.
