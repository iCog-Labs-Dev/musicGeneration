# Fixed-order memory (unified endpoint pipeline)

`SBConfig(memory_order=1)` uses ordinary first-order states throughout.
For `memory_order=k>1`, the **boundary layers remain plain `BeatState`**
values, and intermediate layers contain `AugmentedBeatState` values with
`memory_order=k` and an inclusive history of at most `k` real states.
At the first transition, the plain source is represented to the prior by
`(BOS, ..., BOS, source)`; subsequent augmented nodes carry their own
`bos_padding = k - len(history)`. Histories are not invented as musical states.

A final-step edge always targets a **plain musical terminal**. Consequently
all paths to the same terminal merge, and the standard `solve_endpoint_bridge`
performs reachability, max-flow, endpoint fallback, interior-margin adjustment,
`build_sb_problem` and `solve_sb` for every memory order. There is no separate
augmented solver, grouped terminal IPF, or terminal-history multiplicity.

The rule-based candidate generator still returns ordinary musical states.
Prior-guided proposals and graph edge scoring receive history-aware contexts.
Graph nodes merge only if their current musical state and retained history
agree. The `Layer` constructor rejects mixed plain/augmented classes and
nonhomogeneous augmented window lengths.

`SBConfig(max_histories_per_state=2)` caps each musical state's retained
histories at two per interior layer while respecting the global `k_max`
limit. The default, `None`, leaves the quota disabled. Pruning considers
the highest-ranked histories first and can leave unused slots when there
are too few distinct musical states. The quota can change endpoint
reachability, which the endpoint pipeline checks before solving.
Quota removals are recorded as `history_quota_prune`. The generation
manifest records the resolved memory order and quota in `sb_stats`.

`NeuralPriorConfig(memory_order=k)` optionally requires an **exact** graph
window size; when unspecified, the existing minimum-history declaration
remains supported.

The boundary representation is intentionally different from the alternative's
augmented start nodes: using plain start nodes keeps the original endpoint
distributions and diagnostics unchanged. The first transition still uses the
correct padded history context.

## Prior query contract

* `time_index` is the absolute time of the source layer. Chord guidance,
  candidate ranking, edge scoring, and retained-edge rescoring use the same
  source history and approved section metadata. A gap in section coverage has
  no section name or position. The prior receives plain musical source and
  candidate events. Graph identity stays on the graph.
* `future_hints` is empty or contains the single known terminal state at
  `horizon_end_time`. A multi-state terminal distribution supplies no hint.
  A singleton endpoint constrains the bridge independently and can be supplied
  even when scoring the final transition. Corpus examples omit hints by
  default. When explicitly endpoint-conditioned, they expose the terminal only
  on earlier transitions. Intermediate beats and GTTM successor windows do
  not enter a data-prior query as hints.
* Factorized target masks specify which streams contribute to the score.
  A complete candidate requests all declared factors. Chord guidance
  requests only the chord factor from adapters that support partial targets.
  Other priors use rule-based chord proposals and can still rank complete
  candidates. Undeclared factors contribute zero. Active count-model inputs
  outside their vocabulary raise an error. Batch packing emits target masks,
  history validity and BOS masks, and a terminal-hint validity mask. Token
  ID 0 is an ordinary token when its position is valid.
* A model can require a minimum history order or declare an exact order in
  its neural-prior configuration or manifest. The graph builder checks
  those requirements and the model's declared EDO before expanding any
  layer. A bound model vocabulary must match every runtime token ID and
  its meaning on active streams. A compatible subset may reuse the trained
  vocabulary. External adapters without a bound vocabulary are responsible
  for declaring or checking their model's token mapping.
* Ordered batches return one finite data score per input query. The neural
  wrapper honors its configured batch size and uses the scalar scorer when
  native batching is unavailable or disabled. Invalid scores and model
  errors propagate. Identical queries within a transition-scoring batch
  share one data score, including across distinct GTTM successor windows.
  The key includes the whole query, including time, history, hints and mask.
  Scores are never carried between batches or runs.

For horizon `T`, width cap `K`, outdegree cap `D`, and memory order `k`,
the retained graph stores at most `O(TKk)` history entries and `O(TKD)`
edges, excluding diagnostic payloads and temporary candidate/search work.
The number of possible windows before pruning can grow exponentially in
`k`. Retained-edge GTTM rescoring considers up to `D` successor windows per
edge. The count prior remains a local, history-blind scorer and can run on
either graph representation.
