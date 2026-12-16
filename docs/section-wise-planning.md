# Section-wise Schrödinger Bridge (REQ-02)

`SectioningStrategy.SECTION_WISE` executes one graph build and one SB solve
for every `PlanningSection`. Single-pass generation retains its existing path.

The UI (`python ui.py`) defaults to section-wise planning with intro, theme,
bridge and return, and 16 beats (four per section). Uncheck **Use section-wise
planning** for single-pass generation. Four-section runs require at least four
beats; section names and solver reports are saved in the downloaded manifest.
The CLI keeps its existing default; pass `--sections` to select section-wise planning.

```powershell
python -m aimusic.app.cli generate --seed 11 --beats 16 --sections intro theme bridge return --max-horizon-per-solve 4 --out ./outputs
```

The existing section planner divides the beat count evenly, assigning remainder
beats to the earlier sections. Each local solver uses times `0..section_length`.
Endpoint beat positions follow cumulative song time, so the meter does not
restart at each section. Names, global start/end, index, boundary level and
target tension arc reach priors through `PriorContext`; `graph_time` is local.
Use `--sections-file` to author tension and groove energy on the same section
timeline. The JSON file contains a list of sections with adjacent, zero-based
beat ranges. `end_time` is exclusive, and the final section ends at the total
number of sounding beats.

```json
[
  {
    "name": "Intro", "start_time": 0, "end_time": 8,
    "target_tension_arc": [0.05, 0.2],
    "target_groove_energy_arc": [0.4, 0.6]
  },
  {
    "name": "Build", "start_time": 8, "end_time": 16,
    "target_tension_arc": [0.2, 0.4],
    "target_groove_energy_arc": [0.6, 1.0]
  }
]
```

```sh
python -m aimusic.app.cli generate --sections-file form.json --lambda-target-tension 0.18 --lambda-groove-energy 9
```

The planner interpolates each arc across the section. The two weights default to
zero. Tension uses REQ-04's structural model and `--sigma-tension` tolerance.
Groove energy estimates rhythmic activity from subdivision and syncopation.
Its weighted squared error is applied after graph pruning. For a fixed-graph
energy A/B, use the same section file in both runs and change only
`--lambda-groove-energy`.

Selected transitions record target, realized groove energy, signed deviation,
and contribution in the manifest, including when the energy weight is zero.
The first beat has no incoming transition. The terminal state receives no
groove energy cost. Use the detailed 5/4 fusion grooves to hear the rhythmic
differences between subdivision choices.

For archived `--section-targets` configurations, convert the section lengths
to cumulative start and end beats and rename the arcs as shown above. With the
default `--sigma-tension 0.1`, multiply the old tension weight by 0.02 to match
its squared-error coefficient. The graph and endpoints can differ under the
upstream tension scorer.

## Boundary contract

Each interior boundary retains a shared distribution over ending candidates,
bounded by `PlanConfig.endpoint_top_k`. The next section's starting preferences
are generated at the same global beat position. Since starting and ending
roles can differ, we transfer those preferences onto ending candidates with a
soft distance kernel:

`q(s) ∝ p_left_end(s) × sum_r p_right_start(r) exp(-stitch_cost(s, r))`.

This uses both endpoint preferences and configurable stitching weights without
an additional graph or solve. The candidate comparison costs O(endpoint_top_k²)
per boundary. The hard tolerance applies to actual transitions, not this
comparison between same-time endpoint preferences. Section-aware priors still
score actual transitions in each section graph.

After building every section graph once, each section calls
`solve_endpoint_bridge()` to validate reachability, joint mass feasibility,
convergence, and realized endpoint marginal errors. Adjacent sections receive
identical shared supports and probabilities, with only local time indices
changed. Independent removal, trimming, renormalization or interior blending
of a shared boundary is rejected with section-local context, even when the
configured fallback permits changes at the outer song endpoints. There is no
cross-section retry loop.

Only after solving do we choose actual connections. Sampling carries the
preceding sampled endpoint into the next solved bridge. MAP uses one Viterbi
pass across all solved transition kernels, allowing following sections to
influence the selected connection. Neither procedure reruns SB. The MAP pass
is linear in retained edges and does not construct a monolithic graph.
`boundary_choices` records the retained distribution and final selected state;
join diagnostics expose support sizes, states and probabilities. Song-level
endpoints honor `endpoint_mode`: distribution mode uses the generated positive
probability distributions, while explicit singleton mode alone calls
`select_singleton_endpoints()`. Interior joins remain shared distributions in
both modes.

On downbeats, the section's authored boundary level is applied. Off downbeats,
the endpoint generator's meter-legal local boundary level is retained; section
metadata still records the requested structural boundary. The planner does not
silently add beats to align sections with bars.

Soft stitching penalizes the transition entering an internal anchor and the
transition leaving it. It does not compare the anchor against itself. Costs
are subtracted from edge log weights before pruning and after context-aware
rescoring, so they influence both retained alternatives and SB probabilities.
An edge touching two joins in a one-beat section is penalized only once.

`PlanConfig.stitching` accepts a frozen `StitchingConfig`:

* `key_weight`: normalized circular pitch-class root distance in the chosen EDO.
* `chord_weight`: mean of normalized root distance and quality mismatch.
* `meter_weight`, `groove_weight`, `role_weight`, `head_weight`: categorical
  mismatch distances (0 or 1).
* `boundary_weight`: absolute boundary-level difference divided by 3, capped at 1.
* `max_cost`: maximum weighted cost for each incoming/outgoing transition.

All weights default to 1; the default limit is 7. Setting a weight to zero
disables that preference. Raising weights increases the soft penalty and may
also require adjusting `max_cost`. Edges exceeding the limit are excluded,
and realized joins are checked again. Structural legality remains enforced by
the existing transition rules. Impossible constraints fail with a section name,
index, time range, stage, and chained cause. This version does not retry,
rebuild graphs or adjust infeasible marginal constraints automatically.

## Results, budgets, and limitations

`run_method_a` returns `MethodAPlanResult` for single-pass runs and
`SectionWisePlanResult` for section-wise runs. The latter exposes
`section_results` (local graphs, solutions, bridges and paths), `joins`, a
combined `path`, and global `path_edge_diagnostics`. Shared endpoints appear
only once in the combined path. Both result types expose `solutions` for
diagnostic consumers; `SBDiagnostics.from_plan` builds manifest summaries.
Each section retains `start_mass`, `end_mass`, and `endpoint_resolution`,
including requested/effective probabilities, removed or trimmed mass,
feasibility checks, realized probabilities and maximum marginal errors.
These validated reports are also included in the per-section manifest.
The section-wise MAP score is the log probability of the best connected path
under the composed solved kernels. Shared boundary probability is counted once,
not multiplied in again at every join. This is not a joint optimization of the
SB marginal distributions themselves. Aggregate entropy likewise counts each
shared layer once, including its nonzero entropy.

`SBConfig.max_horizon_per_solve` caps transitions per graph/solve. It is checked
before graph allocation and in the SB contract. A 16-beat song can therefore
run as four 4-beat solves with a limit of 4, while a 16-beat monolithic solve
fails. This is an explicit horizon budget, not a measured RAM guarantee:
section results retain their graphs for review. No whole-song graph is built.
Keeping more boundary options can increase graph-construction time even though
the solve count stays fixed. Endpoint distance/legality heuristics are cached
per candidate within each layer, preserving scores while avoiding repeated
calculations for targets reached by several sources. The cache is discarded
at the next layer. `endpoint_top_k`, `k_max` and `d_max` bound the search.

Random streams are keyed by section index/name and purpose. Repeating the same
configuration and input `RNGKey` reproduces boundaries and paths; the parent key
advances once. Changing section order or names intentionally changes streams.

Coverage: `tests/test_section_planning.py` tests four-section execution, context,
costs/tolerances, shared endpoints, budgets, failures and 12-/19-EDO replay;
it also checks positive multi-state bridge mass, downstream start preferences,
weight-sensitive boundary probabilities, downstream-aware MAP selection and
entropy without duplicated shared layers. `tests/test_cli_workflow.py` covers
MIDI and manifest export.

## Comparing plans and adjusting musical preferences

The generation flags `--phrase-periodicity 1` and `--harmonic-rhythm 1` enable
preferences for four-bar phrases and strong-beat chord changes. Both default
to zero. Their Python equivalents are the corresponding fields on
`PriorWeights`. Phrase scoring uses each solve's local clock. An explicit
meter form supplies bar numbers. Without one, the current meter estimates
elapsed bars, so unscheduled meter changes can shift the grid.

The natural decoder infers repeat, step and leap from the shortest pitch-class
distance between consecutive planned heads in the current EDO. Rests reset
the inference. The eight head IDs remain compatible with existing priors.

To compare plans, pass each configuration and seed through a separate arm.
Use the same seed for matched runs. A failed arm records its error and later
arms still run unless you pass `raise_on_arm_error=True`.

```python
from aimusic.core.config import PlanConfig, PlanMethod
from aimusic.planning.plans import (
    ComparisonRunSpec, MethodARunConfig, MethodBRunConfig, run_comparison,
)

report = run_comparison([
    ComparisonRunSpec("single", MethodARunConfig(total_beats=8, seed=11)),
    ComparisonRunSpec("loop", MethodBRunConfig(
        total_beats=8, seed=11,
        plan_config=PlanConfig(method=PlanMethod.METHOD_B, loop_midpoint=4),
    )),
])
print(report.to_dict())
```

Section-wise Method A uses the same interface with a sectioned configuration.
Each graph reports deterministic head-choice cache hits in
`graph.diagnostics.neighbor_cache_hits`. Passing a `NeuralPrior` also records
`graph.diagnostics.prior_stats`. Model errors propagate by default. For explicit
fallback, pass a `NeuralPriorSession(prior, allow_fallback=True)` from
`aimusic.scoring.priors` and call its `finalize()` after the run to retrieve
aggregate statistics. A failed batch falls back as a unit.

### Additional controls

Use `--head-motion 1` to score planned head intervals and reward stepwise
resolution of leaps. Both scoring and decoding infer motion from the same
EDO-scaled threshold.

For freely planned meter changes, `--strict-phrase-grid` (Python
`StyleConfig(strict_phrase_grid=True)`) requires the previous bar to finish
and the new meter to start on a phrase boundary. It restricts interior
phrase and section boundaries to four- and sixteen-bar multiples on each
solve's local clock. The graph retains one bar count per state and excludes
incoming edges with a different count. It ranks metrically reachable states
first and reserves a quarter of the beam for near-endpoint candidates, subject
to start support. This can make short or constrained runs infeasible.
Prescribed endpoints are exempt from grid gating. An explicit meter form
takes precedence and supplies its own boundaries and bar counts.

For models that accept a stream name in query metadata, use
`open_neural_prior_session(prior, per_stream=True, allow_fallback=True)`.
This explicitly selects scalar stream dispatch. Factorized scores sum the
active streams. Mixed scores add a quarter of that sum to the whole-state
score. Fallback replaces only failed components. Statistics count affected
queries. The default protocol continues to support native model batching.
`load_neural_prior(config, model=model)` loads the manifest and wraps the
supplied model. It does not deserialize model weights.

Use `extract_long_form_diagnostics(result)` or `report.format_summary()` to
inspect section sizes, convergence, iterations and cache usage.

The CLI uses one selected meter. For free changes, pass multiple meters
in Python, for example `StyleConfig(allowed_meters=("4/4", "5/4"), strict_phrase_grid=True)`.
Scoring reads the active vocabulary's meter IDs and accent positions.
