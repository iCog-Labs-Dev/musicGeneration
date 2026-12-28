# Restyle source admission and private budget

The M3 provider-neutral boundary is `invoke_source_with_retries` in
`aimusic/audio/restyle_retry.py`. It evaluates each role/chunk through
`evaluate_restyle_admission`, then every attempt enters the adapter's
`invoke_guarded_endpoint`: **admission → durable reservation → callback**.
The [native stage](audio-restyle-orchestration.md) uses this boundary for every
actual request, passing both the submitted PCM16 chunk and the exact captured
full-source WAV. All graph admissions are rechecked before M3 ledger/cache effects.

## Source custody

`source_material_from_midi` derives the strongest requirement using the existing
renderer tuning classifier. A direct label cannot erase channel-pitch, MPE, MTS,
or opaque MIDI events. `SourceMaterialEvidence` is a frozen canonical snapshot of
the trusted source scorer/capture stage, not an operator assertion of quality.

- Established direct 12-EDO may pass this material gate. It still needs the
  separate compatible M2A source fidelity gate before search.
- Controlled microtonal material needs explicit policy authorization, the exact
  original complete `ToneWindow` set, matching sample rate, source-byte identity,
  and unchanged `TuningCheckConfig`. Report frequencies cannot redefine targets.
- Every controlled chunk needs a complete original pitched window within its
  source interval; targets retain full-stem coordinates and are never shifted,
  clipped, or relabeled to make a report pass. The entire original report is
  checked for every chunk, including per-tone, confidence, coverage, mean and
  P95 requirements. Candidate tuning must later reuse these original targets.
- MTS, MPE, event-only, unmeasured, missing, incomplete and below-floor evidence
  fail closed. Unknown/invalid plans or mismatched role/chunk/request identities
  fail before opening the ledger or entering the adapter.

The source evidence identity includes the role, source digest, exact report and
floors. The chunk identity adds the complete canonical structural plan and chunk
interval. The admission decision binds that identity to the provider request;
the adapter rejects a decision reused for another request. Low-level provider
contract tests can still inject an unbound decision; production source scheduling
uses the source-aware entry, not a hand-built successful decision.

## Budget ledger

`PersistentBudgetLedger.create(path, ledger_sha256=..., limits=...)` explicitly
creates a new owner-private directory. Reopening requires the same identity and
limits and never resets spending. Use a private path outside published output;
no provider credential, raw error body, or audio belongs in this directory.
The ledger is not the legacy in-memory `Orchestrator.BudgetGuard`.

`BudgetLimits.from_usd(calls, usd)` rounds the dollar ceiling **down** to integer
micro-USD. Each full request price rounds **up**. One reservation always consumes
one call, even when mock/replay is used or later evidence proves no dollar charge.
Request, attempt, pricing version, credits and conservative estimated dollars are
bound before the adapter can enter HTTP or cache/staging callbacks. Retries have
separate reservations and identities; an existing uncertain attempt cannot be
submitted again under the same identity.

The journal contains create-only numbered canonical JSON events linked by SHA-256.
Every reservation is file- and directory-fsynced before provider entry. POSIX
local-filesystem directory locks serialize threads and processes. Each operation
revalidates the complete bounded inventory, links, identities and state
transitions. Files are `0600`, the directory is `0700`, symlink ancestors/leaves,
hardlinks and unexpected files are rejected. There is no unsafe Windows fallback.

A valid unfinished reservation keeps its full estimate after a crash. A partial
write, changed event, gap or other corrupt state blocks further spending and is
never automatically discarded/repaired. Preserve the directory for explicit
operator investigation; do not delete it to obtain a fresh budget. Completed
success/failure events retain the full estimate too. The current handle also
rejects truncated or replaced history. These hashes are tamper-*evident*, not an
external authenticity service: a hostile owner who rewrites an entire valid
journal or removes its tail before a fresh process opens it requires an external
trusted checkpoint to detect. Do not claim protection from that threat.

`verify_no_charge` requires exact provider-evidence and verifier identities plus
an explicitly supplied independent verification callback. A transport failure,
HTTP status, missing response or provider account balance is **not** no-charge
proof. Verified no-charge evidence releases estimated dollars only; the invocation
still counts toward the call limit. Duplicate refunds and successful-call refunds
are rejected. No provider-specific billing verifier is shipped here.

Account balance cannot enforce a local per-run ceiling, and accounting only after
a call is too late to prevent overspend or recover an ambiguous charge. The full
estimate must fit before each attempt. These are declared conservative estimates,
not proof of the provider's actual price or final invoice.

### Reproducible totals

For limits of **3 calls / $0.12**, reserving two attempts priced **$0.04** each:

| State | Calls used | Charged micro-USD | Calls remaining | Micro-USD remaining |
|---|---:|---:|---:|---:|
| Two reservations, including an ambiguous failure | 2 | 80000 | 1 | 40000 |
| Independently verified no-charge proof for the first | 2 | 40000 | 1 | 80000 |

`tests/test_audio_restyle_budget.py` reproduces both rows, canonical round trips,
crash recovery, corruption rejection, create-only behavior and concurrent
reservations. `tests/test_audio_restyle_admission.py` records the ordering and uses
explicit provider/cache/staging/publication spies plus filesystem snapshots for
denied evidence, malformed plans and exhausted budgets. Native orchestration
tests add public-filesystem snapshots and publication spies for those denials,
plus budget-limited complete-role success. None establishes aesthetic/production quality.
