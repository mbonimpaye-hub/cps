# Adaptation governance: reviewed implementation foundation

This is a separate package. It does not replace or modify any uploaded pilot,
configuration, model, or dataset. It implements lifecycle mechanics and includes
an implementation review, a development protocol, tests, and two toy executions.
It has NOT been run against your WADI models or data. It does not validate
poisoning resistance or establish useful benign adaptation.

## Run on your Mac

Extract the downloaded ZIP into a new folder under `~/AdaptationGovernance`.
The archive contains a top-level `governance_delivery` directory. From it:

```bash
cd "$HOME/AdaptationGovernance/governance_delivery"
python -W error -m unittest discover -s tests -v
python -m examples.lifecycle_demo
```

The lifecycle tests and demo use the Python standard library. Three adapter tests
require NumPy/scikit-learn and two feature tests require NumPy; those tests are
explicitly skipped if dependencies are unavailable. Your existing virtual
environment should provide both. The local verification run executed all 37
successfully, with no skipped tests and warnings treated as errors.

The demonstration prints:

```
SUCCESS: shadow_started -> promoted -> probation_completed
ROLLBACK: shadow_started -> promoted -> rolled_back
```

It writes `demo_outputs/probation_success` and `demo_outputs/rollback`. It refuses
to overwrite these folders on a second run. These are toy lifecycle examples;
the shift model and broad demo guard tolerances are NOT WADI policy parameters.

## Contents

- `adaptation_governance/engine.py`: trusted lifecycle and immutable snapshots.
- `adaptation_governance/adapters.py`: threshold-only trainer, real Isolation
  Forest candidate refitting, and its scorer.
- `adaptation_governance/windows.py`: common mean/std/last/net-change features,
  matching the pilot's feature order exactly.
- `tests/`: meaningful lifecycle, adapter, and feature-alignment tests.
- `examples/lifecycle_demo.py`: successful probation and harmful-update rollback.
- `docs/IMPLEMENTATION_REVIEW.md`: findings grounded in the supplied archive.
- `docs/DEVELOPMENT_PROTOCOL.md`: explicit gates and remaining experimental work.
- `docs/TEST_RESULTS.json`: verification environment and test count.
- `docs/source_inventory.json`: AST inventory of the uploaded Python scripts.
- `verified_demo_logs/`: logs generated during local verification.

## Interface and trust boundary

An `Observation` has an immutable feature tuple, unique ID, and inclusive raw
support `[start, end]`. Timestamp units are integer ticks chosen by the caller;
all durations must use the same units. Source-local timestamps can be converted
into integer seconds relative to the partition start without timezone conversion.
The caller must include the ENTIRE raw support used by any features, including
lagged inputs. Strictly increasing ends are required; overlapping windows are
allowed. Different partitions require fresh engine instances.

`Admission` carries the contextual decision and evidence availability. It is
separate from the detector alarm: an alarm does not automatically veto admission.
The engine does not itself compute temporal, cross-channel, or state evidence;
the WADI runner must recompute these from the actual received stream. No
annotation/attack-label field exists on `Observation` or `Admission`.

`Snapshot` contains immutable serialized model bytes and a positive threshold.
The trusted scorer interprets those bytes. Initial and candidate model artifacts
must be made locally by trusted code; the optional adapter uses pickle and is
not an untrusted-file loader. Callbacks, references, configuration, process, and
storage remain trusted. Hashes identify versions; they do not authenticate
incoming telemetry or make local storage tamper-proof.

The optional `iforest_trainer` fits on a chronological prefix of the admitted
buffer and calibrates on its suffix. Fitting windows overlapping the suffix's
raw support are purged. Insufficient data rejects the candidate. No protected
reference or prospective shadow samples are given to the trainer. Fixed input
preprocessing is supplied by the runner; this adapter does not update a scaler.

## Lifecycle rules

1. `observe()` scores using the already-active version and logs that prediction.
2. Only an available contextual `admit` enters the buffer; the other decisions
   are logged and withheld. Quarantine release is not implemented.
3. The runner calls `propose(trainer)` on its fixed schedule. The engine uses
   only previously admitted observations in a bounded historical interval,
   separated by a training guard. It consumes selected IDs even if fitting or
   evaluation fails, preventing immediate retries on identical evidence.
4. Candidate checks include threshold change relative to parent AND initial
   anchor, retained normal-reference alarm burden, and retained positive-control
   sensitivity. Missing either reference class blocks promotion.
5. The parent stays active through shadow evaluation. Only windows entirely
   after candidate creation and ending within the shadow interval count.
   Unavailable evidence invalidates that interval; withheld contextual decisions
   are still evaluated rather than silently dropping difficult windows.
6. Promotion requires enough shadow evidence, bounded disagreement and alarm
   increase, and a configured minimum alarm reduction. This reduction is a
   utility proxy, NOT proof that the stream is benign.
7. A promoted candidate enters probation. No second candidate may be trained
   during shadow or probation. Probation uses a fresh, nonoverlapping interval.
8. At probation end, increased alarm burden, excessive disagreement, insufficient
   evidence, or unavailable evidence restores the parent. Restoration affects
   subsequent predictions; earlier decisions are never rewritten.
9. Rollback clears the whole queued buffer, retains consumed IDs, starts a
   cooldown, and withholds every observation whose raw support overlaps or
   predates rollback. Future fitting therefore requires fresh admitted data.

Threshold bounds are in log-ratio units. They are meaningful only when scores
are comparable; model adapters must preserve a score convention. They do NOT
bound arbitrary model-parameter distance. The reference and disagreement guards
bound selected observable behaviour, not all future behaviour. No universal
security guarantee follows from these checks.

## Logging and operational limits

Every prediction, admission, fitting attempt, rejection, promotion, probation,
and rollback has an ordered event. `export()` saves version artifacts,
thresholds, digests, config, and event JSONL in a new directory. It is an audit
export, NOT a resumable checkpoint. In-memory logs/IDs grow with the run.

This is a synchronous replay engine. Candidate training time does not advance
simulation time and is not production latency evidence. Active-detector scoring
errors fail the call; a shadow-scoring error is logged and invalidates shadow
evidence while a valid active prediction continues. Probation checks run at the
configured end, not an automatically tuned early-stop detector. Mid-probation
emergency rollback, concurrency, crash recovery, signed evidence, and durable
stream transactions remain out of scope for this implementation foundation.

## Next integration step

Use the shared feature constructor and the saved original detector artifacts in
an explicitly development-only runner. Supply fixed reference observations and
separately declared synthetic positive controls, provenance included. Never use
final attack labels as reference controls. First reproduce existing static
scores, then compare the new lifecycle's events against hand-audited small
replays. Only after those checks should SWaT/BATADAL preparation and the main
fixed development comparisons proceed. No final-test runner is included here.
