# HAI 21.03 chronological preprocessing v2

Separate corrected package; leaves v1, existing audit and raw files unchanged.
Requires numpy, pandas, pyarrow in the existing environment. No detector fitted.
Official source: https://github.com/icsdataset/hai

Run from this directory:

    python -W error -m unittest discover -s tests -v
    python -W error run_prepare.py --raw "$HOME/hai/hai-21.03" --out "$HOME/AdaptationGovernance/data/processed/hai/prepared_v2" --prepare

## Allocation

train1: all detector_fit (expected 216001).
train2: context_fit first 40% (90720), calibration next 40% (90720),
protected_reference remaining 20% (45361).
train3: development first 60% (287280), benign_test remaining 40% (191521).
Boundaries use exact integer arithmetic and actual file lengths. Compare reported
counts with these expected counts before any model experiment.

Sources must be strictly chronological and nonoverlapping. Within each file,
one-second continuity is enforced. Gaps between files remain explicit.
Generate future windows separately within each source AND partition. Never bridge
file gaps or partition boundaries. No windows are built by this package.

Reads only train1/2/3.csv or gzip equivalents, preferring CSV when both exist.
Never opens, hashes or transforms test files. Attack-prefixed labels must be zero
and are excluded from features. Ordered process schema must match between files.
Missing/nonfinite values, invalid numbers and bad timestamps stop the run.
No sorting, imputation, deduplication, clipping, downsampling or channel removal.

Scaler fits train1 ONLY: median centre, max(IQR, 0.01 * training range) scale;
constant channels use scale 1. Later observations cannot change the parameters.
This fixed preprocessing choice is not a guarantee of anomaly sensitivity.

Outputs original and scaled per-source Parquet files with timestamp, source_file,
and zero-based source observation row. Exact round trips verified. Includes
scaler_parameters.csv, channels.csv, partition_plan.csv with timestamp bounds,
and summary.json with source/script hashes and software versions.
Existing output directories are never overwritten. Failed runs remove their own
temporary files only. Memory use: one source plus fitting subset and working arrays.

Preparation reads/transforms reserved normal observations for conversion only;
it does not score or fit on them. Do not claim these raw normal values were never
read: audit statistics have already been inspected. Keep benign_test inaccessible
to future development/selection scripts. Context/calibration/reference roles must
not enter detector fitting or candidate fitting. Use protected references only
as defined by a later frozen policy.

Tests use synthetic fixtures; actual HAI data are not bundled or executed here.
Next stage: freeze one CPU baseline and its assessment criteria. No detector,
interventions, policy search or reserved attack evaluation is included here.
