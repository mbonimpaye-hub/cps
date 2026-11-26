# HAI 21.03 preparation v1

CPU preprocessing only. Requires numpy, pandas, pyarrow in the existing environment.
Official source: https://github.com/icsdataset/hai

Run tests from this directory:

    python -W error -m unittest discover -s tests -v

Audit first (replace /path/to/hai with your clone):

    python -W error run_prepare.py --raw /path/to/hai --out ../outputs/audit/hai_normal_v1

After reviewing the audit, prepare:

    python -W error run_prepare.py --raw /path/to/hai --out ../data/processed/hai/prepared_v1 --prepare

Accepts the clone root or its hai-21.03 directory. Reads exactly train1/2/3.csv
or gzip equivalents, preferring CSV when both exist. Test files are never opened,
hashed, or transformed. Git LFS pointer files fail validation; obtain actual data.
Only the first column is interpreted as timestamps; attack-prefixed labels must
all be zero and are excluded from process features. Unknown nonnumeric fields,
missingness, schema mismatch, duplicate timestamps or time gaps stop processing.
No sorting, deduplication, imputation, clipping, or downsampling is performed.

Fixed partition rule, independently within each normal source: detector_fit 30%,
context_fit 15%, calibration 15%, protected_reference 10%, development 15%,
benign_test 15%. This is a proposed reproducible experimental allocation, not an
official HAI split. It preserves multiple acquisition episodes in every role.
Within-file chronology is enforced; different sources are never treated as one
continuous stream. All fit segments may be pooled for initial model construction;
later evaluation must occur after those fit segments in wall-clock time if a
global chronological deployment claim is made. Otherwise report independent
episode replay with a pretrained detector, not globally online learning.

Scaler uses only pooled detector_fit observations. Centre = median; scale =
max(IQR, 0.01 * training range), with scale 1 for constant channels. All channels
are retained. Do not select a different scale using future detection outcomes.
Preparation transforms reserved normal segments but does not evaluate them.
Keep benign_test unavailable to subsequent selection scripts. Protected reference
may be used by the frozen governance rule, not by candidate fitting.

Outputs: original and scaled per-source Parquet files, source-row provenance
(zero-based observation rows), scaler parameters, training-file audit statistics,
partition plan, source SHA256 hashes and script/environment versions. Writes use
a temporary directory then rename; existing outputs are never overwritten.
Memory: one normal CSV is loaded at a time, plus the pooled fitting subset.

No detector experiment is included yet: review real-data schema and audit before
freezing model, controls, target-selection rule, policies and stopping criteria.
Tests use synthetic fixtures, not your HAI files. This package does not validate
poisoning defense, physical feasibility, or anomaly sensitivity.
