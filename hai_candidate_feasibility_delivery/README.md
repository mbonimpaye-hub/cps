# HAI candidate feasibility v1

Run with the existing frozen project virtual environment. No installation, network access,
prior-output modification, or initial detector retraining occurs.

```
python -W error -m unittest discover -s tests -v
python -W error run_feasibility.py --check
python -W error run_feasibility.py --freeze
python -W error run_feasibility.py --run
```

Default project: ~/AdaptationGovernance
Output: outputs/integration/hai_candidate_feasibility_v1
Lock and exclusive attempt marker: configs/hai/candidate_feasibility_v1/

This fits nine candidate refits on three fixed, previously scored development episodes.
It measures static versus unconditional update utility, paired probe suppression and clean
alarm cost under identical opportunities. It does not evaluate a defense or promotion guard.
The earlier HAI correction failure remains failed and unchanged. See PROTOCOL.md before running.

The existing numpy/pandas/scikit-learn environment must match the frozen baseline. Parquet
support and threadpoolctl are required. Numerical-library threads are limited to two.
Model binaries are loaded only from the pinned project artifacts; do not substitute untrusted pickles.

If check fails, preserve the error and report it. If fitting fails, preserve the attempt marker
and report the error; do not delete the marker or retry under changed settings.
All unsuccessful episodes and unassessable cohorts are retained. No automatic parameter search.
Actual HAI findings arise only when this package runs on your Mac. Included tests use synthetic data.
