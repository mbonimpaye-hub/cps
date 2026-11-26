# HAI fixed calibration comparison v1

One post-diagnostic correction, not a new detector search. Earlier failed results
remain unchanged. Read PROTOCOL.md BEFORE scoring: this run consumes the reserved
normal evaluation interval. Original attack files remain unopened.

Needs completed prepared_v2, ridge baseline, response attribution audit, and the
same Python environment. Existing numpy/pandas/pyarrow/sklearn/threadpoolctl.
CPU only, two threads. No GPU, deep learning, retraining or policy deployment.

Unzip into ~/AdaptationGovernance, then from this directory:

    "$HOME/AdaptationGovernance/.venv/bin/python" -W error -m unittest discover -s tests -v
    "$HOME/AdaptationGovernance/.venv/bin/python" -W error run_comparison.py --check
    "$HOME/AdaptationGovernance/.venv/bin/python" -W error run_comparison.py --freeze
    "$HOME/AdaptationGovernance/.venv/bin/python" -W error run_comparison.py --run

Results: ~/AdaptationGovernance/outputs/integration/hai_calibration_comparison_v1
Lock: ~/AdaptationGovernance/configs/hai/calibration_comparison_v1/lock.json

Existing outputs never overwritten. Failed attempts retain markers and block
reruns; share errors before changing anything. Nine tests use synthetic fixtures,
including full three-rule comparison with 24 conditions, support purging,
no-refit enforcement, stage separation, source preservation and tamper guards.
Actual HAI evaluation has not been run in the author's environment.
