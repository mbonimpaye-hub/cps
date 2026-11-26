# HAI CPU ridge baseline v1

Requires completed prepared_v2 and existing numpy, pandas, pyarrow, scikit-learn,
threadpoolctl environment. No GPU or deep learning. Read PROTOCOL.md first.

Unzip into ~/AdaptationGovernance. From this delivery directory:

    "$HOME/AdaptationGovernance/.venv/bin/python" -W error -m unittest discover -s tests -v
    "$HOME/AdaptationGovernance/.venv/bin/python" -W error run_baseline.py --check
    "$HOME/AdaptationGovernance/.venv/bin/python" -W error run_baseline.py --freeze
    "$HOME/AdaptationGovernance/.venv/bin/python" -W error run_baseline.py --run

Outputs: ~/AdaptationGovernance/outputs/pilots/hai_ridge_baseline_v1
Lock: ~/AdaptationGovernance/configs/hai/ridge_baseline_v1/lock.json

A failed fitting attempt is retained and blocks retry; share any error before
changing files. Earlier packages/results are unchanged. Tests use synthetic
fixtures, not actual HAI telemetry. The package author has only the uploaded
metadata. This run evaluates clean stability only; anomaly sensitivity remains
unevaluated. No protected-reference, context, reserved normal or attack telemetry
is opened by this runner. Metadata copies contain descriptive audit records only.
