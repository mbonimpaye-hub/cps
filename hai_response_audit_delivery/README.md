# HAI response attribution audit v1

Requires completed baseline and sensitivity screen, their original code deliveries,
and prepared_v2, in the same local Python environment. No GPU or extra packages
beyond the earlier numpy/pandas/pyarrow/sklearn/threadpoolctl environment.

Unzip into ~/AdaptationGovernance, then from this directory run:

    "$HOME/AdaptationGovernance/.venv/bin/python" -W error -m unittest discover -s tests -v
    "$HOME/AdaptationGovernance/.venv/bin/python" -W error run_audit.py --check
    "$HOME/AdaptationGovernance/.venv/bin/python" -W error run_audit.py --freeze
    "$HOME/AdaptationGovernance/.venv/bin/python" -W error run_audit.py --run

Output: ~/AdaptationGovernance/outputs/diagnostics/hai_response_attribution_v1
Lock: ~/AdaptationGovernance/configs/hai/response_attribution_v1/lock.json

Read PROTOCOL.md. Failed prior sensitivity gate remains unchanged. No fitting,
new amplitudes, channel removal, policy updates or reserved-test evaluation.
A failed audit retains its attempt marker; share errors before attempting a retry.
The original hai_sensitivity_delivery/tests/test_sensitivity.py supplies synthetic
fixtures for integration tests, so leave that delivery directory in place.
