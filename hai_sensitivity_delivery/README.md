# HAI fixed sensitivity screen v1

Unzip into ~/AdaptationGovernance. Requires the completed hai_ridge_baseline_v1
and prepared_v2, with the same Python environment used for the baseline.
The original detector implementation is copied byte for byte for pickle loading;
no existing code is modified. Read PROTOCOL.md for fixed conditions and gates.

From this directory:

    "$HOME/AdaptationGovernance/.venv/bin/python" -W error -m unittest discover -s tests -v
    "$HOME/AdaptationGovernance/.venv/bin/python" -W error run_sensitivity.py --check
    "$HOME/AdaptationGovernance/.venv/bin/python" -W error run_sensitivity.py --freeze
    "$HOME/AdaptationGovernance/.venv/bin/python" -W error run_sensitivity.py --run

Result: ~/AdaptationGovernance/outputs/pilots/hai_sensitivity_screen_v1
Lock: ~/AdaptationGovernance/configs/hai/sensitivity_screen_v1/lock.json

No refitting, threshold changes, governance or reserved-test scoring. A failure
retains its attempt marker; do not delete it to repeat. Share errors for review.
Eight tests exercise synthetic data, including a full 24-condition run without
reserved files or fitting, reproduction/tamper guards and paired metrics.
The actual HAI probes have NOT been run by the package author. All actual baseline
output manifest hashes were independently checked against the uploaded archive;
no actual pickle was loaded in the author's different software environment.
