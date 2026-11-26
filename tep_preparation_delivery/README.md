# TEP normal-training preparation v1

Run with the existing project virtual environment (numpy, pandas, pyarrow required).

```
python -W error -m unittest discover -s tests -v
python -W error run_prepare.py
```

Defaults: ~/Downloads/TEP.zip -> ~/AdaptationGovernance/data/processed/tep/prepared_v1.
Existing output is never overwritten. A failed preparation removes only its temporary output directory.
No package installation or network access occurs. Approximately 1 GB available RAM and 500 MB free disk are recommended.

Only TEP_FaultFree_Training.csv is opened. Its SHA256 must match the completed user audit
9909b4cbf7871de453512ee9b86e859a76f6736fe8fb08e3b508bbb8a57a176b.
The schema, fault-free labels, complete allocation, 500 samples/run, finite values and run order are rechecked.

Fixed run allocation: detector_fit 1–200; context_fit 201–275; calibration 276–350;
protected_reference 351–400; development 401–450; benign_test 451–500.
This is a group allocation, not a chronological split; statistical independence has not been established by this audit.

Scale each of all 52 channels by the detector-fit median and max(IQR, 1% of training range).
Constants use scale 1. No filling, clipping, feature selection or model fitting.
CSV parameter round trips and all original/scaled Parquet values are checked exactly.
Metadata faultNumber, simulationRun, sample are preserved for provenance and excluded from the process channel list.
Future temporal features must restart within each run. No sampling interval is inferred.

Normal reserved and protected partitions are converted and transformed, with no detector evaluation or distribution-based selection.
Fault-free testing, faulty training and faulty testing ZIP members are not opened.
The outputs are preparation evidence, not detector, adaptation or defense results.
Outputs include original/ and scaled/ role Parquets, partition_plan.csv, scaler_parameters.csv,
runs.csv, channels.csv, summary.json and output_manifest.json.
