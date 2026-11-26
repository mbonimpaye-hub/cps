# CPS Adaptation Governance Under Sensor Data Poisoning

Code accompanying the manuscript:
Adaptation Governance Under Sensor Data Poisoning:
Sensitivity Loss and Utility Trade-offs in Cyber-Physical Systems.

Authors: Eunice David Likotiko and Festus Edward Ndalama.

## Scope

The study evaluates whether data-admission and model-promotion checks
distinguish useful adaptation from poisoning-induced sensitivity loss.

SWaT provides the principal poisoning evidence. WADI and BATADAL support
screening. HAI and TEP examine calibration and qualification limits.
The findings do not establish general poisoning protection or
independent cross-system replication.

## Structure

- governance_delivery/: lifecycle engine, adapters, tests, and runners.
- scripts/: preparation, screening, and exploratory analyses.
- configs/: partition plans, experiment settings, and frozen records.
- swat_*_delivery/: SWaT experiments and diagnostics.
- hai_*_delivery/: HAI preparation and evaluation.
- tep_*_delivery/: TEP preparation and qualification.
- wadi_*_delivery/: WADI screening and adaptation experiments.
- ardhi_steps1to4_v1/: acceptance audits and reference analysis.
- outputs/: selected historical source copies, where included.

Existing directory names are preserved for relative-path compatibility.
Delivery READMEs describe their respective development stages;
early statements about unfinished work are historical.

## Dependencies and data

Recorded dependencies are listed in configs/requirements.txt.
The manuscript reports Python 3.13 on macOS with 16 GB RAM.

Raw datasets are not included. Obtain each dataset from its provider
and follow its access and redistribution terms.

## Reproduction

Consult the relevant delivery README before executing an experiment.
Some analyses require processed data, fitted models, or saved responses
from earlier stages that are not included in this initial source release.

Frozen lock files record input, protocol, code, and environment identity.
Attempt markers prevent accidental reruns or overwriting.
Preserve original records and reproduce in a separate working copy.
Do not disable integrity checks simply to force execution.

This release has not yet been verified as a complete, self-contained
reproduction package for every manuscript result.

## Interpretation

Synthetic probes and recorded attacks are evaluated separately.
Alarm suppression differs from background alarm inflation.
Refusal alone does not demonstrate useful secure adaptation.
Parent restoration does not establish operational recovery.
