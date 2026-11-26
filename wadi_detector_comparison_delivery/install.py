from pathlib import Path
import shutil

source = Path(__file__).resolve().parent
destination = Path.home() / 'AdaptationGovernance/governance_delivery'
required = ['adaptation_governance/windows.py', 'run_candidate_feasibility.py', 'candidate_plan.json']
for name in required:
    if not (destination / name).is_file():
        raise SystemExit(f'Required earlier file missing: {destination / name}')
files = [source / name for name in ('bounded_detectors.py', 'run_detector_comparison.py',
         'detector_comparison_plan.json', 'READ_DETECTOR_COMPARISON.md')]
files += sorted((source / 'detector_tests').glob('*.py'))
for path in files:
    target = destination / path.relative_to(source)
    if target.exists() and target.read_bytes() != path.read_bytes():
        raise SystemExit(f'Different existing file; refusing overwrite: {target}')
for path in files:
    target = destination / path.relative_to(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
    print(f'Installed: {target}')
print('Earlier experiments and governance settings remain unchanged.')
