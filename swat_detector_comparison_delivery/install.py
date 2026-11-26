from pathlib import Path
import hashlib
import shutil

source = Path(__file__).resolve().parent
target = Path.home() / 'AdaptationGovernance/governance_delivery'
if not (target / 'adaptation_governance/windows.py').is_file():
    raise SystemExit('Existing governance_delivery/adaptation_governance/windows.py required.')
manifest = __import__('json').loads((source / 'SHA256_MANIFEST.json').read_text())
for name, expected in manifest.items():
    if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
        raise SystemExit(f'Package integrity mismatch: {name}')
files = ['run_swat_detector_comparison.py', 'swat_bounded_detectors.py',
         'swat_comparison_helpers.py', 'swat_candidate_plan.json',
         'swat_detector_comparison_plan.json', 'READ_SWAT_COMPARISON.md',
         'swat_detector_tests/test_swat_comparison.py']
# Check every destination before installing anything.
for name in files:
    destination = target / name
    if destination.exists() and destination.read_bytes() != (source / name).read_bytes():
        raise SystemExit(f'Different existing file preserved: {destination}')
for name in files:
    destination = target / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / name, destination)
    print(f'Installed: {destination}')
print('Earlier WADI implementations, datasets, and experimental outputs unchanged.')
