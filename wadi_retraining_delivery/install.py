"""Install this additive runner beside the existing governance package."""
from pathlib import Path
import shutil

source = Path(__file__).resolve().parent
destination = Path.home() / 'AdaptationGovernance/governance_delivery'
if not (destination / 'adaptation_governance/engine.py').is_file():
    raise SystemExit(f'Existing governance package not found: {destination}')
files = [source / name for name in
         ('run_wadi_retraining.py', 'wadi_context_bridge.py', 'READ_WADI_RETRAINING.md')]
files += sorted((source / 'retraining_tests').glob('*.py'))
for path in files:
    target = destination / path.relative_to(source)
    if target.exists() and target.read_bytes() != path.read_bytes():
        raise SystemExit(f'Different file already exists; refusing overwrite: {target}')
for path in files:
    target = destination / path.relative_to(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
    print(f'Installed: {target}')
print('Existing governance engine, data and experimental outputs unchanged.')
