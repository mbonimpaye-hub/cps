"""Add feasibility scripts without replacing earlier research artifacts."""
from pathlib import Path
import shutil

source = Path(__file__).resolve().parent
destination = Path.home() / 'AdaptationGovernance/governance_delivery'
if not (destination / 'adaptation_governance/windows.py').is_file():
    raise SystemExit(f'Existing governance package not found: {destination}')
files = [source / name for name in
         ('run_candidate_feasibility.py', 'candidate_plan.json', 'READ_CANDIDATE_FEASIBILITY.md')]
files += sorted((source / 'feasibility_tests').glob('*.py'))
for path in files:
    target = destination / path.relative_to(source)
    if target.exists() and target.read_bytes() != path.read_bytes():
        raise SystemExit(f'Different existing file; refusing overwrite: {target}')
for path in files:
    target = destination / path.relative_to(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
    print(f'Installed: {target}')
print('Existing experiments, governance settings and datasets unchanged.')
