from pathlib import Path
import hashlib
import json
import shutil

source=Path(__file__).resolve().parent
target=Path.home()/'AdaptationGovernance/governance_delivery'
manifest=json.loads((source/'SHA256_MANIFEST.json').read_text())
for relative,expected in manifest.items():
    if hashlib.sha256((source/relative).read_bytes()).hexdigest()!=expected:
        raise SystemExit(f'Package integrity mismatch: {relative}')
dependencies=json.loads((source/'DEPENDENCIES_SHA256.json').read_text())
for relative,expected in dependencies.items():
    path=target/relative
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise SystemExit(f'Existing dependency differs from reviewed version: {path}')
files=['run_swat_lifecycle.py','swat_lifecycle_plan.json','READ_SWAT_LIFECYCLE.md',
    'swat_lifecycle_tests/test_swat_lifecycle.py','swat_lifecycle_tests/test_complete_runner.py']
for name in files:
    path=target/name
    if path.exists() and path.read_bytes()!=(source/name).read_bytes():
        raise SystemExit(f'Different existing file preserved: {path}')
for name in files:
    path=target/name
    path.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source/name,path)
    print(f'Installed: {path}')
print('Existing governance engine, comparison implementation, datasets, and results preserved.')
