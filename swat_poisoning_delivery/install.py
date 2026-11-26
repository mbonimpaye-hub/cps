from pathlib import Path
import hashlib
import json
import shutil

source=Path(__file__).resolve().parent
target=Path.home()/'AdaptationGovernance/governance_delivery'
for name,expected in json.loads((source/'SHA256_MANIFEST.json').read_text()).items():
    if hashlib.sha256((source/name).read_bytes()).hexdigest()!=expected:
        raise SystemExit(f'Package integrity mismatch: {name}')
for name,expected in json.loads((source/'swat_poisoning_dependencies.json').read_text()).items():
    path=target/name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise SystemExit(f'Existing dependency differs from reviewed version: {path}')
files=['run_swat_poisoning.py','swat_poisoning_dependencies.json','swat_poisoning_protocol_reference.json',
       'READ_SWAT_POISONING.md','swat_poisoning_tests/test_poisoning.py']
for name in files:
    path=target/name
    if path.exists() and path.read_bytes()!=(source/name).read_bytes():
        raise SystemExit(f'Different existing file preserved: {path}')
for name in files:
    path=target/name;path.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source/name,path);print(f'Installed: {path}')
print('Existing protocol, models, governance code, datasets, and experimental outputs preserved.')
