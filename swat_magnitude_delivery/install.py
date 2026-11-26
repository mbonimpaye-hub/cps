from pathlib import Path
import hashlib,json,shutil
source=Path(__file__).resolve().parent
target=Path.home()/'AdaptationGovernance/governance_delivery'
manifest=json.loads((source/'SHA256_MANIFEST.json').read_text())
for name,digest in manifest.items():
    if hashlib.sha256((source/name).read_bytes()).hexdigest()!=digest:raise SystemExit(f'Package mismatch: {name}')
for name,digest in json.loads((source/'swat_magnitude_dependencies.json').read_text()).items():
    path=target/name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise SystemExit(f'Existing dependency differs: {path}')
files=[n for n in manifest if n!='install.py']
for name in files:
    path=target/name
    if path.exists() and path.read_bytes()!=(source/name).read_bytes():raise SystemExit(f'Different existing file preserved: {path}')
for name in files:
    path=target/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/name,path);print(f'Installed: {path}')
print('Earlier models, data, governance settings, and results preserved. One fixed scoring revision; no configuration search.')
