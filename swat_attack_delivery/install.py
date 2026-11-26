"""Install new evaluation files only; preflight all conflicts before writing."""
from pathlib import Path
import hashlib
import json

source=Path(__file__).resolve().parent
root=source.parent
destination=root/'governance_delivery'
require=lambda ok,msg: None if ok else (_ for _ in ()).throw(ValueError(msg))
require(destination.is_dir(),f'Missing governance delivery: {destination}')
manifest=json.loads((source/'package_manifest.json').read_text())
for name,value in manifest.items():
    require(hashlib.sha256((source/name).read_bytes()).hexdigest()==value,f'Package checksum mismatch: {name}')
dependencies=json.loads((source/'swat_attack_dependencies.json').read_text())
for name,value in dependencies.items():
    p=destination/name
    require(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==value,f'Reviewed dependency differs: {name}')
files=[n for n in manifest if n!='install.py']
for name in files:
    p=destination/name
    require(not p.exists() or p.read_bytes()==(source/name).read_bytes(),f'Different existing file preserved: {p}')
for name in files:
    p=destination/name
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as stream:stream.write((source/name).read_bytes())
        print(f'Installed: {p}')
print('Earlier implementations and results preserved. No evaluation executed.')
