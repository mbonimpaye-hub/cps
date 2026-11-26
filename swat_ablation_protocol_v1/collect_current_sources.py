"""Collect current governance source/configuration without reading telemetry."""
from pathlib import Path
from datetime import datetime, timezone
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib, json, argparse

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path.home()/'AdaptationGovernance')
    args=parser.parse_args();root=args.root.resolve();source=root/'governance_delivery'
    if not (source/'adaptation_governance/engine.py').is_file():
        raise SystemExit(f'Missing engine: {source}')
    files=[p for p in source.iterdir() if p.is_file() and p.suffix in {'.py','.json','.md','.txt'}]
    for directory in source.iterdir():
        if directory.is_dir() and (directory.name=='adaptation_governance' or 'test' in directory.name):
            files.extend(p for p in directory.rglob('*.py') if '__pycache__' not in p.parts)
    files=sorted(set(files));manifest={}
    out=root/'outputs/research_records';out.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    destination=out/f'swat_ablation_current_sources_{stamp}.zip'
    with ZipFile(destination,'x',ZIP_DEFLATED) as z:
        for p in files:
            data=p.read_bytes();name=str(p.relative_to(root))
            z.writestr(name,data);manifest[name]=hashlib.sha256(data).hexdigest()
        z.writestr('source_manifest.json',json.dumps(manifest,indent=2)+'\n')
        z.writestr('collection_scope.json',json.dumps({'files':len(files),'telemetry_read':False,'model_binaries_read':False,'experiment_run':False},indent=2)+'\n')
    print(f'Collected {len(files)} source/configuration files')
    print(f'Saved: {destination}')
    print('No experiment executed; existing files unchanged.')

if __name__=='__main__':main()
