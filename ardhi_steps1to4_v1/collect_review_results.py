"""Package derived local audit results; no source telemetry or model binaries."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import argparse

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    args=p.parse_args();root=args.root.resolve()
    source=root/'outputs/diagnostics/matched_reference_audit_v1'
    if not (source/'decision.json').is_file():raise FileNotFoundError('Completed audit decision not found')
    destination=root/'outputs/research_records/swat_matched_reference_audit_v1_evidence.zip'
    destination.parent.mkdir(parents=True,exist_ok=True)
    allowed={'.json','.jsonl','.csv','.parquet'}
    with ZipFile(destination,'x',ZIP_DEFLATED) as z:
        for path in sorted(source.rglob('*')):
            if path.is_file() and path.suffix in allowed:z.write(path,path.relative_to(source.parent))
    print('Saved:',destination)
    print('Derived audit evidence only; no model binaries or source telemetry included.')
