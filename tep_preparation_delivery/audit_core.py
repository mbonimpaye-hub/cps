"""Audit only TEP_FaultFree_Training.csv inside the original ZIP."""
import argparse
import hashlib
import json
import platform
import shutil
import tempfile
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

MEMBER='TEP_FaultFree_Training.csv'
CHANNELS=[f'xmeas_{i}' for i in range(1,42)]+[f'xmv_{i}' for i in range(1,12)]
HEADER=['faultNumber','simulationRun','sample']+CHANNELS


def inspect(chunks):
    runs={};blocks=Counter();last_run=None;row_count=0
    minimum=np.full(len(CHANNELS),np.inf);maximum=np.full(len(CHANNELS),-np.inf)
    missing=np.zeros(len(CHANNELS),dtype=np.int64);invalid=missing.copy();infinite=missing.copy();noninteger=missing.copy()
    for frame in chunks:
        if frame.columns.tolist()!=HEADER:raise ValueError('Unexpected column order/schema; no automatic renaming')
        if frame.empty:continue
        ids={}
        for c in HEADER[:3]:
            values=pd.to_numeric(frame[c],errors='raise').to_numpy(dtype=float)
            if not np.isfinite(values).all() or not np.equal(values,np.floor(values)).all():
                raise ValueError('Invalid metadata values: '+c)
            if (np.abs(values)>2**53-1).any():raise ValueError('Metadata integers exceed exact audit representation')
            ids[c]=values.astype(np.int64)
        if not (ids['faultNumber']==0).all():raise ValueError('Nonzero fault label in fault-free training; stop')
        if (ids['simulationRun']<=0).any() or (ids['sample']<=0).any():raise ValueError('Nonpositive run/sample identifiers')
        run_ids=ids['simulationRun'];samples=ids['sample']
        for i in np.r_[0,np.flatnonzero(run_ids[1:]!=run_ids[:-1])+1]:
            run=int(run_ids[i])
            if last_run!=run:blocks[run]+=1
            last_run=run
        # Grouping is for diagnostics only; source observations are never reordered.
        for run in pd.unique(run_ids):
            selected=samples[run_ids==run];run=int(run)
            if run not in runs:
                runs[run]={'simulationRun':run,'rows':0,'first_sample':int(selected[0]),
                           'last_sample':None,'duplicate_steps':0,'backward_steps':0,'gap_steps':0}
            record=runs[run]
            sequence=selected if record['last_sample'] is None else np.r_[record['last_sample'],selected]
            differences=np.diff(sequence)
            record['duplicate_steps']+=int((differences==0).sum())
            record['backward_steps']+=int((differences<0).sum())
            record['gap_steps']+=int((differences>1).sum())
            record['last_sample']=int(selected[-1]);record['rows']+=len(selected)
        raw=frame[CHANNELS]
        num=raw.apply(pd.to_numeric,errors='coerce')
        x=num.to_numpy(dtype=float);finite=np.isfinite(x)
        missing+=raw.isna().sum().to_numpy(dtype=np.int64)
        invalid+=(num.isna()&raw.notna()).sum().to_numpy(dtype=np.int64)
        infinite+=np.isinf(x).sum(axis=0)
        for j in range(len(CHANNELS)):
            good=x[finite[:,j],j]
            if len(good):
                minimum[j]=min(minimum[j],float(good.min()));maximum[j]=max(maximum[j],float(good.max()))
                noninteger[j]+=int((good!=np.floor(good)).sum())
        row_count+=len(frame)
    if row_count==0:raise ValueError('Empty training CSV')
    table=pd.DataFrame([dict(v,contiguous_blocks=blocks[k]) for k,v in runs.items()])
    table['valid_sequence']=(table.first_sample.eq(1)&table.duplicate_steps.eq(0)&table.backward_steps.eq(0)&table.gap_steps.eq(0)&table.contiguous_blocks.eq(1))
    channels=pd.DataFrame({'channel':CHANNELS,'missing_cells':missing,'invalid_numeric_cells':invalid,
        'infinite_cells':infinite,'minimum':[float(v) if np.isfinite(v) else None for v in minimum],
        'maximum':[float(v) if np.isfinite(v) else None for v in maximum],
        'has_finite_values':np.isfinite(minimum),'constant':np.isfinite(minimum)&(minimum==maximum),
        'noninteger_finite_samples':noninteger})
    summary={'rows':row_count,'process_channels':len(CHANNELS),'simulation_runs':len(table),
       'run_length_counts':{str(int(k)):int(v) for k,v in table.rows.value_counts().sort_index().items()},
       'first_run_in_file':int(table.simulationRun.iloc[0]),'last_run_in_file':int(table.simulationRun.iloc[-1]),
       'invalid_run_sequences':int((~table.valid_sequence).sum()),
       'missing_process_cells':int(missing.sum()),'invalid_numeric_cells':int(invalid.sum()),'infinite_cells':int(infinite.sum()),
       'constant_channels':channels.loc[channels.constant,'channel'].tolist(),
       'audit_pass':bool(table.valid_sequence.all() and not (missing.sum()+invalid.sum()+infinite.sum()) and np.isfinite(minimum).all()),
       'sampling_period_assumed':False,'simulation_run_ids_interpreted_as_wall_clock':False,
       'faulty_or_testing_telemetry_read':False,'filling_scaling_or_fitting':False}
    return summary,table,channels


def run(archive,out,chunksize=25000):
    if out.exists():raise FileExistsError(out)
    if chunksize<=0:raise ValueError('Chunk size must be positive')
    out.parent.mkdir(parents=True,exist_ok=True);work=Path(tempfile.mkdtemp(prefix='.tep-audit-',dir=out.parent))
    try:
        before=archive.stat()
        with ZipFile(archive) as z:
            if z.namelist().count(MEMBER)!=1:raise ValueError('Expected exactly one root-level '+MEMBER)
            info=z.getinfo(MEMBER)
            with z.open(MEMBER) as f:
                summary,runs,channels=inspect(pd.read_csv(f,chunksize=chunksize,float_precision='round_trip'))
            h=hashlib.sha256()
            # Reopen only this same normal-training member for its byte hash.
            with z.open(MEMBER) as f:
                for b in iter(lambda:f.read(1048576),b''):h.update(b)
        after=archive.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Source ZIP changed during audit')
        summary.update(archive=str(archive),member=MEMBER,member_bytes=info.file_size,
                       member_sha256=h.hexdigest(),member_crc32=info.CRC,
                       python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__)
        runs.to_csv(work/'runs.csv',index=False);channels.to_csv(work/'channels.csv',index=False)
        (work/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        work.rename(out)
        print(json.dumps(summary,indent=2));print('\nFIRST TEN RUNS');print(runs.head(10).to_string(index=False));print('Saved:',out)
    except Exception:
        shutil.rmtree(work,ignore_errors=True);raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=Path.home()/'Downloads/TEP.zip')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=args.out.expanduser() if args.out else Path.home()/'AdaptationGovernance/outputs/audit'/('tep_training_'+stamp)
    run(args.archive.expanduser(),out)
