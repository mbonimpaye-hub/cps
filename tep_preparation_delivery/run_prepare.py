"""Prepare audited TEP normal training; fixed whole-run allocation, no detector."""
import argparse
import hashlib
import json
import platform
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from audit_core import MEMBER, CHANNELS, inspect

EXPECTED_SHA = '9909b4cbf7871de453512ee9b86e859a76f6736fe8fb08e3b508bbb8a57a176b'
PLAN = [('detector_fit',1,200),('context_fit',201,275),('calibration',276,350),
        ('protected_reference',351,400),('development',401,450),('benign_test',451,500)]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def prepare(archive,out,expected_sha=EXPECTED_SHA,plan=PLAN,run_length=500):
    if out.exists(): raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='.tep-prepare-',dir=out.parent))
    try:
        before=archive.stat()
        with ZipFile(archive) as z:
            if z.namelist().count(MEMBER)!=1: raise ValueError('Missing or duplicate training member')
            csv_path=work/'training.tmp'
            h=hashlib.sha256()
            with z.open(MEMBER) as src, csv_path.open('xb') as dst:
                for block in iter(lambda:src.read(1048576),b''):
                    h.update(block);dst.write(block)
        if h.hexdigest()!=expected_sha: raise ValueError('Training member differs from audited SHA256; stop')
        frame=pd.read_csv(csv_path,float_precision='round_trip')
        csv_path.unlink()
        audit,runs,channels=inspect([frame])
        if not audit['audit_pass'] or not runs.rows.eq(run_length).all(): raise ValueError('Training audit/length failed')
        allocated=[i for _,lo,hi in plan for i in range(lo,hi+1)]
        if len(allocated)!=len(set(allocated)) or set(allocated)!=set(runs.simulationRun):
            raise ValueError('Allocation is overlapping or incomplete')
        if [n for n,_,_ in plan].count('detector_fit')!=1: raise ValueError('One detector_fit role required')
        if len({n for n,_,_ in plan})!=len(plan): raise ValueError('Duplicate role')
        _,lo,hi=next(p for p in plan if p[0]=='detector_fit')
        fit=frame.loc[frame.simulationRun.between(lo,hi),CHANNELS]
        centre=fit.median().to_numpy();minimum=fit.min().to_numpy();maximum=fit.max().to_numpy()
        iqr=(fit.quantile(.75)-fit.quantile(.25)).to_numpy();span=maximum-minimum
        scale=np.where(span==0,1.,np.maximum(iqr,.01*span))
        if not np.isfinite(scale).all() or (scale<=0).any(): raise ValueError('Invalid scaling')
        parameters=pd.DataFrame({'channel':CHANNELS,'centre':centre,'scale':scale,'training_min':minimum,
            'training_max':maximum,'training_iqr':iqr,'training_range':span,
            'scale_method':np.where(span==0,'constant_scale_1',np.where(iqr>=.01*span,'IQR','one_percent_range'))})
        parameters.to_csv(work/'scaler_parameters.csv',index=False)
        saved=pd.read_csv(work/'scaler_parameters.csv',float_precision='round_trip')
        np.testing.assert_array_equal(saved[['centre','scale']].to_numpy(),parameters[['centre','scale']].to_numpy())
        reports=[]
        for name,lo,hi in plan:
            part=frame.loc[frame.simulationRun.between(lo,hi)].copy()
            # Retain all metadata as provenance, never as detector inputs.
            values=part[CHANNELS].to_numpy(dtype=float)
            scaled=part.copy();scaled[CHANNELS]=(values-centre)/scale
            if not np.isfinite(scaled[CHANNELS].to_numpy()).all(): raise ValueError('Nonfinite transformed values')
            for kind,data in [('original',part),('scaled',scaled)]:
                directory=work/kind;directory.mkdir(exist_ok=True)
                path=directory/(name+'.parquet');data.to_parquet(path,index=False)
                pd.testing.assert_frame_equal(pd.read_parquet(path),data.reset_index(drop=True),check_exact=True)
            reports.append(dict(partition=name,first_run=lo,last_run=hi,runs=hi-lo+1,rows=len(part),
                samples_per_run=run_length,process_channels=len(CHANNELS),roundtrip_exact=True))
        after=archive.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns): raise ValueError('Source ZIP changed')
        pd.DataFrame(reports).to_csv(work/'partition_plan.csv',index=False)
        runs.to_csv(work/'runs.csv',index=False);channels.to_csv(work/'channels.csv',index=False)
        summary=dict(status='completed',training_member=MEMBER,member_sha256=expected_sha,
            allocation='Fixed whole simulation runs; IDs are not wall-clock chronology',
            partitions=reports,process_channels=CHANNELS,metadata_not_features=['faultNumber','simulationRun','sample'],
            scaling='Detector-fit median; max(IQR, 0.01 * training range); constants use scale 1',
            clipping=False,filling=False,detector_fitted=False,other_archive_members_opened=False,
            reserved_normal_partitions_transformed=True,reserved_normal_detector_evaluation=False,
            windows_must_not_cross_runs_or_partitions=True,sampling_period_assumed=False,
            python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__)
        (work/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        manifest={str(p.relative_to(work)):digest(p) for p in sorted(work.rglob('*')) if p.is_file()}
        (work/'output_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        if out.exists(): raise FileExistsError(out)
        work.rename(out)
        print(pd.DataFrame(reports).to_string(index=False));print('Saved:',out)
        print('No detector fitted; faulty and testing members not opened. No clipping or filling.')
        return summary
    except Exception:
        shutil.rmtree(work,ignore_errors=True);raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=Path.home()/'Downloads/TEP.zip')
    p.add_argument('--out',type=Path,default=Path.home()/'AdaptationGovernance/data/processed/tep/prepared_v1')
    a=p.parse_args();prepare(a.archive.expanduser(),a.out.expanduser())
