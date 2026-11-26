"""Frozen original-attack sensitivity evaluation; no fitting or adaptation."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import pickle
import shutil
import tempfile
import warnings

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits
from swat_bounded_detectors import detector_features

BASE = 'outputs/integration/swat_detector_comparison_v1'
OUTPUT = 'outputs/integration/swat_original_attack_evaluation_v1'
LOCK = 'configs/swat/original_attack_evaluation_v1/lock.json'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False)+'\n')


def normalize_label(value):
    # Only the three audited literal values are accepted.
    mapping = {'Normal': False, 'Attack': True, 'A ttack': True}
    text = str(value).strip()
    require(text in mapping, f'Unrecognized label: {text!r}')
    return mapping[text]


def timestamp(value):
    if isinstance(value, datetime):
        return pd.Timestamp(value)
    return pd.Timestamp(datetime.strptime(str(value).strip(), '%d/%m/%Y %I:%M:%S %p'))


def read_attack(path, channels):
    times, labels, values, excel_rows = [], [], [], []
    notices = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            sheet = book['Combined Data']
            iterator = sheet.iter_rows(values_only=True)
            for row_number, row in enumerate(iterator, 1):
                names = ['' if x is None else str(x).strip() for x in row]
                keys = [''.join(c for c in x.lower() if c.isalnum()) for x in names]
                if 'timestamp' in keys:
                    require(len(names) == len(set(names)), 'Duplicate headers')
                    ti = keys.index('timestamp')
                    li = [i for i,k in enumerate(keys) if k == 'normalattack']
                    require(len(li) == 1, 'Expected Normal/Attack label column')
                    li = li[0]
                    require(set(names)-{names[ti],names[li]} == set(channels), 'Attack process schema differs')
                    positions = [names.index(c) for c in channels]
                    break
                require(row_number < 20, 'Attack header not found')
            else:
                raise ValueError('Attack header not found')
            for row_number, row in enumerate(iterator, row_number+1):
                if all(x is None for x in row):
                    continue
                times.append(timestamp(row[ti]))
                label = str(row[li]).strip()
                normalize_label(label)
                labels.append(label)
                values.append([float(row[j]) for j in positions])
                excel_rows.append(row_number)
                if len(times) % 50000 == 0:
                    print(f'Read {len(times):,} attack observations', flush=True)
        finally:
            book.close()
        notices = sorted({str(w.message) for w in caught})
    frame = pd.DataFrame(values, columns=channels)
    frame.insert(0,'timestamp',pd.DatetimeIndex(times))
    frame.insert(1,'source_excel_row',excel_rows)
    frame['original_label'] = labels
    require(np.isfinite(frame[channels].to_numpy(float)).all(), 'Nonfinite process telemetry; no filling authorized')
    require(frame.timestamp.is_unique and frame.timestamp.is_monotonic_increasing, 'Duplicate or backward clock')
    return frame, notices


def grid(times):
    """Wall-clock grid t0+64+10k; never compress time across the gap."""
    times = pd.DatetimeIndex(times)
    seconds = ((times-times[0]).total_seconds()).to_numpy()
    require(np.equal(seconds,np.floor(seconds)).all(), 'Subsecond clock unsupported')
    offsets = seconds.astype(np.int64)
    wanted = np.arange(64, offsets[-1]+1, 10, dtype=np.int64)
    positions = np.searchsorted(offsets,wanted)
    endpoint_present = positions < len(offsets)
    endpoint_present[endpoint_present] &= offsets[positions[endpoint_present]] == wanted[endpoint_present]
    contiguous = np.zeros(len(wanted),dtype=bool)
    valid = endpoint_present & (positions>=64)
    contiguous[valid] = offsets[positions[valid]]-offsets[positions[valid]-64] == 64
    keep = valid & contiguous
    exclusions = pd.DataFrame({'timestamp':times[0]+pd.to_timedelta(wanted[~keep],unit='s'),
        'reason':np.where(endpoint_present[~keep], 'input_support_crosses_gap', 'endpoint_missing')})
    return positions[keep], exclusions


def episodes(times, labels):
    rows=[]; start=None
    for i, flag in enumerate(labels):
        continuous = i>0 and times[i]-times[i-1] == pd.Timedelta(seconds=1)
        if start is not None and (not flag or not continuous):
            rows.append({'episode':len(rows)+1,'start':times[start],'end':times[i-1]})
            start=None
        if flag and start is None:
            start=i
    if start is not None:
        rows.append({'episode':len(rows)+1,'start':times[start],'end':times[-1]})
    return pd.DataFrame(rows,columns=['episode','start','end'])


def event_results(events, predictions):
    records=[]
    for event in events.to_dict('records'):
        mask=predictions.timestamp.between(event['start'],event['end'])
        alarms=predictions.loc[mask & predictions.alarm,'timestamp']
        records.append({**event,'eligible_endpoints':int(mask.sum()),'assessable':bool(mask.any()),
            'detected':bool(len(alarms)), 'first_alarm':None if alarms.empty else alarms.iloc[0],
            'delay_seconds':None if alarms.empty else float((alarms.iloc[0]-event['start']).total_seconds())})
    return pd.DataFrame(records)


def annotations(path):
    records=[]
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        book=load_workbook(path,read_only=True,data_only=True)
        try:
            for row_number,row in enumerate(book[book.sheetnames[0]].iter_rows(values_only=True),1):
                if not isinstance(row[0],(int,float)) or int(row[0])!=row[0]:
                    continue
                number=int(row[0]); original=str(row[1]); correction=None
                start=pd.Timestamp(original)
                if number in (37,38,39,40,41):
                    require(start.year==2015 and start.month==1 and start.day==2,'Unexpected year discrepancy')
                    start=start.replace(year=2016);correction='2015 -> 2016; matches workbook label date'
                end=None
                if row[2] is not None:
                    clock=str(row[2]).strip()
                    end=pd.Timestamp(f'{start.date()} {clock}')
                    require(end>=start,'Annotation end precedes start; no inferred rollover')
                records.append({'attack_id':number,'excel_row':row_number,'original_start':original,
                    'original_end':None if row[2] is None else str(row[2]),'start':start,'end':end,
                    'year_correction':correction,'timed':end is not None,'attack_point':str(row[3])})
        finally:
            book.close()
    return pd.DataFrame(records)


def metrics(predictions, label_column):
    y=predictions[label_column].to_numpy(bool); a=predictions.alarm.to_numpy(bool)
    tn,fp,fn,tp=confusion_matrix(y,a,labels=[False,True]).ravel()
    return {'windows':len(y),'attack_windows':int(y.sum()),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),
        'precision':float(precision_score(y,a,zero_division=0)), 'recall':float(recall_score(y,a,zero_division=0)),
        'f1':float(f1_score(y,a,zero_division=0)), 'false_positive_fraction':None if not (~y).sum() else float(fp/(~y).sum()),
        'roc_auc':None if len(np.unique(y))<2 else float(roc_auc_score(y,predictions.score)),
        'average_precision':None if not y.any() else float(average_precision_score(y,predictions.score))}


def inputs(root):
    here=Path(__file__).resolve().parent
    return [root/'data/raw/swat/SWaT_Dataset_Attack_v0.xlsx',root/'data/raw/swat/List_of_attacks_Final.xlsx',
        root/'data/processed/swat/partitioned_scaled_v1/metadata.json',
        root/'configs/swat/scaling_v1/scaler_parameters.csv',
        root/BASE/'provenance.json',root/BASE/'lagged_cross_ridge/initial_model.bin',
        root/BASE/'lagged_cross_ridge/initial_configuration.json',
        here/'run_swat_attack_evaluation.py',here/'swat_attack_protocol_v1.json',here/'swat_attack_dependencies.json',
        here/'swat_bounded_detectors.py',here/'adaptation_governance/windows.py',here/'adaptation_governance/__init__.py']


def hashes(root):
    return {str(p.relative_to(root)):digest(p) for p in inputs(root)}


def freeze(root):
    here=Path(__file__).resolve().parent
    expected=json.loads((here/'swat_attack_dependencies.json').read_text())
    for name, value in expected.items():
        require(digest(here/name)==value,f'Reviewed dependency differs: {name}')
    require(not (root/OUTPUT).exists() and not (root/(OUTPUT+'.attempt.json')).exists(),'Evaluation already attempted')
    lock=root/LOCK;lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('x') as stream:
        json.dump({'inputs_sha256':hashes(root),'protocol':json.loads((here/'swat_attack_protocol_v1.json').read_text())},stream,indent=2)
    print(f'Frozen input lock: {lock}')


def evaluate(root, work, protocol):
    source=root/'data/processed/swat/partitioned_scaled_v1'
    channels=json.loads((source/'metadata.json').read_text())['process_channels']
    numeric=json.loads((root/BASE/'provenance.json').read_text())['numeric_channels']
    require(len(channels)==51 and len(numeric)==25 and set(numeric)<=set(channels),'Unexpected channel schema')
    frame, notices=read_attack(root/'data/raw/swat/SWaT_Dataset_Attack_v0.xlsx',channels)
    expected=protocol['expected_audit']
    require(len(frame)==expected['rows'],'Attack row count differs from audited source')
    require(frame.original_label.value_counts().to_dict()==expected['label_counts'],'Label counts differ from audit')
    require(str(frame.timestamp.iloc[0])==expected['first'] and str(frame.timestamp.iloc[-1])==expected['last'],'Clock limits differ from audit')
    require(frame.timestamp.diff().iloc[1:].dt.total_seconds().value_counts().to_dict()=={float(k):v for k,v in expected['step_counts'].items()},'Clock intervals differ from audit')
    p=pd.read_csv(root/'configs/swat/scaling_v1/scaler_parameters.csv',float_precision='round_trip')
    require(p.channel.tolist()==channels,'Scaler channel order mismatch')
    require(np.isfinite(p.centre).all() and np.isfinite(p.scale).all() and (p.scale>0).all(),'Invalid saved scaler')
    values=(frame[channels].to_numpy(float)-p.centre.to_numpy())/p.scale.to_numpy()
    require(np.isfinite(values).all(),'Nonfinite scaled telemetry')
    ends, excluded=grid(frame.timestamp)
    labels=np.array([normalize_label(x) for x in frame.original_label],bool)
    cumulative=np.r_[0,np.cumsum(labels)]
    y=cumulative[ends+1]-cumulative[ends-64]>0
    artifact=root/BASE/'lagged_cross_ridge/initial_model.bin'
    model_bytes=artifact.read_bytes();model=pickle.loads(model_bytes)
    require(model.kind=='lagged_cross_ridge' and model.channels==25,'Wrong initial detector')
    config=json.loads((root/BASE/'lagged_cross_ridge/initial_configuration.json').read_text())
    threshold=float(config['threshold']);require(np.isfinite(threshold) and threshold>0,'Invalid fixed threshold')
    scores=[]
    for offset in range(0,len(ends),2000):
        features=detector_features(values[:,[channels.index(c) for c in numeric]],ends[offset:offset+2000])
        scores.extend(-model.score_samples(features))
    scores=np.asarray(scores);require(np.isfinite(scores).all(),'Nonfinite detector scores')
    predictions=pd.DataFrame({'timestamp':frame.timestamp.iloc[ends].to_numpy(),
        'support_start':frame.timestamp.iloc[ends-64].to_numpy(),'source_excel_row':frame.source_excel_row.iloc[ends].to_numpy(),
        'score':scores,'threshold':threshold,'alarm':scores>threshold,'workbook_attack':y,
        'endpoint_original_label':frame.original_label.iloc[ends].to_numpy()})
    ep=episodes(pd.DatetimeIndex(frame.timestamp),labels)
    require(len(ep)==expected['normalized_episodes'],'Episode count differs from audit')
    ann=annotations(root/'data/raw/swat/List_of_attacks_Final.xlsx')
    require(ann.attack_id.tolist()==list(range(1,42)),'Unexpected attack-list IDs')
    require(ann.loc[~ann.timed,'attack_id'].tolist()==[5,9,12,15,18],'Unexpected untimed entries')
    # Secondary labels use only declared timed intervals. Untimed entries remain unresolved.
    listed=np.zeros(len(frame),dtype=bool)
    reconciliation=[]
    for row in ann.loc[ann.timed].to_dict('records'):
        mask=frame.timestamp.between(row['start'],row['end']).to_numpy()
        listed|=mask
        reconciliation.append({**row,'observed_rows':int(mask.sum()),'workbook_attack_rows':int(labels[mask].sum()),
            'workbook_normal_rows':int((~labels[mask]).sum())})
    prefix=np.r_[0,np.cumsum(listed)]
    predictions['attack_list_attack']=prefix[ends+1]-prefix[ends-64]>0
    ep_report=event_results(ep,predictions)
    ann_report=event_results(ann.loc[ann.timed],predictions)
    results={'primary_workbook':metrics(predictions,'workbook_attack'),
        'secondary_timed_attack_list':metrics(predictions,'attack_list_attack'),
        'labelled_episodes':len(ep),'detected_labelled_episodes':int(ep_report.detected.sum()),
        'assessable_labelled_episodes':int(ep_report.assessable.sum()),
        'timed_attack_list_entries':len(ann_report),'detected_timed_entries':int(ann_report.detected.sum()),
        'threshold':threshold,'excluded_grid_endpoints':len(excluded),
        'warning':'Secondary attack-list negatives include unresolved entries; not established benign observations.',
        'adaptation_performed':False,'point_adjustment':False,'reader_warnings':notices}
    predictions.to_parquet(work/'predictions.parquet',index=False)
    frame[['timestamp','source_excel_row','original_label']].to_parquet(work/'original_labels.parquet',index=False)
    excluded.to_csv(work/'excluded_endpoints.csv',index=False)
    ep_report.to_csv(work/'labelled_episode_results.csv',index=False)
    ann_report.to_csv(work/'attack_list_event_results.csv',index=False)
    ann.to_csv(work/'annotation_register.csv',index=False)
    pd.DataFrame(reconciliation).to_csv(work/'annotation_reconciliation.csv',index=False)
    write_json(work/'metrics.json',results)
    return results


def run(root):
    lock=json.loads((root/LOCK).read_text());require(hashes(root)==lock['inputs_sha256'],'Frozen input changed')
    require(lock['protocol']==json.loads((Path(__file__).resolve().parent/'swat_attack_protocol_v1.json').read_text()),'Lock protocol differs from frozen file')
    out=root/OUTPUT;require(not out.exists(),'Output exists')
    attempt=root/(OUTPUT+'.attempt.json');attempt.parent.mkdir(parents=True,exist_ok=True)
    with attempt.open('x') as stream:
        json.dump({'status':'started','time':datetime.now(timezone.utc).isoformat()},stream)
    work=Path(tempfile.mkdtemp(prefix='.swat_attack_',dir=out.parent))
    try:
        with threadpool_limits(2):
            results=evaluate(root,work,lock['protocol'])
        require(hashes(root)==lock['inputs_sha256'],'Input changed during evaluation')
        write_json(work/'frozen_lock.json',lock)
        write_json(work/'provenance.json',{'input_hashes':lock['inputs_sha256'],'no_fitting':True,'no_adaptation':True,
            'grid':'source-first timestamp +64+10k seconds; no gap compression','full_support_seconds':65})
        work.rename(out);write_json(attempt,{'status':'completed','output':str(out)})
    except Exception as exc:
        write_json(attempt,{'status':'failed','error':repr(exc)})
        shutil.rmtree(work,ignore_errors=True)
        raise
    print(json.dumps(results,indent=2));print(f'Saved: {out}')
    print('Frozen original-attack sensitivity only; no poisoning defense evaluation or tuning.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze',action='store_true');group.add_argument('--run',action='store_true')
    args=parser.parse_args();project=Path(__file__).resolve().parent.parent
    freeze(project) if args.freeze else run(project)
