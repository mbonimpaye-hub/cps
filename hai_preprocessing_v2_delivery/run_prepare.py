"""HAI 21.03 normal-data audit and deterministic preprocessing. No test reads."""
import argparse
import csv
import gzip
import hashlib
import json
import platform
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROLES = ('detector_fit', 'context_fit', 'calibration', 'protected_reference',
         'development', 'benign_test')



def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def locate(root):
    if root.name != 'hai-21.03':
        root = root / 'hai-21.03'
    if not root.is_dir():
        raise ValueError('Pass the clone directory or its hai-21.03 subdirectory.')
    files = []
    for i in range(1, 4):
        choices = [root / f'train{i}.csv', root / f'train{i}.csv.gz']
        choices = [p for p in choices if p.is_file()]
        if not choices:
            raise ValueError(f'Missing train{i}.csv or .csv.gz in {root}')
        # Prefer the decompressed file; do not merge duplicate representations.
        files.append(choices[0])
    return root, files


def read_normal(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as f:
        header = next(csv.reader(f))
    names = [s.strip() for s in header]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate normalized column names')
    frame = pd.read_csv(path, float_precision='round_trip')
    frame.columns = names
    if len(frame) < 100:
        raise ValueError('Too few observations')
    time = pd.to_datetime(frame.iloc[:, 0], format='%Y-%m-%d %H:%M:%S', errors='raise')
    delta = time.diff().dt.total_seconds().iloc[1:]
    if not delta.eq(1).all():
        raise ValueError(f'{path.name}: non-unit, duplicate or backward timestamp step')
    labels = [c for c in names[1:] if c.lower().startswith('attack')]
    channels = [c for c in names[1:] if c not in labels]
    if not channels:
        raise ValueError('No process channels')
    for c in labels:
        values = pd.to_numeric(frame[c], errors='raise')
        if not values.eq(0).all():
            raise ValueError(f'Nonzero or missing training label: {c}')
    values = frame[channels].apply(pd.to_numeric, errors='raise').astype('float64')
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError('Missing or nonfinite process values; no automatic imputation')
    if any(c in channels for c in ('timestamp', 'source_file', 'source_row')):
        raise ValueError('Provenance column collision')
    values.insert(0, 'source_row', np.arange(len(frame), dtype=np.int64))
    values.insert(0, 'source_file', path.name)
    values.insert(0, 'timestamp', time)
    return values, channels, labels, names


def segments(n, source):
    name = source.replace('.gz', '')
    if name == 'train1.csv':
        roles, bounds = ['detector_fit'], [0, n]
    elif name == 'train2.csv':
        roles = ['context_fit', 'calibration', 'protected_reference']
        bounds = [0, (2*n)//5, (4*n)//5, n]
    elif name == 'train3.csv':
        roles, bounds = ['development', 'benign_test'], [0, (3*n)//5, n]
    else:
        raise ValueError('Unexpected source file')
    return [(role, a, b) for role, a, b in zip(roles, bounds[:-1], bounds[1:])]


def parameters(frame, channels):
    x = frame[channels]
    centre = x.median()
    iqr = x.quantile(.75) - x.quantile(.25)
    span = x.max() - x.min()
    # Fixed relative floor bounds the training magnitude without deleting tails.
    scale = np.maximum(iqr, .01 * span)
    scale = scale.where(span.gt(0), 1.)
    return pd.DataFrame({'channel': channels, 'centre': centre.to_numpy(),
                         'scale': scale.to_numpy(), 'training_iqr': iqr.to_numpy(),
                         'training_range': span.to_numpy(),
                         'constant_in_training': span.eq(0).to_numpy()})


def run(raw, out, prepare=False):
    root, paths = locate(raw)
    out = out.resolve()
    if out.exists():
        raise FileExistsError(out)
    if out == root.resolve() or root.resolve() in out.parents:
        raise ValueError('Output must be outside the raw dataset directory')
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='.hai-work-', dir=out.parent))
    try:
        manifest, plan, audits, channel_stats, fits = [], [], [], [], []
        schema = None
        previous_end = None
        # First pass audits all three normal files. Never opens test files.
        for path in paths:
            digest = sha(path)
            print('Auditing', path.name, flush=True)
            frame, channels, labels, header = read_normal(path)
            if schema is not None and schema != channels:
                raise ValueError('Ordered process schema differs between training files')
            schema = channels
            if previous_end is not None and frame.timestamp.iloc[0] <= previous_end:
                raise ValueError('Sources overlap or are not in chronological order')
            previous_end = frame.timestamp.iloc[-1]
            manifest.append({'file': path.name, 'sha256': digest, 'bytes': path.stat().st_size})
            audits.append({'file': path.name, 'rows': len(frame), 'channels': len(channels),
                           'first': str(frame.timestamp.iloc[0]), 'last': str(frame.timestamp.iloc[-1]),
                           'label_columns': labels, 'original_header': header})
            for c in channels:
                x = frame[c]
                channel_stats.append({'file': path.name, 'channel': c, 'minimum': float(x.min()),
                                      'maximum': float(x.max()), 'unique': int(x.nunique())})
            for role, a, b in segments(len(frame), path.name):
                plan.append({'source': path.name, 'partition': role, 'start_row': a,
                             'end_row_exclusive': b, 'rows': b-a,
                             'first_timestamp': str(frame.timestamp.iloc[a]),
                             'last_timestamp': str(frame.timestamp.iloc[b-1])})
                if prepare:
                    dest = work / 'original' / role
                    dest.mkdir(parents=True, exist_ok=True)
                    piece = frame.iloc[a:b]
                    target = dest / (path.name.replace('.csv.gz', '').replace('.csv', '') + '.parquet')
                    piece.to_parquet(target, index=False)
                    pd.testing.assert_frame_equal(piece.reset_index(drop=True), pd.read_parquet(target))
                    if role == 'detector_fit':
                        fits.append(piece[channels])
            if sha(path) != digest:
                raise ValueError('Source changed during read')
        if prepare:
            par = parameters(pd.concat(fits, ignore_index=True), schema)
            par.to_csv(work / 'scaler_parameters.csv', index=False)
            # Read back the exact saved parameters before transformation.
            saved = pd.read_csv(work / 'scaler_parameters.csv', float_precision='round_trip')
            np.testing.assert_array_equal(par['scale'], saved['scale'])
            np.testing.assert_array_equal(par['centre'], saved['centre'])
            for src in sorted((work / 'original').rglob('*.parquet')):
                frame = pd.read_parquet(src)
                frame[schema] = (frame[schema].to_numpy() - saved.centre.to_numpy()) / saved.scale.to_numpy()
                if not np.isfinite(frame[schema].to_numpy()).all():
                    raise ValueError('Nonfinite scaled values')
                target = work / 'scaled' / src.relative_to(work / 'original')
                target.parent.mkdir(parents=True, exist_ok=True)
                frame.to_parquet(target, index=False)
                pd.testing.assert_frame_equal(frame, pd.read_parquet(target))
        pd.DataFrame(channel_stats).to_csv(work / 'channels.csv', index=False)
        pd.DataFrame(plan).to_csv(work / 'partition_plan.csv', index=False)
        summary = {'dataset': 'HAI 21.03', 'mode': 'prepare' if prepare else 'audit',
                   'files': audits, 'source_manifest': manifest, 'channels': schema,
                   'partition_rule': 'train1 detector_fit; train2 context/calibration/reference 40/40/20; train3 development/reserved normal 60/40',
                   'scaling': 'train1-only median; max(IQR, 0.01*range); constants scale 1',
                   'test_telemetry_read': False, 'imputation': False, 'clipping': False,
                   'model_fitting': False, 'python': platform.python_version(),
                   'numpy': np.__version__, 'pandas': pd.__version__,
                   'script_sha256': sha(Path(__file__)),
                   'window_rule': 'Build separately within each source and partition; never bridge boundaries.'}
        (work / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        work.rename(out)
        print(pd.DataFrame(audits)[['file', 'rows', 'channels', 'first', 'last']].to_string(index=False))
        print(pd.DataFrame(plan).to_string(index=False))
        print('Saved:', out)
        print('No detector fitted. Test telemetry not opened.')
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    run(args.raw.expanduser(), args.out.expanduser(), args.prepare)
