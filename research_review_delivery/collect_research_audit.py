"""Collect saved research records only; no training, scoring or raw-data reads."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile


STAGES = ('wadi_baseline_equivalence_v1', 'wadi_model_retraining_v1',
          'wadi_candidate_feasibility_v1', 'wadi_detector_comparison_v1')
TABLES = {
    'wadi_baseline_equivalence_v1': [('summary.csv', 2)],
    'wadi_model_retraining_v1': [('summary.csv', 4)],
    'wadi_candidate_feasibility_v1': [('summary.csv', 39), ('probe_sensitivity.csv', 234)],
    'wadi_detector_comparison_v1': [('all_conditions.csv', 78), ('all_probes.csv', 468),
                                    ('screening_decision.csv', 2)],
}


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def is_true(value):
    text = str(value).strip().lower()
    if text not in ('true', 'false', '0', '1'):
        raise ValueError(f'Unexpected boolean field: {value!r}')
    return text in ('true', '1')


def alarm_blocks(path, name):
    import pandas as pd
    frame = pd.read_parquet(path, columns=['timestamp', 'alarm'])
    times = pd.DatetimeIndex(pd.to_datetime(frame['timestamp']))
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError(f'Invalid saved prediction timestamps: {name}')
    if not frame['alarm'].isin([True, False]).all():
        raise ValueError(f'Invalid saved alarm values: {name}')
    origin = times[0] - pd.Timedelta(seconds=64)
    block = ((times - origin).total_seconds() // 14400).astype(int)
    frame = frame.assign(block=block)
    report = []
    for number, group in frame.groupby('block', sort=True):
        report.append({'detector': name, 'four_hour_block': int(number),
            'block_start': str(origin + pd.Timedelta(hours=int(number)*4)),
            'windows': len(group), 'alarm_windows': int(group['alarm'].sum()),
            'alarm_fraction': float(group['alarm'].mean())})
    return report


def collect(root):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    parent = root / 'outputs/research_records'
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / ('design_audit_' + stamp)
    work = Path(tempfile.mkdtemp(prefix='audit_work_', dir=parent))
    inventory, checks, highlights = [], [], {}
    def copy_record(path):
        relative = path.relative_to(root)
        if path.stat().st_size > 16 * 1024 * 1024:
            inventory.append({'path': str(relative), 'copied': False, 'reason': 'over_16_MiB'})
            return
        destination = work / 'records' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        inventory.append({'path': str(relative), 'copied': True,
                          'bytes': path.stat().st_size, 'sha256': sha(path)})
    try:
        for stage in STAGES:
            folder = root / 'outputs/integration' / stage
            for filename, expected in TABLES[stage]:
                path = folder / filename
                record = {'stage': stage, 'table': filename, 'expected_rows': expected,
                          'present': path.is_file()}
                if path.is_file():
                    data = rows(path)
                    record.update(rows=len(data), expected_row_count_matches=len(data) == expected)
                    if filename == 'screening_decision.csv':
                        highlights['detector_screening'] = data
                    elif filename == 'summary.csv' and stage == 'wadi_model_retraining_v1':
                        highlights['model_retraining'] = data
                    elif filename == 'summary.csv' and stage == 'wadi_candidate_feasibility_v1':
                        highlights['candidate_feasibility'] = {
                            'rows': len(data), 'eligible_rows': sum(
                                is_true(row['eligible_for_further_development']) for row in data)}
                checks.append(record)
            if folder.is_dir():
                for path in sorted(folder.rglob('*')):
                    if path.is_file() and path.suffix.lower() in ('.csv', '.json', '.jsonl', '.txt'):
                        copy_record(path)
        # Retain earlier exploratory results rather than only the recent screens.
        pilots = root / 'outputs/pilots'
        if pilots.is_dir():
            for folder in sorted(pilots.iterdir()):
                if folder.is_dir():
                    for name in ('summary.csv', 'configuration.json', 'policy.json'):
                        path = folder / name
                        if path.is_file():
                            copy_record(path)
        blocks, block_errors = [], []
        for name in ('lagged_cross_ridge', 'small_autoencoder'):
            path = root / 'outputs/integration/wadi_detector_comparison_v1' / name / 'full_development_static.parquet'
            if path.is_file():
                try:
                    blocks.extend(alarm_blocks(path, name))
                    inventory.append({'path': str(path.relative_to(root)), 'copied': False,
                        'reason': 'aggregated_only', 'sha256': sha(path)})
                except Exception as error:
                    block_errors.append({'detector': name, 'error': repr(error)})
        if blocks:
            with (work / 'saved_alarm_blocks.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(blocks[0]))
                writer.writeheader()
                writer.writerows(blocks)
        status = {
            'collected_at_utc': stamp, 'stage_checks': checks, 'highlights': highlights,
            'all_expected_tables_present_and_sized': all(
                r['present'] and r.get('expected_row_count_matches', False) for r in checks),
            'saved_prediction_block_errors': block_errors,
            'record_files_copied': sum(r['copied'] for r in inventory),
            'model_training_or_scoring_performed': False,
            'raw_process_data_read': False, 'reserved_test_predictions_read': False,
            'interpretation': 'File/row-count audit only; no independent numerical reproduction or scientific validation.',
            'collector_sha256': sha(Path(__file__)),
        }
        (work / 'audit_status.json').write_text(json.dumps(status, indent=2) + '\n')
        (work / 'record_inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
        (work / 'README.md').write_text(
            '# Saved-evidence audit\n\n'
            'This bundle contains saved research tables, plans and logs, plus an optional '
            'four-hour aggregation of existing detector predictions. No model was fitted '
            'or rescored, and no raw datasets or reserved-test predictions were read.\n\n'
            'Alert timing is descriptive association, not a diagnosis or a false-positive '
            'label. Do not remove blocks or retune gates based on this audit. File counts '
            'and hashes do not independently validate the numerical or scientific claims.\n')
        work.rename(output)
        archive = output.with_suffix('.zip')
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(output.rglob('*')):
                if path.is_file():
                    bundle.write(path, Path(output.name) / path.relative_to(output))
        print('SAVED-EVIDENCE AUDIT')
        print('Expected tables present and correctly sized:', status['all_expected_tables_present_and_sized'])
        print('Record files copied:', status['record_files_copied'])
        print('Block aggregation errors:', len(block_errors))
        print('\nReported detector screening:')
        for row in highlights.get('detector_screening', []):
            print(row)
        print('\nCandidate feasibility:', highlights.get('candidate_feasibility', 'Unavailable'))
        if blocks:
            print('\nFour-hour saved alarm fractions:')
            for row in blocks:
                print(row['detector'], 'block', row['four_hour_block'], f"{row['alarm_fraction']:.6f}")
        print(f'\nAudit directory: {output}')
        print(f'Audit archive: {archive}')
        print('Original experimental files unchanged. No new experiment performed.')
        return output
    except Exception:
        (work / 'INCOMPLETE.txt').write_text('Incomplete collection; inspect before use.\n')
        print(f'Incomplete audit retained: {work}')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'AdaptationGovernance')
    collect(parser.parse_args().root.expanduser().resolve())
