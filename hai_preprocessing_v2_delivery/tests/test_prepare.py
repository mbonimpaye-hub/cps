import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import run_prepare as r


class Tests(unittest.TestCase):
    def make(self, root):
        raw = root / 'hai-21.03'
        raw.mkdir()
        for i in range(1, 4):
            pd.DataFrame({'time': pd.date_range(f'2021-03-0{i}', periods=200, freq='s'),
                          'P1': np.arange(200, dtype=float), 'P2': np.ones(200),
                          'attack': np.zeros(200)}).to_csv(raw / f'train{i}.csv', index=False)
        (raw / 'test1.csv').write_text('DO NOT READ')
        return raw

    def test_complete_roundtrip_reserved_untouched_and_fit_only_scale(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            raw = self.make(root)
            before = {p.name: r.sha(p) for p in raw.iterdir()}
            original = pd.read_csv
            def guarded(path, *a, **kw):
                self.assertNotIn('test1', str(path))
                return original(path, *a, **kw)
            with patch.object(pd, 'read_csv', side_effect=guarded):
                r.run(raw, root / 'out', True)
            self.assertEqual(before, {p.name: r.sha(p) for p in raw.iterdir()})
            self.assertEqual(len(list((root / 'out/original').rglob('*.parquet'))), 6)
            par = pd.read_csv(root / 'out/scaler_parameters.csv')
            self.assertEqual(par.centre.iloc[0], 99.5)
            self.assertEqual(par.scale.iloc[1], 1)
            with self.assertRaises(FileExistsError):
                r.run(raw, root / 'out', True)

    def test_missingness_and_timestamp_gap_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            raw = self.make(Path(d))
            p = raw / 'train1.csv'
            frame = pd.read_csv(p)
            frame.loc[4, 'time'] = frame.loc[3, 'time']
            frame.to_csv(p, index=False)
            with self.assertRaises(ValueError): r.read_normal(p)
            frame.loc[4, 'time'] = '2021-03-01 00:00:04'
            frame['P1'] = frame['P1'].astype(object)
            frame.loc[4, 'P1'] = 'invalid'
            frame.to_csv(p, index=False)
            with self.assertRaises(ValueError): r.read_normal(p)

    def test_labels_never_features_and_nonzero_stops(self):
        with tempfile.TemporaryDirectory() as d:
            raw = self.make(Path(d))
            p = raw / 'train1.csv'
            _, channels, labels, _ = r.read_normal(p)
            self.assertEqual(channels, ['P1', 'P2'])
            self.assertEqual(labels, ['attack'])
            frame = pd.read_csv(p)
            frame.loc[0, 'attack'] = 1
            frame.to_csv(p, index=False)
            with self.assertRaises(ValueError): r.read_normal(p)

    def test_partition_coverage_and_no_overlap(self):
        plan = r.segments(226801, 'train2.csv')
        self.assertEqual(plan[0][1], 0)
        self.assertEqual(plan[-1][2], 226801)
        self.assertEqual([b-a for _, a, b in plan], [90720, 90720, 45361])
        self.assertEqual(r.segments(478801, 'train3.csv')[0][2], 287280)
        self.assertTrue(all(a[2] == b[1] for a, b in zip(plan, plan[1:])))

    def test_future_partition_cannot_change_scaler(self):
        x = pd.DataFrame({'x': np.arange(200.)})
        cutoff = 60
        a = r.parameters(x.iloc[:cutoff], ['x'])
        x.loc[cutoff:, 'x'] = 1e8
        pd.testing.assert_frame_equal(a, r.parameters(x.iloc[:cutoff], ['x']))


    def test_later_files_cannot_change_saved_scaler(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            raw = self.make(root)
            r.run(raw, root / 'first', True)
            for i in (2, 3):
                path = raw / f'train{i}.csv'
                frame = pd.read_csv(path)
                frame['P1'] = frame['P1'] + 1000000
                frame.to_csv(path, index=False)
            r.run(raw, root / 'second', True)
            self.assertEqual((root / 'first/scaler_parameters.csv').read_bytes(),
                             (root / 'second/scaler_parameters.csv').read_bytes())

    def test_overlapping_sources_stop_without_output(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            raw = self.make(root)
            frame = pd.read_csv(raw / 'train2.csv')
            frame['time'] = pd.date_range('2021-03-01', periods=200, freq='s')
            frame.to_csv(raw / 'train2.csv', index=False)
            with self.assertRaises(ValueError): r.run(raw, root / 'out', True)
            self.assertFalse((root / 'out').exists())

if __name__ == '__main__': unittest.main()
