"""Reject misleading archive profiling evidence using game-data-free samples."""
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    'archive_io_bench', Path(__file__).resolve().parents[1] / 'scripts/archive_io_bench.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class ArchiveTraceTests(unittest.TestCase):
    def report(self, **updates):
        row = dict(schema='1', archive='1', offset='24', output_bytes='4',
                   requested_bytes='4', completed_bytes='4', read_calls='1', codec='0',
                   read_ms='0.01', decode_ms='', service_ms='0.02', worker_cpu_ms='',
                   scratch_capacity_bytes='0', retained_scratch_bytes='0', success='1', dropped='0')
        row.update(updates)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.csv'
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
                writer.writerow(row)
            return bench.summarize_trace(path)

    def test_missing_cost_is_unavailable(self):
        report = self.report()
        self.assertIsNone(report['codecs']['0']['decode_ms'])
        self.assertIsNone(report['codecs']['0']['worker_cpu_ms'])
        self.assertIsNone(report['queue_wait_ms'])
        self.assertEqual(report['codecs']['0']['read_ms_observations'], 1)

    def test_reject_failures_missing_bytes_and_drops(self):
        for changes in ({'success': '0'}, {'completed_bytes': '3'}, {'dropped': '1'},
                        {'codec': '3'}, {'schema': '2'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.report(**changes)

    def test_reject_scratch_cap_violation(self):
        with self.assertRaises(ValueError):
            self.report(retained_scratch_bytes=str(1024 * 1024 + 1))

    def test_reject_invalid_durations(self):
        for duration in ('nan', 'inf', '-1'):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                self.report(read_ms=duration)

    def test_reject_negative_accounting(self):
        with self.assertRaises(ValueError):
            self.report(read_calls='-1')

    def test_timeline_reports_extraction_concurrency(self):
        self.assertEqual(self.report(start_ms='0.1', thread_id='7')['peak_extraction_concurrency'], 1)
        self.assertIsNone(self.report()['peak_extraction_concurrency'])


if __name__ == '__main__':
    unittest.main()
