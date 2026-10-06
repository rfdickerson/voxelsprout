#!/usr/bin/env python3
"""Synthetic performance reporter checks; no GPU or retail content required."""
import importlib.util
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SOURCE = Path(__file__).resolve().parents[1] / 'scripts/iridius_bench.py'
spec = importlib.util.spec_from_file_location('iridius_bench', SOURCE)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class PerformanceReporterTests(unittest.TestCase):
    def test_activation_extension_is_versioned_and_preserves_costs(self):
        self.assertIsNone(bench.summarize_activation([{'frame': '1'}]))
        row = dict.fromkeys(bench.ACTIVATION_METRICS, '0')
        row.update(frame='2', activation_version='1', schedule_resolve_ms='4',
                   streamer_callbacks_ms='6', schedule_reservation_checks='12000')
        report = bench.summarize_activation([row])
        self.assertEqual(report['metrics']['schedule_resolve_ms']['max'], 4)
        self.assertEqual(report['outliers'][0]['schedule_reservation_checks'], '12000')
        for invalid in [dict(row, activation_version=''), dict(row, activation_version='2'),
                        dict(row, schedule_gather_ms=''), dict(row, schedule_resolve_ms='nan'),
                        dict(row, schedule_resolve_ms='-1'),
                        dict(row, schedule_candidate_checks='1.5')]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                bench.summarize_activation([row, invalid])

    def test_publication_extension_preserves_oversized_work_and_missing_data(self):
        self.assertIsNone(bench.summarize_publication([{'frame': '1'}]))
        row = dict.fromkeys(bench.PUBLICATION_METRICS, '0')
        row.update(frame='1', publication_version='1', publication_allowance_ms='1',
                   publication_slice_limit_ms='0.25', publication_consumed_ms='3',
                   publication_largest_slice_ms='3', publication_largest_stage='cell',
                   publication_slices='1', publication_slice_overruns='1')
        report = bench.summarize_publication([row])
        self.assertFalse(report['complete_coverage'])
        self.assertEqual(report['allowance_exceeded_frames'], 1)
        self.assertEqual(report['metrics']['publication_consumed_ms']['max'], 3)
        for stage in bench.PUBLICATION_STAGES:
            attributed = bench.summarize_publication([dict(row, publication_largest_stage=stage)])
            self.assertEqual(attributed['outliers'][0]['publication_largest_stage'], stage)
        for invalid in [dict(row, publication_version=''),
                        dict(row, publication_largest_stage='unknown'),
                        dict(row, publication_consumed_ms=''),
                        dict(row, publication_consumed_ms='nan'),
                        dict(row, publication_consumed_ms='-1')]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                bench.summarize_publication([row, invalid])

    def test_power_configuration_records_policy_and_ac(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {
                'firmware/acpi/platform_profile': 'balanced\n',
                'devices/system/cpu/cpufreq/policy0/scaling_governor': 'powersave\n',
                'devices/system/cpu/cpufreq/policy0/energy_performance_preference': 'balance_performance\n',
                'class/power_supply/ADP0/type': 'Mains\n',
                'class/power_supply/ADP0/online': '1\n',
                'class/power_supply/BAT0/type': 'Battery\n',
            }
            for name, value in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(value)
            policy = bench.power_configuration(root)
            self.assertEqual(policy['platform_profile'], 'balanced')
            self.assertEqual(policy['mains_online'], {'ADP0': '1'})
            self.assertEqual(policy['cpu_policies']['policy0'], {
                'governor': 'powersave', 'energy_performance_preference': 'balance_performance'})

    def test_unavailable_power_configuration_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(bench.power_configuration(Path(tmp)), {
                'platform_profile': None, 'cpu_policies': {}, 'mains_online': {}})

    def test_power_policy_and_ac_changes_invalidate_budget(self):
        log = ('selected GPU: synthetic\n'
               'window: logical 768x432, framebuffer 768x432\n'
               'swapchain ready: images=3, extent=768x432, presentMode=MAILBOX\n')
        policy = {'platform_profile': 'balanced', 'cpu_policies': {}, 'mains_online': {'ADP0': '1'}}
        host = bench.hardware(log, power_policy=policy)
        for changed in [dict(policy, platform_profile='performance'),
                        dict(policy, mains_online={'ADP0': '0'}),
                        dict(policy, cpu_policies={'policy0': {
                            'governor': 'performance', 'energy_performance_preference': 'performance'}})]:
            with self.subTest(policy=changed), self.assertRaisesRegex(ValueError, 'uncalibrated hardware'):
                bench.validate_budget({'hardware': bench.hardware(log, power_policy=changed)},
                                      {'hardware': host})

    def test_run_rejects_power_policy_transition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(bench, 'power_configuration', side_effect=[
                    {'platform_profile': 'balanced'}, {'platform_profile': 'performance'}]), \
                    mock.patch.object(bench.subprocess, 'Popen', return_value=mock.Mock(pid=123)), \
                    mock.patch.object(bench.os, 'wait4', return_value=(123, 0, mock.Mock())):
                with self.assertRaisesRegex(ValueError, 'power policy changed during benchmark'):
                    bench.run_once(root / 'odai', root, root / 'run')
            self.assertTrue((root / 'run/runtime.log').is_file())
            self.assertFalse((root / 'run/run.json').exists())

    def test_render_quality_is_explicit(self):
        env = bench.environment(Path('/tmp/frames.csv'), render_scale=0.7, reflection_divisor=4)
        self.assertEqual(env['ODAI_RENDER_SCALE'], '0.7')
        self.assertEqual(env['ODAI_WATER_REFLECTION_DIVISOR'], '4')
        self.assertEqual(env['ODAI_WINDOW_SIZE'], bench.EXTENT)
        for scale in [float('nan'), 0.2, 1.1]:
            with self.assertRaises(ValueError):
                bench.environment(Path('/tmp/frames.csv'), render_scale=scale)

    def test_quality_changes_require_recalibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'budget.json'
            path.write_text(json.dumps({'route_sha256': 'same', 'resource_mode': 'streaming'}))
            result = {'route_sha256': 'same', 'resource_mode': 'streaming',
                      'render_quality': {'render_scale': 0.6, 'reflection_divisor': 4}}
            with self.assertRaisesRegex(ValueError, 'render quality changed'):
                bench.report_verdict(result, path)

    def test_native_quality_preset_identity(self):
        env = bench.environment(Path('/tmp/frames.csv'), quality='balanced')
        self.assertEqual(env['ODAI_QUALITY'], 'balanced')
        self.assertEqual(env['ODAI_WATER_REFLECTION_DIVISOR'], '4')
        self.assertEqual(env['ODAI_RENDER_SCALE'], '1')
        with self.assertRaises(ValueError):
            bench.environment(Path('/tmp/frames.csv'), quality='unknown')
        log = 'render-quality: preset=balanced ODAI_GI=off ODAI_TAA=1\n'
        self.assertEqual(bench.runtime_quality_settings(log, 'balanced')['ODAI_GI'], 'off')
        with self.assertRaisesRegex(ValueError, 'did not apply'):
            bench.runtime_quality_settings(log, 'high')
        with self.assertRaisesRegex(ValueError, 'did not apply'):
            bench.runtime_quality_settings('', 'balanced')

    def test_lighting_changes_require_recalibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'budget.json'
            quality = {'render_scale': 1, 'reflection_divisor': 4,
                       'preset_settings': {'preset': 'balanced', 'ODAI_GI': 'off'}}
            path.write_text(json.dumps({'route_sha256': 'same', 'render_quality': quality}))
            changed = dict(quality, preset_settings={'preset': 'balanced', 'ODAI_GI': 'on'})
            with self.assertRaisesRegex(ValueError, 'render quality changed'):
                bench.report_verdict({'route_sha256': 'same', 'render_quality': changed}, path)

    def timing_rows(self):
        rows = []
        for frame in range(6):
            row = dict(frame=str(frame), schema_version='3', interval_ms='8',
                       cpu_ms='7', gpu_ms='', gpu_submission_id='',
                       submission_id=str(10 + frame), render_attempted='1',
                       present_accepted='1', queued_frames='2', draw_calls='10', triangles='100')
            row.update({key: '0' for key in bench.PHASES})
            row['resident_cells'] = '0'
            row.update(tick_ms='1', render_ms='6', wait_acquire_ms='4',
                       cpu_work_ms='3', render_work_ms='2')
            if frame >= 2:
                row.update(gpu_submission_id=str(10 + frame - 2), gpu_ms=str(frame + 1))
            rows.append(row)
        rows[-1]['interval_ms'] = ''
        return rows

    def read_timing(self, rows, start=1, count=3):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'frames.csv'
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            return bench.measured_timing_rows(path, start, count)

    def test_reflection_culling_control(self):
        for enabled in (False, True):
            env = bench.environment(Path('/tmp/frames.csv'), reflection_material_culling=enabled)
            self.assertEqual(env['ODAI_REFLECTION_MATERIAL_CULLING'], '1' if enabled else '0')
        self.assertNotIn('ODAI_REFLECTION_MATERIAL_CULLING', bench.environment(Path('/tmp/frames.csv')))

    def test_120hz_jitter_limit_is_three_ms(self):
        intervals = {'median': 6, 'p95': 8, 'p99': 9, 'max': 10, 'long_frames': 0}
        report = {'summary': {'frame_interval_ms': intervals}}
        self.assertEqual(bench.validate_120hz(report), [])
        intervals['p99'] = 9.001
        self.assertTrue(any('p99_minus_median' in failure
                            for failure in bench.validate_120hz(report)))
        intervals['p99'] = 8.4
        self.assertEqual(bench.validate_120hz(report), [])

    def test_120hz_requires_mailbox_for_real_reports(self):
        timing = {'frame_interval_ms': {'median': 7, 'p95': 7, 'p99': 8,
                  'max': 9, 'long_frames': 0}}
        report = {'hardware': {'present_mode': 'FIFO'}, 'timing_runs': [timing] * 3}
        self.assertIn('PERF-001 requires selected MAILBOX presentation', bench.validate_120hz(report))
        report['hardware']['present_mode'] = 'MAILBOX'
        self.assertEqual(bench.validate_120hz(report), [])

    def test_preloaded_measurement_boundary(self):
        env = bench.environment(Path('/tmp/frames.csv'), preload_route=True)
        self.assertEqual(env['ODAI_BENCHMARK_PRELOAD'], '1')
        self.assertNotIn('ODAI_TOUR_STREAMING', env)
        self.assertEqual(bench.measurement_start('benchmark measurement start: frame=1800', True), 1800)
        self.assertEqual(bench.measurement_start('', False), bench.WARMUP)
        for log in ('', 'benchmark measurement start: frame=20',
                    'benchmark measurement start: frame=300\nbenchmark measurement start: frame=400'):
            with self.assertRaises(ValueError): bench.measurement_start(log, True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'budget.json'
            path.write_text(json.dumps({'route_sha256': 'route'}))
            with self.assertRaisesRegex(ValueError, 'resource mode'):
                bench.report_verdict({'route_sha256': 'route', 'resource_mode': 'preloaded'}, path)

    def test_three_frame_gpu_readback_tail(self):
        rows = self.timing_rows()
        rows.append(dict(rows[-1], frame='6', submission_id='16'))
        for frame, row in enumerate(rows):
            row['interval_ms'] = '8' if frame < 6 else ''
            row['gpu_submission_id'] = str(10 + frame - 3) if frame >= 3 else ''
            row['gpu_ms'] = str(frame + 1) if frame >= 3 else ''
        result = self.read_timing(rows)
        self.assertEqual([r['gpu_readback_frame'] for r in result], ['4', '5', '6'])
        self.assertEqual(bench.summarize_timing(result)['gpu_coverage'], 1.0)

    def test_gpu_pass_join_and_conditional_coverage(self):
        rows = self.timing_rows()
        for row in rows:
            row.update({key: '' for key in bench.GPU_PASSES})
        rows[3]['gpu_main_ms'] = '2.5' # submission from frame 1
        rows[4]['gpu_main_ms'] = '3.5'
        rows[5]['gpu_main_ms'] = '4.5'
        rows[4]['gpu_ssgi_ms'] = '0.5' # conditional pass, only frame 2
        result = self.read_timing(rows)
        self.assertEqual([r['gpu_main_ms'] for r in result], ['2.5','3.5','4.5'])
        self.assertEqual([r['gpu_ssgi_ms'] for r in result], ['', '0.5', ''])
        summary = bench.summarize_timing(result)
        self.assertEqual(summary['gpu_passes_ms']['gpu_main_ms']['median'], 3.5)
        self.assertEqual(summary['gpu_passes_ms']['gpu_ssgi_ms']['recorded_frames'], 1)
        self.assertNotIn('gpu_water_ms', summary['gpu_passes_ms'])
        rows[0]['gpu_main_ms'] = '1'
        with self.assertRaisesRegex(ValueError, 'originating submission'):
            self.read_timing(rows)

    def test_gpu_pass_rejects_nonfinite_and_negative(self):
        for value in ('nan', '-1'):
            rows = self.timing_rows()
            for row in rows: row['gpu_main_ms'] = ''
            rows[3]['gpu_main_ms'] = value
            with self.assertRaises(ValueError): self.read_timing(rows)

    def test_gpu_join_and_warmup_endpoint(self):
        rows = self.timing_rows()
        rows[0]['interval_ms'] = '90'  # warmup stall must not leak into frame 1
        rows[1]['interval_ms'] = '26'
        rows[1]['tick_ms'] = '25'
        result = self.read_timing(rows)
        self.assertEqual([r['frame'] for r in result], ['1', '2', '3'])
        self.assertEqual([r['gpu_ms'] for r in result], ['4', '5', '6'])
        self.assertEqual([r['gpu_readback_frame'] for r in result], ['3', '4', '5'])
        summary = bench.summarize_timing(result)
        self.assertEqual(summary['frame_interval_ms']['max'], 26)
        self.assertEqual(summary['phases_ms']['tick_ms']['max'], 25)
        self.assertEqual(summary['phases_ms']['wait_acquire_ms']['median'], 4)
        self.assertEqual(summary['tick_outliers'][0]['frame'], 1)
        self.assertEqual(summary['tick_outliers'][0]['tick_ms'], 25)
        self.assertEqual(summary['submissions']['skipped'], 0)
        self.assertEqual(summary['gpu_coverage'], 1)
        runs = [{'timing': summary, 'peak_rss_mb': 500}] * 3
        _, combined = bench.aggregate(runs, [{'allocations_p95': 3}] * 3)
        self.assertEqual(combined['phases_ms']['tick_ms']['max'], 25)
        self.assertEqual(combined['phases_ms']['wait_acquire_ms']['p95'], 4)
        self.assertEqual(combined['submissions']['skipped'], 0)

    def test_timing_csv_rejects_incomplete_or_ambiguous_samples(self):
        for mutation, message in (
            (lambda r: r[1].update(interval_ms=''), 'missing interval_ms'),
            (lambda r: r[1].update(wait_acquire_ms='nan'), 'invalid metric'),
            (lambda r: r[2].update(frame='1'), 'nonconsecutive'),
            (lambda r: r[3].update(gpu_submission_id='10'), 'duplicate GPU'),
            (lambda r: r[3].update(gpu_submission_id='99'), 'unknown'),
            (lambda r: r[3].update(gpu_submission_id=''), 'originating submission'),
            (lambda r: r[1].update(schema_version='1'), 'schema_version 3'),
            (lambda r: r[1].update(submission_id='10'), 'duplicate submission'),
        ):
            with self.subTest(message=message):
                rows = self.timing_rows()
                mutation(rows)
                with self.assertRaisesRegex(ValueError, message):
                    self.read_timing(rows)
        with self.assertRaisesRegex(ValueError, 'missing interval_ms'):
            self.read_timing(self.timing_rows(), start=5, count=1)

    def test_skipped_submission_keeps_wait_and_has_no_gpu_sample(self):
        rows = self.timing_rows()
        rows[1].update(submission_id='0', present_accepted='0', wait_acquire_ms='20')
        rows[3].update(gpu_submission_id='', gpu_ms='')
        result = self.read_timing(rows)
        self.assertEqual(result[0]['gpu_ms'], '')
        self.assertEqual(result[0]['wait_acquire_ms'], '20')
        # The strict gate rejects skipped frames even with smooth intervals.
        summary = {'frame_interval_ms': {'median': 8, 'p95': 8, 'p99': 8,
                   'max': 8, 'long_frames': 0}, 'submissions': {'skipped': 1}}
        self.assertIn('skipped: 1 frames', bench.validate_120hz({'summary': summary}))

    def test_percentiles_and_missing_samples(self):
        self.assertEqual(bench.percentile([1, 2, 3, 4, 5], .95), 4.8)
        with self.assertRaises(ValueError):
            bench.percentile([], .95)

    def test_frame_coverage_and_summary(self):
        row = {'cpu_ms': '4', 'gpu_ms': '5', 'interval_ms': '7',
               'draw_calls': '742', 'triangles': '2184000'}
        rows = [dict(row) for _ in range(100)]
        result = bench.summarize_timing(rows)
        self.assertEqual(result['cpu_frame_ms']['p95'], 4)
        self.assertEqual(result['triangles'], 2184000)
        self.assertEqual(result['frame_interval_ms']['p99'], 7)
        self.assertEqual(result['frame_interval_ms']['long_frames'], 0)
        for item in rows[:6]:
            item['gpu_ms'] = ''
        with self.assertRaisesRegex(ValueError, 'gpu_ms'):
            bench.summarize_timing(rows)

    def test_budget_pass_fail_and_hardware(self):
        hardware = {'cpu': 'a', 'gpu': 'b', 'extent': '768x432'}
        result = {'hardware': hardware, 'metrics': {'cpu_p95_ms': 9.7}}
        budget = {'hardware': hardware, 'baseline': {'cpu_p95_ms': 4.8},
                  'limits': {'cpu_p95_ms': 6}}
        self.assertIn('regression +102.1%', bench.validate_budget(result, budget)[0])
        result['metrics']['cpu_p95_ms'] = 5.5
        self.assertEqual(bench.validate_budget(result, budget), [])
        budget['hardware'] = dict(hardware, gpu='different')
        with self.assertRaisesRegex(ValueError, 'uncalibrated'):
            bench.validate_budget(result, budget)

    def test_csv_frame_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'samples.csv'
            path.write_text('frame,allocations\n0,9\n1,7\n2,11\n')
            rows = bench.measured_rows(path, 1, 2)
            self.assertEqual(bench.summarize_allocations(rows), 10.8)
            with self.assertRaisesRegex(ValueError, 'measured frames'):
                bench.measured_rows(path, 2, 2)

    def test_saved_report_cli_fail_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / 'report.json'
            budget = root / 'budget.json'
            hardware = {'cpu': 'fixture', 'gpu': 'fixture', 'extent': '768x432'}
            report.write_text(json.dumps({'scenario': 'balmora', 'hardware': hardware,
                                          'route_sha256': 'fixture',
                                          'metrics': {'cpu_p95_ms': 9.7}}))
            budget.write_text(json.dumps({'hardware': hardware, 'route_sha256': 'fixture',
                                          'baseline': {'cpu_p95_ms': 4.8},
                                          'limits': {'cpu_p95_ms': 6}}))
            process = subprocess.run([sys.executable, str(SOURCE), 'balmora',
                                      '--report', str(report), '--budget', str(budget)],
                                     text=True, capture_output=True)
            self.assertEqual(process.returncode, 3)
            self.assertIn('regression +102.1%', process.stderr)

    def test_intentional_stall_fails_120hz(self):
        rows = [{'cpu_ms': '2', 'gpu_ms': '4', 'interval_ms': '8',
                 'draw_calls': '10', 'triangles': '100'} for _ in range(200)]
        smooth = bench.summarize_timing(rows)
        self.assertEqual(bench.validate_120hz({'summary': smooth}), [])
        for index in (30, 60, 90, 120, 150):
            rows[index]['interval_ms'] = '25'  # injected recurring stall
        stalled = bench.summarize_timing(rows)
        failures = bench.validate_120hz({'summary': stalled})
        self.assertTrue(any('p99' in failure for failure in failures))
        self.assertTrue(any('routine frames' in failure for failure in failures))

    def test_1080p_extent_is_explicit(self):
        env = bench.environment(Path('/tmp/frames.csv'), extent='1920x1080')
        self.assertEqual(env['ODAI_WINDOW_SIZE'], '1920x1080')
        self.assertEqual(env['ODAI_RENDER_SIZE'], '1920x1080')
        self.assertEqual(env['ODAI_RENDER_SCALE'], '1')
        log = ('selected GPU: synthetic\n'
               'window: logical 1920x1080, framebuffer 1920x1080\n'
               'swapchain ready: extent=1920x1080, presentMode=FIFO')
        self.assertEqual(bench.hardware(log, '1920x1080')['extent'], '1920x1080')
        with self.assertRaisesRegex(ValueError, 'framebuffer'):
            bench.hardware(log)

    def test_one_bad_repetition_fails_strict_gate(self):
        def timing(interval):
            return bench.summarize_timing([dict(cpu_ms='2', gpu_ms='4',
                interval_ms=str(interval), draw_calls='10', triangles='100')] * 100)
        runs = [timing(8), timing(11), timing(8)]
        _, summary = bench.aggregate([dict(timing=t, peak_rss_mb=500) for t in runs],
                                     [dict(allocations_p95=3)] * 3)
        self.assertEqual(bench.validate_120hz({'summary': summary}), [])
        failures = bench.validate_120hz({'summary': summary, 'timing_runs': runs,
                                        'repetitions': 3})
        self.assertTrue(any('run 1: frame p95' in f for f in failures))

    def test_display_inventory_change_invalidates_budget(self):
        log = ('selected GPU: synthetic\n'
               'window: logical 768x432, framebuffer 768x432\n'
               'swapchain ready: images=3, extent=768x432, presentMode=FIFO\n'
               'presentation environment: wsi=wayland, vrr=unavailable\n'
               'presentation monitor: name=DP-1, mode=3840x2160, refreshHz=120\n'
               'presentation completion: enabled=yes, deviceEnabled=yes, maxPending=2')
        host = bench.hardware(log)
        self.assertEqual(host['swapchain_images'], 3)
        self.assertEqual(host['presentation_completion'], 'yes')
        changed = bench.hardware(log.replace('refreshHz=120', 'refreshHz=60'))
        with self.assertRaisesRegex(ValueError, 'uncalibrated hardware'):
            bench.validate_budget({'hardware': changed}, {'hardware': host})

    def test_stationary_control_route_meets_runtime_contract(self):
        def points(name):
            return [tuple(map(float, line.split())) for line in
                    (bench.ROOT / 'benchmarks/routes' / name).read_text().splitlines()
                    if line.strip() and not line.lstrip().startswith('#')]
        control = points('balmora-stationary.tour')
        self.assertGreaterEqual(len(control), 4)
        self.assertTrue(all(len(point) == 6 for point in control))
        self.assertTrue(all(point == control[0] for point in control))
        self.assertEqual(control[0], points('balmora-cell.tour')[0])

    def test_present_mode_control_is_explicit(self):
        env = bench.environment(Path('/tmp/frames.csv'), present_mode='mailbox')
        self.assertEqual(env['ODAI_PRESENT_MODE'], 'mailbox')
        self.assertEqual(bench.environment(Path('/tmp/frames.csv'))['ODAI_PRESENT_MODE'], 'immediate')
        self.assertNotIn('ODAI_PRESENT_COMPLETION', bench.environment(Path('/tmp/frames.csv')))
        self.assertEqual(bench.environment(Path('/tmp/frames.csv'), present_completion=False)['ODAI_PRESENT_COMPLETION'], '0')

    def test_strict_gate_rejects_invalid_repetitions(self):
        with self.assertRaisesRegex(ValueError, 'incomplete timing'):
            bench.validate_120hz({'timing_runs': [], 'repetitions': 3})
        intervals = dict(median=8, p95=float('nan'), p99=8, max=8, long_frames=0)
        with self.assertRaisesRegex(ValueError, 'invalid frame pacing'):
            bench.validate_120hz({'summary': {'frame_interval_ms': intervals}})

    def test_aggregate_keeps_worst_maximum(self):
        runs = []
        for spike in (20, 30, 40):
            rows = [{'cpu_ms': '2', 'gpu_ms': '4', 'interval_ms': '8',
                     'draw_calls': '10', 'triangles': '100'} for _ in range(100)]
            rows[50]['interval_ms'] = str(spike)
            runs.append({'timing': bench.summarize_timing(rows), 'peak_rss_mb': 500})
        _, summary = bench.aggregate(runs, [{'allocations_p95': 3}] * 3)
        self.assertEqual(summary['frame_interval_ms']['max'], 40)
        self.assertEqual(summary['frame_interval_ms']['long_frames'], 3)


if __name__ == '__main__':
    unittest.main()
