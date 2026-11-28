#!/usr/bin/env python3
"""Repeatable local Vulkan traversal benchmark and checked budget reporter."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
ROUTE = ROOT / 'benchmarks/routes/balmora.tour'
BUDGET = ROOT / 'benchmarks/balmora.json'
WARMUP = 240
FRAMES = 1200
EXTENT = '768x432'
PHASES = ('tick_ms', 'render_ms', 'cpu_work_ms', 'render_work_ms',
          'wait_frame_slot_ms', 'wait_acquire_ms', 'wait_present_ms', 'wait_transfer_ms',
          'wait_present_completion_ms',
          'tick_session_ms', 'tick_actors_ms', 'tick_streaming_ms',
          'streamer_update_ms', 'streamer_apply_ms', 'streamer_upload_ms',
          'streamer_callbacks_ms', 'streamer_eviction_ms',
          'streamer_renderer_remove_ms', 'streamer_eviction_callbacks_ms',
          'eviction_collision_ms', 'eviction_navigation_ms', 'eviction_doors_ms',
          'cell_registration_ms',
          'runtime_objects_ms', 'gameplay_cell_ms', 'gameplay_io_ms',
          'gameplay_compile_ms', 'gameplay_publish_ms', 'gameplay_anchor_ms',
          'gameplay_upsert_ms', 'physics_install_ms',
          'collision_world_ms', 'navigation_ms', 'broad_phase_ms')

GPU_PASSES = ('gpu_shadow_ms', 'gpu_contact_trace_ms', 'gpu_contact_resolve_ms', 'gpu_screen_depth_ms', 'gpu_ssgi_ms', 'gpu_gi_occupancy_ms', 'gpu_gi_surface_ms', 'gpu_gi_candidate_ms', 'gpu_gi_temporal_ms', 'gpu_gi_spatial_ms', 'gpu_gi_resolve_ms', 'gpu_gi_inject_ms', 'gpu_gi_propagate_ms', 'gpu_auto_exposure_ms', 'gpu_sun_shafts_ms', 'gpu_prepass_ms', 'gpu_ssao_ms', 'gpu_ssao_blur_ms', 'gpu_skinning_ms', 'gpu_main_ms', 'gpu_prewrite_ms', 'gpu_velocity_ms', 'gpu_taa_ms', 'gpu_water_reflection_resolve_ms', 'gpu_water_ms', 'gpu_reflection_ms', 'gpu_post_ms', 'gpu_ui_ms')

def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered or not all(math.isfinite(x) and x >= 0 for x in ordered):
        raise ValueError('missing or invalid metric samples')
    index = (len(ordered) - 1) * fraction
    low = math.floor(index)
    return ordered[low] + (ordered[math.ceil(index)] - ordered[low]) * (index - low)


def measured_rows(path, first_frame, minimum):
    with path.open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if int(r['frame']) >= first_frame]
    if len(rows) < minimum:
        raise ValueError(f'{path}: {len(rows)} measured frames, expected at least {minimum}')
    return rows[:minimum]


def measured_timing_rows(path, first_frame, count):
    """Join delayed GPU events before selecting the measured CPU frame window."""
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(row.get('schema_version') != '3' for row in rows):
        raise ValueError('timing CSV requires schema_version 3; rerun with the updated runtime')
    frames = [int(row['frame']) for row in rows]
    if frames != list(range(frames[0], frames[0] + len(frames))):
        raise ValueError('timing CSV has duplicate or nonconsecutive frames')
    submissions = {}
    for row in rows:
        submission = int(row['submission_id'])
        if submission < 0 or any(row[key] not in ('0', '1')
                                 for key in ('render_attempted', 'present_accepted')):
            raise ValueError('invalid submission outcome')
        if (submission and row['render_attempted'] != '1') or (
                row['present_accepted'] == '1' and not submission):
            raise ValueError('inconsistent submission outcome')
        if submission:
            if submission in submissions:
                raise ValueError('duplicate submission ID')
            submissions[submission] = int(row['frame'])
    gpu_samples = {}
    for row in rows:
        sample_id = row.get('gpu_submission_id', '')
        if bool(sample_id) != bool(row.get('gpu_ms')):
            raise ValueError('GPU timing must have an originating submission ID')
        if sample_id:
            sample_id = int(sample_id)
            if sample_id not in submissions or submissions[sample_id] >= int(row['frame']):
                raise ValueError('GPU timing has an unknown or nonpreceding submission')
            if sample_id in gpu_samples:
                raise ValueError('duplicate GPU timing event')
            percentile([float(row['gpu_ms'])], .5)  # reject NaN/negative samples
            pass_samples = {key: row.get(key, '') for key in GPU_PASSES}
            for value in pass_samples.values():
                if value: percentile([float(value)], .5)
            gpu_samples[sample_id] = (row['gpu_ms'], row['frame'], pass_samples)
        elif any(row.get(key) for key in GPU_PASSES):
            raise ValueError('GPU pass timing must have an originating submission ID')
    selected = [dict(row) for row in rows
                if first_frame <= int(row['frame']) < first_frame + count]
    if [int(row['frame']) for row in selected] != list(range(first_frame, first_frame + count)):
        raise ValueError(f'{path}: incomplete measured frame window')
    for row in selected:
        for key in ('interval_ms', 'cpu_ms', 'draw_calls', 'triangles',
                    'resident_cells', *PHASES):
            if not row.get(key):
                raise ValueError(f'frame {row["frame"]}: missing {key}')
            percentile([float(row[key])], .5)
        submission = int(row['submission_id'])
        sample, readback_frame, passes = gpu_samples.get(submission, ('', '', {}))
        row.update({key: passes.get(key, '') for key in GPU_PASSES})
        row['gpu_ms'] = sample
        row['gpu_submission_id'] = str(submission) if sample else ''
        row['gpu_readback_frame'] = readback_frame
    return selected


def distribution(values):
    return {'median': percentile(values, .5), 'p95': percentile(values, .95),
            'p99': percentile(values, .99), 'max': max(values),
            'stddev': statistics.pstdev(values)}


PUBLICATION_METRICS = ('publication_allowance_ms', 'publication_slice_limit_ms',
                       'publication_consumed_ms', 'publication_largest_slice_ms',
                       'publication_slices', 'publication_deferred', 'publication_slice_overruns')
PUBLICATION_STAGES = ('none', 'cell', 'retirement', 'actor_textures', 'actor_mesh', 'actor_avatar',
                      'cell_textures', 'cell_vertices', 'cell_draws', 'cell_geometry',
                      'cell_publish', 'cell_activation', 'cell_await_gpu', 'cell_arena')


ACTIVATION_METRICS = ('schedule_gather_ms', 'schedule_resolve_ms', 'gameplay_index_ms',
                      'gameplay_residency_ms', 'cell_doors_ms', 'schedule_candidate_checks',
                      'schedule_reservation_checks', 'activation_instances')


def summarize_activation(rows):
    if not any(row.get('activation_version') for row in rows):
        return None
    if any(row.get('activation_version') != '1' for row in rows):
        raise ValueError('incomplete or unsupported activation telemetry')
    metrics = {}
    for key in ACTIVATION_METRICS:
        if any(not row.get(key) for row in rows):
            raise ValueError(f'missing {key}')
        values = [float(row[key]) for row in rows]
        metrics[key] = distribution(values)
        if key.endswith('_checks') or key == 'activation_instances':
            if any(not value.is_integer() for value in values):
                raise ValueError(f'non-integer {key}')
    stages = ('cell_registration_ms', 'runtime_objects_ms', 'gameplay_upsert_ms',
              'physics_install_ms', 'collision_world_ms', 'navigation_ms')
    return {'scope': 'schedule_residency_doors', 'complete_coverage': False,
            'metrics': metrics, 'outliers': [
        {key: row.get(key) for key in ('frame', 'streamer_callbacks_ms', *stages, *ACTIVATION_METRICS)}
        for row in sorted(rows, key=lambda row: float(row.get('streamer_callbacks_ms') or 0),
                          reverse=True)[:10]]}


def summarize_publication(rows):
    # Optional extension to schema 3. Old evidence remains readable, but missing
    # telemetry is never evidence of zero publication cost or PERF-003 success.
    if not any(row.get('publication_version') for row in rows):
        return None
    if any(row.get('publication_version') != '1' for row in rows):
        raise ValueError('incomplete or unsupported publication telemetry')
    for row in rows:
        if row.get('publication_largest_stage') not in PUBLICATION_STAGES:
            raise ValueError('invalid publication stage')
    metrics = {}
    for key in PUBLICATION_METRICS:
        if any(not row.get(key) for row in rows):
            raise ValueError(f'missing {key}')
        metrics[key] = distribution([float(row[key]) for row in rows])
    return {'scope': 'cell_apply_actor_upload_eviction', 'complete_coverage': False,
            'metrics': metrics,
            'allowance_exceeded_frames': sum(float(r['publication_consumed_ms']) >
                                            float(r['publication_allowance_ms']) for r in rows),
            'outliers': [{key: row[key] for key in
                          ('frame', 'publication_largest_stage', *PUBLICATION_METRICS)}
                         for row in sorted(rows, key=lambda r: float(r['publication_consumed_ms']),
                                           reverse=True)[:10]]}


def summarize_timing(rows):
    def numbers(key, coverage=1):
        data = [float(r[key]) for r in rows if r.get(key)]
        if len(data) < math.ceil(len(rows) * coverage):
            raise ValueError(f'{key}: {len(data)}/{len(rows)} samples; need {coverage:.0%}')
        percentile(data, .5)
        return data
    cpu = numbers('cpu_ms')
    gpu = numbers('gpu_ms', .95)
    interval = numbers('interval_ms')
    draws = numbers('draw_calls')
    triangles = numbers('triangles')
    interval_stats = {
        'median': percentile(interval, .5), 'p95': percentile(interval, .95),
        'p99': percentile(interval, .99), 'max': max(interval),
        'stddev': statistics.pstdev(interval),
        'long_frames': sum(value > 16.67 for value in interval),
    }
    result = {
        'cpu_frame_ms': {'median': percentile(cpu, .5), 'p95': percentile(cpu, .95)},
        'gpu_frame_ms': {'median': percentile(gpu, .5), 'p95': percentile(gpu, .95)},
        'frame_interval_ms': interval_stats,
        'draw_calls': round(percentile(draws, .5)),
        'triangles': round(percentile(triangles, .5)),
        'gpu_coverage': len(gpu) / len(rows),
    }
    result['publication'] = summarize_publication(rows)
    result['activation'] = summarize_activation(rows)
    result['gpu_passes_ms'] = {
        key: dict(distribution([float(row[key]) for row in rows if row.get(key)]),
                  recorded_frames=sum(bool(row.get(key)) for row in rows))
        for key in GPU_PASSES if any(row.get(key) for row in rows)}
    if any(row.get('gi_occupancy_publish_ms') for row in rows):
        result['gi_occupancy_publish_ms'] = distribution(numbers('gi_occupancy_publish_ms'))
    if any('schema_version' in row for row in rows):
        result['phases_ms'] = {key: distribution(numbers(key)) for key in PHASES}
        result['submissions'] = {
            'skipped': sum(int(row['submission_id']) == 0 for row in rows),
            'present_not_accepted': sum(int(row['submission_id']) != 0 and
                                        row['present_accepted'] != '1' for row in rows),
        }
        result['queued_frames'] = distribution(numbers('queued_frames'))
        stages = ('tick_session_ms', 'tick_actors_ms', 'tick_streaming_ms',
                  'streamer_update_ms', 'streamer_apply_ms', 'streamer_upload_ms',
                  'streamer_callbacks_ms', 'streamer_eviction_ms',
                  'streamer_renderer_remove_ms', 'streamer_eviction_callbacks_ms',
                  'eviction_collision_ms', 'eviction_navigation_ms',
                  'eviction_doors_ms',
                  'cell_registration_ms', 'runtime_objects_ms', 'gameplay_cell_ms',
                  'gameplay_io_ms', 'gameplay_compile_ms', 'gameplay_publish_ms',
                  'gameplay_anchor_ms', 'gameplay_upsert_ms',
                  'physics_install_ms', 'collision_world_ms', 'navigation_ms',
                  'broad_phase_ms', 'resident_cells')
        result['tick_outliers'] = [
            {'frame': int(row['frame']), 'tick_ms': float(row['tick_ms']),
             **{key: float(row[key]) for key in stages}}
            for row in sorted(rows, key=lambda row: float(row['tick_ms']), reverse=True)[:10]]
    return result


def summarize_present_feedback(path, frame_csv, first_frame, count):
    with path.open(newline='') as stream:
        events = [row for row in csv.DictReader(stream) if row['kind'] == '0']
    with frame_csv.open(newline='') as stream:
        frames = list(csv.DictReader(stream))
    # Mesa X Present serials are independent of GPU submission IDs. Map their
    # origin-one sequence to accepted presents, including the warm-up prefix.
    if not events or min(int(row['serial']) for row in events) != 1 or not frames or int(frames[0]['frame']) != 0:
        raise ValueError('cannot establish X Present serial origin')
    by_serial = {}
    for row in events:
        serial = int(row['serial'])
        mode, ust, msc = int(row['mode']), int(row['ust_us']), int(row['msc'])
        if serial < 1 or mode not in (0, 1, 2, 3) or ust < 0 or msc < 0 or serial in by_serial:
            raise ValueError('invalid or duplicate X Present event')
        by_serial[serial] = row
    serial = 0
    selected = []
    expected = 0
    for row in frames:
        if row['present_accepted'] == '1':
            serial += 1
            if first_frame <= int(row['frame']) < first_frame + count:
                expected += 1
                if serial in by_serial:
                    selected.append(by_serial[serial])
    displayed = [row for row in selected if row['mode'] != '2']
    times = [int(row['ust_us']) for row in displayed]
    if len(times) < 2 or any(value <= 0 for value in times) or times != sorted(times):
        raise ValueError('missing or nonmonotonic X Present timestamps')
    intervals = [(after - before) / 1000 for before, after in zip(times, times[1:])]
    distinct = sorted(set(times))
    distinct_intervals = [(after - before) / 1000 for before, after in zip(distinct, distinct[1:])]
    if not distinct_intervals:
        raise ValueError('X Present timestamps never advanced')
    result = {'version': 1, 'source': 'XPresentUSTMSC', 'expected_presents': expected,
              'captured_presents': len(selected), 'complete_coverage': expected == count == len(selected),
              'skipped_presents': len(selected) - len(displayed),
              'duplicate_timestamps': len(times) - len(distinct),
              'modes': {str(mode): sum(int(row['mode']) == mode for row in selected) for mode in range(4)},
              'completion_interval_ms': distribution(intervals),
              'distinct_presentation_interval_ms': distribution(distinct_intervals)}
    result['distinct_presentation_interval_ms']['long_frames'] = sum(value > 16.67 for value in distinct_intervals)
    # XWayland completion is a server-side clock, not proof of physical scanout.
    # Report MSC behavior separately from the output mode advertised by GLFW.
    mscs = [int(row['msc']) for row in displayed]
    msc_steps = [after - before for before, after in zip(mscs, mscs[1:])]
    elapsed_us = times[-1] - times[0]
    result['clock_scope'] = 'x_server_completion'
    result['msc_step_counts'] = {str(step): msc_steps.count(step) for step in sorted(set(msc_steps))}
    result['msc_regressions'] = sum(step < 0 for step in msc_steps)
    result['observed_msc_rate_hz'] = ((mscs[-1] - mscs[0]) * 1e6 / elapsed_us
                                      if elapsed_us > 0 and not result['msc_regressions'] else None)
    result['distinct_completion_rate_hz'] = ((len(distinct) - 1) * 1e6 / elapsed_us
                                             if elapsed_us > 0 else None)
    return result


def validate_display_90hz(result):
    runs = result.get('presentation_feedback_runs', [])
    if len(runs) != 3 or any(run is None for run in runs):
        return ['display gate requires three native presentation feedback captures']
    failures = []
    for index, run in enumerate(runs):
        if run.get('version') != 1 or run.get('source') != 'XPresentUSTMSC' or not run.get('complete_coverage'):
            failures.append(f'display run {index}: incomplete native feedback coverage')
        for name in ('skipped_presents', 'duplicate_timestamps', 'msc_regressions'):
            if run.get(name, 0):
                failures.append(f'display run {index}: {name}={run[name]}')
        timing = {'frame_interval_ms': run['distinct_presentation_interval_ms']}
        failures.extend(f'display run {index}: {failure}' for failure in
                        _validate_frame_pacing({'summary': timing}, 90))
    return failures


def summarize_allocations(rows):
    return percentile([float(r['allocations']) for r in rows], .95)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def optimized_build_configuration(binary):
    cache = (binary.parent / 'CMakeCache.txt').read_text()
    match = re.search(r'^CMAKE_BUILD_TYPE:STRING=(.+)$', cache, re.MULTILINE)
    if not match or match.group(1) not in ('RelWithDebInfo', 'Release'):
        raise ValueError('performance measurements require an optimized CMake build')
    return match.group(1)


def power_configuration(sysfs=Path('/sys')):
    def read(path):
        try:
            return path.read_text().strip()
        except OSError:
            return None

    policies = sysfs / 'devices/system/cpu/cpufreq'
    supplies = sysfs / 'class/power_supply'
    return {
        'platform_profile': read(sysfs / 'firmware/acpi/platform_profile'),
        'cpu_policies': {
            policy.name: {
                'governor': read(policy / 'scaling_governor'),
                'energy_performance_preference': read(policy / 'energy_performance_preference'),
            } for policy in sorted(policies.glob('policy*'))
        },
        'mains_online': {
            supply.name: read(supply / 'online')
            for supply in sorted(supplies.glob('*')) if read(supply / 'type') == 'Mains'
        },
    }


def parse_display_configuration(text):
    monitors = {}
    monitor = None
    expecting_mode = False
    for line in text.splitlines():
        name = re.search(r'Monitor (\S+) \(', line)
        if name:
            monitor = name.group(1)
        if 'Current mode' in line:
            expecting_mode = True
        elif expecting_mode:
            mode = re.search(r'(\d+x\d+@[\d.]+)(\+vrr)?', line)
            if monitor and mode:
                monitors[monitor] = {'mode': mode.group(1), 'variable_refresh_mode': bool(mode.group(2))}
            expecting_mode = False
    return {'source': 'gdctl', 'monitors': monitors} if monitors else None


def display_configuration():
    # Capture compositor VRR policy separately from GLFW's window feedback.
    # Availability is explicit; a variable mode does not prove this window uses VRR.
    try:
        result = subprocess.run(['gdctl', 'show'], capture_output=True, text=True,
                                check=True, timeout=5, env=dict(os.environ, LC_ALL='C'))
        return parse_display_configuration(result.stdout)
    except (OSError, subprocess.SubprocessError):
        return None


def hardware(log, extent=EXTENT, power_policy=None, display_policy=None):
    cpuinfo = Path('/proc/cpuinfo').read_text()
    cpu = re.search(r'^model name\s*:\s*(.+)$', cpuinfo, re.MULTILINE)
    gpu = re.search(r'selected GPU:\s*(.+)', log)
    window = re.search(r'window: logical (\d+x\d+), framebuffer (\d+x\d+)', log)
    swapchain = re.search(r'swapchain ready:.*extent=(\d+x\d+), presentMode=(\w+)', log)
    if not cpu or not gpu or not window or not swapchain:
        raise ValueError('cannot identify CPU, GPU, framebuffer or present mode')
    if window.group(2) != extent or swapchain.group(1) != extent:
        raise ValueError(f'benchmark framebuffer is not {extent}')
    identity = {'cpu': cpu.group(1).strip(), 'gpu': gpu.group(1).strip(),
                'extent': extent, 'present_mode': swapchain.group(2),
                'power_policy': power_configuration() if power_policy is None else power_policy,
                'display_configuration': display_policy}
    # New runtime logs fingerprint the presentation environment too. Missing
    # window-output/VRR feedback remains explicitly unavailable in the log.
    environment_line = re.search(r'presentation environment: (.+)', log)
    if environment_line:
        identity['presentation_environment'] = environment_line.group(1)
        identity['monitors'] = re.findall(r'presentation monitor: (.+)', log)
        images = re.search(r'swapchain ready: images=(\d+)', log)
        if not images:
            raise ValueError('missing presentation image count')
        identity['swapchain_images'] = int(images.group(1))
        completion = re.search(r'presentation completion: enabled=(yes|no)', log)
        if completion:
            identity['presentation_completion'] = completion.group(1)
    return identity


def validate_budget(result, budget):
    if result['hardware'] != budget['hardware']:
        raise ValueError('uncalibrated hardware or resolution: run --calibrate on this host')
    failures = []
    for name, limit in budget['limits'].items():
        value = result['metrics'][name]
        if value > limit:
            base = budget['baseline'][name]
            change = (value / base - 1) * 100 if base else float('inf')
            failures.append(f'{name}: baseline {base:.3f}, current {value:.3f}, '
                            f'budget {limit:.3f}, regression {change:+.1f}%')
    return failures


def validate_90hz(result):
    failures = _validate_frame_pacing(result, 90)
    if result.get('frame_pacing', {}).get('max_fps', 0) != 0:
        failures.append('PERF-001 capacity gate requires an uncapped run; evaluate paced cadence separately')
    if 'hardware' in result:
        host = result['hardware']
        power = host.get('power_policy', {})
        policies = power.get('cpu_policies', {})
        if ('Intel(R) Core(TM) Ultra 7 258V' not in host.get('cpu', '') or
                'vendorId=32902' not in host.get('gpu', '') or
                'deviceId=25760' not in host.get('gpu', '')):
            failures.append('PERF-001 requires the Intel 258V/LNL reference host')
        if (power.get('platform_profile') != 'performance' or
                '1' not in power.get('mains_online', {}).values() or not policies or
                any(policy.get('governor') != 'performance' or
                    policy.get('energy_performance_preference') != 'performance'
                    for policy in policies.values())):
            failures.append('PERF-001 requires AC power and performance platform/CPU policy')
        if (result.get('warmup_frames') != 240 or result.get('measured_frames') != 1200 or
                result.get('timing_schema_version') != 3 or
                result.get('build_configuration') not in ('RelWithDebInfo', 'Release')):
            failures.append('PERF-001 requires optimized schema-3 runs with 240 warmup/1200 measured frames')
        quality = result.get('render_quality', {})
        if result['hardware'].get('extent') != '1920x1080' or quality.get('render_scale') != 1.0:
            failures.append('PERF-001 requires native 1920x1080 rendering')
        if (quality.get('preset_settings', {}).get('preset') != 'balanced' or
                quality.get('preset_settings', {}).get('ODAI_TAA') != '1'):
            failures.append('PERF-001 requires balanced quality with TAA enabled')
        if result.get('resource_mode') != 'streaming' or result.get('scenario') != 'balmora':
            failures.append('PERF-001 requires Balmora streaming traversal')
        if 'timing_runs' not in result or result.get('repetitions', 3) != 3:
            failures.append('PERF-001 requires three timing repetitions')
    return failures


def validate_120hz(result):
    # Retain the historical gate for stretch-target comparisons.
    return _validate_frame_pacing(result, 120)


def _validate_frame_pacing(result, hz):
    presentation_failures = []
    if 'hardware' in result and result['hardware'].get('present_mode') != 'MAILBOX':
        presentation_failures.append('PERF-001 requires selected MAILBOX presentation')
    if 'timing_runs' in result:
        if not result['timing_runs'] or len(result['timing_runs']) != result.get('repetitions', 3):
            raise ValueError('incomplete timing repetitions')
        return presentation_failures + [f'run {index}: {failure}'
                for index, timing in enumerate(result['timing_runs'])
                for failure in _validate_frame_pacing({'summary': timing}, hz)]
    intervals = result['summary']['frame_interval_ms']
    frame_budget = 1000.0 / 90 if hz == 90 else 8.33
    limits = {'median': frame_budget, 'p95': frame_budget,
              'p99': 13.0 if hz == 90 else 10.0,
              'max': 16.67, 'p99_minus_median': 3.0}
    if any(not math.isfinite(intervals[key]) or intervals[key] < 0
           for key in ('median', 'p95', 'p99', 'max', 'long_frames')):
        raise ValueError('invalid frame pacing metrics')
    actual = dict(intervals, p99_minus_median=intervals['p99'] - intervals['median'])
    failures = [f'frame {key}: {actual[key]:.3f} ms > {limit:.3f} ms'
                for key, limit in limits.items() if actual[key] > limit]
    if intervals['long_frames']:
        failures.append(f"routine frames >16.67 ms: {intervals['long_frames']}")
    for key, count in result['summary'].get('submissions', {}).items():
        if count:
            failures.append(f'{key}: {count} frames')
    return presentation_failures + failures


def report_verdict(result, budget_path, target_120hz=False, target_90hz=False, target_display_90hz=False):
    budget = json.loads(budget_path.read_text())
    if budget['route_sha256'] != result['route_sha256']:
        raise ValueError('route changed since calibration')
    if result.get('resource_mode', 'streaming') != budget.get('resource_mode', 'streaming'):
        raise ValueError('resource mode changed since calibration')
    if result.get('present_timing_capture', False) != budget.get('present_timing_capture', False):
        raise ValueError('EXT present timing instrumentation changed since calibration')
    if result.get('presentation_feedback_capture', False) != budget.get('presentation_feedback_capture', False):
        raise ValueError('presentation feedback instrumentation changed since calibration')
    uncapped = {'max_fps': 0, 'strategy': 'uncapped'}
    if result.get('frame_pacing', uncapped) != budget.get('frame_pacing', uncapped):
        raise ValueError('frame pacing changed since calibration')
    native_quality = {"render_scale": 1.0, "reflection_divisor": 2}
    if result.get("render_quality", native_quality) != budget.get("render_quality", native_quality):
        raise ValueError("render quality changed since calibration")
    failures = validate_budget(result, budget)
    if target_90hz:
        failures.extend(validate_90hz(result))
    elif target_120hz:
        failures.extend(validate_120hz(result))
    if target_display_90hz:
        failures.extend(validate_display_90hz(result))
    if failures:
        print('PERFORMANCE: FAIL\n' + '\n'.join(failures), file=sys.stderr)
        return 3
    print('PERFORMANCE: PASS')
    return 0


def measurement_start(log_text, preload_route):
    if not preload_route:
        return WARMUP
    markers = re.findall(r'benchmark measurement start: frame=(\d+)', log_text)
    if len(markers) != 1 or int(markers[0]) < WARMUP:
        raise ValueError('missing or invalid resource-ready measurement boundary')
    return int(markers[0])


def environment(csv_path, heap_path=None, interposer=None, extent=EXTENT, present_mode='immediate', present_completion=None, preload_route=False, reflection_material_culling=None, render_scale=1.0, reflection_divisor=None, quality=None, max_fps=0, swapchain_images=0, wsi="automatic", fullscreen=False, present_feedback=False, present_timing=False, present_pacing=False):
    present_timing = present_timing or present_pacing
    if present_pacing and max_fps <= 0:
        raise ValueError('present feedback pacing requires a positive FPS ceiling')
    if present_timing and wsi == 'x11':
        raise ValueError('EXT present timing capture requires Wayland')
    if wsi not in ("automatic", "wayland", "x11"):
        raise ValueError("invalid window platform")
    if not isinstance(swapchain_images, int) or not 0 <= swapchain_images <= 16:
        raise ValueError("invalid swapchain image reserve")
    if not math.isfinite(max_fps) or not (max_fps == 0 or 1 <= max_fps <= 1000):
        raise ValueError("invalid maximum FPS")
    if reflection_divisor is None:
        reflection_divisor = 4 if quality in ('balanced', 'low') else 2
    if not math.isfinite(render_scale) or not 0.3 <= render_scale <= 1.0 or reflection_divisor not in (1, 2, 3, 4):
        raise ValueError("invalid render quality settings")
    if quality not in (None, 'high', 'balanced', 'low'):
        raise ValueError("invalid quality preset")
    env = {k: v for k, v in os.environ.items() if not k.startswith(('ODAI_', 'VK_LAYER')) and k != 'VK_INSTANCE_LAYERS'}
    if quality is not None:
        env['ODAI_QUALITY'] = quality
    env.update({'ODAI_FULLSCREEN': '1' if fullscreen else '0', 'ODAI_WSI': wsi, 'ODAI_SWAPCHAIN_IMAGES': str(swapchain_images), 'ODAI_MAX_FPS': format(max_fps, 'g'), 'ODAI_WINDOW_SIZE': extent, 'ODAI_WINDOW_HIDPI': '0',
                'ODAI_RENDER_SIZE': extent, 'ODAI_RENDER_SCALE': format(render_scale, 'g'),
                'ODAI_WATER_REFLECTION_DIVISOR': str(reflection_divisor),
                'ODAI_PRESENT_MODE': present_mode, 'ODAI_FNV_NOHUD': '1',
                'ODAI_TOUR_FIXED_DT': '1', 'ODAI_TOUR_WARMUP_FRAMES': str(WARMUP),
                'ODAI_TOUR_STREAMING': '1', 'ODAI_BENCHMARK_CSV': '1',
                'ODAI_FRAME_STATS_CSV': str(csv_path)})
    env['ODAI_PRESENT_PACING'] = '1' if present_pacing else '0'
    env['ODAI_PRESENT_TIMING'] = '1' if present_timing else '0'
    if present_timing:
        env['ODAI_PRESENT_TIMING_CSV'] = str(Path(csv_path).with_name('vulkan-presentation.csv'))
    if present_feedback:
        env['ODAI_PRESENT_FEEDBACK_CSV'] = str(Path(csv_path).with_name('presentation.csv'))
    if preload_route:
        env['ODAI_BENCHMARK_PRELOAD'] = '1'
        env.pop('ODAI_TOUR_STREAMING')
    if reflection_material_culling is not None:
        env['ODAI_REFLECTION_MATERIAL_CULLING'] = '1' if reflection_material_culling else '0'
    if present_completion is not None:
        env['ODAI_PRESENT_COMPLETION'] = '1' if present_completion else '0'
    if heap_path:
        env['ODAI_HEAP_ALLOC_CSV'] = str(heap_path)
        env['LD_PRELOAD'] = str(interposer)
    return env


def runtime_quality_settings(log_text, requested=None):
    settings = {}
    for line in log_text.splitlines():
        if line.startswith('render-quality: '):
            settings = dict(token.split('=', 1) for token in line.split()[1:])
    if requested is not None and settings.get('preset') != requested:
        raise ValueError('runtime did not apply the requested quality preset')
    return settings


def summarize_pacing(rows, max_fps):
    if not rows or any(row.get('pacing_version') != '1' or
                       float(row.get('max_fps', 'nan')) != max_fps for row in rows):
        raise ValueError('runtime did not apply the requested maximum FPS')
    result = {}
    for name in ('pacing_wait_ms', 'pacing_late_ms'):
        values = [float(row[name]) for row in rows]
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError('invalid pacing telemetry')
        if max_fps == 0 and any(values):
            raise ValueError('uncapped run recorded a pacing wait or deadline')
        result[name] = distribution(values)
    return result


def summarize_feedback_pacing(rows, requested):
    if not requested:
        if any(row.get('present_pacing_requested', '0') == '1' for row in rows):
            raise ValueError('runtime unexpectedly enabled present feedback pacing')
        return None
    if any(row.get('present_pacing_version') != '1' or row.get('present_pacing_requested') != '1' for row in rows):
        raise ValueError('missing present feedback pacing telemetry')
    locked = [row for row in rows if row.get('present_pacing_locked') == '1']
    if not locked:
        raise ValueError('present feedback pacing never locked; see runtime.log')
    result = {'locked_frames': len(locked), 'fallback_frames': len(rows)-len(locked),
              'lock_coverage': len(locked)/len(rows)}
    for field in ('period', 'wait', 'late', 'phase_error', 'feedback_age'):
        values = [float(row[f'present_pacing_{field}_ms']) for row in locked]
        if any(not math.isfinite(value) or (field != 'phase_error' and value < 0) for value in values):
            raise ValueError('invalid present feedback pacing telemetry')
        result[field + ('_abs_ms' if field == 'phase_error' else '_ms')] = distribution([abs(value) for value in values] if field == 'phase_error' else values)
    return result


def run_once(binary, data, out, allocation=False, extent=EXTENT, route=ROUTE, present_mode='immediate', present_completion=None, preload_route=False, reflection_material_culling=None, keep_endpoint=False, render_scale=1.0, reflection_divisor=None, quality=None, max_fps=0, swapchain_images=0, wsi="automatic", fullscreen=False, present_feedback=False, present_timing=False, present_pacing=False):
    present_timing = present_timing or present_pacing
    if present_pacing and max_fps <= 0:
        raise ValueError('present feedback pacing requires a positive FPS ceiling')
    if present_timing and wsi == 'x11':
        raise ValueError('EXT present timing capture requires Wayland')
    if wsi not in ("automatic", "wayland", "x11"):
        raise ValueError("invalid window platform")
    if not isinstance(swapchain_images, int) or not 0 <= swapchain_images <= 16:
        raise ValueError("invalid swapchain image reserve")
    if not math.isfinite(max_fps) or not (max_fps == 0 or 1 <= max_fps <= 1000):
        raise ValueError("invalid maximum FPS")
    if reflection_divisor is None:
        reflection_divisor = 4 if quality in ('balanced', 'low') else 2
    csv_path = out / 'frames.csv'
    heap_path = out / 'allocations.csv' if allocation else None
    interposer = binary.parent / 'libodai_bench_heap.so'
    if allocation and not interposer.is_file():
        raise ValueError(f'missing allocation interposer: {interposer}')
    env = environment(csv_path, heap_path, interposer, extent, present_mode, present_completion, preload_route, reflection_material_culling, render_scale, reflection_divisor, quality, max_fps, swapchain_images, wsi, fullscreen, present_feedback, present_timing, present_pacing)
    command = [str(binary), '--stream', str(data), '--plugin', 'Morrowind.esm',
               '--worldspace', 'Vvardenfell', '--no-resume',
               '--tour-file', str(route), '--flythrough', str(FRAMES / 60),
               # Four trailing frames close the final interval and retire the
               # three GPU frame slots before screenshot readback/exit work.
               '--screenshot', str(out / 'endpoint.ppm'), str(WARMUP + FRAMES + 4)]
    out.mkdir(parents=True, exist_ok=True)
    power_before = power_configuration()
    display_before = display_configuration()
    with (out / 'runtime.log').open('w') as log:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        started = time.monotonic()
        while True:
            pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
            if pid:
                proc.returncode = os.waitstatus_to_exitcode(status)
                break
            if time.monotonic() - started > 900:
                proc.kill()
                os.waitpid(proc.pid, 0)
                raise TimeoutError('runtime exceeded 900 seconds')
            time.sleep(.1)
    log_text = (out / 'runtime.log').read_text(errors='replace')
    if proc.returncode:
        raise RuntimeError(f'odai exited {proc.returncode}; see {out / "runtime.log"}')
    if power_configuration() != power_before:
        raise ValueError(f'power policy changed during benchmark; see {out}')
    if display_configuration() != display_before:
        raise ValueError(f'display mode or VRR configuration changed during benchmark; see {out}')
    screenshot = out / 'endpoint.ppm'
    if not screenshot.is_file() or not screenshot.open('rb').readline().startswith(b'P6'):
        raise ValueError('runtime did not reach the benchmark endpoint')
    if wsi != 'automatic' and f'presentation environment: wsi={wsi},' not in log_text:
        raise ValueError('runtime did not apply the requested window platform')
    quality_settings = runtime_quality_settings(log_text, quality)
    if not keep_endpoint:
        screenshot.unlink()
    first_frame = measurement_start(log_text, preload_route)
    rows = measured_timing_rows(csv_path, first_frame, FRAMES)
    with (out / 'attributed-frames.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    record = {'peak_rss_mb': usage.ru_maxrss / 1024, 'hardware': hardware(log_text, extent, power_before, display_before),
              'command': command, 'allocation_instrumented': allocation,
              'resource_mode': 'preloaded' if preload_route else 'streaming',
              'frame_pacing': {'max_fps': max_fps, 'strategy': 'present-feedback' if present_pacing else 'deadline' if max_fps else 'uncapped'},
              'render_quality': {'render_scale': render_scale, 'reflection_divisor': reflection_divisor},
              'render_metadata': [line.split('] ', 1)[-1] for line in log_text.splitlines()
                  if 'upscaler:' in line or 'water planar reflection target:' in line],
              'reflection_material_culling': reflection_material_culling,
              'first_measured_frame': first_frame, 'preparation_frames': first_frame - WARMUP,
              'presentation_metadata': [line.split('] ', 1)[-1] for line in log_text.splitlines()
                  if any(marker in line for marker in ('presentation environment:',
                      'presentation monitor:', 'presentation surface:',
                      'presentation completion:', 'swapchain ready:', 'EXT present timing:'))]}
    record['present_timing_capture'] = present_timing
    if present_timing:
        capture = Path(env['ODAI_PRESENT_TIMING_CSV'])
        if not capture.is_file() or 'surfaceEnabled=yes' not in log_text:
            raise ValueError('requested EXT present timing capture is unavailable; see runtime.log')
        record['present_timing_csv'] = str(capture)
    record['pacing'] = summarize_pacing(rows, max_fps)
    record['present_feedback_pacing'] = summarize_feedback_pacing(rows, present_pacing)
    record['presentation_feedback_capture'] = bool(env.get('ODAI_PRESENT_FEEDBACK_CSV'))
    if record['presentation_feedback_capture']:
        record['presentation_feedback'] = summarize_present_feedback(
            Path(env['ODAI_PRESENT_FEEDBACK_CSV']), csv_path, first_frame, FRAMES)
    if quality_settings:
        record['render_quality']['preset_settings'] = quality_settings
    if allocation:
        alloc_rows = measured_rows(heap_path, first_frame, FRAMES)
        record['allocations_p95'] = summarize_allocations(alloc_rows)
    else:
        record['timing'] = summarize_timing(rows)
    (out / 'run.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def aggregate(timings, allocations):
    keymap = {'cpu_p95_ms': ('cpu_frame_ms', 'p95'),
              'gpu_p95_ms': ('gpu_frame_ms', 'p95'),
              'interval_p95_ms': ('frame_interval_ms', 'p95')}
    metrics = {name: statistics.median(run['timing'][field][stat] for run in timings)
               for name, (field, stat) in keymap.items()}
    metrics['memory_mb'] = statistics.median(run['peak_rss_mb'] for run in timings)
    metrics['allocations_per_frame'] = statistics.median(run['allocations_p95'] for run in allocations)
    summary = {}
    for field in ('cpu_frame_ms', 'gpu_frame_ms', 'frame_interval_ms'):
        statistics_to_keep = ('median', 'p95') if field != 'frame_interval_ms' else (
            'median', 'p95', 'p99', 'stddev')
        summary[field] = {stat: statistics.median(run['timing'][field][stat] for run in timings)
                          for stat in statistics_to_keep}
    summary['frame_interval_ms']['max'] = max(
        run['timing']['frame_interval_ms']['max'] for run in timings)
    summary['frame_interval_ms']['long_frames'] = sum(
        run['timing']['frame_interval_ms']['long_frames'] for run in timings)
    summary['frame_interval_ms']['p99_minus_median'] = (
        summary['frame_interval_ms']['p99'] - summary['frame_interval_ms']['median'])
    for field in ('draw_calls', 'triangles'):
        summary[field] = round(statistics.median(run['timing'][field] for run in timings))
    if all('phases_ms' in run['timing'] for run in timings):
        summary['phases_ms'] = {
            phase: {stat: (max if stat == 'max' else statistics.median)(
                run['timing']['phases_ms'][phase][stat] for run in timings)
                    for stat in ('median', 'p95', 'p99', 'max', 'stddev')}
            for phase in PHASES}
        summary['submissions'] = {
            key: sum(run['timing']['submissions'][key] for run in timings)
            for key in ('skipped', 'present_not_accepted')}
        summary['tick_outliers'] = sorted(
            (dict(outlier, run=run_index)
             for run_index, run in enumerate(timings)
             for outlier in run['timing']['tick_outliers']),
            key=lambda row: row['tick_ms'], reverse=True)[:10]
    # Retain conditional coverage per run. Pass brackets overlap; no total is
    # inferred from them, and absent queries are never converted to zeros.
    summary['gpu_passes_ms'] = {
        key: {stat: (max if stat == 'max' else statistics.median)(
            run['timing']['gpu_passes_ms'][key][stat] for run in timings)
              for stat in ('median', 'p95', 'p99', 'max', 'stddev')}
        for key in GPU_PASSES if all(key in run['timing'].get('gpu_passes_ms', {}) for run in timings)}
    if all('gi_occupancy_publish_ms' in run['timing'] for run in timings):
        summary['gi_occupancy_publish_ms'] = {
            stat: (max if stat == 'max' else statistics.median)(
                run['timing']['gi_occupancy_publish_ms'][stat] for run in timings)
            for stat in ('median', 'p95', 'p99', 'max', 'stddev')}
    summary['memory_mb'] = metrics['memory_mb']
    summary['allocations_per_frame'] = metrics['allocations_per_frame']
    return metrics, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenario', choices=['balmora', 'balmora-cell', 'balmora-stationary'])
    parser.add_argument('--calibrate', action='store_true')
    parser.add_argument('--resource-mode', choices=['preloaded', 'streaming'], default='preloaded',
                        help='preload and rehearse the full route before profiling (default), or measure streaming')
    parser.add_argument('--extent', choices=['768x432', '1920x1080'], default=EXTENT,
                        help='fixed native framebuffer extent (1080p needs its own budget)')
    parser.add_argument('--render-scale', type=float, default=1.0, help='internal scene scale; output extent stays unchanged')
    parser.add_argument('--present-pacing', action='store_true', help='pace frame starts from calibrated present feedback; max-fps is a ceiling')
    parser.add_argument('--present-timing', action='store_true', help='opt in to passive VK_EXT_present_timing capture on Wayland')
    parser.add_argument('--present-feedback', action='store_true', help='capture X Present UST/MSC separately from CPU intervals (X11 only)')
    parser.add_argument('--target-display-90hz', action='store_true', help='enforce the separate native presentation cadence gate')
    parser.add_argument('--fullscreen', action='store_true', help='fullscreen output association for presentation diagnostics; requires separate calibration')
    parser.add_argument('--wsi', choices=['automatic', 'wayland', 'x11'], default='automatic', help='GLFW window platform; actual WSI is fingerprinted')
    parser.add_argument('--swapchain-images', type=int, choices=range(17), default=0, help='minimum desired swapchain images, bounded by surface policy; 0 uses default')
    parser.add_argument('--max-fps', type=float, default=0, help='deadline FPS limit; 0 measures uncapped capacity (default)')
    parser.add_argument('--quality', choices=['high', 'balanced', 'low'], help='native scene quality preset; lighting/reflection settings are fingerprinted')
    parser.add_argument('--reflection-divisor', type=int, choices=[1, 2, 3, 4], default=None, help='reflection extent divisor relative to internal scene')
    parser.add_argument('--present-mode', choices=['immediate', 'mailbox', 'fifo', 'fifo_relaxed'],
                        default='mailbox', help='PERF-001 assumes mailbox; the actual surface mode is recorded')
    parser.add_argument('--present-completion', choices=['automatic', 'enabled', 'disabled'],
                        default='automatic', help='control capability-gated present-wait pacing')
    parser.add_argument('--reflection-material-culling', choices=['automatic', 'enabled', 'disabled'],
                        default='automatic', help='compare mirrored material culling with the old two-sided pass')
    parser.add_argument('--data', type=Path, default=Path.home() / '.local/share/Steam/steamapps/common/Morrowind/Data Files')
    parser.add_argument('--binary', type=Path, default=ROOT / 'build-linux-relwithdebinfo/odai')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--budget', type=Path, help='calibrated budget; defaults to the selected milestone budget')
    parser.add_argument('--report', type=Path, help='check a saved report without rerunning the engine')
    pacing = parser.add_mutually_exclusive_group()
    pacing.add_argument('--target-90hz', action='store_true', help='enforce the PERF-001 90 Hz milestone')
    pacing.add_argument('--target-120hz', action='store_true', help='enforce the historical 120 Hz stretch gate')
    args = parser.parse_args()
    if args.budget is None:
        args.budget = ROOT / 'benchmarks/balmora-90hz.json' if args.target_90hz else BUDGET
    if not math.isfinite(args.max_fps) or not (args.max_fps == 0 or 1 <= args.max_fps <= 1000):
        parser.error('--max-fps must be 0 or between 1 and 1000')
    if args.reflection_divisor is None:
        args.reflection_divisor = 4 if args.quality in ('balanced', 'low') else 2
    if args.report:
        try:
            result = json.loads(args.report.read_text())
            if result['scenario'] != args.scenario:
                raise ValueError('report scenario mismatch')
            return report_verdict(result, args.budget, args.target_120hz, args.target_90hz, args.target_display_90hz)
        except (OSError, ValueError, KeyError) as exc:
            print(f'PERFORMANCE: UNCALIBRATED/INVALID: {exc}', file=sys.stderr)
            return 2
    route = ROOT / 'benchmarks/routes' / {
        'balmora': 'balmora.tour', 'balmora-cell': 'balmora-cell.tour',
        'balmora-stationary': 'balmora-stationary.tour'}[args.scenario]
    binary = args.binary.resolve()
    data = args.data.resolve()
    if not binary.is_file() or not (data / 'Morrowind.esm').is_file():
        parser.error('optimized odai binary or local Morrowind.esm is missing')
    try:
        build_configuration = optimized_build_configuration(binary)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    destination = args.output or Path(tempfile.mkdtemp(prefix='iridius-bench-balmora-'))
    destination.mkdir(parents=True, exist_ok=True)
    print(f'benchmark evidence: {destination}', flush=True)
    present_completion = None if args.present_completion == 'automatic' else args.present_completion == 'enabled'
    reflection_material_culling = None if args.reflection_material_culling == 'automatic' else args.reflection_material_culling == 'enabled'
    try:
        timings = [run_once(binary, data, destination / f'timing-{n}', extent=args.extent, route=route, present_mode=args.present_mode, present_completion=present_completion, preload_route=args.resource_mode == 'preloaded', reflection_material_culling=reflection_material_culling, render_scale=args.render_scale, reflection_divisor=args.reflection_divisor, quality=args.quality, max_fps=args.max_fps, swapchain_images=args.swapchain_images, wsi=args.wsi, fullscreen=args.fullscreen, present_feedback=args.present_feedback, present_timing=args.present_timing, present_pacing=args.present_pacing) for n in range(3)]
        allocations = [run_once(binary, data, destination / f'allocations-{n}', True, extent=args.extent, route=route, present_mode=args.present_mode, present_completion=present_completion, preload_route=args.resource_mode == 'preloaded', reflection_material_culling=reflection_material_culling, render_scale=args.render_scale, reflection_divisor=args.reflection_divisor, quality=args.quality, max_fps=args.max_fps, swapchain_images=args.swapchain_images, wsi=args.wsi, fullscreen=args.fullscreen, present_feedback=args.present_feedback, present_timing=args.present_timing, present_pacing=args.present_pacing) for n in range(3)]
        fingerprints = [run['hardware'] for run in timings + allocations]
        if any(item != fingerprints[0] for item in fingerprints):
            raise ValueError('hardware changed between runs')
        if any(run['render_quality'] != timings[0]['render_quality'] for run in timings + allocations):
            raise ValueError('render quality changed between runs')
        metrics, summary = aggregate(timings, allocations)
        result = {'scenario': args.scenario, 'resource_mode': args.resource_mode,
                  'reflection_material_culling': args.reflection_material_culling,
                  'present_timing_capture': args.present_timing or args.present_pacing,
                  'present_feedback_pacing_runs': [run.get('present_feedback_pacing') for run in timings],
                  'presentation_feedback_capture': timings[0].get('presentation_feedback_capture', False),
                  'presentation_feedback_runs': [run.get('presentation_feedback') for run in timings],
                  'frame_pacing': timings[0]['frame_pacing'],
                  'pacing_runs': [run['pacing'] for run in timings],
                  'render_quality': timings[0]['render_quality'],
                  'render_metadata': [run['render_metadata'] for run in timings],
                  'preparation_frames': [run['preparation_frames'] for run in timings],
                  'first_measured_frames': [run['first_measured_frame'] for run in timings],
                  'hardware': fingerprints[0],
                  'route_sha256': digest(route), 'binary_sha256': digest(binary),
                  'build_configuration': build_configuration,
                  'warmup_frames': WARMUP, 'measured_frames': FRAMES,
                  'repetitions': 3, 'timing_schema_version': 3,
                  'metrics': metrics, 'summary': summary,
                  'timing_runs': [run['timing'] for run in timings],
                  'presentation_runs': [run['presentation_metadata'] for run in timings]}
        (destination / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(summary, indent=2))
        if args.calibrate:
            failures = validate_90hz(result) if args.target_90hz else validate_120hz(result) if args.target_120hz else []
            if args.target_display_90hz:
                failures.extend(validate_display_90hz(result))
            if failures:
                print('PERFORMANCE: FAIL — refusing to calibrate a failed target\n' + '\n'.join(failures), file=sys.stderr)
                return 3
            factors = {'cpu_p95_ms': 1.25, 'gpu_p95_ms': 1.25,
                       'interval_p95_ms': 1.25, 'memory_mb': 1.15,
                       'allocations_per_frame': 1.25}
            budget = {'present_timing_capture': result['present_timing_capture'], 'presentation_feedback_capture': result['presentation_feedback_capture'], 'frame_pacing': result['frame_pacing'], 'render_quality': result['render_quality'], 'scenario': args.scenario, 'resource_mode': args.resource_mode, 'hardware': fingerprints[0],
                      'route_sha256': result['route_sha256'], 'baseline': metrics,
                      'limits': {key: round(value * factors[key], 3) for key, value in metrics.items()}}
            args.budget.write_text(json.dumps(budget, indent=2) + '\n')
            print(f'calibrated budget: {args.budget}')
            return 0
        return report_verdict(result, args.budget, args.target_120hz, args.target_90hz, args.target_display_90hz)
    except (OSError, ValueError, RuntimeError, TimeoutError, KeyError) as exc:
        print(f'PERFORMANCE: UNCALIBRATED/INVALID: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
