#!/usr/bin/env python3
"""Matched warm archive controls and bounded BSA trace reporting for PERF-005."""
import argparse
import csv
import ctypes
import mmap
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess


def distribution(values):
    if not values:
        return None
    values = sorted(values)
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('invalid timing sample')
    def percentile(p):
        i = (len(values) - 1) * p
        lo = math.floor(i)
        return values[lo] + (values[math.ceil(i)] - values[lo]) * (i - lo)
    return dict(median=percentile(.5), p95=percentile(.95),
                p99=percentile(.99), max=max(values))


def summarize_trace(path):
    with Path(path).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len(rows) > 65536 or any(r['schema'] != '1' for r in rows):
        raise ValueError('missing or unsupported archive trace')
    for row in rows:
        if row['success'] != '1' or int(row['dropped']):
            raise ValueError('failed extraction or truncated trace coverage')
        if any(int(row[key]) < 0 for key in ('requested_bytes', 'completed_bytes', 'read_calls',
                                           'output_bytes', 'scratch_capacity_bytes', 'retained_scratch_bytes')):
            raise ValueError('negative byte or request accounting')
        if int(row['requested_bytes']) != int(row['completed_bytes']):
            raise ValueError('incomplete read accounting')
        if int(row['retained_scratch_bytes']) > 1024 * 1024:
            raise ValueError('retained scratch exceeds per-worker cap')
        if int(row['codec']) not in (0, 1, 2):
            raise ValueError('unknown codec')
    result = {'scope': 'archive_extraction_only', 'cache_state': 'unspecified',
              'queue_wait_ms': None, 'format_decode_ms': None,
              'prepared_wait_ms': None, 'samples': len(rows), 'codecs': {}}
    result['peak_extraction_concurrency'] = None
    if all(r.get('start_ms') and r.get('thread_id') for r in rows):
        events = []
        for row in rows:
            start, duration = float(row['start_ms']), float(row['service_ms'])
            distribution([start, duration])
            events.extend(((start, 1), (start + duration, -1)))
        active = peak = 0
        for _, change in sorted(events):
            active += change
            peak = max(peak, active)
        result['peak_extraction_concurrency'] = peak
    for codec in sorted({r['codec'] for r in rows}):
        selected = [r for r in rows if r['codec'] == codec]
        metrics = {}
        for key in ('read_ms', 'decode_ms', 'service_ms', 'worker_cpu_ms'):
            metrics[key] = distribution([float(r[key]) for r in selected if r[key]])
            metrics[key + '_observations'] = sum(bool(r[key]) for r in selected)
        metrics.update(requested_bytes=sum(int(r['requested_bytes']) for r in selected),
                       read_calls=sum(int(r['read_calls']) for r in selected),
                       peak_scratch_bytes=max(int(r['scratch_capacity_bytes']) for r in selected),
                       peak_retained_scratch_bytes=max(int(r['retained_scratch_bytes']) for r in selected))
        result['codecs'][codec] = metrics
    return result


def cache_residency(path):
    """Observe Linux page-cache residency without faulting mapped pages in."""
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, 'mincore') or not path.stat().st_size:
        return None
    with path.open('rb') as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
        address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        pages = (len(mapping) + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        resident = (ctypes.c_ubyte * pages)()
        libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
        if libc.mincore(address, len(mapping), resident):
            raise OSError(ctypes.get_errno(), 'mincore failed')
        return {'pages': pages, 'resident_pages': sum(bool(v & 1) for v in resident)}


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def run_pairs(probe, archive, output, pairs, control_probe=None):
    output.mkdir(parents=True, exist_ok=True)
    records = []
    metadata = {'schema': 1, 'cache_state': 'warm_os_page_cache',
                'cache_preparation': 'content fingerprint full read plus per-process workload warmup run 0',
                'archive': str(archive.resolve()), 'archive_sha256': fingerprint(archive),
                'probe_sha256': fingerprint(probe), 'control_probe_sha256': fingerprint(control_probe or probe),
                'comparison': 'positional_reads' if control_probe else 'scratch_reuse_experiment',
                'diagnostic_only': True, 'request_count': 2000, 'measured_runs_per_process': 3,
                'warmup_runs_per_process': 1, 'workers': [1, 4],
                'selection': 'nonempty NIF/DDS entries under 8 MiB; (request * 7919) modulo entry count',
                'pairs': pairs,
                'platform': dict(zip(('sysname', 'nodename', 'release', 'version', 'machine'), os.uname())),
                'cache_observations': []}
    for pair in range(pairs):
        # Alternate order to reduce systematic thermal/order bias.
        for variant in (('control', 'reuse') if pair % 2 == 0 else ('reuse', 'control')):
            env = {k: v for k, v in os.environ.items() if not k.startswith('ODAI_BSA_')}
            env['ODAI_BSA_REUSE_SCRATCH'] = '0' if control_probe or variant == 'control' else '1'
            residency = cache_residency(archive)
            metadata['cache_observations'].append(dict(pair=pair, variant=variant, residency=residency))
            if residency and residency['resident_pages'] != residency['pages']:
                raise ValueError('warm-cache input is not fully resident; prepare cache again')
            binary = control_probe if variant == 'control' and control_probe else probe
            run = subprocess.run([str(binary.resolve()), str(archive.resolve())],
                                 env=env, text=True, capture_output=True, check=True, timeout=180)
            (output / f'pair{pair}-{variant}.log').write_text(run.stdout + run.stderr)
            for line in run.stdout.splitlines():
                match = re.fullmatch(r'workers=(\d+) run=(\d+) ms=([\d.]+) bytes=(\d+) checksum=(\d+) failures=(\d+)', line)
                if not match:
                    raise ValueError('invalid archive probe output')
                workers, repetition, ms, size, checksum, failures = match.groups()
                if int(failures):
                    raise ValueError('archive extraction failed')
                records.append(dict(pair=pair, variant=variant, workers=int(workers),
                                    run=int(repetition), ms=float(ms), bytes=int(size), checksum=int(checksum)))
    if len(records) != pairs * 16 or len({(r['bytes'], r['checksum']) for r in records}) != 1:
        raise ValueError('incomplete workload or inconsistent content')
    summary = []
    for workers in (1, 4):
        for pair in range(pairs):
            values = {v: [r['ms'] for r in records if r['workers'] == workers and
                          r['pair'] == pair and r['variant'] == v and r['run'] > 0]
                      for v in ('control', 'reuse')}
            before, after = (statistics.median(values[v]) for v in ('control', 'reuse'))
            summary.append(dict(pair=pair, workers=workers, control_ms=before, reuse_ms=after,
                                reduction_percent=100 * (1 - after / before)))
    report = dict(metadata=metadata, pairs=summary, raw=records)
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--probe', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--control-probe', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pairs', type=int, default=3)
    args = parser.parse_args()
    if args.trace:
        report = summarize_trace(args.trace)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    else:
        if not args.probe or not args.archive or args.pairs < 3:
            parser.error('matched runs require --probe, --archive and at least three pairs')
        report = run_pairs(args.probe, args.archive, args.output, args.pairs, args.control_probe)
    print(json.dumps(report.get('pairs', report), indent=2))


if __name__ == '__main__':
    main()
