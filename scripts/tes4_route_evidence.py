#!/usr/bin/env python3
"""Verify cell eviction/re-entry evidence; this does not approve visual parity."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def analyze(log):
    resident, evicted, reloaded = set(), set(), set()
    events = 0
    failures = []
    final = None
    validation = False
    for line in log.splitlines():
        validation |= 'createInstance (validation=on' in line
        if re.search(r'Validation Error|Validation Warning|\[error\]|\[fatal\]', line, re.I):
            failures.append(line)
        if 'cell-evidence event=' in line:
            match = re.search(r'event=(resident|evicted) world=(\d+) cell=(\d+) x=(-?\d+) z=(-?\d+)', line)
            if not match:
                failures.append('Malformed cell evidence: ' + line)
                continue
            event, *identity = match.groups()
            key = tuple(map(int, identity))
            events += 1
            if event == 'evicted':
                if key not in resident:
                    failures.append('Eviction without residency: ' + str(key))
                resident.discard(key)
                evicted.add(key)
            else:
                if key in resident:
                    failures.append('Duplicate residency: ' + str(key))
                if key in evicted:
                    reloaded.add(key)
                resident.add(key)
        if 'capture-evidence ' in line:
            final = dict(re.findall(r'(\w+)=([^\s]+)', line.split('capture-evidence ', 1)[1]))
    if not validation:
        failures.append('Vulkan validation was not enabled')
    if not events:
        failures.append('No cell identity evidence')
    if not reloaded:
        failures.append('No identified cell evicted and reloaded')
    try:
        if final is None:
            raise ValueError('Missing final capture evidence')
        duration = float(final['tourDuration'])
        if duration <= 0 or float(final['tourElapsed']) < duration:
            failures.append('Tour did not complete')
        if final['settled'] != '1':
            failures.append('Final capture did not settle')
        for field in ('loading', 'loadFailures', 'missing', 'nodeParseFails', 'droppedLayers'):
            if int(final[field]) != 0:
                failures.append('Nonzero final ' + field)
    except (KeyError, ValueError) as error:
        failures.append('Invalid final capture evidence: ' + str(error))
    return {'schema': 1, 'passed': not failures, 'failures': failures,
            'cell_events': events, 'evicted_cells': sorted(evicted),
            'reloaded_cells': sorted(reloaded), 'final': final,
            'log_sha256': hashlib.sha256(log.encode()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.log.read_text())
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(f"{'PASS' if report['passed'] else 'FAIL'}: {len(report['reloaded_cells'])} identified reloaded cells")
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
