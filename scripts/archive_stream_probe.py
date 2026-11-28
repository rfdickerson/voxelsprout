#!/usr/bin/env python3
"""PERF-005 diagnostic arrival/eviction/revisit route using the existing harness."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import iridius_bench as bench


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=bench.ROOT / 'build-linux-relwithdebinfo/odai')
    parser.add_argument('--data', type=Path, default=Path.home() / '.local/share/Steam/steamapps/common/Morrowind/Data Files')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--cooked-cache', action='store_true')
    parser.add_argument('--validation', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source_route = bench.ROOT / 'benchmarks/routes/balmora.tour'
    lines = [line for line in source_route.read_text().splitlines() if line and not line.startswith('#')]
    route = args.output / 'cycle.tour'
    route.write_text('\n'.join(lines + lines[::-1] + lines) + '\n')
    env = bench.environment(args.output / 'frames.csv', extent='1920x1080', present_mode='mailbox',
                            present_completion=False, quality='balanced', max_fps=60,
                            swapchain_images=5, wsi='wayland', present_timing=True)
    env.pop('ODAI_DEBUG_CHUNK_TIMING', None)
    env['ODAI_BSA_REUSE_SCRATCH'] = '0'
    env['ODAI_RESOURCE_DIR'] = str(bench.ROOT / 'build-linux-relwithdebinfo/share/odai')
    if args.trace:
        env['ODAI_BSA_TRACE_PATH'] = str(args.output / 'archive-trace.csv')
    if args.validation:
        env['VK_INSTANCE_LAYERS'] = 'VK_LAYER_KHRONOS_validation'
        env['VK_LAYER_PATH'] = '/home/rfdickerson/vulkan/1.4.363.0/x86_64/share/vulkan/explicit_layer.d'
    command = [str(args.binary.resolve()), '--stream', str(args.data.resolve()), '--plugin', 'Morrowind.esm',
               '--worldspace', 'Vvardenfell', '--no-resume', '--tour-file', str(route), '--flythrough', '30',
               '--screenshot', str(args.output / 'endpoint.ppm'), '1804']
    if not args.cooked_cache:
        command.append('--no-cache')
    metadata = dict(command=command, binary_sha256=bench.digest(args.binary),
                    route_sha256=bench.digest(route), power=bench.power_configuration(),
                    cache_state='uncontrolled_os_page_cache', cooked_cache=args.cooked_cache,
                    profiling=args.trace, validation=args.validation)
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    samples = []
    with (args.output / 'runtime.log').open('w') as log:
        process = subprocess.Popen(command, cwd=bench.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        start = time.monotonic()
        while process.poll() is None:
            try:
                status = Path(f'/proc/{process.pid}/status').read_text()
                memory = {line.split(':')[0]: int(line.split()[1]) for line in status.splitlines()
                          if line.startswith(('VmRSS:', 'VmHWM:'))}
                samples.append(dict(seconds=time.monotonic() - start, **memory))
            except (OSError, ValueError):
                pass
            if time.monotonic() - start > 300:
                process.kill()
                process.wait()
                raise TimeoutError('streaming probe exceeded 300 seconds')
            time.sleep(.5)
    metadata['power_after'] = bench.power_configuration()
    metadata['exit_code'] = process.returncode
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (args.output / 'rss.json').write_text(json.dumps(samples, indent=2) + '\n')
    print(f'exit={process.returncode} output={args.output}')
    raise SystemExit(process.returncode)


if __name__ == '__main__':
    main()
