# PERF-005: Disk Read and Decompression Optimization

Status: Planned

Priority: P1

## Goal

Reduce asset-to-prepared-cell latency through efficient NVMe reads and parallel
decompression, while keeping CPU use, memory, outstanding I/O and file handles
bounded. Reads and decompression execute on workers so arrival, eviction and
revisit do not stall normal frames. Cover the existing Bethesda imported-scene
path for Morrowind, Oblivion, Fallout 3/New Vegas and Skyrim.

Include archive entries, loose assets, plugin records and cooked-cell reads.
Distinguish storage service, archive decompression, texture/mesh decoding and
scene preparation rather than attributing the entire build to disk throughput.
Tamriel Rebuilt/Tamriel Data profiles and long-distance terrain are first-class
workloads, resolved through normal content providers and winning records.

## Dependencies and ownership

- [PERF-002](PERF-002-multithreaded-game-updates.md): worker ownership and
  deterministic game updates.
- [PERF-003](PERF-003-budgeted-foreground-publication.md): prepared-result
  backpressure, generations, foreground publication and GPU retirement. This
  ticket owns storage/decode preparation; it does not reset or replace that budget.
- WORLD-003 and HARNESS-005: residency correctness, reproducible routes and
  regression reporting.
- [MOD-TES3-001](../modding/MOD-TES3-001-tamriel-rebuilt.md) and
  [PERF-004](PERF-004-long-distance-terrain-lod.md): mainland content and distant
  terrain workloads. Their gameplay/visual acceptance remains independent.

Read owning local guides and inspect
`src/import/bethesda/{asset_source,bsa_archive,lz4_frame,esm_reader,decoded_texture_cache,cell_streamer}`,
imported-scene serialization and `src/core/job_system`. Keep asset resolution in
the importer, orchestration in the existing streaming integration and Vulkan
mutation in the renderer. Preserve archive precedence, record identities and
existing cooked-scene/save compatibility. Do not add a generalized I/O framework
or another game/rendering pipeline without evidence that the current path needs it.

## Starting point

The worker increment documented in PERF-003 retains POSIX archive handles for
independent positional reads, reads compressed size prefixes with their payloads,
and accelerates LZ4 overlapping matches with bounded expansion for known nonzero
output sizes. Windows currently uses independent extraction streams. Existing
synthetic tests cover concurrent extraction and handle/truncation behavior.

Warm four-worker archive-service measurements improve about 48% for sampled
Morrowind reads and 31% for sampled Skyrim LZ4 extraction; sampled Oblivion zlib
service is roughly unchanged. These are starting diagnostics, not cold NVMe
throughput or end-to-end latency acceptance. Sustained storage/decode attribution,
finite request/scratch/handle budgets and automated reference gates remain open.

## Required behavior

1. Attribute queue wait, read service, decompression, format decode, scene build
   and prepared-result wait separately. Record requested/completed bytes, codec,
   request sizes, concurrency, cache state, cancellation, failures and worker CPU
   use. Use bounded telemetry; no synchronous per-asset logging in acceptance runs.
   Missing observations must remain unavailable rather than become zero cost.
2. Use independent reads without a shared archive seek cursor. Preserve exact
   provider/load-order precedence and immutable input identity. Reuse archive
   handles safely, with explicit handle limits and retirement. Handle short reads,
   interrupted operations, truncation and failed/replaced providers predictably.
3. Measure request batching, locality, read-ahead and outstanding-read depth on
   the reference NVMe device. Adopt only changes that improve representative
   latency/throughput without starving approaching cells or reading unbounded
   speculative data. An asynchronous I/O backend is an implementation option,
   not an acceptance requirement; preserve a tested portable fallback.
4. Decode independent payloads concurrently on existing workers. Reduce redundant
   reads, decompression, copies and allocations where provider identity permits.
   Keep scratch storage private or explicitly owned, reuse it within finite caps,
   and release oversized buffers. Cache saturation must not cause accidental
   duplicate decode work or unbounded retained entries.
5. Preserve byte-exact zlib/LZ4 output and supported BSA generation behavior.
   Enforce declared output-size and decompression-memory limits before growth,
   including empty payloads, malformed sizes and excessive expansion. Fail corrupt
   input with actionable diagnostics; never return partial data as a valid asset.
6. Bound outstanding read count/bytes, compressed input, decode scratch, decoded
   cache and prepared-result bytes independently. Apply producer backpressure
   before admission exceeds caps. Coalesce shared immutable requests and cancel
   obsolete work with generation checks; old results must not activate after
   teleport, worldspace/profile changes or eviction.
7. Prioritize approaching playable cells, then visible/distant work, with explicit
   aging and retirement progress. Storage or decode concurrency must leave CPU
   capacity for gameplay/render submission. Routine foreground code neither reads
   files, decodes assets nor joins workers to conceal a missed preparation deadline.

## Verification and acceptance

- Synthetic fixtures exercise uncompressed TES3 archives, v103/v104 zlib and
  v105 LZ4, loose-file overrides, plugin records and cooked-cell reads. Compare
  complete decoded bytes against known outputs across worker counts and completion
  orders. Cover zero/truncated/corrupt payloads, short/interrupted reads, handle
  reuse/reopen/retirement, concurrent requests and cancellation at each stage.
- Controllable-clock and byte-accounting tests enforce queue/scratch/cache/handle
  caps, priority aging and progress under admissible load. Sustained overload is
  reported and bounded. Tests must reject intentional cap violations, stale results
  and starvation; deferring all work forever is not success.
- Pin hardware/storage, filesystem/encryption, build, power policy, content
  fingerprints, worker count and routes. Separate warm OS page-cache runs, cooked-
  cache hits/misses and controlled cold-storage runs. State and verify the cache
  preparation method; first execution alone is not proof of cold storage.
- Run three interleaved optimized before/after pairs for uncompressed, zlib and
  LZ4 archive workloads, plus repeated cell arrival/eviction/revisit routes with
  cooked caches both enabled and disabled. Include a pinned released Tamriel
  Rebuilt/Tamriel Data mainland route. Keep retail assets and derived data local.
- Report median/p95/p99/max queue, read, decode and asset-to-prepared latency,
  throughput, worker CPU, peak/settled memory, pending bytes and cancellations.
  Verify identical settled content and persistent state, no missing playable
  collision or stale activation, and a stable working set during repeated travel.
- Before acceptance, commit versioned workload metadata and finite request-depth,
  byte, handle, memory and preparation-latency limits from measured capacity and
  approach speed. Each repetition must meet those limits and demonstrate a
  repeatable latency improvement over matched controls without regressing codecs,
  gameplay CPU, GPU upload stalls or foreground publication. Retain raw outliers
  and keep PERF-001/003 gates unchanged.
- Run focused importer/jobs/residency tests, full optimized CTest, telemetry/reporter
  rejection tests and Vulkan streaming validation. Exercise all five games with
  game-data-free fixtures. Enforce synthetic regressions in ordinary CI and the
  measured I/O/decode gates on the fixed reference host.

## Definition of Done

Correctness, cancellation, finite resource budgets and three-pair reference
I/O/decode and end-to-end streaming gates pass with automated enforcement and raw
evidence. Update `docs/PARITY.md` only after verification. Existing warm-cache
improvements alone do not complete this ticket; retain Planned or Partial while
cold-storage, codec, mainland or bounded-resource acceptance remains incomplete.
