# Rendering

| Capability | Description | Status |
|---|---|---|
| [RENDER-TES5-001](capabilities/rendering/RENDER-TES5-001-whiterun.md) | Render Whiterun from TES5 — parent for scene-required TES5 compatibility | Planned — JK's Skyrim + SMIM scene scope, child work packages, and integrated validation gates defined; not yet certified. |
| RENDER-TERRAIN-001 | Render Morrowind exterior LAND cell | Implemented |
| RENDER-TERRAIN-002 | Render Morrowind LAND terrain textures | Implemented |
| RENDER-TEX-001 | TES3 object and terrain textures, including high-resolution replacements | Implemented — DDS/TGA/BMP, authored UV/clamp/tint/alpha, full/reduced resolution, 2K/4K/8K pixels, cache/residency and strict zero-missing audits pass; see [verification](validation/RENDER-TEX-001.md). |
| RENDER-WATER-001 | Basic world water rendering | Partial — exterior/interior water, renderer toggle, deterministic animation, packaged normal resource, terrain depth checks, validation smoke, and performance baseline pass; a portable visual golden with clear normal and specular detail remains. |
| RENDER-GI-001 | Global illumination | Partial — deterministic linear red/blue transfer, blocker, off-screen retention, light response, eviction and grid movement pass Vulkan validation; full optimized CTest 60/60. TES3 AMBI and compressed diffuse color feed the existing volume path. Comparison probes use pinned fly cameras at native DPI. Real-scene source/receiver visual acceptance, traversal/transition history evidence, and the full PERF-001 pacing gate remain; see the capability for local measurements. |

# User Interface

| Capability | Description | Status |
|---|---|---|
| [UI-001](capabilities/ui/UI-001-adaptive-rpg-ui.md) | DPI-aware, screen-adaptive RPG widgets with mouse/keyboard, Xbox controller, and observable events | Partial — CPU display metrics, pre-input stack layout, and scoped queued signals verified; input/focus, widget completion, screen integration, and visual/platform gates remain. |

# Performance

| Capability | Description | Status |
|---|---|---|
| PERF-001 | 120 Hz frame pacing | Partial — MAILBOX / three GPU slots; persistent command buffers remove recurring recording stalls. Five-image presentation headroom and endpoint-only benchmark capture reduce release-fence acquisition tails: three optimized preloaded runs have interval p95 7.82–7.94 ms and no intervals >16.67 ms. 66/66 CTest, 22 reporter tests and standalone Vulkan validation pass; 64 steady frames allocate zero command buffers. The revised 3 ms jitter gate passes all three saved preloaded runs. Three streaming/native-1080p runs fail: median 11.47–11.49 ms, p99 18.27–20.43 ms, max 73.29–75.78 ms and 21 long frames each. Reflected-view light masks now reduce matched 1080p GPU median by 0.39–0.49 ms to 10.73–10.74 ms; reflected pixels match the corrected 64-light fallback under Vulkan validation. Worker actor preparation and texture keys reduce streaming maxima to 27.9–28.5 ms and p99 to 13.8–14.8 ms across three native-1080p runs. An explicit 60% temporal scene scale / quarter-resolution reflection setting reaches GPU median 6.61–6.67 ms and p95 7.89–7.95 ms across three streaming runs; Worker bounds/GI preparation and bounded local navigation queries bring reduced-quality interval p99 to 9.41–9.64 ms, maxima to 18.74–19.95 ms and long intervals to 2–3 across three runs; all 66 CTest and 25 reporter tests plus prepared-GI Vulkan validation pass. Worker GPU-stream/gameplay-sidecar preparation and incremental publication bring reduced-quality p99 to 8.84–9.68 ms and maxima to 15.02–17.55 ms: one of three runs passes the full local gate; the other two have one long actor-upload interval each. Incremental actor texture uploads now spread the 38.5 MB guard set across twelve batches, with diagnostic texture calls at most 1.00 ms instead of 6.58–10.45 ms; continuation/interruption Vulkan validation passes. Latest uninstrumented GPU timings rise to median 7.27–10.48 ms and p95 9.42–15.43 ms, so the full pacing gate still fails. Eleven same-binary controls now correlate broad GPU slowdown with graphics clocks falling from 1950 to 1300 MHz and frequent PL1 power-limit indicators; three completion-disabled streaming repetitions reproduce GPU medians 7.52/11.44/11.11 ms and all fail the strict gate. Balanced/performance/balanced sustained controls reproduce the downclock only under balanced; performance holds sampled 1950 MHz for about 100 seconds of load and three streaming repetitions repeat GPU median 7.47–7.55 ms / p95 9.29–9.50 ms, still failing the full gate. Reporter power-policy fingerprints and transition/mismatch rejection pass 29 tests; balanced is restored. Automatic Skyrim guards are removed from Balmora. Finer per-shape main/reflection/cascade culling reduces guard-free streaming submitted triangles by 34.4%, GPU median to 6.02–6.07 ms and p95 to 7.31–7.47 ms at 60% scene scale; all three runs have zero long frames, but two fail p99/jitter and only one passes the complete local gate. A native-quality diagnostic pair improves GPU median 10.75 to 10.24 ms, still above budget. Optimized 66/66 CTest and Khronos validation pass. Conditioned actor on/off controls retain ~6.6 ms GPU median in both cases; actor-free runs still have 4.92–5.73 ms activation slices and fail p95, ruling out animated actors as the sole stall source. Versioned activation telemetry identifies schedule reservation scans; equivalent interval checks reduce three matched resolve maxima from 2.23–2.38 to 0.48–0.54 ms and callback peaks from 5.23–6.01 to 4.23–4.41 ms. 66 CTest, 31 reporter tests and Vulkan validation pass. Full pacing still fails p95. Native GPU cost, remaining streaming tails, reference-hardware enforcement and displayed cadence remain. Vectorized page/shape visibility saves roughly 0.25 ms of sampled CPU visibility work; three matched runs still have interval p95 8.819–8.855 ms, so the requested 1 ms rendering recovery is unproven. Native-1080p quality presets retain TAA: balanced/low save GPU median 2.2/3.5 ms versus high across three pairs. Disabled GI now skips CPU occupancy preparation; 66 CTest, 33 reporter tests and Vulkan toggle regression pass. Balanced/low have no long intervals, but interval p95 10.82–10.92 / 9.49–9.54 ms still fails 120 Hz. |
| PERF-002 | Multithreaded game updates | Partial — cell collision, generated navigation, and vertex normal/color encoding prepare on workers. Optimized Balmora tick p99 is 7.20 ms (2 ms gate); cell upload still reaches 10.91 ms and gameplay upsert 4.86 ms (2 ms step gate). Arena growth, bounded publication/cleanup, steady-state job overlap, and cross-game deterministic verification remain. |
| [PERF-003](capabilities/performance/PERF-003-budgeted-foreground-publication.md) | Budgeted foreground publication | Partial — frame-owned 1 ms admission/accounting spans cell apply, eviction and actor uploads; texture/mesh stages yield separately and versioned diagnostics retain overruns. 66/66 optimized CTest, 30 reporter tests and Vulkan validation pass. One 1200-frame integration diagnostic has full GPU attribution but 30 publication overruns (max 15.61 ms, whole-cell work). Streamed renderer uploads now yield across texture/vertex/draw/transfer batches; five-game cancellation and scene-replacement Vulkan checks pass. Latest three balanced-policy integration runs still fail: publication p99 3.53–4.07 ms, cell activation slices up to 6.20 ms and one 22.71 ms geometry slice. Callback/mesh slicing, full coverage, strict byte/backlog limits, staged activation and reference-host acceptance remain. |

# Physics

| Capability | Description | Status |
|---|---|---|
| PHYS-001 | Static world collision and headless ray/shape queries | Implemented |
| PHYS-002 | Morrowind exterior LAND terrain collision | Implemented |
| PHYS-008 | Morrowind player jump height | Implemented |

# Game Mechanics

| Capability | Description | Status |
|---|---|---|
| MECH-001 | Player inventory: view and drop items | Implemented |
| MECH-002 | Play and complete Morrowind's main quest | Partial — live inventory, scripted transfers, ship pathgrid travel and actor completion work; scripted/restored dialogue opens without replaying results, all topics remain reachable, and long responses fit the window. Gameplay saves select saved TES3 scenes; cross-cell loads use door transitions, and destination actors refresh. New saves retain named cell identities. Indefinite followers move and cross doors; authored synthetic arrival/checkpoint tests pass. Focused tests and local Caius captures pass. Ordinary-input fresh name entry, ship-stair traversal, tutorial acknowledgement, hatch exit onto the Seyda Neen deck, and F5 checkpoint restoration pass locally; pitch-aware actor selection leaves the overhead hatch reachable. Compact opening panels fit X11 and native-DPI captures. Character-generation release, remaining quest behavior, and an end-to-end ordinary-input playthrough remain. |
| MECH-TES3-001 | Morrowind new game and character generation | Partial — fresh launch runs `CharGen`, character menus and persistence are wired, BODY appearance choices and authored input locks are available. Guard coordinate movement/arrival and tutorial gates have synthetic coverage; corrected ship floor placement reaches retail name entry; 66 CTest targets pass. Ordinary-input progression through the Census Office, package gate, camera facing, and Seyda Neen completion remain. |
| MECH-TES3-002 | Main quest dialogue and journal conditions | Partial — authored filters, faction/clothing/stat inputs, result ordering, journal persistence, and a 35-step retail opening replay pass; normal leveling and the remaining retail main-quest gate trace remain. |
| MECH-TES3-003 | Main quest MWScript commands and effects | Partial — the 1,609-program local route closure has no blocked operations or unresolved starts; eight isolated base-game opening, Corprus, artifact, Heart, and finale checkpoints and 60 CTest tests pass. Dialogue-result rollback spans MessageBox suspension. Event-driven standard-route verification remains. |
| MECH-TES3-004 | Main quest items and equipment | Partial — scripted world pickup, duplicate prevention, inventory equip, artifact script events, and save/load fixtures pass; normal-input route acquisition, reading, and final use remain. |
| MECH-TES3-005 | Main quest encounters and finale | Partial — actor residency and enable overrides, indefinite follow movement, nearby follower door transfer, scripted combat pursuit with controller-residency preservation, directed melee retaliation with the Fight-zero script exception, imported Fight initiation with visibility and disposition checks, and authored synthetic arrival/checkpoint tests are implemented. All 66 tests pass. Ordinary-input required encounters, Falura’s journey, finale and post-quest play remain unverified; timed/cell-qualified package behavior remains incomplete. |
| MECH-TES3-006 | Morrowind player skill advancement and leveling | Partial — progression rules, live run/jump/melee uses, training/books, rest/attribute UI, and save/load pass synthetic verification; 65 CTest targets and local retail record initialization pass. Remaining skill-use producers, complete rest/service parity, and normal-input level-3/Caius verification remain. |
| MECH-TES3-007 | Morrowind alchemy: brewing, ingredient eating, and potion use | Planned |

# Mod Content

| Capability | Description | Status |
|---|---|---|
| MOD-TES3-001 | Tamriel Rebuilt released mainland regions and quests | Partial — installed 25.08.12 A/B profiles pinned and structurally inventoried; all cells/quests remain UNVERIFIED, strict scripts fail, and gameplay/classification/process-restart validation is incomplete. [Certification](validation/MOD-TES3-001.md). |

## Engineering Harness

| Capability | Description | Status |
|---|---|---|
| HARNESS-001 | Headless engine test runner | Implemented |
| HARNESS-002 | Scenario definition format | Implemented |
| HARNESS-003 | State snapshot/dump | Implemented |
| HARNESS-004 | Visual regression testing | Implemented |
| HARNESS-005 | Performance scenarios | Implemented |
| HARNESS-006 | Headless UI testing | Implemented |
| HARNESS-007 | Bethesda probe artifact and record validation | Implemented — typed record and BSA/NIF/DDS/animation assertions, malformed-input checks, deterministic reports, and local retail validation pass. |
