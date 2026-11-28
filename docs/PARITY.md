# Rendering

| Capability | Description | Status |
|---|---|---|
| [RENDER-TES4-001](capabilities/rendering/RENDER-TES4-001-anvil.md) | Basic Oblivion TES4 asset support and Anvil city rendering | Partial — repaired-profile static asset/assembly audit passes across 177 cells / 2,269 assets; fresh Tamriel route verifies 15 identified cell reloads under Vulkan validation. Independent landmark/repair appearance review, complete reproducible provenance and AnvilWorld traversal remain open. TES4 preview actor physics integration and synthetic gravity/grounded-walking checks added. |
| [RENDER-TES5-001](capabilities/rendering/RENDER-TES5-001-whiterun.md) | Render Whiterun from TES5 — parent for scene-required TES5 compatibility | Planned — JK's Skyrim + SMIM scene scope, child work packages, and integrated validation gates defined; not yet certified. |
| RENDER-TERRAIN-001 | Render Morrowind exterior LAND cell | Implemented |
| RENDER-TERRAIN-002 | Render Morrowind LAND terrain textures | Implemented |
| RENDER-TEX-001 | TES3 object and terrain textures, including high-resolution replacements | Implemented — DDS/TGA/BMP, authored UV/clamp/tint/alpha, full/reduced resolution, 2K/4K/8K pixels, cache/residency and strict zero-missing audits pass; see [verification](validation/RENDER-TEX-001.md). |
| RENDER-WATER-001 | Basic world water rendering | Partial — exterior/interior water, renderer toggle, deterministic animation, packaged normal resource, terrain depth checks, validation smoke, and performance baseline pass; a portable visual golden with clear normal and specular detail remains. |
| RENDER-GI-001 | Global illumination | Partial — deterministic linear red/blue transfer, blocker, off-screen retention, light response, eviction and grid movement pass Vulkan validation; full optimized CTest 60/60. TES3 AMBI and compressed diffuse color feed the existing volume path. Comparison probes use pinned fly cameras at native DPI. Real-scene source/receiver visual acceptance, traversal/transition history evidence, and the full PERF-001 pacing gate remain; see the capability for local measurements. |

# World

| Capability | Description | Status |
|---|---|---|
| [WORLD-004](capabilities/world/WORLD-004-tes4-open-cities.md) | TES4 Open Cities: continuous Anvil harbor-to-city traversal with full-detail buildings visible through the gate | Partial — Anvil composition, gate openings and main-gate/cathedral/waterfront flight available; 70 optimized tests pass. Physical walking, persistent-state reload, independent visual review, composed-output audit and frame-budget acceptance remain open. |

# User Interface

| Capability | Description | Status |
|---|---|---|
| [UI-001](capabilities/ui/UI-001-adaptive-rpg-ui.md) | DPI-aware, screen-adaptive RPG widgets with mouse/keyboard, Xbox controller, and observable events | Partial — CPU display metrics, pre-input stack layout, and scoped queued signals verified; input/focus, widget completion, screen integration, and visual/platform gates remain. |

# Performance

| Capability | Description | Status |
|---|---|---|
| PERF-001 | 90 Hz frame pacing milestone | Implemented — user-approved MAILBOX rendering-capacity gate passes at native 1920x1080 balanced/TAA Balmora streaming on AC/performance, X11/XWayland, seven swapchain images and three GPU slots. Three timing and separate allocation runs plus an independent holdout pass the committed benchmarks/balmora-90hz.json reference. GPU p95 10.110 ms gives 1.001 ms headroom; 66 CTest, 45 reporter tests and Vulkan validation pass. Uniform physical 90 Hz cadence and Wayland stalls remain separate follow-ups. |
| PERF-002 | Multithreaded game updates | Partial — cell collision, generated navigation, and vertex normal/color encoding prepare on workers. Optimized Balmora tick p99 is 7.20 ms (2 ms gate); cell upload still reaches 10.91 ms and gameplay upsert 4.86 ms (2 ms step gate). Arena growth, bounded publication/cleanup, steady-state job overlap, and cross-game deterministic verification remain. |
| [PERF-003](capabilities/performance/PERF-003-budgeted-foreground-publication.md) | Budgeted foreground publication | Partial — shared 1 ms accounting and streamed renderer continuations are implemented. Collision buckets and gameplay catalog/schedule/index preparation run on workers; activation polls readiness, rejects stale catalog snapshots and publishes complete buffers before residency. Three additional native-1080p pairs reduce callback maxima from 1.08–1.30 ms to 0.54–0.91 ms and publication frames over 1.25 ms from 46 to 10, with matching 15 cells/1769 instances. 66 optimized CTest targets, 48 reporter tests and Vulkan validation pass. Arena preparation now has separate slice attribution; partial-copy failure and scene-replacement retirement respect pending uploads, with fault-injected Vulkan validation passing. Worker archive reads use shared positional handles and bounded LZ4 expansion; repeated no-cache travel validates 60 loads/25 evictions with 35 settled resident chunks and no unavailable cells. Object/script registration still exceeds the 0.25 ms slice target; geometry-stage outliers, strict pending-byte/backlog/latency limits, mesh slicing, full coverage and reference-host enforcement remain. Private catalog/index copies increase measured RSS about 20–36 MiB. Displayed p99 remains about 25 ms. |
| [PERF-004](capabilities/performance/PERF-004-long-distance-terrain-lod.md) | Long-distance terrain LOD and first-class Tamriel Rebuilt data | Partial — tested TES3 reduction/hierarchy with full-resolution perimeter edges; pinned TR profiles pass preparation coverage for 3,898 height surfaces, including 2,592 winning mainland cells. Runtime hierarchy/materials, worker streaming, bounded residency, cross-cell seams, visual handoff and 32-cell performance verification remain. |
| [PERF-005](capabilities/performance/PERF-005-disk-read-decompression.md) | Disk read and decompression optimization | Planned — worker NVMe read/decode attribution, bounded I/O/scratch/cache/handle resources, codec correctness, mainland workloads and cold/warm reference gates defined; existing positional-read/LZ4 improvements are starting evidence. |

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

Harbor vegetation follow-up: [confirmed bark-import and LOD fixes](validation/ANVIL-VEGETATION.md). Oblivion SPT geometry remains approximate; this does not upgrade RENDER-TES4-001 from Partial.
