# MECH-002: Play and Complete Morrowind's Main Quest

Status: Partial

## Goal

The player can begin a new Morrowind game, follow the standard main-quest route through ordinary gameplay, defeat Dagoth Ur, and continue playing afterward. Quest progression uses the imported `Morrowind.esm` content and its authored conditions, dialogue, scripts, journal entries, items, actors, and world references. A debug command or preseeded journal state is not a substitute for playable progression.

Reference: [UESP's Morrowind Main Quest guide](https://en.uesp.net/wiki/Morrowind:Main_Quest). The imported game data is authoritative for record IDs, conditions, ordering, and outcomes.

## Dependencies

- MECH-TES3-001: Morrowind New Game and Character Generation
- MECH-TES3-002: Main Quest Dialogue and Journal Conditions
- MECH-TES3-003: Main Quest MWScript Commands and Effects
- MECH-TES3-004: Main Quest Items and Equipment
- MECH-TES3-005: Main Quest Encounters and Finale
- TES3 plugin and asset loading, including quest dialogue, journal entries, and scripts
- Playable Morrowind exterior and interior travel, interaction, and combat
- Player inventory, item pickup/use, and quest-item transfer
- TES3 dialogue, journal, and MWScript runtime behavior
- Save/load of the player, world, journal, dialogue, and script state
- Deterministic headless verification infrastructure

MECH-002 remains Partial until the full route works, including travel to all required quest locations and end-to-end verification.

## Required Behavior

### MECH-002-A: Start and investigate

From normal character creation and release in Seyda Neen, the player can deliver the package to Caius Cosades. Caius's instructions and the informant investigations progress through their authored dialogue, item, and journal conditions. The player can reach the Urshilaku, Sixth House, and Corprus Cure portions of the story without setting quest stages externally.

### MECH-002-B: Fulfill the prophecies

The player can pursue the lost prophecies and the Path of the Incarnate. The three Great House Hortator recognitions and four Ashlander Nerevarine recognitions are all obtainable through their authored encounters. These seven recognitions can progress in the orders allowed by the game content; completing one does not erase or incorrectly block another.

### MECH-002-C: Defeat Dagoth Ur

After the standard recognition route, the player can meet the Archcanon and Vivec, obtain and use the required artifacts, enter the Sixth House citadels, and complete the final confrontation and Heart of Lorkhan sequence. The resulting journal and world state reflect completion, and the player can continue traveling and interacting afterward.

### MECH-002-D: Preserve and present progression

The journal and available dialogue reflect completed and pending steps using the imported content. Quest conditions, item ownership, actor state, and world changes remain consistent across cell transitions and save/load. Repeating an interaction or reloading a save must not grant duplicate one-time rewards or leave the route in an impossible state.

## Verification

- Add focused, game-data-free tests for representative TES3 journal and dialogue conditions, scripted item and artifact gates, independent recognition progress, final encounter state changes, and save/load at quest checkpoints.
- Verify the standard route end to end in `odai` using locally installed base-game data, from a fresh start through the post-finale playable state. Record the build, content profile, checkpoints, and any remaining blockers; do not commit or redistribute game data or local captures.
- Run the relevant CTest targets and the full suite before marking the capability Implemented. Keep failures and incomplete acceptance criteria visible as Partial in `docs/PARITY.md`.

## Out of Scope

- The level-gated short route and Yagrum Bagarn back path
- Tribunal and Bloodmoon main quests
- Optional side quests, including independently resolving Sleepers Awake
- New quest content or rewritten dialogue

## Definition of Done

MECH-002 is Implemented only when all required behavior is playable through normal input, the focused automated tests and existing suite pass, a local base-game end-to-end playthrough reaches and verifies the post-finale state, and `docs/PARITY.md` records the verified status.

## Current implementation

TES3 dialogue item conditions now read the live player inventory. Scripted `AddItem` and `RemoveItem` calls update that dialogue view immediately and are reconciled with world state after the queued commands apply. A synthetic test covers pickup, delivery, scripted grant, and subsequent dialogue eligibility.

The opening slice now connects scripted guard travel and coordinate escort destinations to live actor movement, exposes arrival to opening scripts, pauses those scripts during tutorial choices, and settles the fresh player below the ship deck before creating its physics capsule. Interior TES3 PGRD connections route the guard through the rear stairwell. Actor synchronization uses TES3 runtime identities instead of requiring later-game FormIDs, so arrival releases the opening script's control lock. Retry planning preserves the route's final destination. Synthetic movement, pathgrid decoding/routing, menu-gate, and save/load checks pass. An optional local ship-geometry physics check verifies the guard's descent and return upstairs; an ordinary-input base-game playtest confirms the movement tutorial releases WASD and the player can follow the guard. All 66 CTest targets pass after a complete build.

Overhead hatch selection now includes camera pitch. Attached scripts that do not query `OnActivate` allow default activation, preserving the ship hatch's proximity tutorial without swallowing its door action. Synthetic activation tests and selection against the local ship scene pass. First-person camera placement interpolates fixed physics positions without changing authoritative movement or save state; interpolation and restore tests pass. Interactive performance checks use the optimized build. Morrowind interior save loading skips Skyrim's Golden Claw setup. Gameplay-save startup now reads the checksummed player placement before scene import and selects named TES3 interior or exterior spaces without a traversal sidecar or explicit `--interior`. New player saves use TES3 cell identities; exterior grid lookup preserves grids sharing an authored cell name. Legacy saves containing synthetic FormID spaces retain the traversal/explicit-scene fallback. Synthetic tests cover interior/exterior placement, physics feet origin, previous-generation recovery, and rejected metadata without output mutation. A local replay checkpoint restores Caius's house and active dialogue without `--interior` or traversal state; the native-DPI capture is 1152x648. All 66 CTest targets pass after the optimized rebuild. This verifies startup restoration, not ordinary-input route completion.

Gameplay reload now prepares the saved scene through the existing door-transition path after staged save validation and before committing world state, preserving the restored controller position. Synthetic tests verify successful preparation, rejection without changing existing quest state, and rejection of corrupt saves before scene preparation. Morrowind actor presentation now refreshes after door transitions, checkpoint loads, and settled exterior residency changes, using saved actor spaces, transforms, and enabled state. A local explicit prison-ship start followed by the Caius replay checkpoint replaces the room and its three ship actors with Caius and restores the active conversation. A second local check starts at the Balmora exterior doorstep, replaces its 13 nearby actors with Caius in the saved interior, and restores the same response. Both captures use the optimized build and a 1152x648 native-DPI framebuffer. This exercises the gameplay-load transition used by F9, but is not an ordinary-input end-to-end quest playthrough.

Save reconciliation after a content-profile change now checks TES3 named records, dialogue topics and INFOs, and defining-plugin FRMR references against the imported winning content. The application previously sent these identities through later-game FormID resolution, rejecting valid Morrowind quest records. Synthetic tests verify surviving records, deletion and type/owner mismatches, mid-dialogue quest-state restoration, and rejection of missing INFOs without changing the live session. The optimized runtime builds; TES3 content/runtime and save-format tests pass. The local 1,609-program route closure audit and 35-step base-game opening dialogue replay also pass. These headless checks do not verify ordinary-input travel or the complete quest.

Scripted greetings and saved active dialogue now open the application conversation panel from the existing response without executing its result again. TES3 topics are no longer truncated to eight entries, and the rendered list no longer stops at nine. A separate, smaller serif face and bounded response window keep long text and topic choices inside the 768x432 logical window; Left/Right and the mouse wheel scroll response text. Local native-DPI captures show topic 12 in a 20-topic Caius list, and the Nerevarine response with lines 1-5 of 7 and topic 12 of 16 visible. Synthetic tests cover scripted greeting presentation, restored response/choices without state mutation, and equipped-weapon melee delivery of HitOnMe with cooldown, health, event consumption, and save/load. The optimized runtime and five focused runtime, script, save, dialogue, and UI test targets pass. These captures use headless-replay saves and do not establish an ordinary-input quest playthrough.

TES3 indefinite `AIFollow` packages now resolve stable runtime targets and enter the continuous actor follow loop, rather than a one-time FormID navigation request. This addresses the missing movement bridge exercised by the base game's Falura script in the Zainab bride route. Nearby living player followers transfer through ordinary doors using the existing scene path; transfers preserve identity, actor scale, package state, and controller placement, honor `stayOutside`, and exclude distant or other-world actors. The read-only OpenMW door behavior supplies the 800-unit proximity reference. Checkpoint loading does not carry followers from the old session into the saved world. Actor presentation also honors enable overrides on unmaterialized actors and schedules a refresh for newly enabled nearby actors.

Synthetic tests exercise indefinite following, adjacent exterior grids, destination-cell arrival with authored journal and package changes, controller placement, stopped/dead/distant followers, `stayOutside`, and save/load before and after arrival without repeating the journal transition. Existing actor follow movement tests verify retargeting and stopping behavior. The optimized build and all 66 CTest targets pass. Falura's retail acquisition and journey remain unverified through ordinary input. Timed and cell-qualified follow/escort completion, chained followers, and general AI-package parity remain incomplete.

TES3 scripted combat targets now take priority over follow targets in the actor movement loop. Pursuit uses stopping distances inside the fixed-tick melee resolver's 170-unit reach; ordinary follower spacing remains unchanged. Combat waits through missing controller residency and across different interiors or worlds instead of discarding the authored target or attacking actors at unrelated cell-local coordinates. Synthetic runtime tests cover missing controllers, separated interiors, resumed melee contact, cooldown, and controller unload after contact; actor movement tests cover pursuit and stopping inside melee reach. The optimized build and all 66 CTest targets pass. These checks do not verify the retail required encounters or full combat behavior through ordinary input.

Directed TES3 melee attacks now provoke retaliation on contact attempts, including missed hit rolls. Player attacks set declared local `OnPCHitMe` variables; authored Fight-zero actors declaring that variable retain script control instead of forced retaliation. Existing combat targets remain intact, and player combat stays under input control. Synthetic tests cover landed hits, guaranteed misses, peaceful scripted actors, and saved retaliation targets. The optimized build and all 66 CTest targets pass. Friendly-fire tolerance, allied responses, and retail encounter verification remain incomplete.

Imported TES3 Fight settings now initiate player-directed combat in the fixed-tick session. The threshold uses imported distance and disposition GMSTs, live Fight/disposition overrides, and Frenzy magnitude. Initiation requires resident controllers in the same space and an unobstructed ray within the existing 2,048-unit detection range; dead, disabled, ghost, player-following, and immobile actors are excluded, as are invisible players and actors under Calm. Synthetic NPC tests verify distance/disposition thresholds, Fight overrides, wall occlusion, Calm, invisibility, follow exclusion, death, separated cells, and missing residency. The optimized runtime and all 66 CTest targets pass. Retail encounters remain unverified; full stealth awareness, allied/escort aggression policy, and cancellation of existing combat by Calm remain incomplete.

A separate local X11 fresh-game session now verifies ordinary keyboard name entry, authored movement-tutorial acknowledgement, F5 checkpoint creation, and checkpoint startup restoration without a spawn override or seeded journal state. It has not reached release into Seyda Neen. Character and tutorial panels use the compact serif face; character choices derive their visible rows from panel height, and the footer uses device-specific controls. Seven opening keyboard action tokens resolve to the implemented movement, activation, journal, and rest keys. Ready-item and ready-magic token handling remains incomplete. UI density is bounded by the framebuffer-to-window ratio, correcting X11 preferred-text scaling without reducing the native render extent. Local captures verify a bounded 768x432 X11 stats panel and readable name entry in a 1152x648 native-DPI framebuffer for the 768x432 Wayland logical window. The optimized build and all 66 CTest targets pass.

The local ordinary-input opening playtest now traverses the lower cargo aisle, climbs the rear stairs, follows the upper passage, acknowledges the authored hatch tutorial, and uses E to exit onto the ship deck in Seyda Neen. Looking upward previously selected a guard below the hatch because TES3 dialogue actor selection checked only yaw and took priority over doors. TES3 actor selection now tests pitch against the actor's vertical extent while retaining the existing range/yaw checks; other games retain their existing selection path. Synthetic tests cover level/downward aim, upward and below-body rejection, opposite yaw, and a shorter actor. The optimized build and all 66 CTest targets pass. Local captures and an F5 checkpoint preserve the entered name, `CharGenState` 10, and the named exterior Seyda Neen cell. Census Office choices, authored package acquisition, the release gate, and post-release save/load remain unverified; arrival on the deck does not satisfy the opening Definition of Done.

The standard route remains unverified and incomplete. The runtime does not yet provide a verified ordinary-input character-generation route through release in Seyda Neen, all quest-required gameplay commands and effects, or an end-to-end playthrough for the base-game quest.
