# MECH-TES3-005: Main Quest Encounters and Finale

Status: Partial

## Goal

The required actors and encounters on MECH-002's standard route can be resolved through gameplay, culminating in Dagoth Ur and the Heart of Lorkhan sequence.

## Dependencies

- Playable world/cell interaction, actor placement, movement, collision, and combat
- MECH-TES3-002 dialogue and journal conditions
- MECH-TES3-003 quest scripts and effects
- MECH-TES3-004 quest items and equipment

## Required Behavior

- Required NPCs and creatures are reachable in their authored locations and can be spoken to, activated, followed, fought, or otherwise interacted with as the quest requires. Cell changes preserve their relevant state.
- Combat, health, death, and disease outcomes are visible to TES3 scripts, dialogue conditions, and journal transitions. Required kills or cures are recorded once; defeated actors do not reappear in a state that blocks progression.
- The player can survive and resolve the Sixth House and final citadel encounters using ordinary controls and acquired equipment. The Heart sequence produces its authored world and quest-state changes, followed by continued playable interaction.
- Save/load before and after required encounters preserves actor, combat, disease, artifact, and finale state without repeating one-time events.

## Verification

- Add synthetic tests for actor death counts, scripted encounter transitions, disease/cure state, Heart interaction gates, and save/load before and after an encounter.
- With local base-game data, verify representative Sixth House and Corprus encounters and the complete final sequence through normal play. Record any inaccessible location or failed transition; do not commit game data or captures.
- Run the relevant CTest targets and existing suite before changing status in `docs/PARITY.md`.

## Definition of Done

Every required encounter on the standard route has a playable resolution, and the finale reaches the authored post-quest state without debug commands or seeded journal progress.

## Implementation progress

Morrowind destination actors refresh after doors, checkpoint loads, and exterior residency changes. Saved actor cells, transforms, and enabled state determine presentation. Newly enabled nearby references are materialized even when the script's `Enable` operation had no resident object to emit a render delta. Indefinite TES3 follow packages use stable runtime targets and the continuous actor movement loop; nearby living player followers can transfer through doors while preserving package and controller state and honoring `stayOutside`.

Synthetic verification covers follower arrival with an authored journal transition, package replacement, controller position, and checkpoints before and after arrival without duplicate progression. Existing tests cover death counts, Corprus cure spell state, equipped-weapon Heart hits, and save/load. The optimized build and all 66 CTest targets pass. Local checkpoint captures verify a saved Caius interior and dialogue restore from another interior and from the Balmora exterior.

Scripted TES3 combat targets now drive moving-target pursuit with stopping distances inside the melee resolver's reach, and take priority over follow packages. Fixed-tick combat preserves a valid target while either controller is absent, waits across different cell-local interiors or worlds, and resumes contact when both controllers are ready in the same space. Movement and runtime tests cover pursuit spacing, missing controllers, separated cells, contact/cooldown, and controller unload; all 66 CTest targets pass after the optimized rebuild.

Directed TES3 melee attacks now provoke retaliation on contact attempts, including missed hit rolls. Player attacks set declared local `OnPCHitMe` variables; authored Fight-zero actors declaring that variable retain script control instead of forced retaliation. Existing combat targets remain intact, and player combat stays under input control. Synthetic tests cover landed hits, guaranteed misses, peaceful scripted actors, and saved retaliation targets. The optimized build and all 66 CTest targets pass. Friendly-fire tolerance, allied responses, and retail encounter verification remain incomplete.

Imported TES3 Fight settings now initiate player-directed combat in the fixed-tick session. The threshold uses imported distance and disposition GMSTs, live Fight/disposition overrides, and Frenzy magnitude. Initiation requires resident controllers in the same space and an unobstructed ray within the existing 2,048-unit detection range; dead, disabled, ghost, player-following, and immobile actors are excluded, as are invisible players and actors under Calm. Synthetic NPC tests verify distance/disposition thresholds, Fight overrides, wall occlusion, Calm, invisibility, follow exclusion, death, separated cells, and missing residency. The optimized runtime and all 66 CTest targets pass. Retail encounters remain unverified; full stealth awareness, allied/escort aggression policy, and cancellation of existing combat by Calm remain incomplete.

The required encounters and finale have not passed ordinary-input base-game verification. Falura's acquisition and escort, representative Sixth House and Corprus gameplay, the final citadel and Heart sequence, and continued post-finale play remain unverified. Timed and cell-qualified follow/escort completion and general AI-package behavior remain incomplete. The Definition of Done has not passed.
