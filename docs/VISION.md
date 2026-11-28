# Project Aether vision

Aether is an independent engine for playing original Morrowind, Oblivion (2006),
and Skyrim content using legally obtained, user-provided game data. Original game
behavior is the compatibility reference. Modern graphics, performance, Linux
support and Windows portability must preserve content and gameplay semantics.

The selected Skyrim inspection baseline is the original 2011 PC line at
1.9.32.0.8. M1 selects explicit PC patch/expansion targets in INSPECTION.md;
these selections are not claims of retail verification. Special Edition/Anniversary Edition need
explicit profiles and evidence before support is claimed. Oblivion Remastered,
Fallout games, script-extender binary compatibility, and original save imports
are not initial commitments. Expansion and patch support still require named
acceptance evidence. No executable patching or proprietary assets are required
for the foundation.

Compatibility means more than opening files: identity, load order, scripts,
quests, animation, collision, materials, timing, and persistence must agree with
observed behavior. Each release will publish a tested feature matrix and known
limitations. Optional modern gameplay changes must be separately configured.
Unknown required behavior must produce a diagnostic rather than a silent guess.

Milestone 0 establishes buildable, testable CPU foundations and a dependency
policy. It implements only bounded binary reads and a minimal CLI. Vulkan 1.4
and Slang are future renderer choices, not current dependencies. M1 adds versioned archive/plugin envelope inspection. World simulation, graphics,
physics, scripting, asset decoding and UI remain unimplemented.

Progress is gated by tests and recorded observations, not calendar promises.
Synthetic redistributable fixtures run in CI; optional local original-game probes
record game version, load order, observations and differences without publishing
game files. The inherited engine is a separate legacy codebase, not a shortcut to
Aether's acceptance gates.
