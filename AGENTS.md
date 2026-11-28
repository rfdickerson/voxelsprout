# Project Aether

## Mission

Aether is an independent, modern open-world RPG engine
compatible with the original game data of:

- The Elder Scrolls III: Morrowind
- The Elder Scrolls IV: Oblivion (2006)
- The Elder Scrolls V: Skyrim

The project aims to preserve gameplay and content
semantics while providing modern rendering, performance,
platform support, and extensibility.

## Architecture

- C++23, CMake, Ninja, Vulkan 1.4 and Slang.
- Separate binary format parsing, content resolution,
  game semantics, runtime simulation, and rendering.
- Format parsers must not depend on Vulkan.
- Game-specific mechanics belong in src/games/.
- The renderer must be independent of Bethesda formats.
- Use explicit CMake targets to enforce dependencies.
- Avoid circular dependencies.
- Prefer composition over inheritance.
- Do not create speculative abstractions.

## Compatibility

- Original game behavior is the compatibility reference.
- Do not assume similarly named records across game
  generations have identical semantics.
- Preserve record identity, provenance and load order.
- Document unsupported features explicitly.
- Never silently substitute behavior for unsupported
  scripts, records or materials.
- Keep modern gameplay changes optional and separate
  from compatibility behavior.

## C++ Engineering

- Prefer RAII, value semantics and strong types.
- Use std::span for bounded binary data.
- Use std::expected for recoverable parsing errors.
- Avoid raw owning pointers and global mutable state.
- Make ownership and thread safety explicit.
- Avoid unnecessary heap allocations in hot paths.
- Measure performance before optimizing.
- Never introduce undefined behavior intentionally.

## Binary Formats

- Treat every input file as untrusted.
- Validate sizes, offsets, counts and references.
- Use explicit endianness.
- Never reinterpret arbitrary file bytes as C++ structs.
- Document the evidence for binary format assumptions.
- Test truncated, corrupt and unsupported inputs.
- Do not invent undocumented format semantics.

## Vulkan

- Use dynamic rendering and synchronization2.
- Query and validate required device features.
- Use explicit resource lifetime management.
- Avoid vkDeviceWaitIdle during normal rendering.
- Track GPU resource usage and synchronization.
- Support validation layers in debug builds.
- Prefer GPU-driven rendering where justified.
- Advanced features require a capability policy.

## Testing

- Every parser feature requires automated tests.
- Every bug fix requires a regression test.
- Run relevant tests before completing a task.
- Use ASan and UBSan for CPU-side tests.
- Keep test fixtures small and redistributable.
- Maintain headless tests independent of graphics.
- Never claim a test passed unless it was executed.

## Intellectual Property

- Require user-provided, legally obtained game data.
- Do not redistribute proprietary game assets.
- Do not commit original Bethesda game files.
- Record external code and documentation provenance.
- Do not incorporate code with incompatible licensing.

## Development Workflow

- Read docs/ARCHITECTURE.md and docs/ROADMAP.md.
- Read applicable subsystem AGENTS.md files.
- Keep changes focused on the assigned milestone.
- Do not introduce dependencies without justification.
- Record significant architectural changes as ADRs.
- Update the compatibility matrix when support changes.
- Report remaining limitations and verification results.
- Do not implement unrelated future milestones.
