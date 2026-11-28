# Aether foundation

This subtree contains the active Aether implementation. Root project
instructions apply. Legacy siblings are not Aether dependencies.

- Core owns bounded binary primitives; expose only core/include to consumers.
- Formats owns versioned archive/plugin envelopes; it depends only on core.
- Content owns master ordering, stable identities, revision provenance and selected
  reference checks. Read docs/CONTENT.md before expanding coverage.
- Assets converts supported formats to neutral scene values; read docs/ASSETS.md.
- Scene contains concrete renderer-independent values, with no format dependency.
- App (app/) owns command-line interaction. Keep graphics and game formats out of core.
- Run the aether-debug and aether-sanitize configure/build/test presets.
- Future game mechanics belong under src/games/ in separate Aether targets.
- Add subsystem directories and targets only when concrete functionality exists.
