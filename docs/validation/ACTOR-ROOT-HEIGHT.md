# Actor root-height correction — 2026-11-28

The Weynon Priory NPC Eronor appeared waist-deep in the path. A close-up with
wandering disabled reproduced it; the identical camera with animation disabled
showed the bind-pose body above the path. Temporary runtime diagnostics measured
feet at Y=13458 and collision ground Y=13461.8. Expanding the ground search did
not find a higher surface: this small navigation/collision difference did not
explain the half-body intersection.

Eronor's Bip01 local rest Y is 67.414; the idle keys Bip01 to Y=0. The existing
NonAccum conversion also zeroed the child's first-key height, dropping the
animated body's combined reference height by 67.414 units. The correction
preserves the child bind translation and compensates for the parent's first-key
height relative to bind, while retaining the existing vertical-bob and horizontal
root-motion policies. It uses skeleton/clip values, not an actor-name offset.
Fallout-style unanimated parents and explicitly keyed bind-height parents retain
the same combined reference height. This fixes the observed legacy adapter;
it does not establish complete root-motion/animation fidelity across all rigs.

Verification:

- Optimized `odai` and `odai_animation_root_motion_tests` built successfully.
- `ctest --test-dir build-linux-relwithdebinfo -R '^odai_animation_root_motion_tests$' --output-on-failure`: 1/1 passed.
- Focused test compiled with GCC C++23, ASan+UBSan, frame pointers, no sanitizer
  recovery, function/data sections and linker garbage collection against the
  production `character_builder.cc`: passed with `ASAN_OPTIONS=detect_leaks=1`.
  Initial LeakSanitizer execution was blocked by sandbox ptrace restrictions;
  the unrestricted rerun passed. This is focused coverage, not a full-engine
  sanitizer run.
- Four synthetic cases cover transferred parent height, missing parent track,
  explicit parent bind-height keys, and partial transfer with nonzero child bind
  translation. They also verify preserved vertical bob and parent displacement.
- Captured `/tmp/aether-eronor-before.png`, `/tmp/aether-eronor-bind.png`, and
  `/tmp/aether-eronor-fixed.png` from actual renderer output. The corrected idle
  shows legs and feet above the path. Source textures/captures stay local.

Capture command (before/fixed use the corresponding executable):

```sh
ODAI_FNV_NOWANDER=1 ODAI_FNV_SPAWN_POS=-56750,13590,-87316 \
ODAI_FNV_YAW=0 ODAI_FNV_PITCH=-8 scripts/render-spt-mesh-preview.sh \
  --screenshot /tmp/aether-eronor-fixed.ppm 90
```

The diagnostic bind-pose capture additionally used `ODAI_FNV_NOANIM=1`.
Temporary instrumentation was removed. Collision, navigation, foliage and sky
settings were not changed by this correction. It runs at clip conversion time;
no frame-rate benchmark or unrelated test suites were run.
