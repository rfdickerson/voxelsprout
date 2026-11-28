# Aether tests

Use Catch2 assertions, including in Release builds, as required by Milestone 0.
This overrides the parent guide's legacy hand-rolled assert convention for this
subdirectory. Keep fixtures synthetic and in source. Register tests in
cmake/Aether.cmake and validate with the Aether CMake/CTest presets; legacy ODAI
navigation maps do not describe these targets.

Place Catch2 tests and compile checks in unit/, CLI CMake tests in integration/,
and synthetic fixture builders/writers in fixtures/. Fixture include paths must
remain private to tests; do not broaden production public include roots.
