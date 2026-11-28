include(CTest)
option(AETHER_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer." OFF)
option(AETHER_FETCH_CATCH2 "Fetch pinned Catch2 if no matching installed package exists." ON)

set(CMAKE_CXX_EXTENSIONS OFF)
include(CheckCXXSourceCompiles)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
check_cxx_source_compiles("#include <expected>
int main() { std::expected<int, int> value{1}; return *value - 1; }"
    AETHER_HAS_STD_EXPECTED)
if(NOT AETHER_HAS_STD_EXPECTED)
    message(FATAL_ERROR "Aether needs a C++23 compiler and standard library with std::expected.")
endif()

if(AETHER_ENABLE_SANITIZERS)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        message(FATAL_ERROR "Combined ASan/UBSan requires GCC or Clang with sanitizer runtimes; MSVC is unsupported.")
    endif()
    set(CMAKE_REQUIRED_FLAGS "-fsanitize=address,undefined")
    check_cxx_source_compiles("int main() { return 0; }" AETHER_HAS_SANITIZERS)
    unset(CMAKE_REQUIRED_FLAGS)
    if(NOT AETHER_HAS_SANITIZERS)
        message(FATAL_ERROR "ASan/UBSan compiler and linker support is required for this configuration.")
    endif()
endif()

function(aether_target_defaults target)
    target_compile_features(${target} PUBLIC cxx_std_23)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /Zc:__cplusplus)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
    endif()
    if(AETHER_ENABLE_SANITIZERS)
        # PUBLIC propagates instrumentation and runtime linkage to core consumers.
        target_compile_options(${target} PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
        target_link_options(${target} PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    endif()
endfunction()

add_library(aether_core STATIC src/aether/core/io/binary_reader.cpp)
add_library(aether::core ALIAS aether_core)
target_include_directories(aether_core PUBLIC "${PROJECT_SOURCE_DIR}/src/aether/core/include")
aether_target_defaults(aether_core)

add_library(aether_formats STATIC src/aether/formats/common/inspection.cpp src/aether/formats/esm/plugin_metadata.cpp src/aether/formats/dds/dds.cpp src/aether/formats/nif/nif.cpp src/aether/formats/spt/spt.cpp src/aether/formats/spt/spline.cpp src/aether/formats/esm/oblivion_tree.cpp)
add_library(aether::formats ALIAS aether_formats)
target_include_directories(aether_formats PUBLIC "${PROJECT_SOURCE_DIR}/src/aether/formats/include")
target_link_libraries(aether_formats PRIVATE aether::core)
aether_target_defaults(aether_formats)

add_library(aether_content STATIC src/aether/content/load_order/resolution.cpp)
add_library(aether::content ALIAS aether_content)
target_include_directories(aether_content PUBLIC "${PROJECT_SOURCE_DIR}/src/aether/content/include")
target_link_libraries(aether_content PUBLIC aether::formats)
aether_target_defaults(aether_content)

add_library(aether_scene INTERFACE)
add_library(aether::scene ALIAS aether_scene)
target_include_directories(aether_scene INTERFACE "${PROJECT_SOURCE_DIR}/src/aether/scene/include")
target_compile_features(aether_scene INTERFACE cxx_std_23)

add_library(aether_assets STATIC src/aether/assets/textures/texture.cpp src/aether/assets/meshes/mesh.cpp)
add_library(aether::assets ALIAS aether_assets)
target_include_directories(aether_assets PUBLIC "${PROJECT_SOURCE_DIR}/src/aether/assets/include")
target_link_libraries(aether_assets PUBLIC aether::formats aether::scene)
aether_target_defaults(aether_assets)

add_executable(aether src/aether/app/main.cpp)
target_link_libraries(aether PRIVATE aether::content aether::assets)
aether_target_defaults(aether)

if(BUILD_TESTING)
    find_package(Catch2 3.8.1 EXACT CONFIG QUIET)
    if(NOT Catch2_FOUND)
        if(NOT AETHER_FETCH_CATCH2)
            message(FATAL_ERROR "Install Catch2 3.8.1 or enable AETHER_FETCH_CATCH2.")
        endif()
        include(FetchContent)
        FetchContent_Declare(Catch2
            URL https://codeload.github.com/catchorg/Catch2/tar.gz/refs/tags/v3.8.1
            URL_HASH SHA256=18b3f70ac80fccc340d8c6ff0f339b2ae64944782f8d2fca2bd705cf47cadb79
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
        FetchContent_MakeAvailable(Catch2)
    endif()
    add_library(aether_scene_header_check OBJECT tests/aether/unit/scene_header_check.cpp)
    target_link_libraries(aether_scene_header_check PRIVATE aether::scene)
    aether_target_defaults(aether_scene_header_check)
    add_executable(aether_nif_fixture_writer tests/aether/fixtures/nif_fixture_writer.cpp)
    aether_target_defaults(aether_nif_fixture_writer)
    add_test(NAME aether.assets.nif.cli COMMAND ${CMAKE_COMMAND}
        "-DCLI=$<TARGET_FILE:aether>" "-DWRITER=$<TARGET_FILE:aether_nif_fixture_writer>"
        "-DFIXTURES=${PROJECT_BINARY_DIR}/nif-fixtures"
        -P "${PROJECT_SOURCE_DIR}/tests/aether/integration/nif_cli_test.cmake")
    add_executable(aether_nif_tests tests/aether/unit/nif_tests.cpp)
    target_link_libraries(aether_nif_tests PRIVATE aether::assets Catch2::Catch2WithMain)
    aether_target_defaults(aether_nif_tests)
    target_include_directories(aether_nif_tests PRIVATE "${PROJECT_SOURCE_DIR}/tests/aether/fixtures")
    add_test(NAME aether.assets.nif COMMAND aether_nif_tests)
    add_executable(aether_texture_tests tests/aether/unit/texture_tests.cpp)
    target_link_libraries(aether_texture_tests PRIVATE aether::assets Catch2::Catch2WithMain)
    aether_target_defaults(aether_texture_tests)
    target_include_directories(aether_texture_tests PRIVATE "${PROJECT_SOURCE_DIR}/tests/aether/fixtures")
    add_test(NAME aether.assets COMMAND aether_texture_tests)
    add_executable(aether_texture_fixture_writer tests/aether/fixtures/texture_fixture_writer.cpp)
    aether_target_defaults(aether_texture_fixture_writer)
    add_test(NAME aether.assets.cli COMMAND ${CMAKE_COMMAND}
        "-DCLI=$<TARGET_FILE:aether>" "-DWRITER=$<TARGET_FILE:aether_texture_fixture_writer>"
        "-DFIXTURES=${PROJECT_BINARY_DIR}/texture-fixtures"
        -P "${PROJECT_SOURCE_DIR}/tests/aether/integration/texture_cli_test.cmake")
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME aether.vegetation.cli COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/aether/integration/spt_cli_test.py cli $<TARGET_FILE:aether>)
    endif()
    add_executable(aether_vegetation_tests tests/aether/unit/vegetation_tests.cpp tests/aether/unit/spt_spline_tests.cpp)
    target_link_libraries(aether_vegetation_tests PRIVATE aether::content Catch2::Catch2WithMain)
    target_include_directories(aether_vegetation_tests PRIVATE "${PROJECT_SOURCE_DIR}/tests/aether/fixtures")
    aether_target_defaults(aether_vegetation_tests)
    add_test(NAME aether.vegetation COMMAND aether_vegetation_tests)
    add_executable(aether_core_tests tests/aether/unit/binary_reader_tests.cpp)
    target_link_libraries(aether_core_tests PRIVATE aether::core Catch2::Catch2WithMain)
    aether_target_defaults(aether_core_tests)
    # One invocation also avoids executing instrumented binaries during configure/build.
    add_test(NAME aether.core COMMAND aether_core_tests)
    add_executable(aether_inspection_tests tests/aether/unit/inspection_tests.cpp)
    target_link_libraries(aether_inspection_tests PRIVATE aether::formats Catch2::Catch2WithMain)
    aether_target_defaults(aether_inspection_tests)
    target_include_directories(aether_inspection_tests PRIVATE "${PROJECT_SOURCE_DIR}/tests/aether/fixtures")
    add_test(NAME aether.inspection COMMAND aether_inspection_tests)
    add_executable(aether_content_tests tests/aether/unit/content_tests.cpp)
    target_link_libraries(aether_content_tests PRIVATE aether::content Catch2::Catch2WithMain)
    aether_target_defaults(aether_content_tests)
    target_include_directories(aether_content_tests PRIVATE "${PROJECT_SOURCE_DIR}/tests/aether/fixtures")
    add_test(NAME aether.content COMMAND aether_content_tests)
    add_executable(aether_content_fixture_writer tests/aether/fixtures/content_fixture_writer.cpp)
    aether_target_defaults(aether_content_fixture_writer)
    add_test(NAME aether.content.cli COMMAND ${CMAKE_COMMAND}
        "-DCLI=$<TARGET_FILE:aether>"
        "-DWRITER=$<TARGET_FILE:aether_content_fixture_writer>"
        "-DFIXTURES=${PROJECT_BINARY_DIR}/content-fixtures"
        -P "${PROJECT_SOURCE_DIR}/tests/aether/integration/content_cli_test.cmake")
    add_executable(aether_fixture_writer tests/aether/fixtures/fixture_writer.cpp)
    aether_target_defaults(aether_fixture_writer)
    add_test(NAME aether.inspection.cli COMMAND ${CMAKE_COMMAND}
        "-DCLI=$<TARGET_FILE:aether>"
        "-DWRITER=$<TARGET_FILE:aether_fixture_writer>"
        "-DFIXTURES=${PROJECT_BINARY_DIR}/inspection-fixtures"
        -P "${PROJECT_SOURCE_DIR}/tests/aether/integration/inspection_cli_test.cmake")
    function(aether_cli_test name expected_exit expected_text)
        add_test(NAME aether.cli.${name} COMMAND ${CMAKE_COMMAND}
            "-DCLI=$<TARGET_FILE:aether>"
            "-DCLI_ARGUMENTS=${ARGN}"
            "-DEXPECTED_EXIT=${expected_exit}"
            "-DEXPECTED_TEXT=${expected_text}"
            -P "${PROJECT_SOURCE_DIR}/tests/aether/integration/cli_test.cmake")
    endfunction()
    aether_cli_test(help 0 "Usage: aether" --help)
    aether_cli_test(version 0 "Aether 0.1.0" --version)
    aether_cli_test(no_arguments 0 "Usage: aether")
    aether_cli_test(invalid 2 "Unsupported arguments" --unknown)
    aether_cli_test(extra_arguments 2 "Unsupported arguments" --version extra)
endif()
