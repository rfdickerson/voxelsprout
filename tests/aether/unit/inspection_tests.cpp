#include <aether/formats/inspection.hpp>
#include <catch2/catch_test_macros.hpp>
#include "inspection_fixtures.hpp"

#include <array>
#include <limits>

using namespace aether::formats;
using namespace fixtures;
namespace {
constexpr std::array profiles{Profile::morrowind, Profile::oblivion, Profile::skyrim_classic};
constexpr std::array<std::size_t, 3> header_sizes{16, 20, 24};
constexpr std::array<std::size_t, 3> subheader_sizes{8, 6, 6};
}

TEST_CASE("Explicit profiles do not silently select another game", "[inspection]") {
    for (const auto profile : profiles) CHECK(parse_profile(profile_name(profile)) == profile);
    CHECK_FALSE(parse_profile("skyrim"));
    CHECK_FALSE(parse_profile("skyrim-se"));
    const auto invalid = static_cast<Profile>(99);
    CHECK_FALSE(inspect_archive({}, invalid));
    CHECK_FALSE(inspect_plugin({}, invalid));
    CHECK(profile_name(invalid) == "unsupported");
}

TEST_CASE("Archive envelopes inspect all three game layouts", "[archive]") {
    for (int game = 0; game < 3; ++game) {
        const auto bytes = archive(game);
        const auto result = inspect_archive(bytes, profiles[static_cast<std::size_t>(game)]);
        REQUIRE(result);
        CHECK(result->version == (game == 0 ? 256U : (game == 1 ? 103U : 104U)));
        CHECK(result->files == 1);
        CHECK(result->folders == (game == 0 ? 0U : 1U));
        CHECK(result->minimum_index_end == bytes.size() - 3);
        CHECK(result->index_offset == (game == 0 ? 30U : 36U));
    }
}

TEST_CASE("Archive truncation is rejected throughout required index extents", "[archive]") {
    for (int game = 0; game < 3; ++game) {
        auto bytes = archive(game);
        for (std::size_t length = 0; length < bytes.size() - 3; ++length) {
            CHECK_FALSE(inspect_archive(std::span{bytes}.first(length), profiles[static_cast<std::size_t>(game)]));
        }
        // This is intentionally NOT payload validation; all output says so.
        bytes.resize(bytes.size() - 3);
        CHECK(inspect_archive(bytes, profiles[static_cast<std::size_t>(game)]));
    }
}

TEST_CASE("Archives reject wrong versions profiles and magic", "[archive]") {
    for (int game = 0; game < 3; ++game) {
        auto bytes = archive(game);
        patch32(bytes, game == 0 ? 0 : 4, 999);
        const auto result = inspect_archive(bytes, profiles[static_cast<std::size_t>(game)]);
        REQUIRE_FALSE(result);
        CHECK(result.error().code == InspectionErrorCode::unsupported_version);
        CHECK(result.error().offset == (game == 0 ? 0U : 4U));
    }
    CHECK_FALSE(inspect_archive(archive(1), Profile::skyrim_classic));
    CHECK_FALSE(inspect_archive(archive(2), Profile::oblivion));
    auto bytes = archive(2); patch32(bytes, 4, 105);
    CHECK_FALSE(inspect_archive(bytes, Profile::skyrim_classic));
    bytes = archive(1); bytes[0] = std::byte{0};
    const auto result = inspect_archive(bytes, Profile::oblivion);
    REQUIRE_FALSE(result);
    CHECK(result.error().code == InspectionErrorCode::invalid_format);
}

TEST_CASE("Archive offsets counts and lengths cannot wrap or overlap header", "[archive]") {
    for (int game = 0; game < 3; ++game) {
        for (auto field : (game == 0 ? std::vector<std::size_t>{4, 8} : std::vector<std::size_t>{8, 16, 20, 24, 28})) {
            auto bytes = archive(game); patch32(bytes, field, 0xffffffffU);
            CHECK_FALSE(inspect_archive(bytes, profiles[static_cast<std::size_t>(game)]));
        }
    }
    auto bytes = archive(0); patch32(bytes, 4, 4);
    const auto overlap = inspect_archive(bytes, Profile::morrowind);
    REQUIRE_FALSE(overlap);
    CHECK(overlap.error().code == InspectionErrorCode::invalid_format);
    for (int game : {1, 2}) {
        bytes = archive(game); patch32(bytes, 8, 35);
        CHECK_FALSE(inspect_archive(bytes, profiles[static_cast<std::size_t>(game)]));
        bytes = archive(game); patch32(bytes, 44, 2);
        CHECK_FALSE(inspect_archive(bytes, profiles[static_cast<std::size_t>(game)]));
        bytes = archive(game); patch32(bytes, 16, 0);
        CHECK_FALSE(inspect_archive(bytes, profiles[static_cast<std::size_t>(game)]));
        bytes = archive(game); patch32(bytes, 12, 0);
        CHECK_FALSE(inspect_archive(bytes, profiles[static_cast<std::size_t>(game)]));
        for (auto flag : {0x40U, 0x200U}) {
            bytes = archive(game); patch32(bytes, 12, flag | 3);
            const auto unsupported = inspect_archive(bytes, profiles[static_cast<std::size_t>(game)]);
            if (game == 2) {
                REQUIRE_FALSE(unsupported);
                CHECK(unsupported.error().code == InspectionErrorCode::unsupported_feature);
            } else {
                REQUIRE(unsupported); // TES4 flags must not inherit TES5 meanings.
                CHECK(unsupported->flags == (flag | 3));
            }
        }
    }
}

TEST_CASE("Empty and nameless archive envelope extents are supported", "[archive]") {
    Bytes empty; u32(empty, 256); u32(empty, 0); u32(empty, 0);
    CHECK(inspect_archive(empty, Profile::morrowind));
    for (int game : {1, 2}) {
        auto bytes = archive(game); bytes.resize(36);
        for (std::size_t field : {12U, 16U, 20U, 24U, 28U}) patch32(bytes, field, 0);
        CHECK(inspect_archive(bytes, profiles[static_cast<std::size_t>(game)]));
        bytes = archive(game); patch32(bytes, 12, 0); patch32(bytes, 24, 0); patch32(bytes, 28, 0);
        CHECK(inspect_archive(bytes, profiles[static_cast<std::size_t>(game)]));
    }
}

TEST_CASE("Plugin header versions and framing are generation-specific", "[plugin]") {
    for (int game = 0; game < 3; ++game) {
        const auto result = inspect_plugin(plugin(game), profiles[static_cast<std::size_t>(game)]);
        REQUIRE(result);
        CHECK(result->version == (game == 0 ? 1.3f : (game == 1 ? 1.0f : 1.7f)));
        CHECK(result->records == 2);
        CHECK(result->groups == (game == 0 ? 0U : 1U));
        CHECK(result->subrecords == 2);
        CHECK(result->declared_records == (game == 0 ? 1U : 2U));
        for (int other = 0; other < 3; ++other) {
            if (other != game) CHECK_FALSE(inspect_plugin(plugin(game), profiles[static_cast<std::size_t>(other)]));
        }
    }
    auto old_tes3 = header(0); patch32(old_tes3, 24, std::bit_cast<std::uint32_t>(1.2f));
    CHECK(inspect_plugin(old_tes3, Profile::morrowind));
    auto old_tes4 = header(1); patch32(old_tes4, 26, std::bit_cast<std::uint32_t>(0.8f));
    CHECK(inspect_plugin(old_tes4, Profile::oblivion));
    auto old_tes5 = header(2); patch32(old_tes5, 30, std::bit_cast<std::uint32_t>(0.94f));
    CHECK(inspect_plugin(old_tes5, Profile::skyrim_classic));
}

TEST_CASE("Every plugin prefix must end at a complete supported envelope", "[plugin]") {
    for (int game = 0; game < 3; ++game) {
        const auto bytes = plugin(game);
        for (std::size_t length = 0; length < bytes.size(); ++length) {
            const auto result = inspect_plugin(std::span{bytes}.first(length), profiles[static_cast<std::size_t>(game)]);
            CHECK(result.has_value() == (length == header(game).size()));
        }
        auto trailing = bytes; trailing.push_back(std::byte{1});
        CHECK_FALSE(inspect_plugin(trailing, profiles[static_cast<std::size_t>(game)]));
    }
}

TEST_CASE("Missing duplicate wrong-sized and unsupported HEDR are diagnosed", "[plugin]") {
    for (int game = 0; game < 3; ++game) {
        const auto hs = header_sizes[static_cast<std::size_t>(game)];
        const auto shs = subheader_sizes[static_cast<std::size_t>(game)];
        CHECK_FALSE(inspect_plugin(record(game, game == 0 ? "TES3" : "TES4", {}), profiles[static_cast<std::size_t>(game)]));
        auto bytes = header(game); bytes[hs] = std::byte{'X'};
        CHECK_FALSE(inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]));
        bytes = header(game);
        Bytes twice(bytes.begin() + static_cast<std::ptrdiff_t>(hs), bytes.end());
        const auto original = twice; twice.insert(twice.end(), original.begin(), original.end());
        const auto duplicate = inspect_plugin(record(game, game == 0 ? "TES3" : "TES4", twice), profiles[static_cast<std::size_t>(game)]);
        REQUIRE_FALSE(duplicate); CHECK(duplicate.error().context == "duplicate HEDR");
        bytes = header(game); bytes[hs + 4] = std::byte{1};
        const auto short_hedr = inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]);
        REQUIRE_FALSE(short_hedr); CHECK(short_hedr.error().context == "HEDR size");
        for (const auto bits : {std::bit_cast<std::uint32_t>(42.0f), 0x7fc00001U, 0x7f800000U}) {
            bytes = header(game); patch32(bytes, hs + shs, bits);
            const auto version = inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]);
            REQUIRE_FALSE(version);
            CHECK(version.error().code == InspectionErrorCode::unsupported_version);
            CHECK(version.error().offset == hs + shs);
        }
    }
}

TEST_CASE("Record and subrecord lengths are bounded by their containing objects", "[plugin]") {
    for (int game = 0; game < 3; ++game) {
        auto bytes = plugin(game); patch32(bytes, 4, 0xffffffffU);
        CHECK_FALSE(inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]));
        bytes = header(game); bytes[header_sizes[static_cast<std::size_t>(game)] + 4] = std::byte{0xff};
        bytes[header_sizes[static_cast<std::size_t>(game)] + 5] = std::byte{0xff};
        const auto sub = inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]);
        REQUIRE_FALSE(sub); CHECK(sub.error().code == InspectionErrorCode::truncated);
        bytes = header(game); const auto duplicate = bytes;
        bytes.insert(bytes.end(), duplicate.begin(), duplicate.end());
        CHECK_FALSE(inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]));
    }
    for (int game : {1, 2}) {
        auto bytes = plugin(game); const auto group_offset = header(game).size();
        patch32(bytes, group_offset + 4, static_cast<std::uint32_t>(header_sizes[static_cast<std::size_t>(game)] - 1));
        CHECK_FALSE(inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]));
        bytes = plugin(game); patch32(bytes, group_offset + 4, 0xffffffffU);
        CHECK_FALSE(inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]));
        bytes = plugin(game);
        patch32(bytes, group_offset + header_sizes[static_cast<std::size_t>(game)] + 4, 0xffffffffU);
        const auto child = inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]);
        REQUIRE_FALSE(child);
        CHECK(child.error().offset == group_offset + header_sizes[static_cast<std::size_t>(game)] + 4);
        // Child cannot use bytes outside its group even when the file has them.
        bytes = plugin(game); patch32(bytes, group_offset + 4, static_cast<std::uint32_t>(header_sizes[static_cast<std::size_t>(game)] + 1));
        CHECK_FALSE(inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]));
    }
}

TEST_CASE("Unsupported compressed extended and post-classic plugin encodings fail explicitly", "[plugin]") {
    for (int game : {1, 2}) {
        auto bytes = plugin(game); patch32(bytes, 8, 0x40000);
        auto result = inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]);
        REQUIRE_FALSE(result); CHECK(result.error().code == InspectionErrorCode::unsupported_feature);
        bytes = header(game);
        const auto compressed = record(game, "ZZZZ", {}, 0x40000);
        bytes.insert(bytes.end(), compressed.begin(), compressed.end());
        result = inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]);
        REQUIRE_FALSE(result); CHECK(result.error().context == "compressed plugin record");
        bytes = header(game);
        const auto extended = record(game, "ZZZZ", subrecord(game, "XXXX", Bytes(4)));
        bytes.insert(bytes.end(), extended.begin(), extended.end());
        result = inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]);
        REQUIRE_FALSE(result); CHECK(result.error().context == "extended subrecord size");
        bytes = header(game); patch32(bytes, 12, 1);
        CHECK_FALSE(inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]));
    }
    auto bytes = header(2); bytes[20] = std::byte{44};
    CHECK_FALSE(inspect_plugin(bytes, Profile::skyrim_classic));
    bytes = header(2); patch32(bytes, 8, 0x200);
    CHECK_FALSE(inspect_plugin(bytes, Profile::skyrim_classic));
}

TEST_CASE("Nested groups and resource budgets use bounded iterative traversal", "[plugin]") {
    for (int game : {1, 2}) {
        auto child = record(game, "ZZZZ", {});
        for (int depth = 1; depth <= 65; ++depth) {
            child = group(game, child);
            auto bytes = header(game); bytes.insert(bytes.end(), child.begin(), child.end());
            const auto result = inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]);
            CHECK(result.has_value() == (depth <= 64));
            if (result) CHECK(result->groups == static_cast<std::size_t>(depth));
            else CHECK(result.error().code == InspectionErrorCode::resource_limit);
        }
        auto bytes = header(game); const auto empty = group(game, {});
        bytes.insert(bytes.end(), empty.begin(), empty.end());
        CHECK(inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]));
        CHECK_FALSE(inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)], {100, 0}));
    }
    for (const auto profile : profiles) {
        const auto bytes = plugin(static_cast<int>(profile));
        CHECK_FALSE(inspect_plugin(bytes, profile, {0, 64}));
        CHECK_FALSE(inspect_plugin(bytes, profile, {1, 64}));
        CHECK(inspect_plugin(bytes, profile, {5, 64}));
    }
}

TEST_CASE("Uninterpreted signatures counts and payloads remain opaque", "[plugin]") {
    for (int game = 0; game < 3; ++game) {
        auto bytes = plugin(game);
        patch32(bytes, header_sizes[static_cast<std::size_t>(game)] + subheader_sizes[static_cast<std::size_t>(game)] + (game == 0 ? 296 : 4), 999);
        const auto result = inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]);
        REQUIRE(result); CHECK(result->declared_records == 999);
        CHECK(result->records == 2);
    }
}

TEST_CASE("Adversarial mutations remain bounded with absolute error offsets", "[inspection]") {
    for (int game = 0; game < 3; ++game) {
        for (bool is_plugin : {false, true}) {
            const auto original = is_plugin ? plugin(game) : archive(game);
            for (std::size_t offset = 0; offset < original.size(); ++offset) {
                for (const auto value : {0U, 127U, 128U, 255U}) {
                    auto bytes = original; bytes[offset] = static_cast<std::byte>(value);
                    if (is_plugin) {
                        const auto result = inspect_plugin(bytes, profiles[static_cast<std::size_t>(game)]);
                        if (!result) CHECK(result.error().offset <= bytes.size());
                        else CHECK(result->records <= bytes.size() / 16);
                    } else {
                        const auto result = inspect_archive(bytes, profiles[static_cast<std::size_t>(game)]);
                        if (!result) CHECK(result.error().offset <= bytes.size());
                        else CHECK(result->minimum_index_end <= bytes.size());
                    }
                }
            }
        }
    }
}

TEST_CASE("TES3 plugin type excludes saves without sharing later-generation flags", "[plugin]") {
    auto bytes = header(0); patch32(bytes, 28, 1);
    CHECK(inspect_plugin(bytes, Profile::morrowind));
    patch32(bytes, 12, 0x40000); // Not TES4's compression flag in TES3.
    CHECK(inspect_plugin(bytes, Profile::morrowind));
    for (const auto type : {2U, 32U, 0xffffffffU}) {
        patch32(bytes, 28, type);
        const auto result = inspect_plugin(bytes, Profile::morrowind);
        REQUIRE_FALSE(result);
        CHECK(result.error().code == InspectionErrorCode::unsupported_feature);
        CHECK(result.error().offset == 28);
    }
}
