#include <aether/assets/texture.hpp>
#include <catch2/catch_test_macros.hpp>
#include "texture_fixtures.hpp"
#include <limits>
using namespace aether;
using namespace texture_fixtures;

TEST_CASE("All game profiles convert legacy DDS mips into owned neutral images", "[assets]") {
    for (auto profile : {formats::Profile::morrowind, formats::Profile::oblivion, formats::Profile::skyrim_classic}) {
        for (int kind = 0; kind < 5; ++kind) {
            auto bytes = dds(kind, 4, 4, 3);
            const auto original = bytes;
            auto result = assets::convert_dds(bytes, profile, "synthetic/Texture.dds", scene::ColorSpace::srgb);
            REQUIRE(result); CHECK(result->provenance.profile == profile);
            CHECK(result->provenance.source == "synthetic/Texture.dds");
            CHECK(result->image.color_space == scene::ColorSpace::srgb);
            REQUIRE(result->image.mips.size() == 3);
            CHECK(result->image.encoding == (kind < 2 ? scene::ImageEncoding::rgba8 : (kind == 2 ? scene::ImageEncoding::bc1 : (kind == 3 ? scene::ImageEncoding::bc2 : scene::ImageEncoding::bc3))));
            bytes.clear(); bytes.shrink_to_fit(); // Result does not borrow input bytes.
            std::size_t end = 0;
            for (std::size_t i = 0; i < 3; ++i) {
                const auto& mip = result->image.mips[i];
                CHECK(mip.width == (4U >> i)); CHECK(mip.height == mip.width);
                CHECK(mip.offset == end); end += mip.size;
                CHECK(result->provenance.source_mips[i].offset == mip.offset + 128);
                CHECK(result->provenance.source_mips[i].size == mip.size);
            }
            CHECK(end == result->image.bytes.size());
            for (std::size_t i = 0; i < result->image.bytes.size(); ++i) {
                const auto source = kind == 1 ? (i / 4 * 4 + (i % 4 == 0 ? 2 : (i % 4 == 2 ? 0 : i % 4))) : i;
                CHECK(result->image.bytes[i] == original[128 + source]);
            }
        }
    }
}
TEST_CASE("DDS block rounding handles non-square and sub-block mip tails", "[assets]") {
    for (int kind : {2, 3, 4}) {
        const auto result = formats::inspect_dds(dds(kind, 7, 5, 3));
        REQUIRE(result); const auto block = kind == 2 ? 8U : 16U;
        CHECK(result->mips[0].size == 4 * block); CHECK(result->mips[0].row_pitch == 2 * block);
        CHECK(result->mips[1].width == 3); CHECK(result->mips[1].height == 2);
        CHECK(result->mips[1].size == block); CHECK(result->mips[2].size == block);
    }
    auto bytes = dds(0, 1, 8, 4); const auto result = formats::inspect_dds(bytes);
    REQUIRE(result); CHECK(result->mips[3].width == 1); CHECK(result->mips[3].height == 1);
}
TEST_CASE("Every truncated DDS prefix fails with bounded offsets", "[assets]") {
    for (int kind = 0; kind < 5; ++kind) {
        const auto bytes = dds(kind, 4, 4, 3);
        for (std::size_t size = 0; size < bytes.size(); ++size) {
            const auto result = formats::inspect_dds(std::span{bytes}.first(size));
            REQUIRE_FALSE(result); CHECK(result.error().offset <= size);
        }
    }
}
TEST_CASE("DDS malformed headers and unsupported layouts fail explicitly", "[assets]") {
    const std::array<std::pair<std::size_t, std::uint32_t>, 17> mutations{{
        {0, 0}, {4, 123}, {76, 31}, {12, 0}, {16, 0}, {28, 4}, {24, 1}, {112, 0x200},
        {116, 1}, {120, 1}, {80, 0x40}, {88, 24}, {92, 0xf}, {104, 0}, {108, 0x200}, {8, 0x800000}, {20, 99}
    }};
    for (const auto& [offset, value] : mutations) {
        auto bytes = dds(0); patch32(bytes, offset, value);
        const auto result = formats::inspect_dds(bytes);
        REQUIRE_FALSE(result); CHECK(result.error().offset <= bytes.size());
    }
    for (auto code : {0x30315844U, 0x32545844U, 0x34545844U, 0U}) {
        auto bytes = dds(2); patch32(bytes, 84, code);
        const auto result = formats::inspect_dds(bytes);
        REQUIRE_FALSE(result); CHECK(result.error().code == formats::InspectionErrorCode::unsupported_feature);
    }
    auto bytes = dds(2); bytes.push_back(std::byte{0});
    CHECK_FALSE(formats::inspect_dds(bytes));
    bytes = dds(2); patch32(bytes, 8, 0x100f); CHECK_FALSE(formats::inspect_dds(bytes));
    bytes = dds(0); patch32(bytes, 8, 0x81007); CHECK_FALSE(formats::inspect_dds(bytes));
}
TEST_CASE("DDS limits and caller interpretation are validated without guessing", "[assets]") {
    const auto bytes = dds(0);
    CHECK_FALSE(formats::inspect_dds(bytes, {3, bytes.size()}));
    CHECK_FALSE(formats::inspect_dds(bytes, {4, bytes.size() - 1}));
    CHECK(formats::inspect_dds(bytes, {4, bytes.size()}));
    auto huge = bytes; patch32(huge, 16, 0xffffffffU); patch32(huge, 12, 0xffffffffU); patch32(huge, 8, 0x1007);
    CHECK_FALSE(formats::inspect_dds(huge, {0xffffffffU, std::numeric_limits<std::size_t>::max()}));
    CHECK_FALSE(assets::convert_dds(bytes, static_cast<formats::Profile>(99), "", scene::ColorSpace::linear));
    CHECK_FALSE(assets::convert_dds(bytes, formats::Profile::morrowind, "", static_cast<scene::ColorSpace>(99)));
    CHECK_FALSE(assets::convert_dds(bytes, formats::Profile::morrowind, std::string(4097, 'a'), scene::ColorSpace::linear));
    const auto linear = assets::convert_dds(bytes, formats::Profile::morrowind, "", scene::ColorSpace::linear);
    const auto srgb = assets::convert_dds(bytes, formats::Profile::morrowind, "", scene::ColorSpace::srgb);
    REQUIRE(linear); REQUIRE(srgb); CHECK(linear->image.bytes == srgb->image.bytes);
    CHECK(linear->image.color_space != srgb->image.color_space);
}
TEST_CASE("Legacy advisory flags and unspecified mip count have bounded interpretation", "[assets]") {
    auto bytes = dds(0); patch32(bytes, 8, 0); patch32(bytes, 28, 0); patch32(bytes, 108, 0);
    const auto result = formats::inspect_dds(bytes); REQUIRE(result); CHECK(result->mip_count == 1);
    bytes = dds(0, 4, 4, 3); patch32(bytes, 8, 0); patch32(bytes, 108, 0);
    const auto mips = formats::inspect_dds(bytes); REQUIRE(mips); CHECK(mips->mip_count == 3);
}
TEST_CASE("Mutated DDS headers never produce out-of-range mip spans", "[assets]") {
    for (int kind = 0; kind < 5; ++kind) {
        const auto original = dds(kind, 4, 4, 3);
        for (std::size_t i = 0; i < 128; ++i) {
            auto bytes = original; bytes[i] ^= std::byte{0xff};
            const auto result = formats::inspect_dds(bytes);
            if (!result) { CHECK(result.error().offset <= bytes.size()); continue; }
            REQUIRE(result->mip_count <= 32);
            for (std::uint32_t mip = 0; mip < result->mip_count; ++mip) {
                CHECK(result->mips[mip].offset <= bytes.size());
                CHECK(result->mips[mip].size <= bytes.size() - result->mips[mip].offset);
            }
        }
    }
}
