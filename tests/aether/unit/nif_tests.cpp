#include <aether/assets/mesh.hpp>
#include <catch2/catch_test_macros.hpp>
#include "nif_fixtures.hpp"
using namespace aether;
using namespace nif_fixtures;
TEST_CASE("Minimal NIF converts geometry exactly and retains owned provenance", "[nif]") {
    for (bool attributes : {false, true}) for (bool data_first : {false, true}) {
        auto fixture = mesh(attributes, data_first);
        const auto result = assets::convert_nif(fixture.bytes, formats::Profile::morrowind, "synthetic/triangle.nif");
        REQUIRE(result);
        CHECK(result->mesh.positions == std::vector<std::array<float,3>>{{0,0,0},{2,0,0},{0,3,0}});
        CHECK(result->mesh.indices == std::vector<std::uint32_t>{0,2,1});
        CHECK(result->mesh.normals.size() == (attributes ? 3 : 0)); CHECK(result->mesh.uv.size() == (attributes ? 3 : 0));
        if (attributes) {
            CHECK(result->mesh.normals[2] == std::array<float,3>{0,0,1});
            CHECK(result->mesh.uv[2] == std::array<float,2>{0,1});
        }
        const auto& p = result->provenance;
        CHECK(p.name == "Synthetic triangle"); CHECK(p.source == "synthetic/triangle.nif"); CHECK(p.version == 0x04000002);
        CHECK(p.shape_block == (data_first ? 1 : 0)); CHECK(p.data_block == (data_first ? 0 : 1));
        CHECK(p.shape_range.offset == fixture.at["shape"]); CHECK(p.data_range.offset == fixture.at["data"]);
        CHECK(p.positions_range.offset == fixture.at["positions"]); CHECK(p.positions_range.size == 36);
        CHECK(p.indices_range.offset == fixture.at["indices"]); CHECK(p.indices_range.size == 6);
        CHECK(p.normals_range.size == (attributes ? 36 : 0)); CHECK(p.uv_range.size == (attributes ? 24 : 0));
        for (auto range : {p.shape_range,p.data_range,p.positions_range,p.normals_range,p.uv_range,p.indices_range}) {
            CHECK(range.offset <= fixture.bytes.size()); CHECK(range.size <= fixture.bytes.size() - range.offset);
        }
        fixture.bytes.clear(); fixture.bytes.shrink_to_fit(); CHECK(result->mesh.positions[1][0] == 2.F);
    }
}
TEST_CASE("Every truncated NIF prefix fails with bounded diagnostics", "[nif]") {
    for (bool reverse : {false,true}) {
        const auto f = mesh(true, reverse);
        for (std::size_t n = 0; n < f.bytes.size(); ++n) {
            const auto result = formats::read_nif_mesh(std::span{f.bytes}.first(n), formats::Profile::morrowind);
            REQUIRE_FALSE(result); CHECK(result.error().offset <= n);
        }
    }
}
TEST_CASE("NIF references counts and indices are validated", "[nif]") {
    for (auto field : {"link", "root"}) for (auto value : {0xffffffffU, 2U, 99U}) {
        auto f = mesh(); patch32(f.bytes, f.at[field], value);
        const auto result = formats::read_nif_mesh(f.bytes, formats::Profile::morrowind);
        REQUIRE_FALSE(result); CHECK(result.error().code == formats::InspectionErrorCode::invalid_format);
        CHECK(result.error().offset == f.at[field]);
    }
    auto f = mesh(); patch32(f.bytes, f.at["link"], 0); CHECK_FALSE(formats::read_nif_mesh(f.bytes, formats::Profile::morrowind));
    for (auto value : {0U,2U,4U,0xffffffffU}) {
        f = mesh(); patch32(f.bytes, f.at["points"], value); CHECK_FALSE(formats::read_nif_mesh(f.bytes, formats::Profile::morrowind));
    }
    f = mesh(); patch16(f.bytes, f.at["indices"], 3);
    const auto invalid = formats::read_nif_mesh(f.bytes, formats::Profile::morrowind);
    REQUIRE_FALSE(invalid); CHECK(invalid.error().offset == f.at["indices"]);
    f = mesh(); patch16(f.bytes, f.at["vertices"], 0); CHECK_FALSE(formats::read_nif_mesh(f.bytes, formats::Profile::morrowind));
    f = mesh(); patch16(f.bytes, f.at["triangles"], 0); CHECK_FALSE(formats::read_nif_mesh(f.bytes, formats::Profile::morrowind));
}
TEST_CASE("Unsupported NIF features do not silently lose semantics", "[nif]") {
    for (auto field : {"extra","controller","skin","properties","bbox","colors","roots","blocks"}) {
        auto f = mesh(); patch32(f.bytes, f.at[field], 3);
        const auto result = formats::read_nif_mesh(f.bytes, formats::Profile::morrowind);
        REQUIRE_FALSE(result); CHECK(result.error().code == formats::InspectionErrorCode::unsupported_feature);
    }
    for (auto field : {"flags","uv_sets","groups"}) {
        auto f = mesh(); patch16(f.bytes, f.at[field], 2);
        const auto result = formats::read_nif_mesh(f.bytes, formats::Profile::morrowind);
        REQUIRE_FALSE(result); CHECK(result.error().code == formats::InspectionErrorCode::unsupported_feature);
    }
    auto f = mesh(); patch32(f.bytes, f.at["transform"], std::bit_cast<std::uint32_t>(1.F));
    CHECK_FALSE(formats::read_nif_mesh(f.bytes, formats::Profile::morrowind));
    f = mesh(); f.bytes[f.at["shape"] + 4] = std::byte{'X'};
    CHECK_FALSE(formats::read_nif_mesh(f.bytes, formats::Profile::morrowind));
    f = mesh(); patch32(f.bytes, f.at["has_uv"], 0); CHECK_FALSE(formats::read_nif_mesh(f.bytes, formats::Profile::morrowind));
    f = mesh(); f.bytes.push_back(std::byte{0}); CHECK_FALSE(formats::read_nif_mesh(f.bytes, formats::Profile::morrowind));
}
TEST_CASE("NIF floats budgets and versions fail safely", "[nif]") {
    for (auto field : {"positions","normals","uv","bound","transform"}) for (auto bits : {0x7fc00000U,0x7f800000U,0xff800000U}) {
        auto f = mesh(); patch32(f.bytes, f.at[field], bits);
        const auto result = formats::read_nif_mesh(f.bytes, formats::Profile::morrowind);
        REQUIRE_FALSE(result); CHECK(result.error().code == formats::InspectionErrorCode::invalid_format);
        CHECK(result.error().offset == f.at[field]);
    }
    auto f = mesh(); patch32(f.bytes, f.at["bound"]+12, std::bit_cast<std::uint32_t>(-1.F));
    CHECK_FALSE(formats::read_nif_mesh(f.bytes, formats::Profile::morrowind));
    f = mesh(); CHECK_FALSE(formats::read_nif_mesh(f.bytes, formats::Profile::morrowind, {f.bytes.size()-1,3,1}));
    CHECK_FALSE(formats::read_nif_mesh(f.bytes, formats::Profile::morrowind, {f.bytes.size(),2,1}));
    CHECK_FALSE(formats::read_nif_mesh(f.bytes, formats::Profile::morrowind, {f.bytes.size(),3,0}));
    CHECK(formats::read_nif_mesh(f.bytes, formats::Profile::morrowind, {f.bytes.size(),3,1}));
    for (auto p : {formats::Profile::oblivion, formats::Profile::skyrim_classic, static_cast<formats::Profile>(99)}) {
        const auto result = assets::convert_nif(f.bytes, p, "file"); REQUIRE_FALSE(result);
        CHECK(result.error().code == formats::InspectionErrorCode::unsupported_version);
    }
    CHECK_FALSE(assets::convert_nif(f.bytes, formats::Profile::morrowind, std::string(4097,'a')));
    patch32(f.bytes, f.at["version"], 0x14000005); CHECK_FALSE(formats::read_nif_mesh(f.bytes, formats::Profile::morrowind));
    f = mesh(); patch32(f.bytes, f.at["shape"], 0xffffffff); CHECK_FALSE(formats::read_nif_mesh(f.bytes, formats::Profile::morrowind));
}
TEST_CASE("NIF byte mutations preserve array and reference invariants", "[nif]") {
    const auto fixture = mesh();
    for (std::size_t i = 0; i < fixture.bytes.size(); ++i) {
        auto bytes = fixture.bytes; bytes[i] ^= std::byte{0xff};
        const auto result = assets::convert_nif(bytes, formats::Profile::morrowind, "mutation");
        if (!result) { CHECK(result.error().offset <= bytes.size()); continue; }
        REQUIRE_FALSE(result->mesh.positions.empty());
        CHECK(result->mesh.indices.size() % 3 == 0);
        for (auto index : result->mesh.indices) CHECK(index < result->mesh.positions.size());
        const auto& p = result->provenance;
        for (auto range : {p.shape_range,p.data_range,p.positions_range,p.normals_range,p.uv_range,p.indices_range}) {
            CHECK(range.offset <= bytes.size()); CHECK(range.size <= bytes.size() - range.offset);
        }
    }
}
