#include <aether/content/resolution.hpp>
#include <catch2/catch_test_macros.hpp>
#include <limits>
#include "content_fixtures.hpp"

using namespace aether::content;
using aether::formats::signature;
using namespace content_fixtures;
namespace {
Profile profile(int game) { return static_cast<Profile>(game); }
Identity target_key(int game, std::string name = "spell", std::string origin = "base.esm", std::uint32_t object = 0x800) {
    if (game == 0) return NamedIdentity{signature("SPEL"), std::move(name)};
    return FormIdentity{std::move(origin), object};
}
SourceInput source(std::string name, const Bytes& bytes) { return {name, "synthetic/" + name, bytes}; }
Result<Resolution> run(int game, std::initializer_list<SourceInput> inputs, ResolutionLimits limits = {}) {
    return resolve(profile(game), std::span{inputs.begin(), inputs.size()}, limits);
}
}

TEST_CASE("Three generation override chains preserve every source and deletion", "[content]") {
    for (int game = 0; game < 3; ++game) {
        auto base = plugin_header(game); append(base, target_record(game, "Spell", 0x800));
        auto first = plugin_header(game, {"BASE.ESM"}); append(first, target_record(game, "spell", 0x800));
        auto deletion = plugin_header(game, {"Base.esm"}); append(deletion, target_record(game, "SPELL", 0x800, true));
        auto revival = plugin_header(game, {"Base.esm"}); append(revival, target_record(game, "SpElL", 0x800));
        auto result = run(game, {source("Base.esm", base), source("first.esp", first), source("delete.esp", deletion)});
        REQUIRE(result);
        const auto& history = result->records.at(target_key(game)).history;
        REQUIRE(history.size() == 3);
        CHECK(history[0].source == SourceId{0}); CHECK(history[1].source == SourceId{1});
        CHECK(history.back().deleted);
        CHECK(result->sources[1].masters[0].declared_name == "BASE.ESM");
        CHECK(result->sources[1].masters[0].declared_size == 1234);
        CHECK(result->sources[1].masters[0].source == SourceId{0});
        CHECK(result->sources[0].bytes == base);
        CHECK(result->sources[0].name == "Base.esm");
        CHECK(result->sources[0].provenance == "synthetic/Base.esm");
        for (const auto& revision : history) {
            const auto& file = result->sources[revision.source.value];
            const auto& metadata = file.metadata.records[revision.record];
            const auto& raw = file.metadata.index.records[metadata.record_index];
            CHECK(raw.offset > 0);
            CHECK(raw.size <= file.bytes.size() - raw.offset);
            CHECK(raw.form_id.has_value() == (game != 0));
        }
        result = run(game, {source("Base.esm", base), source("first.esp", first), source("delete.esp", deletion), source("revive.esp", revival)});
        REQUIRE(result);
        CHECK(result->records.at(target_key(game)).history.size() == 4);
        CHECK_FALSE(result->records.at(target_key(game)).history.back().deleted);
    }
}

TEST_CASE("Independent plugin order determines winner without changing stable identity", "[content]") {
    for (int game = 0; game < 3; ++game) {
        auto base = plugin_header(game); append(base, target_record(game, "spell", 0x800));
        auto a = plugin_header(game, {"Base.esm"}); append(a, target_record(game, "spell", 0x800, true));
        auto b = plugin_header(game, {"Base.esm"}); append(b, target_record(game, "spell", 0x800));
        const auto ab = run(game, {source("Base.esm", base), source("a.esp", a), source("b.esp", b)});
        const auto ba = run(game, {source("Base.esm", base), source("b.esp", b), source("a.esp", a)});
        REQUIRE(ab); REQUIRE(ba);
        CHECK(ab->records.begin()->first == ba->records.begin()->first);
        CHECK_FALSE(ab->records.at(target_key(game)).history.back().deleted);
        CHECK(ba->records.at(target_key(game)).history.back().deleted);
    }
}

TEST_CASE("Masters are mapped in declaration order not global load order", "[content]") {
    for (int game : {1, 2}) {
        auto a = plugin_header(game); append(a, target_record(game, "", 0x800));
        auto b = plugin_header(game); append(b, target_record(game, "", 0x800));
        auto c = plugin_header(game, {"B.esm", "A.esm"});
        append(c, target_record(game, "", 0x800)); // local 0 = B, despite B loading second
        append(c, referencing_record(game, "", 0x02000801, "", 0x01000800)); // local 1 = A, self = 2
        const auto result = run(game, {source("A.esm", a), source("B.esm", b), source("C.esp", c)});
        REQUIRE(result);
        CHECK(result->records.size() == 3);
        CHECK(result->records.at(FormIdentity{"b.esm", 0x800}).history.size() == 2);
        CHECK(result->records.at(FormIdentity{"a.esm", 0x800}).history.size() == 1);
        REQUIRE(result->references.size() == 1);
        CHECK(result->references[0].target == Identity{FormIdentity{"a.esm", 0x800}});
        CHECK(result->references[0].status == ReferenceStatus::resolved);
        CHECK(result->records.contains(FormIdentity{"c.esp", 0x801}));
        const auto mapped = map_form_id(*result, {2}, 0x02000801);
        REQUIRE(mapped); CHECK(*mapped == FormIdentity{"c.esp", 0x801});
    }
}

TEST_CASE("TES3 uses typed folded names without inventing FormIDs", "[content]") {
    auto base = plugin_header(0);
    append(base, named_record("SPEL", "Shared")); append(base, named_record("STAT", "Shared"));
    append(base, named_record("NPC_", "Actor", false, {"sHaReD"}));
    const auto result = run(0, {source("Base.esm", base)});
    REQUIRE(result); CHECK(result->records.size() == 3);
    CHECK(result->records.contains(NamedIdentity{signature("STAT"), "shared"}));
    CHECK(result->references[0].target == Identity{NamedIdentity{signature("SPEL"), "shared"}});
    CHECK(result->references[0].status == ReferenceStatus::resolved);
    CHECK_FALSE(map_form_id(*result, {0}, 0x800));
}

TEST_CASE("Dependency validation rejects missing duplicate cyclic and misordered masters", "[content]") {
    for (int game = 0; game < 3; ++game) {
        auto base = plugin_header(game);
        auto child = plugin_header(game, {"Base.esm"});
        auto result = run(game, {source("Child.esp", child)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::missing_master);
        CHECK(result.error().offset > 0);
        result = run(game, {source("Child.esp", child), source("Base.esm", base)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::invalid_load_order);
        auto duplicate = plugin_header(game, {"Base.esm", "BASE.ESM"});
        result = run(game, {source("Base.esm", base), source("Child.esp", duplicate)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::duplicate_master);
        auto cycle_a = plugin_header(game, {"B.esm"}); auto cycle_b = plugin_header(game, {"A.esm"});
        result = run(game, {source("A.esm", cycle_a), source("B.esm", cycle_b)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::dependency_cycle);
        auto self = plugin_header(game, {"Self.esm"});
        result = run(game, {source("Self.esm", self)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::dependency_cycle);
        result = run(game, {source("Base.esm", base), source("BASE.ESM", base)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::duplicate_source);
    }
}

TEST_CASE("Reference resolution sees final winners including forward and deleted targets", "[content]") {
    for (int game = 0; game < 3; ++game) {
        auto base = plugin_header(game);
        append(base, referencing_record(game, "Actor", 0x801, "Spell", 0x800)); // forward reference
        append(base, target_record(game, "Spell", 0x800));
        auto result = run(game, {source("Base.esm", base)});
        REQUIRE(result); REQUIRE(result->references.size() == 1);
        CHECK(result->references[0].status == ReferenceStatus::resolved);
        const auto absolute = result->references[0].offset;
        CHECK(absolute > plugin_header(game).size());
        auto deleted = plugin_header(game, {"Base.esm"}); append(deleted, target_record(game, "Spell", 0x800, true));
        result = run(game, {source("Base.esm", base), source("Delete.esp", deleted)});
        REQUIRE(result); CHECK(result->references[0].status == ReferenceStatus::deleted);
        auto absent = plugin_header(game); append(absent, referencing_record(game, "Actor", 0x801, "missing", 0x888));
        result = run(game, {source("Base.esm", absent)});
        REQUIRE(result); CHECK(result->references[0].status == ReferenceStatus::missing);
        CHECK(result->references[0].source == SourceId{0});
        CHECK(result->references[0].offset == absolute);
    }
}

TEST_CASE("Only active winners contribute reference failures while history is preserved", "[content]") {
    for (int game = 0; game < 3; ++game) {
        auto base = plugin_header(game); append(base, referencing_record(game, "actor", 0x801, "missing", 0x888));
        auto patch = plugin_header(game, {"Base.esm"});
        append(patch, game == 0 ? named_record("NPC_", "actor", true) : form_record(game, "REFR", 0x801, true));
        const auto result = run(game, {source("Base.esm", base), source("Patch.esp", patch)});
        REQUIRE(result); CHECK(result->references.empty());
        CHECK(result->records.begin()->second.history.size() == 2);
        CHECK(result->sources[0].metadata.records[0].references.size() == 1);
    }
}

TEST_CASE("Full-plugin FormID errors are explicit and cannot alias unrelated records", "[content]") {
    for (int game : {1, 2}) {
        auto base = plugin_header(game); append(base, target_record(game, "", 0x800));
        for (auto raw : {0U, 0x01000800U, 0xff000800U, 0x01000000U}) {
            auto bad = plugin_header(game); append(bad, target_record(game, "", raw));
            const auto result = run(game, {source("bad.esm", bad)});
            REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::invalid_identity);
        }
        auto injected = plugin_header(game, {"Base.esm"}); append(injected, target_record(game, "", 0x999));
        auto result = run(game, {source("Base.esm", base), source("Patch.esp", injected)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::missing_origin);
        auto conflict = plugin_header(game, {"Base.esm"}); append(conflict, form_record(game, "SPEL", 0x800));
        result = run(game, {source("Base.esm", base), source("Patch.esp", conflict)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::type_conflict);
        auto null = plugin_header(game); append(null, referencing_record(game, "", 0x801, "", 0));
        result = run(game, {source("Base.esm", null)});
        REQUIRE(result); CHECK(result->references[0].status == ReferenceStatus::null_reference);
        CHECK_FALSE(result->references[0].target);
        CHECK_FALSE(map_form_id(*result, {99}, 0x800));
        CHECK_FALSE(map_form_id(*result, {0}, 0xff000800));
        auto bad_ref = plugin_header(game); append(bad_ref, referencing_record(game, "", 0x801, "", 0x01000800));
        result = run(game, {source("Base.esm", bad_ref)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::invalid_identity);
    }
}

TEST_CASE("Duplicate records are rejected without losing an occurrence", "[content]") {
    for (int game = 0; game < 3; ++game) {
        auto bytes = plugin_header(game); append(bytes, target_record(game, "Case", 0x800)); append(bytes, target_record(game, "case", 0x800));
        const auto result = run(game, {source("base.esm", bytes)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::duplicate_record);
    }
}

TEST_CASE("Malformed master wire metadata is rejected in all generations", "[metadata]") {
    for (int game = 0; game < 3; ++game) {
        const auto hs = game == 0 ? 16U : (game == 1 ? 20U : 24U);
        const auto sh = game == 0 ? 8U : 6U;
        auto bytes = plugin_header(game, {"base.esm"});
        bytes.resize(bytes.size() - sh - 8); patch32(bytes, 4, static_cast<std::uint32_t>(bytes.size() - hs));
        auto result = run(game, {source("bad.esp", bytes)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::format_error);
        bytes = plugin_header(game); append(bytes, subrecord(game, "DATA", Bytes(8)));
        patch32(bytes, 4, static_cast<std::uint32_t>(bytes.size() - hs));
        CHECK_FALSE(run(game, {source("bad.esp", bytes)}));
        bytes = plugin_header(game, {"base.esm"});
        bytes[header(game).size() + sh + 8] = std::byte{'x'}; // Remove name terminator.
        CHECK_FALSE(run(game, {source("bad.esp", bytes)}));
        bytes = plugin_header(game, {"base.esm"});
        bytes[bytes.size() - 8 - sh] = std::byte{'X'};
        CHECK_FALSE(run(game, {source("bad.esp", bytes)}));
    }
}

TEST_CASE("Unsupported TES3 identities and malformed names are not guessed", "[metadata]") {
    auto bytes = plugin_header(0); append(bytes, named_record("CELL", "cell"));
    auto result = run(0, {source("base.esm", bytes)});
    REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::unsupported);
    bytes = plugin_header(0); append(bytes, record(0, "STAT", {}));
    CHECK_FALSE(run(0, {source("base.esm", bytes)}));
    auto payload = subrecord(0, "NAME", zstring("a")); append(payload, subrecord(0, "NAME", zstring("b")));
    bytes = plugin_header(0); append(bytes, record(0, "STAT", payload));
    CHECK_FALSE(run(0, {source("base.esm", bytes)}));
    payload = subrecord(0, "NAME", Bytes{std::byte{0xff}, std::byte{0}});
    bytes = plugin_header(0); append(bytes, record(0, "STAT", payload));
    result = run(0, {source("base.esm", bytes)});
    REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::unsupported);
    payload = subrecord(0, "NAME", zstring("actor")); append(payload, subrecord(0, "NPCS", Bytes(3)));
    bytes = plugin_header(0); append(bytes, record(0, "NPC_", payload));
    CHECK_FALSE(run(0, {source("base.esm", bytes)}));
}

TEST_CASE("Deletion conventions are generation-specific", "[content]") {
    auto bytes = plugin_header(0); auto rec = named_record("STAT", "a"); patch32(rec, 12, 0x20); append(bytes, rec);
    auto result = run(0, {source("base.esm", bytes)});
    REQUIRE(result); CHECK_FALSE(result->records.begin()->second.history.back().deleted);
    for (int game = 0; game < 3; ++game) {
        bytes = plugin_header(game); rec = target_record(game, "a", 0x800);
        patch32(rec, game == 0 ? 12 : 8, 0x1000); append(bytes, rec);
        result = run(game, {source("base.esm", bytes)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::unsupported);
    }
}

TEST_CASE("Resolution owns source data and deterministic ordering", "[content]") {
    auto bytes = plugin_header(0); append(bytes, named_record("STAT", "z")); append(bytes, named_record("STAT", "a"));
    const auto expected = bytes;
    auto first = run(0, {source("base.esm", bytes)}); auto second = run(0, {source("base.esm", bytes)});
    REQUIRE(first); REQUIRE(second);
    CHECK(first->records.begin()->first == second->records.begin()->first);
    CHECK(std::get<NamedIdentity>(first->records.begin()->first).name == "a");
    bytes.clear(); bytes.shrink_to_fit();
    CHECK(first->sources[0].bytes == expected);
    auto moved = std::move(*first); CHECK(moved.sources[0].bytes == expected);
}

TEST_CASE("Input and aggregate resource limits fail explicitly", "[content]") {
    const auto bytes = plugin_header(0);
    CHECK_FALSE(run(0, {}));
    CHECK_FALSE(run(0, {source("../bad.esm", bytes)}));
    CHECK_FALSE(run(0, {source("base.esm", bytes)}, {0, 1024, 100}));
    CHECK_FALSE(run(0, {source("base.esm", bytes)}, {10, 1, 100}));
    CHECK_FALSE(run(0, {source("base.esm", bytes)}, {10, 1024, 1}));
    CHECK_FALSE(run(0, {source("a.esm", bytes), source("b.esm", bytes)}, {10, bytes.size(), 100}));
    CHECK_FALSE(run(0, {source("a.esm", bytes), source("b.esm", bytes)}, {10, 1024, 3}));
    CHECK_FALSE(resolve(static_cast<Profile>(99), std::array{source("base.esm", bytes)}));
}

TEST_CASE("Format indexes preserve nested offsets and pass the same rejection gates", "[metadata]") {
    for (int game : {1, 2}) {
        auto bytes = plugin_header(game); const auto group_offset = bytes.size();
        append(bytes, group(game, form_record(game, "STAT", 0x800)));
        const auto indexed = aether::formats::index_plugin(bytes, profile(game));
        REQUIRE(indexed); REQUIRE(indexed->records.size() == 2);
        CHECK(indexed->records[1].parent_group_offset == group_offset);
        CHECK(indexed->records[1].form_id == 0x800);
        CHECK(indexed->records[1].offset == group_offset + (game == 1 ? 20U : 24U));
        for (std::size_t size = 0; size < bytes.size(); ++size) {
            const auto input = std::span{bytes}.first(size);
            CHECK(aether::formats::index_plugin(input, profile(game)).has_value() == aether::formats::inspect_plugin(input, profile(game)).has_value());
        }
    }
}

TEST_CASE("Reference wire fields and master sizes are validated before resolution", "[metadata]") {
    for (int game : {1, 2}) {
        auto bytes = plugin_header(game); append(bytes, form_record(game, "REFR", 0x801, true));
        auto result = run(game, {source("base.esm", bytes)});
        REQUIRE(result); CHECK(result->references.empty());
        auto missing = record(game, "REFR", {}); patch32(missing, 12, 0x801);
        bytes = plugin_header(game); append(bytes, missing);
        CHECK_FALSE(run(game, {source("base.esm", bytes)}));
        auto data = subrecord(game, "NAME", Bytes(3));
        auto malformed = record(game, "REFR", data); patch32(malformed, 12, 0x801);
        bytes = plugin_header(game); append(bytes, malformed);
        CHECK_FALSE(run(game, {source("base.esm", bytes)}));
        data = subrecord(game, "NAME", Bytes(4)); append(data, subrecord(game, "NAME", Bytes(4)));
        malformed = record(game, "REFR", data); patch32(malformed, 12, 0x801);
        bytes = plugin_header(game); append(bytes, malformed);
        CHECK_FALSE(run(game, {source("base.esm", bytes)}));
    }
    for (int game = 0; game < 3; ++game) {
        auto bytes = plugin_header(game); append(bytes, subrecord(game, "MAST", zstring("base.esm")));
        append(bytes, subrecord(game, "DATA", Bytes(7)));
        patch32(bytes, 4, static_cast<std::uint32_t>(bytes.size() - (game == 0 ? 16U : (game == 1 ? 20U : 24U))));
        const auto result = run(game, {source("bad.esp", bytes)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::format_error);
    }
}

TEST_CASE("Partial Skyrim forms are rejected rather than losing inherited fields", "[content]") {
    for (const auto type : {"CELL", "DIAL", "WRLD"}) {
        auto bytes = plugin_header(2); auto rec = form_record(2, type, 0x800);
        patch32(rec, 8, 0x4000); append(bytes, rec);
        const auto result = run(2, {source("base.esm", bytes)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::unsupported);
    }
}

TEST_CASE("Transitive masters never replace a source's explicit FormID namespace", "[content]") {
    for (int game : {1, 2}) {
        auto base = plugin_header(game); append(base, target_record(game, "", 0x800));
        auto addon = plugin_header(game, {"Base.esm"}); append(addon, target_record(game, "", 0x01000800));
        auto patch = plugin_header(game, {"Addon.esm"}); append(patch, target_record(game, "", 0x800, true));
        const auto result = run(game, {source("Base.esm", base), source("Addon.esm", addon), source("Patch.esp", patch)});
        REQUIRE(result);
        CHECK_FALSE(result->records.at(FormIdentity{"base.esm", 0x800}).history.back().deleted);
        CHECK(result->records.at(FormIdentity{"addon.esm", 0x800}).history.back().deleted);
        const auto mapped = map_form_id(*result, {2}, 0x01000800);
        REQUIRE(mapped); CHECK(*mapped == FormIdentity{"patch.esp", 0x800});
    }
}

TEST_CASE("Metadata mutations preserve bounds and absolute diagnostic provenance", "[metadata]") {
    for (int game = 0; game < 3; ++game) {
        auto original = plugin_header(game); append(original, target_record(game, "Spell", 0x800));
        append(original, referencing_record(game, "actor", 0x801, "Spell", 0x800));
        for (std::size_t offset = 0; offset < original.size(); ++offset) {
            for (auto value : {0U, 255U}) {
                auto bytes = original; bytes[offset] = static_cast<std::byte>(value);
                const auto result = run(game, {source("base.esm", bytes)});
                if (!result) { CHECK(result.error().source == SourceId{0}); CHECK(result.error().offset <= bytes.size()); }
                else { CHECK(result->sources[0].bytes == bytes); CHECK(result->records.size() <= 2); }
            }
        }
    }
}

TEST_CASE("Fixed-width TES3 spell IDs and duplicate deletion metadata are handled explicitly", "[metadata]") {
    const std::string full_name(32, 'a');
    auto bytes = plugin_header(0); append(bytes, named_record("SPEL", full_name));
    append(bytes, named_record("NPC_", "actor", false, {full_name}));
    auto result = run(0, {source("base.esm", bytes)});
    REQUIRE(result); CHECK(result->references[0].status == ReferenceStatus::resolved);
    auto payload = subrecord(0, "NAME", zstring("spell"));
    append(payload, subrecord(0, "DELE", {})); append(payload, subrecord(0, "DELE", Bytes(4)));
    bytes = plugin_header(0); append(bytes, record(0, "SPEL", payload));
    CHECK_FALSE(run(0, {source("base.esm", bytes)}));
    bytes = plugin_header(0); append(bytes, named_record("NPC_", "actor", false, {""}));
    CHECK_FALSE(run(0, {source("base.esm", bytes)}));
    bytes = plugin_header(0); append(bytes, named_record("STAT", std::string(1025, 'a')));
    CHECK_FALSE(run(0, {source("base.esm", bytes)}));
}

TEST_CASE("Resource ceilings apply before master and source graph expansion", "[content]") {
    const auto bytes = plugin_header(0);
    std::vector<SourceInput> many(256, source("base.esm", bytes));
    auto result = resolve(Profile::morrowind, many);
    REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::resource_limit);
    auto input = source("base.esm", bytes); input.provenance = std::string(4097, 'a');
    CHECK_FALSE(resolve(Profile::morrowind, std::array{input}));
    CHECK_FALSE(run(0, {source(std::string(256, 'a'), bytes)}));
    for (int game : {1, 2}) {
        auto master_heavy = plugin_header(game);
        for (int i = 0; i < 255; ++i) {
            append(master_heavy, subrecord(game, "MAST", zstring("m" + std::to_string(i) + ".esm")));
            append(master_heavy, subrecord(game, "DATA", Bytes(8)));
        }
        patch32(master_heavy, 4, static_cast<std::uint32_t>(master_heavy.size() - (game == 1 ? 20U : 24U)));
        result = run(game, {source("base.esm", master_heavy)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::unsupported);
    }
}

TEST_CASE("TES3 script identity uses SCHD and preserves override provenance", "[content][script]") {
    auto base = plugin_header(0);
    append(base, script_record("Shared")); append(base, named_record("SPEL", "Shared"));
    auto patch = plugin_header(0, {"Base.esm"}); append(patch, script_record("sHaReD", true));
    auto revival = plugin_header(0, {"Base.esm"}); append(revival, script_record("SHARED"));
    const Identity key = NamedIdentity{signature("SCPT"), "shared"};
    auto result = run(0, {source("Base.esm", base), source("Patch.esp", patch)});
    REQUIRE(result); CHECK(result->records.size() == 2);
    const auto& history = result->records.at(key).history;
    REQUIRE(history.size() == 2); CHECK(history.back().deleted);
    CHECK(history.back().source == SourceId{1});
    CHECK_FALSE(result->records.at(NamedIdentity{signature("SPEL"), "shared"}).history.back().deleted);
    const auto& file = result->sources[1];
    const auto& metadata = file.metadata.records[history.back().record];
    CHECK(metadata.name == "sHaReD"); CHECK(file.bytes == patch);
    const auto& raw = file.metadata.index.records[metadata.record_index];
    CHECK(raw.subrecords[0].type == signature("SCHD"));
    CHECK(raw.subrecords[0].data_size == 52);
    result = run(0, {source("Base.esm", base), source("Patch.esp", patch), source("Revive.esp", revival)});
    REQUIRE(result); CHECK(result->records.at(key).history.size() == 3);
    CHECK_FALSE(result->records.at(key).history.back().deleted);
    append(base, script_record("SHARED"));
    result = run(0, {source("Base.esm", base)});
    REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::duplicate_record);
}

TEST_CASE("NPC script references are typed and audited against active winners", "[content][script]") {
    auto base = plugin_header(0);
    const auto npc_offset = base.size();
    append(base, scripted_npc("actor", zstring("sHaReD"))); // Forward reference.
    append(base, named_record("SPEL", "Shared"));
    auto result = run(0, {source("Base.esm", base)});
    REQUIRE(result); REQUIRE(result->references.size() == 1);
    CHECK(result->references[0].status == ReferenceStatus::missing); // Spell cannot satisfy script.
    CHECK(result->references[0].target == Identity{NamedIdentity{signature("SCPT"), "shared"}});
    CHECK(result->references[0].offset > npc_offset);
    append(base, script_record("Shared"));
    result = run(0, {source("Base.esm", base)});
    REQUIRE(result); CHECK(result->references[0].status == ReferenceStatus::resolved);
    const auto& npc = result->sources[0].metadata.index.records[1];
    CHECK(result->references[0].offset == npc.subrecords.back().data_offset);
    auto deletion = plugin_header(0, {"Base.esm"}); append(deletion, script_record("Shared", true));
    result = run(0, {source("Base.esm", base), source("Delete.esp", deletion)});
    REQUIRE(result); CHECK(result->references[0].status == ReferenceStatus::deleted);
    auto clear = plugin_header(0, {"Base.esm"}); append(clear, named_record("NPC_", "actor"));
    result = run(0, {source("Base.esm", base), source("Delete.esp", deletion), source("Clear.esp", clear)});
    REQUIRE(result); CHECK(result->references.empty());
    CHECK(result->sources[0].metadata.records[0].references.size() == 1);
}

TEST_CASE("Script headers validate width identity and duplicate metadata", "[content][script]") {
    for (std::size_t size : {0U, 31U, 32U, 51U, 53U}) {
        auto bytes = plugin_header(0); Bytes data(size, std::byte{'a'});
        const auto offset = bytes.size() + 16;
        append(bytes, record(0, "SCPT", subrecord(0, "SCHD", data)));
        const auto result = run(0, {source("Base.esm", bytes)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::format_error);
        CHECK(result.error().offset == offset);
    }
    for (int problem = 0; problem < 5; ++problem) {
        auto bytes = plugin_header(0); Bytes data(52); data[0] = std::byte{'A'};
        if (problem == 1) data[0] = std::byte{0};
        if (problem == 2) data[0] = std::byte{0xff};
        auto payload = subrecord(0, "SCHD", data);
        if (problem == 0) payload = subrecord(0, "NAME", zstring("NotTheIdentity"));
        if (problem == 3) append(payload, subrecord(0, "SCHD", data));
        if (problem == 4) { append(payload, subrecord(0, "DELE", {})); append(payload, subrecord(0, "DELE", {})); }
        append(bytes, record(0, "SCPT", payload));
        const auto result = run(0, {source("Base.esm", bytes)});
        REQUIRE_FALSE(result);
        CHECK(result.error().code == (problem == 2 ? ResolutionErrorCode::unsupported : ResolutionErrorCode::format_error));
    }
    auto bytes = plugin_header(0);
    append(bytes, script_record("ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"));
    const auto result = run(0, {source("Base.esm", bytes)});
    REQUIRE(result);
    CHECK(result->records.contains(NamedIdentity{signature("SCPT"), "abcdefghijklmnopqrstuvwxyz123456"}));
}

TEST_CASE("Optional script links distinguish empty absent and malformed fields", "[content][script]") {
    for (const auto& value : {Bytes{}, Bytes{std::byte{0}}}) {
        auto bytes = plugin_header(0); append(bytes, scripted_npc("actor", value));
        auto result = run(0, {source("Base.esm", bytes)});
        REQUIRE(result); CHECK(result->references.empty());
    }
    for (const auto& value : {Bytes{std::byte{'x'}}, Bytes(2), Bytes{std::byte{0xff}, std::byte{0}}, Bytes(1025)}) {
        auto bytes = plugin_header(0); append(bytes, scripted_npc("actor", value));
        CHECK_FALSE(run(0, {source("Base.esm", bytes)}));
    }
    auto npc = scripted_npc("actor", zstring("first"));
    append(npc, subrecord(0, "SCRI", zstring("second")));
    patch32(npc, 4, static_cast<std::uint32_t>(npc.size() - 16));
    auto bytes = plugin_header(0); append(bytes, npc);
    const auto result = run(0, {source("Base.esm", bytes)});
    REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::format_error);
}

TEST_CASE("Script metadata is generation specific and bounded under truncation", "[content][script]") {
    auto bytes = plugin_header(0); const auto header_size = bytes.size();
    append(bytes, script_record("Script"));
    for (std::size_t n = header_size + 1; n < bytes.size(); ++n) {
        const auto result = resolve(Profile::morrowind, std::array{SourceInput{"Base.esm", "synthetic", std::span{bytes}.first(n)}});
        REQUIRE_FALSE(result); CHECK(result.error().offset <= n);
    }
    for (int game : {1, 2}) {
        auto modern = plugin_header(game);
        auto rec = record(game, "SCPT", subrecord(game, "SCHD", Bytes(1)));
        patch32(rec, 12, 0x800); append(modern, rec);
        const auto result = run(game, {source("Base.esm", modern)});
        REQUIRE(result); CHECK(result->records.contains(FormIdentity{"base.esm", 0x800}));
        CHECK_FALSE(result->sources[0].metadata.records[0].name);
    }
}

TEST_CASE("TES3 race class faction identities retain typed history and load order", "[content][npc-links]") {
    for (const auto type : {"RACE", "CLAS", "FACT"}) {
        auto base = plugin_header(0); append(base, named_record(type, "Shared"));
        auto deleted = plugin_header(0, {"Base.esm"}); append(deleted, named_record(type, "SHARED", true));
        auto live = plugin_header(0, {"Base.esm"}); append(live, named_record(type, "shared"));
        auto result = run(0, {source("Base.esm", base), source("Delete.esp", deleted), source("Live.esp", live)});
        REQUIRE(result); REQUIRE(result->records.size() == 1);
        const auto& history = result->records.begin()->second.history;
        REQUIRE(history.size() == 3); CHECK(history[1].deleted); CHECK_FALSE(history[2].deleted);
        CHECK(history[2].source == SourceId{2}); CHECK(result->sources[1].bytes == deleted);
        CHECK(result->sources[1].provenance == "synthetic/Delete.esp");
        CHECK(result->sources[1].metadata.records[0].name == "SHARED");
        result = run(0, {source("Base.esm", base), source("Live.esp", live), source("Delete.esp", deleted)});
        REQUIRE(result); CHECK(result->records.begin()->second.history.back().deleted);
        append(base, named_record(type, "SHARED"));
        result = run(0, {source("Base.esm", base)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::duplicate_record);
    }
}

TEST_CASE("NPC links resolve forward by type and report deleted or missing targets", "[content][npc-links]") {
    const std::array fields{"RNAM", "CNAM", "ANAM"};
    const std::array types{signature("RACE"), signature("CLAS"), signature("FACT")};
    auto npc = named_record("NPC_", "actor");
    for (auto field : fields) add_named_field(npc, field, zstring("sHaReD"));
    auto base = plugin_header(0); append(base, npc);
    append(base, named_record("RACE", "Shared")); append(base, named_record("CLAS", "Shared"));
    // Identical IDs in the other types cannot satisfy the missing faction.
    auto result = run(0, {source("Base.esm", base)});
    REQUIRE(result); REQUIRE(result->references.size() == 3);
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(result->references[i].target == Identity{NamedIdentity{types[i], "shared"}});
        CHECK(result->references[i].source == SourceId{0});
        const auto& subs = result->sources[0].metadata.index.records[1].subrecords;
        CHECK(result->references[i].offset == subs[subs.size() - 3 + i].data_offset);
        CHECK(result->references[i].status == (i == 2 ? ReferenceStatus::missing : ReferenceStatus::resolved));
    }
    append(base, named_record("FACT", "shared"));
    auto patch = plugin_header(0, {"Base.esm"}); append(patch, named_record("CLAS", "shared", true));
    result = run(0, {source("Base.esm", base), source("Patch.esp", patch)});
    REQUIRE(result); CHECK(result->references[1].status == ReferenceStatus::deleted);
    CHECK(result->references[2].status == ReferenceStatus::resolved);
    auto clear = plugin_header(0, {"Base.esm"}); append(clear, named_record("NPC_", "actor", true));
    result = run(0, {source("Base.esm", base), source("Patch.esp", patch), source("Clear.esp", clear)});
    REQUIRE(result); CHECK(result->references.empty());
    CHECK(result->sources[0].metadata.records[0].references.size() == 3);
}

TEST_CASE("NPC typed links reject duplicate malformed and required empty identifiers", "[content][npc-links]") {
    for (auto field : {"RNAM", "CNAM", "ANAM"}) {
        for (const auto& value : {Bytes{std::byte{'x'}}, Bytes(2), Bytes{std::byte{0xff}, std::byte{0}}, Bytes(1025)}) {
            auto npc = named_record("NPC_", "actor"); add_named_field(npc, field, value);
            auto base = plugin_header(0); append(base, npc);
            CHECK_FALSE(run(0, {source("Base.esm", base)}));
        }
        for (const auto& value : {Bytes{}, Bytes{std::byte{0}}}) {
            auto npc = named_record("NPC_", "actor"); add_named_field(npc, field, value);
            auto base = plugin_header(0); append(base, npc);
            auto result = run(0, {source("Base.esm", base)});
            if (std::string_view{field} == "ANAM") { REQUIRE(result); CHECK(result->references.empty()); }
            else CHECK_FALSE(result);
        }
        auto npc = named_record("NPC_", "actor");
        add_named_field(npc, field, zstring("first")); add_named_field(npc, field, zstring("second"));
        auto base = plugin_header(0); append(base, npc);
        const auto result = run(0, {source("Base.esm", base)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::format_error);
    }
}

TEST_CASE("Race spell links preserve repeated fields and follow spell tombstones", "[content][npc-links]") {
    auto base = plugin_header(0); append(base, named_record("RACE", "race", false, {"Power", "POWER"}));
    append(base, named_record("SPEL", "Power"));
    auto result = run(0, {source("Base.esm", base)});
    REQUIRE(result); REQUIRE(result->references.size() == 2);
    CHECK(result->references[0].status == ReferenceStatus::resolved);
    CHECK(result->references[1].status == ReferenceStatus::resolved);
    CHECK(result->references[0].offset != result->references[1].offset);
    auto patch = plugin_header(0, {"Base.esm"}); append(patch, named_record("SPEL", "Power", true));
    result = run(0, {source("Base.esm", base), source("Patch.esp", patch)});
    REQUIRE(result); CHECK(result->references[0].status == ReferenceStatus::deleted);
    auto bad = named_record("RACE", "race"); add_named_field(bad, "NPCS", Bytes(31));
    auto invalid = plugin_header(0); append(invalid, bad);
    CHECK_FALSE(run(0, {source("Base.esm", invalid)}));
}

TEST_CASE("New TES3 identities validate NAME and truncated records without cross-generation inference", "[content][npc-links]") {
    for (auto type : {"RACE", "CLAS", "FACT"}) {
        for (int problem = 0; problem < 4; ++problem) {
            Bytes payload;
            if (problem == 1) payload = subrecord(0, "NAME", Bytes{std::byte{0}});
            if (problem == 2) payload = subrecord(0, "NAME", Bytes{std::byte{0xff}, std::byte{0}});
            if (problem == 3) { payload = subrecord(0, "NAME", zstring("a")); const auto duplicate = payload; append(payload, duplicate); }
            auto base = plugin_header(0); append(base, record(0, type, payload));
            CHECK_FALSE(run(0, {source("Base.esm", base)}));
        }
        auto base = plugin_header(0); const auto start = base.size(); append(base, named_record(type, "identity"));
        for (std::size_t n = start + 1; n < base.size(); ++n) {
            const auto result = resolve(Profile::morrowind, std::array{SourceInput{"Base.esm", "synthetic", std::span{base}.first(n)}});
            REQUIRE_FALSE(result); CHECK(result.error().offset <= n);
        }
    }
    // FACT RNAM describes rank text, not an NPC race link; repeated ranks stay opaque.
    auto faction = named_record("FACT", "faction");
    add_named_field(faction, "RNAM", Bytes(32)); add_named_field(faction, "RNAM", Bytes(32));
    auto base = plugin_header(0); append(base, faction);
    const auto result = run(0, {source("Base.esm", base)});
    REQUIRE(result); CHECK(result->references.empty());
    for (int game : {1, 2}) {
        auto modern = plugin_header(game);
        auto rec = record(game, "NPC_", subrecord(game, "RNAM", Bytes(4)));
        patch32(rec, 12, 0x800); append(modern, rec);
        const auto resolved = run(game, {source("Base.esm", modern)});
        REQUIRE(resolved); CHECK(resolved->references.empty());
    }
}

TEST_CASE("Faction reactions preserve signed wire values repeated targets and offsets", "[content][reactions]") {
    auto faction = named_record("FACT", "owner");
    add_reaction(faction, "TaRgEt", -25); add_reaction(faction, "TARGET", 50);
    add_reaction(faction, "owner", std::numeric_limits<std::int32_t>::min());
    add_reaction(faction, "target", std::numeric_limits<std::int32_t>::max());
    auto base = plugin_header(0); append(base, faction); append(base, named_record("FACT", "target"));
    auto result = run(0, {source("Base.esm", base)});
    REQUIRE(result); REQUIRE(result->references.size() == 4);
    const auto& meta = result->sources[0].metadata.records[0];
    REQUIRE(meta.reactions.size() == 4);
    CHECK(meta.reactions[0].value == -25); CHECK(meta.reactions[1].value == 50);
    CHECK(meta.reactions[2].value == std::numeric_limits<std::int32_t>::min());
    CHECK(meta.reactions[3].value == std::numeric_limits<std::int32_t>::max());
    const auto& subs = result->sources[0].metadata.index.records[1].subrecords;
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(meta.reactions[i].reference == i);
        CHECK(meta.reactions[i].offset == subs[2 + 2 * i].data_offset);
        CHECK(result->references[i].offset == subs[1 + 2 * i].data_offset);
        CHECK(result->references[i].status == ReferenceStatus::resolved);
    }
    CHECK(std::get<aether::formats::NamedReference>(meta.references[0].value).name == "TaRgEt");
    CHECK(result->sources[0].bytes == base);
    auto deleted = plugin_header(0, {"Base.esm"}); append(deleted, named_record("FACT", "target", true));
    result = run(0, {source("Base.esm", base), source("Delete.esp", deleted)});
    REQUIRE(result); CHECK(result->references[0].status == ReferenceStatus::deleted);
    CHECK(result->references[2].status == ReferenceStatus::resolved);
    auto clear = plugin_header(0, {"Base.esm"}); append(clear, named_record("FACT", "owner"));
    result = run(0, {source("Base.esm", base), source("Clear.esp", clear)});
    REQUIRE(result); CHECK(result->references.empty());
    CHECK(result->sources[0].metadata.records[0].reactions.size() == 4);
    CHECK(result->records.at(NamedIdentity{signature("FACT"), "owner"}).history.size() == 2);
    result = run(0, {source("Clear.esp", clear), source("Base.esm", base)});
    REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::invalid_load_order);
}

TEST_CASE("Faction pairs reject missing mismatched duplicate and malformed INTV", "[content][reactions]") {
    for (int problem = 0; problem < 7; ++problem) {
        auto rec = named_record("FACT", "owner");
        if (problem != 0) add_named_field(rec, "ANAM", problem == 6 ? Bytes{std::byte{0}} : zstring("target"));
        if (problem != 1) add_named_field(rec, problem == 2 ? "RNAM" : "INTV", Bytes(problem == 3 ? 3 : (problem == 4 ? 5 : 4)));
        if (problem == 5) add_named_field(rec, "INTV", Bytes(4));
        auto base = plugin_header(0); append(base, rec);
        const auto result = run(0, {source("Base.esm", base)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::format_error);
        CHECK(result.error().offset >= plugin_header(0).size());
        CHECK(result.error().offset <= base.size());
    }
    auto rec = named_record("FACT", "owner"); add_reaction(rec, "absent", 0);
    auto base = plugin_header(0); const auto start = base.size(); append(base, rec);
    const auto result = run(0, {source("Base.esm", base)});
    REQUIRE(result); CHECK(result->references[0].status == ReferenceStatus::missing);
    for (std::size_t n = start + 1; n < base.size(); ++n) {
        const auto truncated = resolve(Profile::morrowind, std::array{SourceInput{"Base.esm", "synthetic", std::span{base}.first(n)}});
        REQUIRE_FALSE(truncated); CHECK(truncated.error().offset <= n);
    }
}

TEST_CASE("NPC head hair references use BODY identities and preserve revision chains", "[content][body]") {
    auto npc = named_record("NPC_", "actor");
    add_named_field(npc, "BNAM", zstring("Head")); add_named_field(npc, "KNAM", zstring("Hair"));
    auto base = plugin_header(0); append(base, npc);
    append(base, named_record("SPEL", "head")); // Wrong type must not satisfy head.
    auto result = run(0, {source("Base.esm", base)});
    REQUIRE(result); REQUIRE(result->references.size() == 2);
    CHECK(result->references[0].status == ReferenceStatus::missing);
    CHECK(result->references[1].status == ReferenceStatus::missing);
    append(base, named_record("BODY", "head")); append(base, named_record("BODY", "hair"));
    auto deletion = plugin_header(0, {"Base.esm"}); append(deletion, named_record("BODY", "HEAD", true));
    auto live = plugin_header(0, {"Base.esm"}); append(live, named_record("BODY", "Head"));
    result = run(0, {source("Base.esm", base), source("Live.esp", live), source("Delete.esp", deletion)});
    REQUIRE(result); CHECK(result->references[0].status == ReferenceStatus::deleted);
    CHECK(result->references[1].status == ReferenceStatus::resolved);
    CHECK(result->references[0].target == Identity{NamedIdentity{signature("BODY"), "head"}});
    const auto& subs = result->sources[0].metadata.index.records[1].subrecords;
    CHECK(result->references[0].offset == subs[subs.size() - 2].data_offset);
    result = run(0, {source("Base.esm", base), source("Delete.esp", deletion), source("Live.esp", live)});
    REQUIRE(result); CHECK(result->references[0].status == ReferenceStatus::resolved);
    const auto& history = result->records.at(NamedIdentity{signature("BODY"), "head"}).history;
    REQUIRE(history.size() == 3); CHECK(history[1].deleted); CHECK_FALSE(history[2].deleted);
    CHECK(result->sources[1].bytes == deletion); CHECK(result->sources[1].metadata.records[0].name == "HEAD");
    auto cleared = plugin_header(0, {"Base.esm"}); append(cleared, named_record("NPC_", "actor"));
    result = run(0, {source("Base.esm", base), source("Clear.esp", cleared)});
    REQUIRE(result); CHECK(result->references.empty());
    CHECK(result->sources[0].metadata.records[0].references.size() == 2);
}

TEST_CASE("Head hair and BODY identity reject malformed data while allowing absent links", "[content][body]") {
    for (auto field : {"BNAM", "KNAM"}) {
        for (const auto& data : {Bytes{}, Bytes{std::byte{0}}}) {
            auto npc = named_record("NPC_", "actor"); add_named_field(npc, field, data);
            auto base = plugin_header(0); append(base, npc);
            const auto result = run(0, {source("Base.esm", base)});
            REQUIRE(result); CHECK(result->references.empty());
        }
        for (const auto& data : {Bytes(2), Bytes{std::byte{'a'}}, Bytes{std::byte{0xff}, std::byte{0}}, Bytes(1025)}) {
            auto npc = named_record("NPC_", "actor"); add_named_field(npc, field, data);
            auto base = plugin_header(0); append(base, npc); CHECK_FALSE(run(0, {source("Base.esm", base)}));
        }
        auto npc = named_record("NPC_", "actor");
        add_named_field(npc, field, zstring("a")); add_named_field(npc, field, zstring("b"));
        auto base = plugin_header(0); append(base, npc); CHECK_FALSE(run(0, {source("Base.esm", base)}));
    }
    for (int problem = 0; problem < 4; ++problem) {
        Bytes payload;
        if (problem == 1) payload = subrecord(0, "NAME", Bytes{std::byte{0}});
        if (problem == 2) payload = subrecord(0, "NAME", Bytes{std::byte{0xff}, std::byte{0}});
        if (problem == 3) { payload = subrecord(0, "NAME", zstring("a")); append(payload, subrecord(0, "NAME", zstring("b"))); }
        auto base = plugin_header(0); append(base, record(0, "BODY", payload)); CHECK_FALSE(run(0, {source("Base.esm", base)}));
    }
    auto base = plugin_header(0); append(base, named_record("BODY", "head")); append(base, named_record("BODY", "HEAD"));
    const auto duplicate = run(0, {source("Base.esm", base)});
    REQUIRE_FALSE(duplicate); CHECK(duplicate.error().code == ResolutionErrorCode::duplicate_record);
}

TEST_CASE("Reaction and appearance fields remain scoped to owner and generation", "[content][body][reactions]") {
    // Deleted owners retain raw bytes but do not parse stale reference payloads.
    auto base = plugin_header(0);
    auto dead = named_record("FACT", "dead", true); add_named_field(dead, "ANAM", Bytes(1)); append(base, dead);
    auto npc = named_record("NPC_", "dead", true); add_named_field(npc, "BNAM", Bytes(2)); append(base, npc);
    const auto result = run(0, {source("Base.esm", base)});
    REQUIRE(result); CHECK(result->references.empty()); CHECK(result->sources[0].bytes == base);
    for (int game : {1, 2}) {
        auto modern = plugin_header(game);
        auto rec = record(game, "FACT", subrecord(game, "ANAM", Bytes(4)));
        patch32(rec, 12, 0x800); append(modern, rec);
        auto other = record(game, "NPC_", subrecord(game, "BNAM", Bytes(4)));
        patch32(other, 12, 0x801); append(modern, other);
        const auto resolved = run(game, {source("Base.esm", modern)});
        REQUIRE(resolved); CHECK(resolved->references.empty());
        CHECK(resolved->sources[0].metadata.records[0].reactions.empty());
    }
}

TEST_CASE("BODY race references preserve typed target provenance and winner order", "[content][body-race]") {
    auto body = named_record("BODY", "head"); add_named_field(body, "FNAM", zstring("DuNmEr"));
    auto base = plugin_header(0); append(base, body); append(base, named_record("CLAS", "dunmer"));
    auto result = run(0, {source("Base.esm", base)});
    REQUIRE(result); REQUIRE(result->references.size() == 1);
    CHECK(result->references[0].status == ReferenceStatus::missing);
    CHECK(result->references[0].target == Identity{NamedIdentity{signature("RACE"), "dunmer"}});
    CHECK(result->references[0].source == SourceId{0});
    CHECK(result->references[0].offset == result->sources[0].metadata.index.records[1].subrecords.back().data_offset);
    CHECK(std::get<aether::formats::NamedReference>(result->sources[0].metadata.records[0].references[0].value).name == "DuNmEr");
    append(base, named_record("RACE", "Dunmer")); // Forward reference within a source.
    auto deletion = plugin_header(0, {"Base.esm"}); append(deletion, named_record("RACE", "dunmer", true));
    auto revival = plugin_header(0, {"Base.esm"}); append(revival, named_record("RACE", "DUNMER"));
    result = run(0, {source("Base.esm", base), source("Live.esp", revival), source("Delete.esp", deletion)});
    REQUIRE(result); CHECK(result->references[0].status == ReferenceStatus::deleted);
    result = run(0, {source("Base.esm", base), source("Delete.esp", deletion), source("Live.esp", revival)});
    REQUIRE(result); CHECK(result->references[0].status == ReferenceStatus::resolved);
    CHECK(result->sources[0].bytes == base); CHECK(result->sources[0].provenance == "synthetic/Base.esm");
    auto clear = plugin_header(0, {"Base.esm"}); append(clear, named_record("BODY", "HEAD"));
    result = run(0, {source("Base.esm", base), source("Clear.esp", clear)});
    REQUIRE(result); CHECK(result->references.empty());
    CHECK(result->sources[0].metadata.records[0].references.size() == 1);
    const auto& history = result->records.at(NamedIdentity{signature("BODY"), "head"}).history;
    REQUIRE(history.size() == 2); CHECK(history.back().source == SourceId{1});
}

TEST_CASE("BODY race fields distinguish empty links from malformed or duplicate identifiers", "[content][body-race]") {
    for (const auto& value : {Bytes{}, Bytes{std::byte{0}}}) {
        auto body = named_record("BODY", "head"); add_named_field(body, "FNAM", value);
        auto base = plugin_header(0); append(base, body);
        auto result = run(0, {source("Base.esm", base)});
        REQUIRE(result); CHECK(result->references.empty());
        add_named_field(body, "FNAM", zstring("race"));
        base = plugin_header(0); const auto offset = base.size() + body.size() - 13;
        append(base, body); result = run(0, {source("Base.esm", base)});
        REQUIRE_FALSE(result); CHECK(result.error().code == ResolutionErrorCode::format_error);
        CHECK(result.error().offset == offset);
    }
    for (const auto& value : {Bytes(2), Bytes{std::byte{'a'}}, Bytes{std::byte{0xff}, std::byte{0}}, Bytes(1025)}) {
        auto body = named_record("BODY", "head"); add_named_field(body, "FNAM", value);
        auto base = plugin_header(0); const auto offset = base.size() + body.size() - value.size(); append(base, body);
        const auto result = run(0, {source("Base.esm", base)});
        REQUIRE_FALSE(result); CHECK(result.error().offset == offset);
    }
    auto body = named_record("BODY", "head"); add_named_field(body, "FNAM", zstring("race"));
    auto base = plugin_header(0); const auto start = base.size(); append(base, body);
    for (std::size_t n = start + 1; n < base.size(); ++n) {
        const auto result = resolve(Profile::morrowind, std::array{SourceInput{"Base.esm", "synthetic", std::span{base}.first(n)}});
        REQUIRE_FALSE(result); CHECK(result.error().offset <= n);
    }
}

TEST_CASE("FNAM reference interpretation is limited to live TES3 BODY owners", "[content][body-race]") {
    auto base = plugin_header(0);
    auto body = named_record("BODY", "head", true); add_named_field(body, "FNAM", Bytes(2)); append(base, body);
    for (auto type : {"NPC_", "RACE", "FACT", "CLAS", "STAT", "SPEL"}) {
        auto rec = named_record(type, "named"); add_named_field(rec, "FNAM", zstring("Display name")); append(base, rec);
    }
    const auto result = run(0, {source("Base.esm", base)});
    REQUIRE(result); CHECK(result->references.empty()); CHECK(result->sources[0].bytes == base);
    for (int game : {1, 2}) {
        auto modern = plugin_header(game);
        auto rec = record(game, "BODY", subrecord(game, "FNAM", Bytes(4)));
        patch32(rec, 12, 0x800); append(modern, rec);
        const auto resolved = run(game, {source("Base.esm", modern)});
        REQUIRE(resolved); CHECK(resolved->references.empty());
    }
}
