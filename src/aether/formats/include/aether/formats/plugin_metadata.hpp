#pragma once
#include <aether/formats/plugin_index.hpp>
#include <aether/formats/oblivion_tree.hpp>
#include <string>
#include <variant>

namespace aether::formats {
struct MasterMetadata {
    std::string name;
    std::uint64_t declared_size;
    std::size_t offset;
};
struct NamedReference {
    Signature type; // Wire field determines the target family; never infer it from the name.
    std::string name; // Original spelling.
};
struct ReferenceField {
    // Typed TES3 name or a raw TES4/TES5 REFR.NAME FormID.
    std::variant<NamedReference, std::uint32_t> value;
    std::size_t offset;
};
struct FactionReaction {
    std::size_t reference; // Index into this record's references, preserving repeated targets.
    std::int32_t value;
    std::size_t offset; // Absolute INTV payload offset.
};
struct RecordMetadata {
    std::size_t record_index;
    std::optional<std::string> name; // TES3 NAME or SCPT SCHD name; original spelling.
    bool deleted;
    std::vector<ReferenceField> references;
    std::optional<OblivionTree> tree;
    std::optional<OblivionPlacement> placement;
    std::vector<FactionReaction> reactions; // Wire values only; no reaction aggregation/gameplay.
};
struct PluginMetadata {
    PluginIndex index;
    std::vector<MasterMetadata> masters;
    std::vector<RecordMetadata> records;
};
// Narrow M2 wire metadata only, with explicit unsupported TES3 identity families.
// No master lookup, case folding, override selection or filesystem access here.
[[nodiscard]] InspectionResult<PluginMetadata> read_plugin_metadata(
    std::span<const std::byte> bytes, Profile profile, InspectionLimits limits = {});
}
