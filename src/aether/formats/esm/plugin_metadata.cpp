#include <aether/formats/plugin_metadata.hpp>
#include <aether/core/binary_reader.hpp>

namespace aether::formats {
namespace {
using Code = InspectionErrorCode;
auto fail(Code code, std::size_t offset, std::string_view context) {
    return std::unexpected(InspectionError{code, offset, context});
}
InspectionResult<std::string> text(std::span<const std::byte> bytes, std::size_t offset, bool fixed = false) {
    if (bytes.empty() || bytes.size() > 1024) return fail(Code::invalid_format, offset, "empty or oversized identifier");
    std::string result;
    for (const auto byte : bytes) {
        const auto c = std::to_integer<unsigned char>(byte);
        if (c == 0) break;
        if (c < 32 || c > 126) return fail(Code::unsupported_feature, offset, "non-ASCII or control character in identifier");
        result.push_back(static_cast<char>(c));
    }
    if (result.empty()) return fail(Code::invalid_format, offset, "empty identifier");
    if (!fixed && result.size() + 1 != bytes.size()) return fail(Code::invalid_format, offset, "identifier must have one terminal NUL");
    return result;
}
}
InspectionResult<PluginMetadata> read_plugin_metadata(std::span<const std::byte> bytes,
    Profile profile, InspectionLimits limits) {
    auto indexed = index_plugin(bytes, profile, limits);
    if (!indexed) return std::unexpected(indexed.error());
    PluginMetadata result{std::move(*indexed), {}, {}};
    const auto payload = [bytes](const SubrecordIndex& sub) { return bytes.subspan(sub.data_offset, sub.data_size); };
    const auto& header = result.index.records.front();
    for (std::size_t i = 0; i < header.subrecords.size(); ++i) {
        const auto& sub = header.subrecords[i];
        if (sub.type == signature("DATA")) return fail(Code::invalid_format, sub.offset, "unpaired header DATA");
        if (sub.type != signature("MAST")) continue;
        auto name = text(payload(sub), sub.data_offset);
        if (!name) return std::unexpected(name.error());
        if (i + 1 >= header.subrecords.size()) return fail(Code::invalid_format, sub.offset, "MAST requires following DATA");
        const auto& data = header.subrecords[++i];
        if (data.type != signature("DATA") || data.data_size != 8) return fail(Code::invalid_format, data.offset, "MAST DATA must be eight bytes");
        core::BinaryReader reader{payload(data)};
        result.masters.push_back({std::move(*name), *reader.read_le<std::uint64_t>(), sub.offset});
    }
    const bool tes3 = profile == Profile::morrowind;
    for (std::size_t i = 1; i < result.index.records.size(); ++i) {
        const auto& record = result.index.records[i];
        if (tes3 && record.type != signature("STAT") && record.type != signature("SPEL") && record.type != signature("NPC_") && record.type != signature("SCPT")
            && record.type != signature("RACE") && record.type != signature("CLAS") && record.type != signature("FACT") && record.type != signature("BODY")) {
            return fail(Code::unsupported_feature, record.offset, "TES3 identity family outside STAT/SPEL/NPC_/SCPT/RACE/CLAS/FACT/BODY subset");
        }
        RecordMetadata metadata{i, std::nullopt, !tes3 && (record.flags & 0x20U) != 0, {}, {}, {}, {}};
        if (profile == Profile::oblivion && record.type == signature("TREE")) {
            auto tree = decode_oblivion_tree(bytes, record);
            if (!tree) return std::unexpected(tree.error());
            metadata.tree = std::move(*tree);
        }
        if (profile == Profile::oblivion && record.type == signature("REFR")) {
            auto placement = decode_oblivion_placement(bytes, record);
            if (!placement) return std::unexpected(placement.error());
            metadata.placement = std::move(*placement);
        }
        const bool script = tes3 && record.type == signature("SCPT");
        if (tes3) {
            for (const auto& sub : record.subrecords) {
                if (!script && sub.type == signature("NAME")) {
                    if (metadata.name) return fail(Code::invalid_format, sub.offset, "duplicate TES3 NAME");
                    auto name = text(payload(sub), sub.data_offset);
                    if (!name) return std::unexpected(name.error());
                    metadata.name = std::move(*name);
                }
                if (script && sub.type == signature("SCHD")) {
                    if (metadata.name) return fail(Code::invalid_format, sub.offset, "duplicate SCPT SCHD");
                    // Original TES3 SCHD: fixed 32-byte identity plus five u32 fields.
                    // The remaining fields and script body stay opaque in M2.
                    if (sub.data_size != 52) return fail(Code::invalid_format, sub.offset, "SCPT SCHD must be 52 bytes");
                    auto name = text(payload(sub).first(32), sub.data_offset, true);
                    if (!name) return std::unexpected(name.error());
                    metadata.name = std::move(*name);
                }
                if (sub.type == signature("DELE")) {
                    if (metadata.deleted) return fail(Code::invalid_format, sub.offset, "duplicate TES3 DELE");
                    metadata.deleted = true; // Presence, not its opaque payload or the record flag.
                }
            }
            if (!metadata.name) return fail(Code::invalid_format, record.offset, script ? "missing SCPT SCHD identity" : "missing TES3 NAME identity");
        }
        bool base_seen = false;
        bool script_seen = false;
        bool body_race_seen = false;
        std::array<bool, 5> npc_links_seen{};
        if (!metadata.deleted) for (std::size_t field = 0; field < record.subrecords.size(); ++field) {
            const auto& sub = record.subrecords[field];
            if (tes3 && (record.type == signature("NPC_") || record.type == signature("RACE")) && sub.type == signature("NPCS")) {
                if (sub.data_size != 32) return fail(Code::invalid_format, sub.offset, "NPCS must be 32 bytes");
                auto name = text(payload(sub), sub.data_offset, true);
                if (!name) return std::unexpected(name.error());
                metadata.references.push_back({NamedReference{signature("SPEL"), std::move(*name)}, sub.data_offset});
            }
            if (tes3 && record.type == signature("NPC_") && sub.type == signature("SCRI")) {
                if (script_seen) return fail(Code::invalid_format, sub.offset, "duplicate NPC_ SCRI");
                script_seen = true;
                // An absent or empty optional script means no attachment, not a dangling reference.
                const auto data = payload(sub);
                if (data.empty() || (data.size() == 1 && data.front() == std::byte{0})) continue;
                auto name = text(data, sub.data_offset);
                if (!name) return std::unexpected(name.error());
                metadata.references.push_back({NamedReference{signature("SCPT"), std::move(*name)}, sub.data_offset});
            }
            if (tes3 && record.type == signature("NPC_")) {
                constexpr std::array fields{signature("RNAM"), signature("CNAM"), signature("ANAM"), signature("BNAM"), signature("KNAM")};
                constexpr std::array targets{signature("RACE"), signature("CLAS"), signature("FACT"), signature("BODY"), signature("BODY")};
                for (std::size_t link = 0; link < fields.size(); ++link) {
                    if (sub.type != fields[link]) continue;
                    if (npc_links_seen[link]) return fail(Code::invalid_format, sub.offset, "duplicate NPC race/class/faction/head/hair link");
                    npc_links_seen[link] = true;
                    const auto data = payload(sub);
                    // Empty faction/head/hair links carry no target. Present race/class IDs must be nonempty.
                    if (link >= 2 && (data.empty() || (data.size() == 1 && data.front() == std::byte{0}))) continue;
                    auto name = text(data, sub.data_offset);
                    if (!name) return std::unexpected(name.error());
                    metadata.references.push_back({NamedReference{targets[link], std::move(*name)}, sub.data_offset});
                }
            }
            if (tes3 && record.type == signature("BODY") && sub.type == signature("FNAM")) {
                if (body_race_seen) return fail(Code::invalid_format, sub.offset, "duplicate BODY FNAM");
                body_race_seen = true;
                const auto data = payload(sub);
                // Optional race association; empty is not an unresolved reference.
                if (data.empty() || (data.size() == 1 && data.front() == std::byte{0})) continue;
                auto name = text(data, sub.data_offset);
                if (!name) return std::unexpected(name.error());
                metadata.references.push_back({NamedReference{signature("RACE"), std::move(*name)}, sub.data_offset});
            }
            if (tes3 && record.type == signature("FACT")) {
                if (sub.type == signature("INTV")) return fail(Code::invalid_format, sub.offset, "unpaired faction INTV");
                if (sub.type == signature("ANAM")) {
                    auto name = text(payload(sub), sub.data_offset);
                    if (!name) return std::unexpected(name.error());
                    if (field + 1 >= record.subrecords.size()) return fail(Code::invalid_format, sub.offset, "faction ANAM requires following INTV");
                    const auto& value = record.subrecords[++field];
                    if (value.type != signature("INTV") || value.data_size != 4)
                        return fail(Code::invalid_format, value.offset, "faction INTV must be four bytes immediately after ANAM");
                    core::BinaryReader reader{payload(value)};
                    metadata.reactions.push_back({metadata.references.size(), *reader.read_le<std::int32_t>(), value.data_offset});
                    metadata.references.push_back({NamedReference{signature("FACT"), std::move(*name)}, sub.data_offset});
                }
            }
            if (!tes3 && record.type == signature("REFR") && sub.type == signature("NAME")) {
                if (base_seen || sub.data_size != 4) return fail(Code::invalid_format, sub.offset, "REFR requires one four-byte NAME");
                base_seen = true;
                core::BinaryReader reader{payload(sub)};
                metadata.references.push_back({*reader.read_le<std::uint32_t>(), sub.data_offset});
            }
        }
        if (!tes3 && record.type == signature("REFR") && !metadata.deleted && !base_seen) {
            return fail(Code::invalid_format, record.offset, "missing REFR NAME reference");
        }
        result.records.push_back(std::move(metadata));
    }
    return result;
}
}
