#pragma once
#include <aether/formats/inspection.hpp>
#include <array>
#include <optional>
#include <vector>

namespace aether::formats {
using Signature = std::array<char, 4>;
constexpr Signature signature(const char (&text)[5]) noexcept {
    return {text[0], text[1], text[2], text[3]};
}
struct SubrecordIndex {
    Signature type;
    std::size_t offset;
    std::size_t data_offset;
    std::size_t data_size;
};
struct RecordIndex {
    Signature type;
    std::size_t offset;
    std::size_t size; // Includes header.
    std::uint32_t flags;
    std::optional<std::uint32_t> form_id; // Never synthesize FormIDs for TES3.
    std::optional<std::size_t> parent_group_offset;
    std::vector<SubrecordIndex> subrecords;
};
struct PluginIndex {
    PluginInfo summary;
    std::vector<RecordIndex> records; // Includes file header; in on-disk order.
};
// Same validation as inspect_plugin; owns indices, not input bytes. May allocate.
// Offsets remain usable only against the identical bytes that were indexed.
[[nodiscard]] InspectionResult<PluginIndex> index_plugin(std::span<const std::byte> bytes,
    Profile profile, InspectionLimits limits = {});
}
