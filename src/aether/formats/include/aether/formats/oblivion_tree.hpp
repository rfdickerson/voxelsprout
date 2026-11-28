#pragma once
#include <aether/formats/plugin_index.hpp>
#include <string>

namespace aether::formats {
struct OblivionTreeData {
    float leaf_curvature, minimum_leaf_angle, maximum_leaf_angle;
    float branch_dimming, leaf_dimming;
    std::int32_t shadow_radius; // Not a float/wind parameter; preserve sentinels.
    float rock_speed, rustle_speed;
};
struct OblivionTree {
    std::optional<std::string> model, leaf_texture;
    std::optional<std::vector<std::uint32_t>> seeds; // Absence differs from empty array.
    std::optional<OblivionTreeData> data;
    std::optional<std::array<float, 2>> billboard_dimensions;
    std::vector<SubrecordIndex> uninterpreted; // Original ranges, not discarded.
};
struct OblivionPlacement {
    std::optional<std::array<float, 6>> transform; // Source XYZ, XYZ radians, no axis conversion.
    std::optional<float> scale; // Absent retains absence, not a synthesized 1.
};
// RecordIndex must refer to the supplied immutable bytes; all ranges revalidated.
[[nodiscard]] InspectionResult<OblivionTree> decode_oblivion_tree(
    std::span<const std::byte> bytes, const RecordIndex& record);
[[nodiscard]] InspectionResult<OblivionPlacement> decode_oblivion_placement(
    std::span<const std::byte> bytes, const RecordIndex& record);
}
