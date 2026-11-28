#include <aether/formats/oblivion_tree.hpp>
#include <aether/core/binary_reader.hpp>
#include <cmath>

namespace aether::formats {
namespace {
using C = InspectionErrorCode;
auto fail(C code, std::size_t at, std::string_view context) {
    return std::unexpected(InspectionError{code, at, context});
}
InspectionResult<std::span<const std::byte>> payload(
    std::span<const std::byte> bytes, const SubrecordIndex& sub) {
    auto data = core::BinaryReader(bytes).region(sub.data_offset, sub.data_size);
    if (!data) return fail(C::truncated, sub.data_offset, "vegetation subrecord range");
    return *data;
}
InspectionResult<std::string> path(std::span<const std::byte> bytes, std::size_t offset) {
    if (bytes.empty() || bytes.size() > 4096 || bytes.back() != std::byte{0})
        return fail(C::invalid_format, offset, "TREE path size or terminal NUL");
    std::string value;
    for (std::size_t i = 0; i + 1 < bytes.size(); ++i) {
        const auto c = std::to_integer<unsigned char>(bytes[i]);
        if (c < 32 || c > 126) return fail(C::unsupported_feature, offset + i, "TREE path encoding");
        value.push_back(static_cast<char>(c));
    }
    return value; // Preserve exporter spelling; no resource lookup or normalization.
}
}
InspectionResult<OblivionTree> decode_oblivion_tree(
    std::span<const std::byte> bytes, const RecordIndex& record) {
    if (record.type != signature("TREE"))
        return fail(C::invalid_format, record.offset, "expected TREE record");
    OblivionTree result;
    for (const auto& sub : record.subrecords) {
        const auto data = payload(bytes, sub);
        if (!data) return std::unexpected(data.error());
        core::BinaryReader reader(*data);
        if (sub.type == signature("MODL") || sub.type == signature("ICON")) {
            auto& target = sub.type == signature("MODL") ? result.model : result.leaf_texture;
            if (target) return fail(C::invalid_format, sub.offset, "duplicate TREE path");
            auto value = path(*data, sub.data_offset);
            if (!value) return std::unexpected(value.error());
            target = std::move(*value);
        } else if (sub.type == signature("SNAM")) {
            if (result.seeds || sub.data_size % 4 != 0)
                return fail(C::invalid_format, sub.offset, "duplicate or misaligned TREE seed array");
            if (sub.data_size > 65536) return fail(C::resource_limit, sub.offset, "TREE seed budget");
            result.seeds.emplace();
            while (reader.remaining()) result.seeds->push_back(*reader.read_le<std::uint32_t>());
        } else if (sub.type == signature("CNAM")) {
            if (result.data || sub.data_size != 32)
                return fail(C::invalid_format, sub.offset, "duplicate or incorrect TREE CNAM size");
            OblivionTreeData d{};
            d.leaf_curvature = *reader.read_f32_le();
            d.minimum_leaf_angle = *reader.read_f32_le();
            d.maximum_leaf_angle = *reader.read_f32_le();
            d.branch_dimming = *reader.read_f32_le();
            d.leaf_dimming = *reader.read_f32_le();
            d.shadow_radius = *reader.read_le<std::int32_t>();
            d.rock_speed = *reader.read_f32_le();
            d.rustle_speed = *reader.read_f32_le();
            for (float v : {d.leaf_curvature,d.minimum_leaf_angle,d.maximum_leaf_angle,
                            d.branch_dimming,d.leaf_dimming,d.rock_speed,d.rustle_speed})
                if (!std::isfinite(v)) return fail(C::invalid_format, sub.data_offset, "nonfinite TREE parameter");
            result.data = d;
        } else if (sub.type == signature("BNAM")) {
            if (result.billboard_dimensions || sub.data_size != 8)
                return fail(C::invalid_format, sub.offset, "duplicate or incorrect TREE BNAM size");
            const float width = *reader.read_f32_le(), height = *reader.read_f32_le();
            if (!(width > 0 && height > 0 && std::isfinite(width) && std::isfinite(height)))
                return fail(C::invalid_format, sub.data_offset, "invalid TREE billboard dimensions");
            result.billboard_dimensions = {width, height};
        } else result.uninterpreted.push_back(sub);
    }
    return result;
}
InspectionResult<OblivionPlacement> decode_oblivion_placement(
    std::span<const std::byte> bytes, const RecordIndex& record) {
    if (record.type != signature("REFR"))
        return fail(C::invalid_format, record.offset, "expected REFR record");
    OblivionPlacement result;
    for (const auto& sub : record.subrecords) {
        if (sub.type != signature("DATA") && sub.type != signature("XSCL")) continue;
        auto data = payload(bytes, sub);
        if (!data) return std::unexpected(data.error());
        core::BinaryReader reader(*data);
        if (sub.type == signature("DATA")) {
            if (result.transform || sub.data_size != 24)
                return fail(C::invalid_format, sub.offset, "duplicate or incorrect REFR DATA size");
            std::array<float, 6> values{};
            for (auto& v : values) {
                v = *reader.read_f32_le();
                if (!std::isfinite(v)) return fail(C::invalid_format, sub.data_offset, "nonfinite REFR transform");
            }
            result.transform = values;
        } else {
            if (result.scale || sub.data_size != 4)
                return fail(C::invalid_format, sub.offset, "duplicate or incorrect REFR XSCL size");
            auto scale = *reader.read_f32_le();
            if (!std::isfinite(scale) || scale <= 0)
                return fail(C::invalid_format, sub.data_offset, "invalid REFR scale");
            result.scale = scale;
        }
    }
    return result;
}
}
