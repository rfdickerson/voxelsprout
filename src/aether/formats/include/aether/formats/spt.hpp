#pragma once
#include <aether/formats/inspection.hpp>
#include <optional>
#include <array>
#include <string>
#include <variant>
#include <vector>

namespace aether::formats {
enum class SptValueKind { marker, unsigned_integer, signed_integer, real, byte, text, opaque_bytes, real_array };
struct SptField {
    std::uint32_t tag;
    std::size_t offset;
    std::size_t size; // Includes tag and any length word.
    SptValueKind kind;
    std::variant<std::monostate, std::uint32_t, std::int32_t, float, std::string, std::vector<std::byte>, std::vector<float>> value;
};
struct SptUnsupported {
    std::uint32_t tag;
    std::size_t offset;
    std::size_t remaining_bytes; // Includes the unknown tag, never guessed/skipped.
};
struct SptInspection {
    std::vector<SptField> fields;
    std::size_t consumed_bytes = 0;
    std::optional<SptUnsupported> unsupported;
    // Even at EOF this is only a wire-prefix inspection, not a geometry decoder.
};
struct SptLimits {
    std::size_t max_bytes = 16U * 1024U * 1024U;
    std::size_t max_fields = 4096;
    std::size_t max_string_bytes = 65536;
    std::size_t max_blob_bytes = 65536; // Opaque payload bytes per field (splines or fixed words).
    std::size_t max_array_values = 65536; // Fixed vectors and counted atlas coordinates.
};
// Explicit Oblivion context is required; signature alone does not identify SDK/game.
// Independent of I/O, archives, renderer and procedural geometry generation.
[[nodiscard]] InspectionResult<SptInspection> inspect_spt(
    std::span<const std::byte> bytes, Profile profile, SptLimits limits = {});
// Indices refer to the original inspection's fields; no payload copies or roles
// (trunk/branch/leaf) are inferred. Byte ranges include opening/closing markers.
struct SptBlockRange {
    std::size_t first_field;
    std::size_t field_count;
    std::size_t offset;
    std::size_t size;
};
struct SptTreePrefix {
    std::vector<SptBlockRange> levels;
    std::vector<SptBlockRange> leaf_maps;
    std::size_t validated_bytes = 0; // Through initial 1001 only, not later sections.
};
// Validates the documented initial tree layout of an inspect_spt result.
// Different layouts are explicitly unsupported; spline/generator semantics are
// not validated. Ranges remain meaningful only with that unchanged inspection.
[[nodiscard]] InspectionResult<SptTreePrefix> inspect_spt_tree_prefix(const SptInspection&);

struct SptSplineNumber {
    float value;
    std::size_t offset; // Absolute source token span, not a rewritten number.
    std::size_t size;
};
struct SptSplinePoint {
    std::array<SptSplineNumber, 2> position;
    std::array<SptSplineNumber, 2> tangent;
    SptSplineNumber weight;
};
struct SptSpline {
    std::uint32_t tag;
    std::size_t field_offset;
    std::size_t payload_offset;
    std::size_t payload_size;
    // Header roles/scaling are not inferred from numeric values.
    std::array<SptSplineNumber, 3> header_parameters;
    std::vector<SptSplinePoint> points;
};
struct SptSplineLimits {
    std::size_t max_bytes = 65536;
    std::size_t max_points = 4096;
};
// Decodes a supported length-prefixed spline field while leaving original bytes
// untouched. No evaluation, tangent normalization or generator scaling implied.
[[nodiscard]] InspectionResult<SptSpline> decode_spt_spline(
    const SptField&, SptSplineLimits = {});

}
