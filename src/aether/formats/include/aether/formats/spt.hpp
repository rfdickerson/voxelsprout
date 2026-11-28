#pragma once
#include <aether/formats/inspection.hpp>
#include <optional>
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
}
