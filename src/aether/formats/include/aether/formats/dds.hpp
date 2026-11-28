#pragma once
#include <aether/formats/inspection.hpp>
#include <array>

namespace aether::formats {
enum class DdsEncoding { rgba8, bgra8, dxt1, dxt3, dxt5 };
struct DdsMip {
    std::uint32_t width, height;
    std::size_t offset, size, row_pitch;
};
struct DdsInfo {
    DdsEncoding encoding;
    std::uint32_t mip_count;
    std::array<DdsMip, 32> mips{};
};
struct DdsLimits {
    std::uint32_t max_dimension = 16384;
    std::size_t max_bytes = 256U * 1024U * 1024U;
};
// Allocation-free. Validates a tightly packed 2D legacy DDS and all mip extents.
// No pixel/block decoding, color inference, filesystem access or graphics API.
[[nodiscard]] InspectionResult<DdsInfo> inspect_dds(std::span<const std::byte> bytes,
    DdsLimits limits = {}) noexcept;
}
