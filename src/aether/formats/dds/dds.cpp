#include <aether/formats/dds.hpp>
#include <aether/core/binary_reader.hpp>
#include <algorithm>
#include <limits>

namespace aether::formats {
InspectionResult<DdsInfo> inspect_dds(std::span<const std::byte> bytes, DdsLimits limits) noexcept {
    using Code = InspectionErrorCode;
    const auto fail = [](Code code, std::size_t offset, std::string_view context) {
        return std::unexpected(InspectionError{code, offset, context});
    };
    if (bytes.size() > limits.max_bytes) return fail(Code::resource_limit, 0, "DDS byte budget");
    if (bytes.size() < 128) return fail(Code::truncated, bytes.size(), "DDS header requires 128 bytes");
    core::BinaryReader reader{bytes.first(128)};
    std::array<std::uint32_t, 32> header{};
    for (auto& word : header) word = *reader.read_le<std::uint32_t>();
    if (header[0] != 0x20534444U) return fail(Code::invalid_format, 0, "DDS magic");
    if (header[1] != 124 || header[19] != 32) return fail(Code::invalid_format, header[1] != 124 ? 4 : 76, "DDS header size");
    const auto flags = header[2];
    const auto width = header[4], height = header[3];
    if (width == 0 || height == 0) return fail(Code::invalid_format, width == 0 ? 16 : 12, "zero DDS dimension");
    if (width > limits.max_dimension || height > limits.max_dimension) return fail(Code::resource_limit, 12, "DDS dimension budget");
    // Missing advisory caps/mipmap flags are tolerated; unsupported topology is not.
    if ((flags & 0x800000U) != 0 || header[6] != 0 || header[28] != 0 || header[29] != 0 || header[30] != 0)
        return fail(Code::unsupported_feature, 24, "DDS volume/cube/extended caps unsupported");
    if ((flags & ~(0x1U | 0x2U | 0x4U | 0x8U | 0x1000U | 0x20000U | 0x80000U)) != 0)
        return fail(Code::unsupported_feature, 8, "unknown DDS flags");
    if ((header[27] & ~(0x8U | 0x1000U | 0x400000U)) != 0)
        return fail(Code::unsupported_feature, 108, "unsupported DDS caps");
    DdsInfo result{};
    std::size_t block_bytes = 0;
    if (header[20] == 4) {
        switch (header[21]) {
        case 0x31545844U: result.encoding = DdsEncoding::dxt1; block_bytes = 8; break;
        case 0x33545844U: result.encoding = DdsEncoding::dxt3; block_bytes = 16; break;
        case 0x35545844U: result.encoding = DdsEncoding::dxt5; block_bytes = 16; break;
        default: return fail(Code::unsupported_feature, 84, "DDS FourCC (including DX10) unsupported");
        }
    } else if (header[20] == 0x41 && header[21] == 0 && header[22] == 32 && header[24] == 0xff00 && header[26] == 0xff000000U) {
        if (header[23] == 0xff && header[25] == 0xff0000) result.encoding = DdsEncoding::rgba8;
        else if (header[23] == 0xff0000 && header[25] == 0xff) result.encoding = DdsEncoding::bgra8;
        else return fail(Code::unsupported_feature, 92, "DDS RGB masks unsupported");
    } else return fail(Code::unsupported_feature, 80, "DDS pixel format unsupported");
    const bool compressed = block_bytes != 0;
    if ((compressed && (flags & 8U) != 0) || (!compressed && (flags & 0x80000U) != 0))
        return fail(Code::invalid_format, 8, "DDS pitch/linear-size flag conflicts with encoding");
    std::uint32_t full_chain = 1;
    for (auto dim = std::max(width, height); dim > 1; dim /= 2) ++full_chain;
    result.mip_count = header[7] == 0 ? 1 : header[7];
    if (result.mip_count > full_chain) return fail(Code::invalid_format, 28, "DDS mip count exceeds dimensions");
    std::size_t offset = 128;
    auto w = width, h = height;
    for (std::uint32_t mip = 0; mip < result.mip_count; ++mip) {
        // Widen before adding/multiplying; also check size_t for 32-bit hosts.
        const std::uint64_t columns = compressed ? (std::uint64_t{w} + 3) / 4 : w;
        const std::uint64_t rows = compressed ? (std::uint64_t{h} + 3) / 4 : h;
        const std::uint64_t pitch = columns * (compressed ? block_bytes : 4);
        if (pitch > std::numeric_limits<std::size_t>::max() || rows > std::numeric_limits<std::size_t>::max() / pitch)
            return fail(Code::resource_limit, offset, "DDS mip size overflow");
        const auto size = static_cast<std::size_t>(pitch * rows);
        if (mip == 0 && (flags & (8U | 0x80000U)) != 0 && header[5] != (compressed ? size : pitch))
            return fail(Code::unsupported_feature, 20, "DDS padded or inconsistent pitch/linear size");
        if (size > bytes.size() - offset) return fail(Code::truncated, offset, "DDS mip payload truncated");
        result.mips[mip] = {w, h, offset, size, static_cast<std::size_t>(pitch)};
        offset += size;
        w = std::max(1U, w / 2); h = std::max(1U, h / 2);
    }
    if (offset != bytes.size()) return fail(Code::unsupported_feature, offset, "DDS trailing data unsupported");
    return result;
}
}
