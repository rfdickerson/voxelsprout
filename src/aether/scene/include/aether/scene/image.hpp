#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace aether::scene {
// No file-format or graphics API types. BC blocks retain alpha and channel bits.
enum class ImageEncoding { rgba8, bc1, bc2, bc3 };
enum class ColorSpace { linear, srgb };
struct ImageMip {
    std::uint32_t width, height;
    std::size_t offset, size, row_pitch; // Offsets into Image::bytes; BC pitch is a block row.
};
struct Image {
    ImageEncoding encoding;
    ColorSpace color_space; // Explicit caller intent; legacy files cannot determine this.
    std::vector<ImageMip> mips;
    std::vector<std::byte> bytes; // Owned tightly packed mip chain; no container headers.
};
}
