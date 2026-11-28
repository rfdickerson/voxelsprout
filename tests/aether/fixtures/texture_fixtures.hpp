#pragma once
// Independently authored DDS fixtures; no game or external implementation bytes.
#include "inspection_fixtures.hpp"
#include <algorithm>
namespace texture_fixtures {
using fixtures::Bytes;
using fixtures::patch32;
// kind: 0=RGBA8, 1=BGRA8, 2=DXT1, 3=DXT3, 4=DXT5.
inline Bytes dds(int kind, std::uint32_t width = 4, std::uint32_t height = 4, std::uint32_t levels = 1) {
    Bytes out(128);
    patch32(out, 0, 0x20534444); patch32(out, 4, 124);
    patch32(out, 8, 0x1007U | (kind < 2 ? 8U : 0x80000U) | (levels > 1 ? 0x20000U : 0));
    patch32(out, 12, height); patch32(out, 16, width); patch32(out, 28, levels);
    patch32(out, 76, 32); patch32(out, 108, 0x1000U | (levels > 1 ? 0x400008U : 0));
    if (kind < 2) {
        patch32(out, 80, 0x41); patch32(out, 88, 32);
        patch32(out, 92, kind == 0 ? 0xff : 0xff0000); patch32(out, 96, 0xff00);
        patch32(out, 100, kind == 0 ? 0xff0000 : 0xff); patch32(out, 104, 0xff000000);
    } else {
        patch32(out, 80, 4); patch32(out, 84, kind == 2 ? 0x31545844U : (kind == 3 ? 0x33545844U : 0x35545844U));
    }
    for (std::uint32_t mip = 0; mip < levels; ++mip) {
        const auto size = kind < 2 ? width * height * 4 : ((width + 3) / 4) * ((height + 3) / 4) * (kind == 2 ? 8U : 16U);
        if (mip == 0) patch32(out, 20, kind < 2 ? width * 4 : size);
        for (std::uint32_t i = 0; i < size; ++i) out.push_back(static_cast<std::byte>((i + mip * 17) & 255));
        width = std::max(1U, width / 2); height = std::max(1U, height / 2);
    }
    return out;
}
}
