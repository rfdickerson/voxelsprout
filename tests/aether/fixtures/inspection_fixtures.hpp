#pragma once
// Independently authored synthetic byte layouts. No game files, copied schemas,
// production parser constants, or external implementations used as fixtures.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace fixtures {
using Bytes = std::vector<std::byte>;
inline void u32(Bytes& bytes, std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) bytes.push_back(static_cast<std::byte>((value >> (8 * i)) & 255));
}
inline void u16(Bytes& bytes, std::uint16_t value) {
    bytes.push_back(static_cast<std::byte>(value & 255));
    bytes.push_back(static_cast<std::byte>(value >> 8));
}
inline void text(Bytes& bytes, std::string_view value) {
    for (char c : value) bytes.push_back(static_cast<std::byte>(static_cast<unsigned char>(c)));
}
inline void patch32(Bytes& bytes, std::size_t offset, std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) bytes.at(offset + i) = static_cast<std::byte>((value >> (8 * i)) & 255);
}
inline Bytes subrecord(int game, std::string_view name, const Bytes& data) {
    Bytes bytes; text(bytes, name);
    if (game == 0) u32(bytes, static_cast<std::uint32_t>(data.size()));
    else u16(bytes, static_cast<std::uint16_t>(data.size()));
    for (const auto byte : data) bytes.push_back(byte);
    return bytes;
}
inline Bytes record(int game, std::string_view name, const Bytes& data, std::uint32_t flags = 0) {
    Bytes bytes; text(bytes, name); u32(bytes, static_cast<std::uint32_t>(data.size()));
    if (game == 0) { u32(bytes, 0); u32(bytes, flags); }
    else { u32(bytes, flags); u32(bytes, name == "TES4" ? 0U : 0x01000800U); u32(bytes, 0); }
    if (game == 2) { u16(bytes, 43); u16(bytes, 0); }
    bytes.insert(bytes.end(), data.begin(), data.end());
    return bytes;
}
inline Bytes group(int game, const Bytes& data) {
    Bytes bytes; text(bytes, "GRUP"); u32(bytes, static_cast<std::uint32_t>(data.size()) + (game == 1 ? 20U : 24U));
    text(bytes, "ZZZZ"); u32(bytes, 0); u32(bytes, 0);
    if (game == 2) u32(bytes, 0);
    bytes.insert(bytes.end(), data.begin(), data.end()); return bytes;
}
inline Bytes header(int game) {
    Bytes hedr; u32(hedr, std::bit_cast<std::uint32_t>(game == 0 ? 1.3f : (game == 1 ? 1.0f : 1.7f)));
    if (game == 0) { hedr.resize(296); u32(hedr, 1); }
    else { u32(hedr, 2); u32(hedr, 0x801); }
    return record(game, game == 0 ? "TES3" : "TES4", subrecord(game, "HEDR", hedr));
}
inline Bytes plugin(int game) {
    auto bytes = header(game);
    auto child = record(game, "ZZZZ", subrecord(game, "ABCD", Bytes{std::byte{0x12}, std::byte{0x34}}));
    if (game != 0) child = group(game, child);
    bytes.insert(bytes.end(), child.begin(), child.end()); return bytes;
}
inline Bytes archive(int game) {
    Bytes bytes;
    if (game == 0) {
        u32(bytes, 0x100); u32(bytes, 18); u32(bytes, 1);
        u32(bytes, 3); u32(bytes, 0); // size and raw-data-relative offset
        u32(bytes, 0); text(bytes, std::string_view{"a.bin\0", 6});
        u32(bytes, 0); u32(bytes, 0); // opaque hash
        text(bytes, "xyz");
    } else {
        text(bytes, std::string_view{"BSA\0", 4}); u32(bytes, game == 1 ? 103 : 104);
        u32(bytes, 36); u32(bytes, 3); u32(bytes, 1); u32(bytes, 1);
        u32(bytes, 2); u32(bytes, 6); u32(bytes, 0);
        u32(bytes, 0); u32(bytes, 0); u32(bytes, 1); u32(bytes, 58);
        bytes.push_back(std::byte{2}); text(bytes, std::string_view{"x\0", 2});
        u32(bytes, 0); u32(bytes, 0); u32(bytes, 3); u32(bytes, 77);
        text(bytes, std::string_view{"a.bin\0", 6}); text(bytes, "xyz");
    }
    return bytes;
}
}
