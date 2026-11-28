#pragma once
// Independently authored minimal NIF 4.0.0.2 bytes; no proprietary fixture data.
#include "inspection_fixtures.hpp"
#include <map>
#include <string>
namespace nif_fixtures {
using namespace fixtures;
inline void real(Bytes& out, float value) { u32(out, std::bit_cast<std::uint32_t>(value)); }
inline void string(Bytes& out, std::string_view value) { u32(out, static_cast<std::uint32_t>(value.size())); text(out, value); }
struct Fixture { Bytes bytes; std::map<std::string, std::size_t> at; };
inline Fixture mesh(bool attributes = true, bool data_first = false) {
    Fixture f; auto& b = f.bytes;
    auto mark = [&](const char* label) { f.at[label] = b.size(); };
    text(b, "NetImmerse File Format, Version 4.0.0.2\n");
    mark("version"); u32(b, 0x04000002); mark("blocks"); u32(b, 2);
    auto shape = [&] {
        mark("shape"); string(b, "NiTriShape"); string(b, "Synthetic triangle");
        mark("extra"); u32(b, 0xffffffff); mark("controller"); u32(b, 0xffffffff);
        mark("flags"); u16(b, 14); mark("transform");
        for (int i = 0; i < 16; ++i) real(b, i == 3 || i == 7 || i == 11 || i == 12 ? 1.0F : 0.0F);
        mark("properties"); u32(b, 0); mark("bbox"); u32(b, 0);
        mark("link"); u32(b, data_first ? 0 : 1); mark("skin"); u32(b, 0xffffffff);
    };
    auto data = [&] {
        mark("data"); string(b, "NiTriShapeData"); mark("vertices"); u16(b, 3);
        mark("has_vertices"); u32(b, 1); mark("positions");
        for (float value : {0.F, 0.F, 0.F, 2.F, 0.F, 0.F, 0.F, 3.F, 0.F}) real(b, value);
        mark("has_normals"); u32(b, attributes ? 0xffffffffU : 0);
        mark("normals"); if (attributes) for (int i = 0; i < 3; ++i) { real(b, 0); real(b, 0); real(b, 1); }
        mark("bound"); for (float value : {1.F, 1.F, 0.F, 4.F}) real(b, value);
        mark("colors"); u32(b, 0); mark("uv_sets"); u16(b, attributes ? 1 : 0);
        mark("has_uv"); u32(b, attributes ? 1 : 0); mark("uv");
        if (attributes) for (float value : {0.F, 0.F, 1.F, 0.F, 0.F, 1.F}) real(b, value);
        mark("triangles"); u16(b, 1); mark("points"); u32(b, 3);
        mark("indices"); u16(b, 0); u16(b, 2); u16(b, 1); mark("groups"); u16(b, 0);
    };
    if (data_first) { data(); shape(); } else { shape(); data(); }
    mark("roots"); u32(b, 1); mark("root"); u32(b, data_first ? 1 : 0);
    return f;
}
inline void patch16(Bytes& bytes, std::size_t offset, std::uint16_t value) {
    bytes.at(offset) = static_cast<std::byte>(value & 255);
    bytes.at(offset + 1) = static_cast<std::byte>(value >> 8);
}
}
