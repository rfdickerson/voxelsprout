#pragma once
#include "inspection_fixtures.hpp"
#include <initializer_list>

namespace content_fixtures {
using namespace fixtures;
inline void append(Bytes& to, const Bytes& from) { to.insert(to.end(), from.begin(), from.end()); }
inline Bytes zstring(std::string_view value) { Bytes out; text(out, value); out.push_back(std::byte{0}); return out; }
inline Bytes plugin_header(int game, std::initializer_list<std::string_view> masters = {}) {
    auto out = header(game);
    for (auto name : masters) {
        append(out, subrecord(game, "MAST", zstring(name)));
        Bytes size; u32(size, 1234); u32(size, 0);
        append(out, subrecord(game, "DATA", size));
    }
    patch32(out, 4, static_cast<std::uint32_t>(out.size() - (game == 0 ? 16U : (game == 1 ? 20U : 24U))));
    return out;
}
inline Bytes named_record(std::string_view type, std::string_view name, bool deleted = false,
    std::initializer_list<std::string_view> spells = {}) {
    auto payload = subrecord(0, "NAME", zstring(name));
    if (deleted) append(payload, subrecord(0, "DELE", Bytes(4)));
    else {
        for (const auto spell : spells) {
            Bytes data(32);
            for (std::size_t i = 0; i < spell.size() && i < data.size(); ++i)
                data[i] = static_cast<std::byte>(static_cast<unsigned char>(spell[i]));
            append(payload, subrecord(0, "NPCS", data));
        }
        if (type == "STAT") append(payload, subrecord(0, "MODL", zstring("synthetic.nif")));
        if (type == "SPEL") append(payload, subrecord(0, "SPDT", Bytes(12)));
        if (type == "NPC_") {
            append(payload, subrecord(0, "NPDT", Bytes(12)));
            append(payload, subrecord(0, "FLAG", Bytes(4)));
        }
    }
    return record(0, type, payload);
}
inline void add_named_field(Bytes& rec, std::string_view field, const Bytes& value) {
    append(rec, subrecord(0, field, value));
    patch32(rec, 4, static_cast<std::uint32_t>(rec.size() - 16));
}
inline void add_reaction(Bytes& rec, std::string_view target, std::int32_t value) {
    add_named_field(rec, "ANAM", zstring(target));
    Bytes data; u32(data, static_cast<std::uint32_t>(value));
    add_named_field(rec, "INTV", data);
}
inline Bytes script_record(std::string_view name, bool deleted = false) {
    Bytes header_data(52);
    for (std::size_t i = 0; i < name.size() && i < 32; ++i)
        header_data[i] = static_cast<std::byte>(static_cast<unsigned char>(name[i]));
    auto payload = subrecord(0, "SCHD", header_data);
    if (deleted) append(payload, subrecord(0, "DELE", Bytes(4)));
    else { append(payload, subrecord(0, "SCDT", {})); append(payload, subrecord(0, "SCTX", zstring("synthetic opaque source"))); }
    return record(0, "SCPT", payload);
}
inline Bytes scripted_npc(std::string_view name, const Bytes& attachment) {
    auto out = named_record("NPC_", name);
    append(out, subrecord(0, "SCRI", attachment));
    patch32(out, 4, static_cast<std::uint32_t>(out.size() - 16));
    return out;
}
inline Bytes form_record(int game, std::string_view type, std::uint32_t id, bool deleted = false,
    std::uint32_t base = 0) {
    Bytes payload;
    if (type == "REFR" && !deleted) { Bytes data; u32(data, base); payload = subrecord(game, "NAME", data); }
    auto out = record(game, type, payload, deleted ? 0x20 : 0);
    patch32(out, 12, id); return out;
}
inline Bytes target_record(int game, std::string_view name, std::uint32_t id, bool deleted = false) {
    return game == 0 ? named_record("SPEL", name, deleted) : form_record(game, "STAT", id, deleted);
}
inline Bytes referencing_record(int game, std::string_view name, std::uint32_t id, std::string_view target, std::uint32_t raw) {
    return game == 0 ? named_record("NPC_", name, false, {target}) : form_record(game, "REFR", id, false, raw);
}
}
