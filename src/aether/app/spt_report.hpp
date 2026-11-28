#pragma once
#include <aether/formats/spt.hpp>
#include <ostream>
#include <type_traits>

namespace aether::app {
inline void json_string(std::ostream& out, std::string_view value) {
    constexpr char hex[] = "0123456789abcdef";
    out << '"';
    for (char character : value) {
        const auto c = static_cast<unsigned char>(character);
        if (c == '"' || c == '\\') out << '\\' << static_cast<char>(c);
        else if (c < 32 || c >= 127) out << "\\u00" << hex[c >> 4] << hex[c & 15];
        else out << static_cast<char>(c);
    }
    out << '"';
}
// ASCII format strings only; provenance filenames are emitted separately by callers.
inline void spt_json(std::ostream& out, const formats::InspectionResult<formats::SptInspection>& result) {
    out << "{\"scope\":\"known-wire-prefix\",\"generation_supported\":false";
    if (!result) {
        out << ",\"status\":\"error\",\"error\":";
        json_string(out, formats::error_name(result.error().code));
        out << ",\"offset\":" << result.error().offset << ",\"context\":";
        json_string(out, result.error().context);
    } else {
        out << ",\"status\":\"" << (result->unsupported ? "unsupported-tail" : "known-prefix-at-eof")
            << "\",\"consumed_bytes\":" << result->consumed_bytes << ",\"fields\":[";
        bool first = true;
        for (const auto& field : result->fields) {
            if (!first) out << ',';
            first = false;
            out << "{\"tag\":" << field.tag << ",\"offset\":" << field.offset << ",\"size\":" << field.size << ",\"value\":";
            std::visit([&](const auto& value) {
                using T = std::decay_t<decltype(value)>;
                if constexpr (std::is_same_v<T, std::monostate>) out << "null";
                else if constexpr (std::is_same_v<T, std::string>) json_string(out, value);
                else if constexpr (std::is_same_v<T, std::vector<std::byte>>) {
                    constexpr char hex[] = "0123456789abcdef";
                    out << "{\"encoding\":\"hex\",\"semantics_supported\":false,\"data\":\"";
                    for (auto byte : value) {
                        const auto c = std::to_integer<unsigned char>(byte);
                        out << hex[c >> 4] << hex[c & 15];
                    }
                    out << "\"}";
                }
                else if constexpr (std::is_same_v<T, std::vector<float>>) {
                    out << '[';
                    for (std::size_t i = 0; i < value.size(); ++i) {
                        if (i != 0) out << ',';
                        out << value[i];
                    }
                    out << ']';
                }
                else out << value;
            }, field.value);
            out << '}';
        }
        out << ']';
        if (result->unsupported) out << ",\"unsupported\":{\"tag\":" << result->unsupported->tag
            << ",\"offset\":" << result->unsupported->offset << ",\"remaining_bytes\":"
            << result->unsupported->remaining_bytes << '}';
    }
    out << '}';
}
}
