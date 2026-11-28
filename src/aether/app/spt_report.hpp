#pragma once
#include <aether/formats/spt.hpp>
#include <ostream>
#include <type_traits>
#include <limits>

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
        out << ",\"splines\":[";
        bool first_spline = true;
        for (std::size_t index = 0; index < result->fields.size(); ++index) {
            const auto& field = result->fields[index];
            if (!((field.tag >= 6000 && field.tag <= 6007) || field.tag == 6017 || field.tag == 13005))
                continue;
            if (!first_spline) out << ',';
            first_spline = false;
            const auto spline = formats::decode_spt_spline(field);
            out << "{\"field_index\":" << index << ",\"evaluation_supported\":false";
            if (!spline) {
                out << ",\"status\":\"uninterpreted\",\"error\":";
                json_string(out, formats::error_name(spline.error().code));
                out << ",\"offset\":" << spline.error().offset << ",\"context\":";
                json_string(out, spline.error().context);
            } else {
                out << ",\"status\":\"control-points-decoded\",\"payload_offset\":" << spline->payload_offset
                    << ",\"payload_size\":" << spline->payload_size << ",\"header_parameters\":[";
                const auto number = [&](const auto& n) {
                    const auto precision = out.precision(std::numeric_limits<float>::max_digits10);
                    out << "{\"value\":" << n.value << ",\"offset\":" << n.offset << ",\"size\":" << n.size << '}';
                    out.precision(precision);
                };
                for (std::size_t i = 0; i < 3; ++i) {
                    if (i) out << ',';
                    number(spline->header_parameters[i]);
                }
                out << "],\"control_points\":[";
                bool first_point = true;
                for (const auto& point : spline->points) {
                    if (!first_point) out << ',';
                    first_point = false;
                    out << "{\"position\":["; number(point.position[0]); out << ','; number(point.position[1]);
                    out << "],\"tangent\":["; number(point.tangent[0]); out << ','; number(point.tangent[1]);
                    out << "],\"weight\":"; number(point.weight); out << '}';
                }
                out << ']';
            }
            out << '}';
        }
        out << ']';
        const auto tree = formats::inspect_spt_tree_prefix(*result);
        out << ",\"tree_structure\":{\"scope\":\"initial-tree-prefix\",\"generation_supported\":false";
        if (!tree) {
            out << ",\"status\":\"unvalidated\",\"error\":";
            json_string(out, formats::error_name(tree.error().code));
            out << ",\"offset\":" << tree.error().offset << ",\"context\":";
            json_string(out, tree.error().context);
        } else {
            out << ",\"status\":\"validated\",\"validated_bytes\":" << tree->validated_bytes;
            const auto ranges = [&](std::string_view name, const auto& blocks) {
                out << ','; json_string(out, name); out << ":[";
                bool first_block = true;
                for (const auto& block : blocks) {
                    if (!first_block) out << ',';
                    first_block = false;
                    out << "{\"first_field\":" << block.first_field
                        << ",\"field_count\":" << block.field_count
                        << ",\"offset\":" << block.offset << ",\"size\":" << block.size << '}';
                }
                out << ']';
            };
            ranges("levels", tree->levels);
            ranges("leaf_maps", tree->leaf_maps);
        }
        out << '}';
        if (result->unsupported) out << ",\"unsupported\":{\"tag\":" << result->unsupported->tag
            << ",\"offset\":" << result->unsupported->offset << ",\"remaining_bytes\":"
            << result->unsupported->remaining_bytes << '}';
    }
    out << '}';
}
}
