#include <aether/formats/spt.hpp>
#include <aether/core/binary_reader.hpp>
#include <cmath>
#include <initializer_list>

namespace aether::formats {
InspectionResult<SptInspection> inspect_spt(std::span<const std::byte> bytes,
    Profile profile, SptLimits limits) {
    using C = InspectionErrorCode;
    const auto fail = [](C code, std::size_t offset, std::string_view context) {
        return std::unexpected(InspectionError{code, offset, context});
    };
    if (profile != Profile::oblivion)
        return fail(C::unsupported_version, 0, "SPT inspection requires explicit Oblivion context");
    if (bytes.size() > limits.max_bytes)
        return fail(C::resource_limit, 0, "SPT byte budget");
    core::BinaryReader reader(bytes);
    auto tag = reader.read_le<std::uint32_t>();
    if (!tag) return fail(C::truncated, 0, "SPT signature tag");
    if (*tag != 1000) return fail(C::invalid_format, 0, "SPT signature tag must be 1000");
    auto length = reader.read_le<std::uint32_t>();
    if (!length) return fail(C::truncated, 4, "SPT signature length");
    if (*length != 12) return fail(C::unsupported_version, 4, "unsupported SPT signature length");
    auto magic = reader.read_bytes(12);
    if (!magic) return fail(C::truncated, 8, "SPT signature");
    constexpr std::string_view expected = "__IdvSpt_02_";
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (std::to_integer<unsigned char>((*magic)[i]) != static_cast<unsigned char>(expected[i]))
            return fail(C::unsupported_version, 8 + i, "unsupported SPT signature");
    SptInspection result;
    result.consumed_bytes = reader.position();
    while (reader.remaining()) {
        const auto offset = reader.position();
        if (result.fields.size() >= limits.max_fields)
            return fail(C::resource_limit, offset, "SPT field budget");
        auto field_tag = reader.read_le<std::uint32_t>();
        if (!field_tag) return fail(C::truncated, offset, "SPT tag");
        SptField field{*field_tag, offset, 0, SptValueKind::marker, {}};
        switch (*field_tag) {
        case 1001: case 1002: case 1003: case 1004: case 1005:
        case 1007: case 1008: case 1009: case 1010: case 1011: case 1012:
        case 1015: case 1016: case 1017:
        case 7000: case 7001: case 8000: case 8001:
        case 11000: case 11001: case 12000: case 12001:
        case 13000: case 13001: case 14000: case 14001:
        case 15000: case 15001: case 16000: case 16001:
        case 18000: case 18001: case 19000: case 19001: case 20000: case 20001:
        case 9000: case 9001: case 9005: case 9006: case 10000: case 10001:
            break;
        // Verified wire shapes only: no branch roles, count-driven allocation,
        // spline evaluation or inferred payload sizes. Evidence: docs/formats/spt.md.
        case 1006: case 1014: case 3001: case 3008: case 6008: case 6009:
        case 11002: case 13002: case 13003: case 13004: case 13006:
        case 13008: case 13009: case 14007: case 14008: case 16003: case 16013:
        case 8002: case 8004: case 8007: case 8008: case 9002: case 9007: case 9011: {
            field.kind = SptValueKind::signed_integer;
            const auto value = reader.read_le<std::int32_t>();
            if (!value) return fail(C::truncated, offset + 4, "SPT signed integer");
            field.value = *value;
            break;
        }
        case 6000: case 6001: case 6002: case 6003: case 6004:
        case 6005: case 6006: case 6007: case 6017: case 13005: {
            field.kind = SptValueKind::opaque_bytes;
            const auto count = reader.read_le<std::uint32_t>();
            if (!count) return fail(C::truncated, offset + 4, "SPT spline payload length");
            if (*count > limits.max_blob_bytes)
                return fail(C::resource_limit, offset + 4, "SPT spline payload budget");
            const auto data = reader.read_bytes(*count);
            if (!data) return fail(C::truncated, offset + 8, "SPT spline payload");
            // Preserve bytes exactly, including whitespace/NUL/non-ASCII. The
            // envelope is supported; the embedded spline grammar is not.
            field.value = std::vector<std::byte>(data->begin(), data->end());
            break;
        }
        case 19002: {
            // Reference agrees on four bytes, but not integer versus float.
            // Preserve bits without certifying either interpretation.
            field.kind = SptValueKind::opaque_bytes;
            if (limits.max_blob_bytes < 4)
                return fail(C::resource_limit, offset + 4, "SPT opaque word budget");
            const auto data = reader.read_bytes(4);
            if (!data) return fail(C::truncated, offset + 4, "SPT opaque word");
            field.value = std::vector<std::byte>(data->begin(), data->end());
            break;
        }
        case 2000: case 4003: case 14002: case 18005: case 20002: {
            field.kind = SptValueKind::text;
            const auto length_offset = reader.position();
            const auto count = reader.read_le<std::uint32_t>();
            if (!count) return fail(C::truncated, length_offset, "SPT texture string length");
            if (*count > limits.max_string_bytes)
                return fail(C::resource_limit, length_offset, "SPT string budget");
            const auto data = reader.read_bytes(*count);
            if (!data) return fail(C::truncated, length_offset + 4, "SPT texture string");
            std::string value;
            value.reserve(*count);
            for (std::size_t i = 0; i < data->size(); ++i) {
                const auto c = std::to_integer<unsigned char>((*data)[i]);
                if (c == 0 && i + 1 == data->size()) break;
                if (c < 32 || c > 126)
                    return fail(C::unsupported_feature, length_offset + 4 + i, "SPT texture encoding");
                value.push_back(static_cast<char>(c));
            }
            field.value = std::move(value);
            break;
        }
        case 2001: case 2003: case 2006: case 2007:
        case 3000: case 3002: case 3004: case 3005: case 3007: case 3010:
        case 4002: case 4007: case 5005:
        case 6010: case 6011: case 6012: case 6013: case 6014:
        case 8006: case 9003: case 9004: case 9008: case 9009: case 9010:
        case 9012: case 9013: case 9014:
        case 13010: case 13011: case 13012: case 13013:
        case 14003: case 14004: case 14005: case 14006:
        case 15003: case 16002: case 16004: case 16005: case 16006:
        case 16007: case 16008: case 16009: case 16010: case 16011:
        case 16012: case 16014: case 21000: case 21001: {
            field.kind = SptValueKind::real;
            const auto value = reader.read_f32_le();
            if (!value) return fail(C::truncated, offset + 4, "SPT float");
            if (!std::isfinite(*value)) return fail(C::invalid_format, offset + 4, "nonfinite SPT float");
            field.value = *value;
            break;
        }
        case 2002: case 3003: case 3006: case 3009: case 4000: case 5006:
        case 6015: case 6016: case 13007: case 15002: case 20003: case 20004: case 22000: {
            field.kind = SptValueKind::byte;
            const auto value = reader.read_le<std::uint8_t>();
            if (!value) return fail(C::truncated, offset + 4, "SPT byte");
            field.value = static_cast<std::uint32_t>(*value);
            break;
        }
        case 4001: case 4004: case 4005: case 4006:
        case 5000: case 5001: case 5002: case 5003: case 5004:
        case 8003: case 8005: case 8009:
        case 12002: case 12003: case 12004:
        case 18002: case 18003: case 18004: case 20005:
        case 10002: case 10003: case 10004: {
            field.kind = SptValueKind::real_array;
            std::size_t count = (*field_tag == 8003 || *field_tag == 8005 || *field_tag == 8009) ? 13 : 3;
            if (*field_tag == 20005) count = 8;
            if (*field_tag >= 12002 && *field_tag <= 12004) count = *field_tag - 11998;
            if (*field_tag >= 10002 && *field_tag <= 10004) {
                const auto quads = reader.read_le<std::int32_t>();
                if (!quads) return fail(C::truncated, offset + 4, "SPT atlas quad count");
                if (*quads < 0) return fail(C::invalid_format, offset + 4, "negative SPT atlas quad count");
                if (static_cast<std::size_t>(*quads) > limits.max_array_values / 8)
                    return fail(C::resource_limit, offset + 4, "SPT atlas coordinate budget");
                count = static_cast<std::size_t>(*quads) * 8;
            }
            if (count > limits.max_array_values)
                return fail(C::resource_limit, offset + 4, "SPT real array budget");
            if (count > reader.remaining() / sizeof(float))
                return fail(C::truncated, reader.position(), "SPT real array payload");
            std::vector<float> values;
            values.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                const auto at = reader.position();
                const auto value = reader.read_f32_le();
                if (!value) return fail(C::truncated, at, "SPT real array component");
                if (!std::isfinite(*value)) return fail(C::invalid_format, at, "nonfinite SPT real array component");
                values.push_back(*value);
            }
            field.value = std::move(values);
            break;
        }
        case 2005: {
            field.kind = SptValueKind::unsigned_integer;
            const auto value = reader.read_le<std::uint32_t>();
            if (!value) return fail(C::truncated, offset + 4, "SPT seed");
            field.value = *value;
            break;
        }
        default:
            result.unsupported = SptUnsupported{*field_tag, offset, bytes.size() - offset};
            return result;
        }
        field.size = reader.position() - offset;
        result.fields.push_back(std::move(field));
        result.consumed_bytes = reader.position();
    }
    return result;
}
InspectionResult<SptTreePrefix> inspect_spt_tree_prefix(const SptInspection& wire) {
    using C = InspectionErrorCode;
    const auto fail = [](C code, std::size_t offset, std::string_view context) {
        return std::unexpected(InspectionError{code, offset, context});
    };
    // Verify arithmetic before returning ranges, even for caller-built objects.
    std::size_t end = 20;
    for (const auto& field : wire.fields) {
        if (field.offset != end || end > wire.consumed_bytes ||
            field.size < 4 || field.size > wire.consumed_bytes - end)
            return fail(C::invalid_format, end, "SPT noncontiguous field range");
        end += field.size;
    }
    if (end != wire.consumed_bytes)
        return fail(C::invalid_format, end, "SPT consumed range mismatch");
    std::size_t cursor = 0;
    const auto at = [&]() {
        return cursor < wire.fields.size() ? wire.fields[cursor].offset : wire.consumed_bytes;
    };
    const auto expect = [&](std::uint32_t tag) -> InspectionResult<bool> {
        if (cursor == wire.fields.size())
            return fail(wire.unsupported ? C::unsupported_feature : C::truncated,
                        at(), "SPT incomplete initial tree structure");
        if (wire.fields[cursor].tag != tag)
            return fail(C::unsupported_feature, at(), "SPT unsupported initial tree layout");
        ++cursor;
        return true;
    };
    const auto sequence = [&](std::initializer_list<std::uint32_t> tags) -> InspectionResult<bool> {
        for (const auto tag : tags) {
            auto checked = expect(tag);
            if (!checked) return std::unexpected(checked.error());
        }
        return true;
    };
    const auto count = [&](std::uint32_t tag) -> InspectionResult<std::size_t> {
        auto checked = expect(tag);
        if (!checked) return std::unexpected(checked.error());
        const auto& field = wire.fields[cursor - 1];
        const auto* value = std::get_if<std::int32_t>(&field.value);
        if (!value || field.kind != SptValueKind::signed_integer || *value < 0)
            return fail(C::invalid_format, field.offset, "SPT invalid structure count");
        return static_cast<std::size_t>(*value);
    };
    const auto range = [&](std::size_t begin) {
        const auto offset = wire.fields[begin].offset;
        const auto& last = wire.fields[cursor - 1];
        return SptBlockRange{begin, cursor - begin, offset, last.offset + last.size - offset};
    };
    SptTreePrefix result;
    auto checked = sequence({1002,2000,2001,2002,2003,2005,2006,2007});
    if (!checked) return std::unexpected(checked.error());
    auto levels = count(1014);
    if (!levels) return std::unexpected(levels.error());
    const auto level_count_offset = wire.fields[cursor - 1].offset;
    // Iterate actual bounded fields, never declared counts.
    while (cursor < wire.fields.size() && wire.fields[cursor].tag == 1016) {
        const auto begin = cursor;
        checked = sequence({1016,6000,6001,6002,6003,6004,6005,6006,6007,
                            6008,6009,6010,6011,6012,6013,6014,6015,6016,6017,1017});
        if (!checked) return std::unexpected(checked.error());
        result.levels.push_back(range(begin));
    }
    checked = expect(1015);
    if (!checked) return std::unexpected(checked.error());
    if (result.levels.size() != *levels)
        return fail(C::invalid_format, level_count_offset, "SPT level count mismatch");
    checked = sequence({1003,1004,3000,3001,3002,3003,3004,3009,3010,
                        3005,3006,3007,3008,1009});
    if (!checked) return std::unexpected(checked.error());
    auto maps = count(1006);
    if (!maps) return std::unexpected(maps.error());
    const auto map_count_offset = wire.fields[cursor - 1].offset;
    while (cursor < wire.fields.size() && wire.fields[cursor].tag == 1007) {
        const auto begin = cursor;
        checked = sequence({1007,4000,4001,4002,4003,4004,4005,4006,4007,1008});
        if (!checked) return std::unexpected(checked.error());
        result.leaf_maps.push_back(range(begin));
    }
    checked = expect(1010);
    if (!checked) return std::unexpected(checked.error());
    if (result.leaf_maps.size() != *maps)
        return fail(C::invalid_format, map_count_offset, "SPT leaf map count mismatch");
    checked = sequence({1005,1011,5000,5001,5002,5003,5004,5005,5006,1012,1001});
    if (!checked) return std::unexpected(checked.error());
    const auto& last = wire.fields[cursor - 1];
    result.validated_bytes = last.offset + last.size;
    return result;
}

}
