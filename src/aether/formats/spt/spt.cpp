#include <aether/formats/spt.hpp>
#include <aether/core/binary_reader.hpp>
#include <cmath>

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
}
