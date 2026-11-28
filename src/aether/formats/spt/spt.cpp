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
        case 1015: case 1016: case 1017:
            break;
        // Verified wire shapes only: no branch roles, count-driven allocation,
        // spline evaluation or inferred payload sizes. Evidence: docs/formats/spt.md.
        case 1014: case 6008: case 6009: {
            field.kind = SptValueKind::signed_integer;
            const auto value = reader.read_le<std::int32_t>();
            if (!value) return fail(C::truncated, offset + 4, "SPT level/segment integer");
            field.value = *value;
            break;
        }
        case 6000: case 6001: case 6002: case 6003: case 6004:
        case 6005: case 6006: case 6007: case 6017: {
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
        case 2000: {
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
        case 6010: case 6011: case 6012: case 6013: case 6014: {
            field.kind = SptValueKind::real;
            const auto value = reader.read_f32_le();
            if (!value) return fail(C::truncated, offset + 4, "SPT float");
            if (!std::isfinite(*value)) return fail(C::invalid_format, offset + 4, "nonfinite SPT float");
            field.value = *value;
            break;
        }
        case 2002: case 6015: case 6016: {
            field.kind = SptValueKind::byte;
            const auto value = reader.read_le<std::uint8_t>();
            if (!value) return fail(C::truncated, offset + 4, "SPT byte");
            field.value = static_cast<std::uint32_t>(*value);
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
