#include <aether/formats/nif.hpp>
#include <aether/core/binary_reader.hpp>
#include <cmath>
#include <new>
namespace aether::formats {
namespace {
using Code = InspectionErrorCode;
auto fail(Code code, std::size_t offset, std::string_view context) {
    return std::unexpected(InspectionError{code, offset, context});
}
class Reader {
public:
    core::BinaryReader input;
    explicit Reader(std::span<const std::byte> bytes) : input(bytes) {}
    template<class T> InspectionResult<T> integer() {
        const auto value = input.read_le<T>();
        if (!value) return fail(Code::truncated, input.position(), "NIF scalar truncated");
        return *value;
    }
    InspectionResult<float> real() {
        const auto offset = input.position();
        const auto value = input.read_f32_le();
        if (!value) return fail(Code::truncated, offset, "NIF float truncated");
        if (!std::isfinite(*value)) return fail(Code::invalid_format, offset, "non-finite NIF float");
        return *value;
    }
    InspectionResult<std::string> string() {
        auto size = integer<std::uint32_t>();
        if (!size) return std::unexpected(size.error());
        if (*size > 1024) return fail(Code::resource_limit, input.position() - 4, "NIF string budget");
        auto bytes = input.read_bytes(*size);
        if (!bytes) return fail(Code::truncated, input.position(), "NIF string truncated");
        std::string result;
        for (const auto byte : *bytes) {
            const auto c = std::to_integer<unsigned char>(byte);
            if (c < 32 || c > 126) return fail(Code::unsupported_feature, input.position() - *size, "non-ASCII NIF name");
            result.push_back(static_cast<char>(c));
        }
        return result;
    }
};
// Every recoverable read is propagated before its value is used.
#define READ(name, expression) auto name##_result = (expression); if (!name##_result) return std::unexpected(name##_result.error()); auto name = std::move(*name##_result)
InspectionResult<NifMesh> parse(std::span<const std::byte> bytes, NifLimits limits) {
    if (bytes.size() > limits.max_bytes) return fail(Code::resource_limit, 0, "NIF byte budget");
    constexpr std::string_view header = "NetImmerse File Format, Version 4.0.0.2\n";
    if (bytes.size() < header.size()) return fail(Code::truncated, bytes.size(), "NIF header truncated");
    for (std::size_t i = 0; i < header.size(); ++i)
        if (bytes[i] != static_cast<std::byte>(header[i])) return fail(Code::unsupported_version, i, "NIF header must be 4.0.0.2");
    Reader r{bytes}; (void)r.input.seek(header.size());
    READ(version, r.integer<std::uint32_t>());
    if (version != 0x04000002U) return fail(Code::unsupported_version, header.size(), "NIF binary version");
    READ(blocks, r.integer<std::uint32_t>());
    if (blocks != 2) return fail(Code::unsupported_feature, r.input.position() - 4, "NIF requires exactly shape and data blocks");
    NifMesh result;
    bool shape_seen = false, data_seen = false;
    std::uint32_t data_link = 0; std::size_t data_link_offset = 0;
    for (std::uint32_t block = 0; block < blocks; ++block) {
        const auto start = r.input.position();
        READ(type, r.string());
        if (type == "NiTriShape") {
            if (shape_seen) return fail(Code::invalid_format, start, "duplicate NIF shape");
            shape_seen = true; result.shape_block = block;
            READ(name, r.string()); result.name = std::move(name);
            for (int link = 0; link < 2; ++link) {
                READ(value, r.integer<std::uint32_t>());
                if (value != 0xffffffffU) return fail(Code::unsupported_feature, r.input.position() - 4, "NIF extra data/controllers unsupported");
            }
            READ(flags, r.integer<std::uint16_t>());
            if (flags != 14) return fail(Code::unsupported_feature, r.input.position() - 2, "NIF shape flags outside static visible subset");
            for (int i = 0; i < 16; ++i) { // Translation, rotation, scale, velocity.
                READ(value, r.real());
                const float expected = (i == 3 || i == 7 || i == 11 || i == 12) ? 1.0F : 0.0F;
                if (value != expected) return fail(Code::unsupported_feature, r.input.position() - 4, "NIF non-identity transform/velocity unsupported");
            }
            READ(properties, r.integer<std::uint32_t>());
            if (properties != 0) return fail(Code::unsupported_feature, r.input.position() - 4, "NIF materials/properties unsupported");
            READ(bounds, r.integer<std::uint32_t>());
            if (bounds != 0) return fail(Code::unsupported_feature, r.input.position() - 4, "NIF bounding-volume objects unsupported");
            data_link_offset = r.input.position(); READ(link, r.integer<std::uint32_t>()); data_link = link;
            READ(skin, r.integer<std::uint32_t>());
            if (skin != 0xffffffffU) return fail(Code::unsupported_feature, r.input.position() - 4, "NIF skin unsupported");
            result.shape_range = {start, r.input.position() - start};
        } else if (type == "NiTriShapeData") {
            if (data_seen) return fail(Code::invalid_format, start, "duplicate NIF geometry data");
            data_seen = true; result.data_block = block;
            READ(count, r.integer<std::uint16_t>());
            if (count == 0) return fail(Code::invalid_format, r.input.position() - 2, "empty NIF vertices");
            if (count > limits.max_vertices) return fail(Code::resource_limit, r.input.position() - 2, "NIF vertex budget");
            READ(has_vertices, r.integer<std::uint32_t>());
            if (has_vertices == 0) return fail(Code::unsupported_feature, r.input.position() - 4, "NIF missing vertices");
            result.positions_range = {r.input.position(), std::size_t{count} * 12};
            // Bound allocations against actual input, not only a declared vertex count.
            if (!r.input.region(r.input.position(), count, 12)) return fail(Code::truncated, r.input.position(), "NIF vertex array truncated");
            result.positions.resize(count);
            for (auto& vertex : result.positions) for (auto& component : vertex) { READ(value, r.real()); component = value; }
            READ(has_normals, r.integer<std::uint32_t>());
            if (has_normals != 0) {
                result.normals_range = {r.input.position(), std::size_t{count} * 12};
                if (!r.input.region(r.input.position(), count, 12)) return fail(Code::truncated, r.input.position(), "NIF normal array truncated");
                result.normals.resize(count);
                for (auto& normal : result.normals) for (auto& component : normal) { READ(value, r.real()); component = value; }
            }
            for (auto& component : result.declared_bound) { READ(value, r.real()); component = value; }
            if (result.declared_bound[3] < 0) return fail(Code::invalid_format, r.input.position() - 4, "negative NIF radius");
            READ(colors, r.integer<std::uint32_t>());
            if (colors != 0) return fail(Code::unsupported_feature, r.input.position() - 4, "NIF vertex colors unsupported");
            READ(uv_sets, r.integer<std::uint16_t>()); READ(has_uv, r.integer<std::uint32_t>());
            if (uv_sets > 1) return fail(Code::unsupported_feature, r.input.position() - 6, "NIF UV sets/flags unsupported");
            if ((uv_sets != 0) != (has_uv != 0)) return fail(Code::invalid_format, r.input.position() - 4, "NIF UV count/presence mismatch");
            if (uv_sets == 1) {
                result.uv_range = {r.input.position(), std::size_t{count} * 8};
                if (!r.input.region(r.input.position(), count, 8)) return fail(Code::truncated, r.input.position(), "NIF UV array truncated");
                result.uv.resize(count);
                for (auto& uv : result.uv) for (auto& component : uv) { READ(value, r.real()); component = value; }
            }
            READ(triangles, r.integer<std::uint16_t>()); READ(points, r.integer<std::uint32_t>());
            if (triangles == 0 || points != std::uint32_t{triangles} * 3) return fail(Code::invalid_format, r.input.position() - 6, "NIF triangle count mismatch/empty");
            if (triangles > limits.max_triangles) return fail(Code::resource_limit, r.input.position() - 6, "NIF triangle budget");
            result.indices_range = {r.input.position(), std::size_t{points} * 2};
            if (!r.input.region(r.input.position(), points, 2)) return fail(Code::truncated, r.input.position(), "NIF triangles truncated");
            result.indices.reserve(points);
            for (std::uint32_t i = 0; i < points; ++i) {
                READ(index, r.integer<std::uint16_t>());
                if (index >= count) return fail(Code::invalid_format, r.input.position() - 2, "NIF triangle index out of range");
                result.indices.push_back(index);
            }
            READ(groups, r.integer<std::uint16_t>());
            if (groups != 0) return fail(Code::unsupported_feature, r.input.position() - 2, "NIF match groups unsupported");
            result.data_range = {start, r.input.position() - start};
        } else return fail(Code::unsupported_feature, start, "unsupported NIF block type");
    }
    if (!shape_seen || !data_seen || data_link != result.data_block) return fail(Code::invalid_format, data_link_offset, "NIF shape data reference invalid");
    READ(roots, r.integer<std::uint32_t>());
    if (roots != 1) return fail(Code::unsupported_feature, r.input.position() - 4, "NIF requires one root shape");
    READ(root, r.integer<std::uint32_t>());
    if (root != result.shape_block) return fail(Code::invalid_format, r.input.position() - 4, "NIF root reference invalid");
    if (r.input.remaining() != 0) return fail(Code::unsupported_feature, r.input.position(), "NIF trailing bytes");
    return result;
}
#undef READ
}
InspectionResult<NifMesh> read_nif_mesh(std::span<const std::byte> bytes, Profile profile, NifLimits limits) {
    if (profile != Profile::morrowind) return fail(Code::unsupported_version, 0, "NIF mesh conversion supports Morrowind only");
    try { return parse(bytes, limits); }
    catch (const std::bad_alloc&) { return fail(Code::resource_limit, 0, "NIF allocation failed"); }
}
}
