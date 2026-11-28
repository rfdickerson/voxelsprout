#include <aether/assets/mesh.hpp>
#include <new>
namespace aether::assets {
formats::InspectionResult<ConvertedMesh> convert_nif(std::span<const std::byte> bytes,
    formats::Profile profile, std::string_view source, formats::NifLimits limits) {
    using Code = formats::InspectionErrorCode;
    if (source.size() > 4096) return std::unexpected(formats::InspectionError{Code::resource_limit, 0, "mesh provenance label"});
    auto parsed = formats::read_nif_mesh(bytes, profile, limits);
    if (!parsed) return std::unexpected(parsed.error());
    try {
        auto& p = *parsed;
        ConvertedMesh result{{std::move(p.positions), std::move(p.normals), std::move(p.uv), {}},
            {profile, std::string{source}, std::move(p.name), 0x04000002, p.shape_block, p.data_block,
             p.shape_range, p.data_range, p.positions_range, p.normals_range, p.uv_range, p.indices_range, p.declared_bound}};
        result.mesh.indices.assign(p.indices.begin(), p.indices.end());
        return result;
    } catch (const std::bad_alloc&) { return std::unexpected(formats::InspectionError{Code::resource_limit, 0, "mesh allocation failed"}); }
}
}
