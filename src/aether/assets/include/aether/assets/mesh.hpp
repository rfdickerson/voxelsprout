#pragma once
#include <aether/formats/nif.hpp>
#include <aether/scene/mesh.hpp>
namespace aether::assets {
struct MeshProvenance {
    formats::Profile profile;
    std::string source, name;
    std::uint32_t version, shape_block, data_block;
    formats::NifRange shape_range, data_range, positions_range, normals_range, uv_range, indices_range;
    std::array<float, 4> declared_bound;
};
struct ConvertedMesh { scene::Mesh mesh; MeshProvenance provenance; };
[[nodiscard]] formats::InspectionResult<ConvertedMesh> convert_nif(std::span<const std::byte> bytes,
    formats::Profile profile, std::string_view source, formats::NifLimits limits = {});
}
