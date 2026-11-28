#pragma once
#include <aether/formats/inspection.hpp>
#include <array>
#include <string>
#include <vector>
namespace aether::formats {
struct NifRange { std::size_t offset = 0, size = 0; };
struct NifMesh {
    std::string name;
    std::uint32_t shape_block = 0, data_block = 0;
    NifRange shape_range, data_range, positions_range, normals_range, uv_range, indices_range;
    std::array<float, 4> declared_bound{}; // Metadata only; not trusted as a computed mesh bound.
    std::vector<std::array<float, 3>> positions, normals;
    std::vector<std::array<float, 2>> uv;
    std::vector<std::uint16_t> indices;
};
struct NifLimits {
    std::size_t max_bytes = 64U * 1024U * 1024U;
    std::uint32_t max_vertices = 65535, max_triangles = 65535;
};
// Only the exact static root-shape Morrowind 4.0.0.2 subset in docs/formats/nif.md.
[[nodiscard]] InspectionResult<NifMesh> read_nif_mesh(std::span<const std::byte> bytes,
    Profile profile, NifLimits limits = {});
}
