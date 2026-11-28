#pragma once
#include <array>
#include <cstdint>
#include <vector>
namespace aether::scene {
// Geometry only: source coordinates/units, winding and UV orientation are unchanged.
// No material is implied. Empty attribute arrays denote absent source attributes.
struct Mesh {
    std::vector<std::array<float, 3>> positions, normals;
    std::vector<std::array<float, 2>> uv;
    std::vector<std::uint32_t> indices;
};
}
