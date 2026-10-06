#pragma once
#include <cstdint>

namespace odai::render {
// GPU layouts shared by worker preparation and Vulkan upload; shader layouts
// and attribute offsets remain unchanged. These are not serialized scene data.
struct ImportedShadowVertex {
    float position[3];
    float uv[2];
    std::uint32_t textureIndex = 0xffffffffu;
    std::uint32_t flags = 0u;
    std::uint32_t layerWeights = 0u;
    std::uint32_t lightingMaterialIndex = 0xffffffffu;
};
struct ImportedMeshVertex {
    float position[3];
    std::uint32_t packedNormal = 0u;   // octahedral snorm16x2
    std::uint32_t packedColor = 0xffffffffu;  // sRGB8 rgba, a=unused
    float uv[2];
    std::uint32_t textureIndex = 0xffffffffu;
    std::uint32_t flags = 0u;
    // Terrain layer blend (Fallout ATXT/VTXT). These are BINDLESS SLOTS, not
    // scene texture indices -- uploadImportedScene remaps them the same way
    // it remaps textureIndex. Live only when the vertex carries
    // kImportedSceneMaterialFlagTerrainLayers. Two slots per word, low half
    // first; 0xffff is "no layer".
    std::uint32_t packedLayerTexture01 = 0xffffffffu;
    std::uint32_t packedLayerTexture23 = 0xffffffffu;
    std::uint32_t layerWeights = 0u;
    std::uint32_t packedTerrainNormal01 = 0xffffffffu;
    std::uint32_t packedTerrainNormal23 = 0xffffffffu;
    std::uint32_t packedTerrainNormal45 = 0xffffffffu;
    std::uint32_t lightingMaterialIndex = 0xffffffffu;
    std::uint32_t terrainSurface01 = 0, terrainSurface23 = 0, terrainSurface45 = 0;
};
static_assert(sizeof(ImportedMeshVertex) == 76);
static_assert(sizeof(ImportedShadowVertex) == 36);
} // namespace odai::render
