#pragma once
#include "render/imported_gi_occupancy.h"
#include "render/imported_vertex_stream.h"
#include <cstring>
#include <cmath>
#include <limits>
#include <span>

namespace odai::render {
struct ImportedDrawBounds {
    float min[3] = {
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max()
    };
    float max[3] = {
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest()
    };
    bool valid = false;
};

// Packed tree parts are emitted contiguously per placed instance. Aggregate
// all LODs once at upload, not per frame. Keep actual shape bounds for culling.
// Contiguous runs also prevent 16-bit group reuse from joining distant trees.
inline std::vector<ImportedDrawBounds> importedVegetationLodBounds(
    std::span<const importer::ImportedScenePackedDraw> draws,
    std::span<const ImportedDrawBounds> shapeBounds) {
    std::vector<ImportedDrawBounds> result(draws.size());
    if (shapeBounds.size() != draws.size()) return result;
    for (std::size_t begin = 0; begin < draws.size();) {
        if (!(draws[begin].reserved[0] & importer::kImportedSceneVegetationDraw)) {
            ++begin;
            continue;
        }
        std::size_t end = begin;
        ImportedDrawBounds bounds;
        while (end < draws.size() &&
               (draws[end].reserved[0] & importer::kImportedSceneVegetationDraw) &&
               draws[end].reserved[1] == draws[begin].reserved[1] &&
               draws[end].reserved[2] == draws[begin].reserved[2]) {
            const auto& part = shapeBounds[end++];
            if (!part.valid) continue;
            bounds.valid = true;
            for (int axis = 0; axis < 3; ++axis) {
                bounds.min[axis] = std::min(bounds.min[axis], part.min[axis]);
                bounds.max[axis] = std::max(bounds.max[axis], part.max[axis]);
            }
        }
        for (auto i = begin; i < end; ++i) result[i] = bounds;
        begin = end;
    }
    return result;
}

inline ImportedDrawBounds computeImportedDrawBounds(
    const std::vector<odai::importer::ImportedScenePackedVertex>& vertices,
    const std::vector<std::uint32_t>& indices,
    std::span<const odai::importer::ImportedScenePackedDraw> draws
) {
    ImportedDrawBounds bounds{};
    for (const odai::importer::ImportedScenePackedDraw& draw : draws) {
        const std::size_t indexEnd = static_cast<std::size_t>(draw.firstIndex) + static_cast<std::size_t>(draw.indexCount);
        if (draw.indexCount == 0 || indexEnd > indices.size()) {
            continue;
        }
        for (std::size_t i = draw.firstIndex; i < indexEnd; ++i) {
            const std::uint32_t vertexIndex = indices[i];
            if (vertexIndex >= vertices.size()) {
                continue;
            }
            bounds.valid = true;
            for (unsigned axis = 0; axis < 3; ++axis) {
                bounds.min[axis] = std::min(bounds.min[axis], vertices[vertexIndex].position[axis]);
                bounds.max[axis] = std::max(bounds.max[axis], vertices[vertexIndex].position[axis]);
            }
        }
    }
    return bounds;
}

// Shape bounds remain transient: packed scene/cache layouts are unchanged.
// Malformed geometry or shader-deformed foliage disables shape rejection.
// Rest-pose bounds may be requested for LOD sizing only, never for rejection.
inline ImportedDrawBounds computeImportedShapeBounds(
    const importer::ImportedScene& scene, const importer::ImportedScenePackedDraw& draw,
    bool restPoseForLod = false) {
    ImportedDrawBounds bounds{};
    const std::size_t end = static_cast<std::size_t>(draw.firstIndex) + draw.indexCount;
    if (draw.indexCount == 0 || end > scene.packedIndices.size()) return bounds;
    for (std::size_t i = draw.firstIndex; i < end; ++i) {
        const auto index = scene.packedIndices[i];
        if (index >= scene.packedVertices.size()) return ImportedDrawBounds{};
        if (!restPoseForLod && (scene.packedVertices[index].flags &
             (importer::kImportedSceneMaterialFlagFoliageWind |
              importer::kImportedSceneMaterialFlagGrass)) != 0u) return ImportedDrawBounds{};
        const auto& position = scene.packedVertices[index].position;
        for (unsigned axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(position[axis])) return ImportedDrawBounds{};
            bounds.min[axis] = std::min(bounds.min[axis], position[axis]);
            bounds.max[axis] = std::max(bounds.max[axis], position[axis]);
        }
    }
    bounds.valid = true;
    return bounds;
}

// Transient worker product; no device state or serialized layout. Publication
// consumes the triangle storage and assigns the current resident chunk identity.
struct PreparedImportedSceneGeometry {
    ImportedDrawBounds terrainBounds, staticBounds;
    std::vector<ImportedDrawBounds> drawBounds;
    std::vector<ImportedMeshVertex> vertices;
    std::vector<ImportedShadowVertex> shadowVertices;
    std::vector<ImportedGiTriangle> triangles;
};
inline PreparedImportedSceneGeometry prepareImportedSceneGeometry(const importer::ImportedScene& scene, bool interior, bool includeGi = true, bool includeVertices = true) {
    PreparedImportedSceneGeometry out;
    out.drawBounds.reserve(scene.packedDraws.size());
    for (const auto& draw : scene.packedDraws)
        out.drawBounds.push_back(computeImportedShapeBounds(scene, draw));
    if (includeVertices) {
        out.vertices.resize(scene.packedVertices.size());
        out.shadowVertices.resize(scene.packedVertices.size());
        for (std::size_t i = 0; i < scene.packedVertices.size(); ++i) {
            const auto& source = scene.packedVertices[i];
            auto& vertex = out.vertices[i];
            std::memcpy(vertex.position, source.position, sizeof(vertex.position));
            std::memcpy(vertex.uv, source.uv, sizeof(vertex.uv));
            vertex.packedNormal = scene.vertexEncodings.size() == scene.packedVertices.size()
                ? scene.vertexEncodings[i].normal : importer::packImportedVertexNormal(source.normal);
            vertex.packedColor = scene.vertexEncodings.size() == scene.packedVertices.size()
                ? scene.vertexEncodings[i].color : importer::packImportedVertexColor(source.color, source.colorAlpha);
            vertex.flags = source.flags;
            vertex.layerWeights = source.layerWeights;
            auto& shadow = out.shadowVertices[i];
            std::memcpy(shadow.position, source.position, sizeof(shadow.position));
            std::memcpy(shadow.uv, source.uv, sizeof(shadow.uv));
            shadow.flags = source.flags;
            shadow.layerWeights = source.layerWeights;
            // Texture/material slots stay invalid until acquired on the device's
            // owning thread. Worker preparation never reserves residency slots.
        }
    }
    const std::span<const importer::ImportedScenePackedDraw> allDraws(scene.packedDraws);
    const std::size_t terrainCount = interior
        ? 0u : std::min<std::size_t>(scene.sourceLandscapeCellCount, allDraws.size());
    out.terrainBounds = computeImportedDrawBounds(scene.packedVertices, scene.packedIndices, allDraws.first(terrainCount));
    out.staticBounds = computeImportedDrawBounds(scene.packedVertices, scene.packedIndices, allDraws.subspan(terrainCount));
    if (!includeGi) return out;
    std::vector<ImportedGiTriangle> triangles;
    // Bounded by the resident imported geometry; eviction removes these
    // triangles alongside its GPU draw ranges. Never silently truncate walls.
    const std::size_t kImportedGiTriangleLimit =
        scene.packedIndices.size() / 3u;
    triangles.reserve(
        std::min<std::size_t>(scene.packedIndices.size() / 3u, kImportedGiTriangleLimit));
    for (const odai::importer::ImportedScenePackedDraw& draw : allDraws) {
        const std::size_t indexEnd =
            static_cast<std::size_t>(draw.firstIndex) + static_cast<std::size_t>(draw.indexCount);
        if (draw.indexCount < 3u || indexEnd > scene.packedIndices.size()) {
            continue;
        }
        for (std::size_t indexOffset = draw.firstIndex; indexOffset + 2u < indexEnd; indexOffset += 3u) {
            const std::uint32_t i0 = scene.packedIndices[indexOffset + 0u];
            const std::uint32_t i1 = scene.packedIndices[indexOffset + 1u];
            const std::uint32_t i2 = scene.packedIndices[indexOffset + 2u];
            if (i0 >= scene.packedVertices.size() ||
                i1 >= scene.packedVertices.size() ||
                i2 >= scene.packedVertices.size()) {
                continue;
            }

            const odai::importer::ImportedScenePackedVertex& v0 = scene.packedVertices[i0];
            const odai::importer::ImportedScenePackedVertex& v1 = scene.packedVertices[i1];
            const odai::importer::ImportedScenePackedVertex& v2 = scene.packedVertices[i2];
            if (triangles.size() >= kImportedGiTriangleLimit) break;
            // Transparent effects must not become opaque GI blockers.
            if ((v0.flags & (odai::importer::kImportedSceneMaterialFlagAlphaBlend |
                             odai::importer::kImportedSceneMaterialFlagAlphaTest)) != 0u) continue;
            ImportedGiTriangle triangle{};
            // Chunk identity is assigned by the publication thread.
            std::memcpy(triangle.p0, v0.position, sizeof(triangle.p0));
            std::memcpy(triangle.p1, v1.position, sizeof(triangle.p1));
            std::memcpy(triangle.p2, v2.position, sizeof(triangle.p2));
            const std::array<float, 3> c0 = sampleImportedGiAlbedo(scene.textures, v0);
            const std::array<float, 3> c1 = sampleImportedGiAlbedo(scene.textures, v1);
            const std::array<float, 3> c2 = sampleImportedGiAlbedo(scene.textures, v2);
            triangle.albedo[0] = (c0[0] + c1[0] + c2[0]) * (1.0f / 3.0f);
            triangle.albedo[1] = (c0[1] + c1[1] + c2[1]) * (1.0f / 3.0f);
            triangle.albedo[2] = (c0[2] + c1[2] + c2[2]) * (1.0f / 3.0f);
            triangles.push_back(triangle);
            if (triangles.size() >= kImportedGiTriangleLimit) {
                break;
            }
        }
        if (triangles.size() >= kImportedGiTriangleLimit) {
            break;
        }
    }
    out.triangles = std::move(triangles);
    return out;
}
} // namespace odai::render
