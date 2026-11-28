#pragma once

#include "import/bethesda/morrowind_terrain.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace odai::importer::bethesda {

// Geometry-only worker input/output. Source post indices retain access to LAND
// normals, colors and material coordinates without resolving any assets here.
// Every outer edge retains all 65 posts, including at mixed levels and beside
// near terrain. This requires agreeing source heights on adjacent winning LAND;
// reconciling inconsistent authored edges is the caller's responsibility.
struct MorrowindTerrainLod {
    std::vector<std::uint32_t> sourcePosts;
    std::vector<std::uint32_t> indices;
    float maxHeightError = 0;
};

struct MorrowindTerrainLodHierarchy {
    // Finest to coarsest. Each level retains the same source perimeter.
    std::array<MorrowindTerrainLod, 7> levels;
    [[nodiscard]] bool valid() const { return !levels[0].indices.empty(); }
};

// A cell is never merged with missing LAND. Invalid input returns an empty
// result, distinct from a successfully reduced flat cell. Supported strides
// divide the 64-quad cell and are powers of two, from 1 through 64.
[[nodiscard]] inline MorrowindTerrainLod reduceMorrowindTerrain(
    const MorrowindTerrainSurface& surface, int stride) {
    MorrowindTerrainLod out;
    constexpr int size = kMorrowindLandGridSize;
    constexpr int extent = size - 1;
    if (!surface.valid() || stride < 1 || stride > extent ||
        (stride & (stride - 1)) != 0) return out;
    std::array<int, size * size> remap;
    remap.fill(-1);
    const auto vertex = [&](int x, int y) {
        const int post = y * size + x;
        if (remap[post] < 0) {
            remap[post] = static_cast<int>(out.sourcePosts.size());
            out.sourcePosts.push_back(static_cast<std::uint32_t>(post));
        }
        return static_cast<std::uint32_t>(remap[post]);
    };
    const auto triangle = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
        out.indices.insert(out.indices.end(), {a, b, c});
        // Bound vertical deviation at every original height post covered by
        // this triangle. No source mutation: collision retains original LAND.
        const auto pa = out.sourcePosts[a], pb = out.sourcePosts[b], pc = out.sourcePosts[c];
        const int ax = pa % size, ay = pa / size;
        const int bx = pb % size, by = pb / size;
        const int cx = pc % size, cy = pc / size;
        const float determinant = static_cast<float>((by - cy) * (ax - cx) + (cx - bx) * (ay - cy));
        for (int y = std::min({ay, by, cy}); y <= std::max({ay, by, cy}); ++y) {
            for (int x = std::min({ax, bx, cx}); x <= std::max({ax, bx, cx}); ++x) {
                const float u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / determinant;
                const float v = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / determinant;
                const float w = 1 - u - v;
                if (u < 0 || v < 0 || w < 0) continue;
                const float height = u * surface.heights[pa] + v * surface.heights[pb] + w * surface.heights[pc];
                out.maxHeightError = std::max(out.maxHeightError,
                    std::abs(height - surface.heights[y * size + x]));
            }
        }
    };
    for (int y = 0; y < extent; y += stride) {
        for (int x = 0; x < extent; x += stride) {
            if (stride == 1) {
                triangle(vertex(x, y), vertex(x + 1, y), vertex(x + 1, y + 1));
                triangle(vertex(x, y), vertex(x + 1, y + 1), vertex(x, y + 1));
                continue;
            }
            // Counterclockwise in engine X/Z coordinates (source Y is -Z).
            // Split only perimeter edges; interior edges share coarse corners.
            std::vector<std::uint32_t> ring;
            const int topStep = y == 0 ? 1 : stride;
            const int rightStep = x + stride == extent ? 1 : stride;
            const int bottomStep = y + stride == extent ? 1 : stride;
            const int leftStep = x == 0 ? 1 : stride;
            for (int dx = 0; dx < stride; dx += topStep) ring.push_back(vertex(x + dx, y));
            for (int dy = 0; dy < stride; dy += rightStep) ring.push_back(vertex(x + stride, y + dy));
            for (int dx = stride; dx > 0; dx -= bottomStep) ring.push_back(vertex(x + dx, y + stride));
            for (int dy = stride; dy > 0; dy -= leftStep) ring.push_back(vertex(x, y + dy));
            const auto center = vertex(x + stride / 2, y + stride / 2);
            for (std::size_t i = 0; i < ring.size(); ++i)
                triangle(center, ring[i], ring[(i + 1) % ring.size()]);
        }
    }
    return out;
}

[[nodiscard]] inline MorrowindTerrainLodHierarchy buildMorrowindTerrainLodHierarchy(
    const MorrowindTerrainSurface& surface) {
    MorrowindTerrainLodHierarchy out;
    if (!surface.valid()) return out;
    for (int level = 0; level < 7; ++level)
        out.levels[level] = reduceMorrowindTerrain(surface, 1 << level);
    return out;
}

// Pure selection policy for worker-prepared geometry. The caller supplies a
// positive conservative lower bound on camera-space depth over the tile's
// source and reduced surfaces; tiles crossing the near plane use level zero.
// focalPixels = viewportHeight / (2 * tan(verticalFov / 2)). The error metric
// is height error * focalPixels / depth. It is a projected-error estimate;
// perspective depth changes under camera pitch and silhouette/material error
// require runtime validation before treating it as a screen-space bound.
// Coarsening needs headroom; refinement always obeys the hard pixel limit.
// No distance, residency, I/O, or collision state is changed here.
[[nodiscard]] inline int selectMorrowindTerrainLod(
    const MorrowindTerrainLodHierarchy& hierarchy, float minimumDepth,
    float focalPixels, float maximumErrorPixels, int previousLevel = -1,
    float coarsenRatio = .8f) {
    if (!hierarchy.valid()) return -1;
    if (!std::isfinite(minimumDepth) || minimumDepth <= 0 ||
        !std::isfinite(focalPixels) || focalPixels <= 0 ||
        !std::isfinite(maximumErrorPixels) || maximumErrorPixels <= 0 ||
        !std::isfinite(coarsenRatio) || coarsenRatio <= 0 || coarsenRatio > 1)
        return 0;
    const auto fits = [&](int level, float limit) {
        return static_cast<double>(hierarchy.levels[level].maxHeightError) *
            focalPixels / minimumDepth <= limit;
    };
    const bool hasPrevious = previousLevel >= 0 && previousLevel < 7;
    // Error need not be monotonic between different triangulations. Test each
    // candidate rather than stopping at the first rejected level.
    for (int level = 6; level >= 0; --level) {
        const float limit = hasPrevious && level > previousLevel
            ? maximumErrorPixels * coarsenRatio : maximumErrorPixels;
        if (fits(level, limit)) return level;
    }
    return 0;
}

} // namespace odai::importer::bethesda
