#include "import/bethesda/morrowind_terrain_lod.h"

#include <cassert>
#include <limits>
#include <map>
#include <utility>

using namespace odai::importer::bethesda;

int main() {
    constexpr int size = kMorrowindLandGridSize;
    std::vector<float> heights(size * size);
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x) heights[y * size + x] = 2.f * x + 3.f * y;
    const auto original = heights;
    const MorrowindTerrainSurface surface{-7, -3, heights};
    std::size_t previousTriangles = 8193;
    for (int stride : {1, 2, 4, 8, 16, 32, 64}) {
        const auto mesh = reduceMorrowindTerrain(surface, stride);
        assert(!mesh.indices.empty());
        assert(mesh.indices.size() / 3 < previousTriangles);
        previousTriangles = mesh.indices.size() / 3;
        assert(mesh.maxHeightError < .001f);
        std::map<std::pair<unsigned, unsigned>, int> edges;
        int twiceArea = 0;
        for (std::size_t i = 0; i < mesh.indices.size(); i += 3) {
            unsigned posts[3];
            for (int j = 0; j < 3; ++j) posts[j] = mesh.sourcePosts.at(mesh.indices[i + j]);
            const int ax = posts[0] % size, ay = posts[0] / size;
            const int bx = posts[1] % size, by = posts[1] / size;
            const int cx = posts[2] % size, cy = posts[2] / size;
            const int area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
            assert(area > 0); // Uniform upward winding, no degenerate triangles.
            twiceArea += area;
            for (int j = 0; j < 3; ++j) {
                const auto a = posts[j], b = posts[(j + 1) % 3];
                ++edges[{std::min(a, b), std::max(a, b)}];
            }
        }
        assert(twiceArea == 2 * 64 * 64);
        int boundaryEdges = 0;
        for (const auto& [edge, count] : edges) {
            if (count == 2) continue;
            assert(count == 1);
            const auto [a, b] = edge;
            const bool horizontal = a / size == b / size &&
                (a / size == 0 || a / size == 64) && b - a == 1;
            const bool vertical = a % size == b % size &&
                (a % size == 0 || a % size == 64) && b - a == size;
            assert(horizontal || vertical); // No interior holes or T junctions.
            ++boundaryEdges;
        }
        assert(boundaryEdges == 256); // Identical edge segmentation at every LOD.
        assert(mesh.sourcePosts == reduceMorrowindTerrain(surface, stride).sourcePosts);
        assert(mesh.indices == reduceMorrowindTerrain(surface, stride).indices);
    }
    assert(heights == original);
    // A narrow peak discarded at coarse detail must contribute to error.
    heights[17 * size + 17] += 100;
    assert(reduceMorrowindTerrain(surface, 8).maxHeightError >= 99.99f);
    assert(reduceMorrowindTerrain(surface, 1).maxHeightError == 0);
    const auto hierarchy = buildMorrowindTerrainLodHierarchy(surface);
    assert(hierarchy.valid());
    for (int level = 0; level < 7; ++level) {
        const auto direct = reduceMorrowindTerrain(surface, 1 << level);
        assert(hierarchy.levels[level].indices == direct.indices);
        assert(hierarchy.levels[level].maxHeightError == direct.maxHeightError);
    }
    const int nearLevel = selectMorrowindTerrainLod(hierarchy, 1, 1000, 1);
    assert(nearLevel >= 0 && nearLevel < 6);
    assert(hierarchy.levels[nearLevel].maxHeightError * 1000 <= 1);
    assert(selectMorrowindTerrainLod(hierarchy, 1000000, 1000, 1) == 6);
    // Isolate policy thresholds from the geometry fixture. A previous coarse
    // level is retained within the hard limit, but newly coarsening requires
    // headroom. Crossing the hard limit immediately refines.
    auto policy = hierarchy;
    for (int level = 0; level < 7; ++level)
        policy.levels[level].maxHeightError = static_cast<float>(level);
    assert(selectMorrowindTerrainLod(policy, 6, 1, 1) == 6);
    assert(selectMorrowindTerrainLod(policy, 6, 1, 1, 5) == 5);
    assert(selectMorrowindTerrainLod(policy, 7.5f, 1, 1, 5) == 6);
    assert(selectMorrowindTerrainLod(policy, 5.9f, 1, 1, 6) == 5);
    policy.levels[5].maxHeightError = 100;
    assert(selectMorrowindTerrainLod(policy, 6, 1, 1) == 6);
    assert(selectMorrowindTerrainLod(policy, 0, 1, 1) == 0);
    assert(selectMorrowindTerrainLod(policy, 1, 1, 1, -1, 0) == 0);
    assert(selectMorrowindTerrainLod(policy, 1, std::numeric_limits<float>::infinity(), 1) == 0);
    assert(selectMorrowindTerrainLod(buildMorrowindTerrainLodHierarchy({}), 1, 1, 1) == -1);
    // Neighbor placement, including negative coordinates, uses unchanged posts.
    std::vector<float> neighborHeights(size * size);
    for (int y = 0; y < size; ++y) neighborHeights[y * size] = heights[y * size + 64];
    const MorrowindTerrainSurface neighbor{-6, -3, neighborHeights};
    for (int y = 0; y < size; ++y) {
        const auto a = surface.post(y, 64), b = neighbor.post(y, 0);
        assert(a.x == b.x && a.y == b.y && a.z == b.z);
    }
    for (int stride : {0, -1, 3, 128}) assert(reduceMorrowindTerrain(surface, stride).indices.empty());
    assert(reduceMorrowindTerrain({}, 4).indices.empty());
    heights[0] = std::numeric_limits<float>::quiet_NaN();
    assert(reduceMorrowindTerrain(surface, 4).indices.empty());
}
