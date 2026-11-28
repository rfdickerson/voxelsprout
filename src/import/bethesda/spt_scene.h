#pragma once

#include <cstdint>
#include <array>
#include <string>
#include <string_view>
#include <vector>

#include "import/bethesda/nif_scene.h"

namespace odai::importer::bethesda {

// Renderer-independent subset of an Oblivion SpeedTree source. Retail SPT 2
// stores a tagged procedural description rather than triangles; the importer
// checks the header and scans texture strings; it does NOT decode or validate
// the complete tagged grammar or authored branch/leaf geometry.
struct SptPreviewBranch {
    std::array<float,3> start, end;
    float radius;
    std::size_t sourceLevelOffset;
    std::array<std::array<float,3>,5> path{};
    std::array<float,5> radii{};
};
struct SptPreviewLeaf {
    std::array<float,3> center;
    float width, height;
    std::size_t sourceMapOffset;
    std::array<float,3> tangent{0,0,1};
    float twigSpread = 0.f;
    std::size_t sourceLeafLevelOffset = 0;
};
struct OblivionSptTree {
    std::vector<SptPreviewLeaf> previewLeaves;
    std::vector<SptPreviewBranch> previewBranches; // Explicit experimental generator only.
    std::string sourcePath;
    std::string barkTexturePath;
    std::string leafTexturePath;
    std::string billboardTexturePath;
    std::uint32_t seed = 0u;
    float billboardWidth = 0.0f;
    float billboardHeight = 0.0f;
    float wind[8] = {};
    std::uint32_t taggedSectionCount = 0u;
    std::uint32_t splineTokenCount = 0u;
};

bool parseOblivionSpt(
    const std::vector<std::uint8_t>& bytes,
    std::string_view sourcePath,
    std::string_view leafTexturePath,
    std::uint32_t seed,
    float billboardWidth,
    float billboardHeight,
    const float wind[8],
    OblivionSptTree& outTree,
    std::string& outError);

// Opt-in diagnostic reconstruction, not original SpeedTree generation.
// Rejects unsupported source structure; keeps decoded level provenance.
bool prepareOblivionSptPreview(const std::vector<std::uint8_t>& bytes,
    OblivionSptTree& tree, std::string& error);

// Explicit intermediate billboard preview; does not parse/generate SPT geometry.
// Uses the whole per-species texture, BNAM dimensions and a base-centred Z-up
// crossed-card convention. Invalid/absent metadata is an error, not a default.
bool buildOblivionTreeBillboard(std::string_view sourcePath, float width, float height,
    NifModel& outModel, std::string& outError);

// Produces deterministic vegetation LOD geometry in Bethesda model space
// (Z-up). Near geometry is an approximate cylinder and seeded leaf-card crown,
// NOT the authored SpeedTree geometry. Missing bark uses the complete retail
// billboard instead of displaying a crown without a trunk; medium/far LODs
// always use that billboard. Full SpeedTree reconstruction remains unsupported.
// Collision is intentionally absent: presentation must not invent gameplay
// collision.
bool buildOblivionSptModel(
    const OblivionSptTree& tree, NifModel& outModel, std::string& outError);

} // namespace odai::importer::bethesda
