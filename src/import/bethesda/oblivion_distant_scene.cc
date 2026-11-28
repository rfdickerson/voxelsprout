#include "import/bethesda/oblivion_distant_scene.h"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace odai::importer::bethesda {

std::string oblivionDistantModelPath(std::string_view modelPath) {
  std::string path(modelPath);
  for (auto &c : path)
    c = c == '/' ? '\\' : char(std::tolower(static_cast<unsigned char>(c)));
  if (!path.ends_with(".nif"))
    return {};
  if (!path.ends_with("_far.nif"))
    path.insert(path.size() - 4, "_far");
  return path;
}

bool selectOblivionDistantReference(const FalloutPlacedReference &ref,
                                    const FalloutWorldTables &tables,
                                    const FalloutCellIndex &index,
                                    const OblivionDistantRequest &request) {
  if (ref.isDeleted || (ref.recordFlags & 0x20u) || !std::isfinite(ref.scale) ||
      ref.scale <= 0 || ref.scale > 100)
    return false;
  for (int axis = 0; axis < 3; ++axis)
    if (!std::isfinite(ref.position[axis]) ||
        !std::isfinite(ref.rotationRadians[axis]))
      return false;
  if (ref.hasEnableParent ? !initialReferenceEnabled(index, ref.formId)
                          : (ref.recordFlags & 0x800u) != 0)
    return false;
  const auto type = tables.staticRecordTypes.find(ref.baseFormId);
  if (type == tables.staticRecordTypes.end())
    return false;
  const bool tree =
      type->second == "TREE" && tables.treesByFormId.contains(ref.baseFormId);
  // TES4's placed-reference VWD flag, not the later STAT LOD flag policy.
  if (!tree && (type->second != "STAT" || (ref.recordFlags & 0x8000u) == 0))
    return false;
  const double x = std::floor(double(ref.position[0]) / kExteriorCellSize);
  const double y = std::floor(double(ref.position[1]) / kExteriorCellSize);
  const int radius = tree ? request.treeRadius : request.objectRadius;
  if (std::abs(x - request.cellX) > radius ||
      std::abs(y - request.cellY) > radius)
    return false;
  // Only bounded coordinates reach the integer conversion.
  if (x < INT32_MIN || x > INT32_MAX || y < INT32_MIN || y > INT32_MAX)
    return false;
  return !request.detailedCells.contains(
      {static_cast<std::int32_t>(x), static_cast<std::int32_t>(y)});
}

void batchOblivionDistantDraws(ImportedScene &scene) {
  const auto flags =
      [&](const ImportedScenePackedDraw &draw) -> std::optional<std::uint32_t> {
    if (draw.firstIndex >= scene.packedIndices.size())
      return {};
    const auto vertex = scene.packedIndices[draw.firstIndex];
    if (vertex >= scene.packedVertices.size())
      return {};
    return scene.packedVertices[vertex].flags;
  };
  std::vector<ImportedScenePackedDraw> draws;
  draws.reserve(scene.packedDraws.size());
  for (auto &page : scene.pageRanges) {
    const auto first = page.firstDraw;
    const auto count = page.drawCount;
    page.firstDraw = static_cast<std::uint32_t>(draws.size());
    for (std::size_t i = first;
         i < std::min<std::size_t>(scene.packedDraws.size(),
                                   std::size_t(first) + count);
         ++i) {
      const auto &source = scene.packedDraws[i];
      if (draws.size() > page.firstDraw) {
        auto &previous = draws.back();
        // Blended surfaces and independently animated objects retain their
        // draws.
        const auto sourceFlags = flags(source);
        if (sourceFlags &&
            (*sourceFlags & kImportedSceneMaterialFlagAlphaBlend) == 0 &&
            sourceFlags == flags(previous) &&
            source.rigidAnimationIndex == 0xffffffffu &&
            previous.rigidAnimationIndex == source.rigidAnimationIndex &&
            previous.alphaThreshold == source.alphaThreshold &&
            std::equal(std::begin(previous.reserved),
                       std::end(previous.reserved),
                       std::begin(source.reserved)) &&
            std::uint64_t(previous.firstIndex) + previous.indexCount ==
                source.firstIndex) {
          previous.indexCount += source.indexCount;
          continue;
        }
      }
      draws.push_back(source);
    }
    page.drawCount = static_cast<std::uint32_t>(draws.size()) - page.firstDraw;
  }
  if (!scene.pageRanges.empty())
    scene.packedDraws = std::move(draws);
}

bool buildOblivionDistantScene(
    const FalloutAssetSource &assets, const FalloutWorldTables &tables,
    const FalloutCellIndex &index, const FalloutLoadOrder *order,
    const std::filesystem::path &plugin, const OblivionDistantRequest &request,
    ImportedScene &scene, OblivionDistantStats &stats, std::string &error) {
  scene = {};
  stats = {};
  error.clear();
  if (tables.morrowind || tables.skyrim || request.treeRadius < 0 ||
      request.treeRadius > 32 || request.objectRadius < 0 ||
      request.objectRadius > 32) {
    error = "Oblivion distant scene requires TES4 and radii within 0..32 cells";
    return false;
  }
  // Small presentation table: prevents lights, particles, grass and gameplay
  // geometry from entering the far scene. Base records retain resolved IDs.
  FalloutWorldTables distant;
  distant.oblivionTreeBillboardPreview = true;
  distant.staticEditorIds = tables.staticEditorIds;
  distant.staticRecordTypes = tables.staticRecordTypes;
  distant.treesByFormId = tables.treesByFormId;
  distant.pluginFileNamesByRegularSlot = tables.pluginFileNamesByRegularSlot;
  std::unordered_set<std::uint32_t> checkedModels;
  std::unordered_set<std::uint32_t> emittedReferences;
  const auto paths = assets.virtualPaths();
  const std::unordered_set<std::string> available(paths.begin(), paths.end());
  CellSceneBuilder builder(assets, distant);
  builder.setMaxTextureSize(256);
  EsmReader reader;
  if (!order && !reader.open(plugin)) {
    error = reader.lastError();
    return false;
  }
  const auto radius = std::max(request.treeRadius, request.objectRadius);
  for (const auto &entry : index.cells) {
    if (entry.isInterior || entry.worldspaceFormId != request.worldspace)
      continue;
    if (entry.hasGridCoords &&
        (std::abs(std::int64_t(entry.gridX) - request.cellX) > radius ||
         std::abs(std::int64_t(entry.gridZ) - request.cellY) > radius ||
         request.detailedCells.contains({entry.gridX, entry.gridZ})))
      continue;
    if (!entry.hasGridCoords && request.persistentDetailed)
      continue;
    FalloutCellRecord cell;
    std::string extractionError;
    if (!(order ? extractFalloutCellMerged(index, *order, entry, cell,
                                           extractionError)
                : extractFalloutCellAt(reader, entry, cell, extractionError))) {
      error += extractionError;
      return false;
    }
    ++stats.cells;
    std::erase_if(cell.references, [&](auto &ref) {
      // The merged index assigns moved references to their winning cell.
      const auto owner = index.cellIndexByReferenceFormId.find(ref.formId);
      if (owner != index.cellIndexByReferenceFormId.end() &&
          (owner->second >= index.cells.size() ||
           &index.cells[owner->second] != &entry))
        return true;
      if (!selectOblivionDistantReference(ref, tables, index, request))
        return true;
      if (checkedModels.insert(ref.baseFormId).second) {
        const auto source = tables.staticModelPaths.find(ref.baseFormId);
        if (source != tables.staticModelPaths.end()) {
          const bool tree = tables.treesByFormId.contains(ref.baseFormId);
          const auto path =
              tree ? source->second : oblivionDistantModelPath(source->second);
          std::string canonical = path;
          for (auto &c : canonical)
            c = c == '/' ? '\\'
                         : char(std::tolower(static_cast<unsigned char>(c)));
          if (tree || available.contains(canonical.starts_with("meshes\\")
                                             ? canonical
                                             : "meshes\\" + canonical))
            distant.staticModelPaths.emplace(ref.baseFormId, path);
          else {
            ++stats.missingModels;
            error += "missing authored far mesh: " + path + "; ";
          }
        }
      }
      if (!distant.staticModelPaths.contains(ref.baseFormId) ||
          emittedReferences.contains(ref.formId))
        return true;
      if (emittedReferences.size() >= 100000) {
        if (stats.referencesOverBudget++ == 0)
          error += "distant scenery exceeds 100000-reference budget; ";
        return true;
      }
      emittedReferences.insert(ref.formId);
      if (ref.hasEnableParent)
        ref.recordFlags &= ~0x800u;
      if (tables.treesByFormId.contains(ref.baseFormId))
        ++stats.trees;
      else
        ++stats.objects;
      return false;
    });
    cell.land.reset();
    cell.navMeshes.clear();
    builder.addCellStatics(cell);
  }
  // Trees use the renderer's existing distant-tree material policy. The near
  // mesh path and its wind/LOD remain unchanged.
  auto &pending = builder.scene();
  for (const auto &instance : pending.instances) {
    auto path = instance.modelPath;
    std::transform(path.begin(), path.end(), path.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    if (path.ends_with(".spt") && instance.meshIndex < pending.meshes.size())
      for (auto &part : pending.meshes[instance.meshIndex].parts)
        part.vegetationReserved[0] |= kImportedSceneMeshPartTreeLod;
  }
  builder.finish(scene);
  stats.conversion = builder.stats();
  scene.sourceTag =
      "oblivion_distant_objects:" + std::to_string(request.worldspace);
  scene.collisionTriangles.clear();
  batchOblivionDistantDraws(scene);
  stats.triangles = scene.packedIndices.size() / 3;
  stats.draws = scene.packedDraws.size();
  return true;
}
} // namespace odai::importer::bethesda
