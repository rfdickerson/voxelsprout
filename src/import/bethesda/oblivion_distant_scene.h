#pragma once

#include "import/bethesda/cell_builder.h"
#include "import/cell_residency_planner.h"
#include <unordered_set>

namespace odai::importer::bethesda {

// Presentation only. Coordinates and IDs are in the resolved plugin's space.
struct OblivionDistantRequest {
  std::uint32_t worldspace = 0;
  std::int32_t cellX = 0, cellY = 0;
  int treeRadius = 16, objectRadius = 32;
  bool persistentDetailed = false;
  std::unordered_set<CellCoord, CellCoordHash> detailedCells;
};
struct OblivionDistantStats {
  std::size_t cells = 0, trees = 0, objects = 0, missingModels = 0;
  std::size_t referencesOverBudget = 0, triangles = 0, draws = 0;
  CellBuildStats conversion;
};

// Independent of asset IO so near/far selection and enable-state rules can be
// exercised on synthetic resolved records. Does not modify source records.
bool selectOblivionDistantReference(const FalloutPlacedReference &reference,
                                    const FalloutWorldTables &tables,
                                    const FalloutCellIndex &index,
                                    const OblivionDistantRequest &request);
std::string oblivionDistantModelPath(std::string_view modelPath);

// Merges only compatible static draws within an existing spatial page; source
// instances remain intact as provenance. No collision or simulation is created.
void batchOblivionDistantDraws(ImportedScene &scene);

bool buildOblivionDistantScene(
    const FalloutAssetSource &assets, const FalloutWorldTables &tables,
    const FalloutCellIndex &index, const FalloutLoadOrder *order,
    const std::filesystem::path &plugin, const OblivionDistantRequest &request,
    ImportedScene &scene, OblivionDistantStats &stats, std::string &error);

} // namespace odai::importer::bethesda
