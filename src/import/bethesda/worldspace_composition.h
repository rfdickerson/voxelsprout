#pragma once

#include <algorithm>
#include <cmath>
#include <iterator>
#include <unordered_set>
#include "import/bethesda/fallout_records.h"

namespace odai::importer::bethesda {

// Only city-to-parent exterior gates disappear. Interior doors and ordinary
// same-worldspace teleports retain their authored geometry and destinations.
inline bool isComposedCityGate(const FalloutPlacedReference& reference,
                              const FalloutCellIndexEntry& source,
                              const FalloutCellIndexEntry& destination,
                              std::uint32_t parentWorldspace) {
    return reference.hasTeleport && !source.isInterior && !destination.isInterior &&
        source.worldspaceFormId != parentWorldspace &&
        destination.worldspaceFormId == parentWorldspace;
}

// Only exact authored placements are duplicates. Different nearby clutter and
// independently scaled architecture must survive composition.
inline bool sameWorldspacePlacement(const FalloutPlacedReference& a,
                                    const FalloutPlacedReference& b) {
    if (a.baseFormId != b.baseFormId || !std::isfinite(a.scale) || !std::isfinite(b.scale) ||
        std::abs(a.scale - b.scale) > 0.001f) return false;
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(a.position[axis]) || !std::isfinite(b.position[axis]) ||
            !std::isfinite(a.rotationRadians[axis]) || !std::isfinite(b.rotationRadians[axis]) ||
            std::abs(a.position[axis] - b.position[axis]) > 0.01f ||
            std::abs(std::remainder(a.rotationRadians[axis] - b.rotationRadians[axis],
                                   6.28318530718f)) > 0.001f) return false;
    }
    return true;
}

inline void filterComposedWorldspaceReferences(
    FalloutCellRecord& record, const std::unordered_set<std::uint32_t>& suppressed) {
    std::erase_if(record.references, [&](const auto& ref) { return suppressed.contains(ref.formId); });
}

// Cell identities stay in the source index. This temporary record is a single
// residency/publication unit, using child-authored LAND over the parent LAND.
inline void appendComposedWorldspaceCell(FalloutCellRecord& parent, FalloutCellRecord child) {
    parent.references.insert(parent.references.end(),
        std::make_move_iterator(child.references.begin()), std::make_move_iterator(child.references.end()));
    parent.navMeshes.insert(parent.navMeshes.end(),
        std::make_move_iterator(child.navMeshes.begin()), std::make_move_iterator(child.navMeshes.end()));
    if (child.land) parent.land = std::move(child.land);
    if (child.hasWater) {
        parent.hasWater = true;
        parent.waterHeight = child.waterHeight;
        parent.waterFormId = child.waterFormId;
    }
}

} // namespace odai::importer::bethesda
