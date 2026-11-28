#pragma once

#include <filesystem>
#include <string>
#include "import/bethesda/asset_source.h"
#include "import/bethesda/plugin_load_order.h"

// Strict, manifest-scoped production parsing audit. Writes evidence even when
// assets fail; false and a diagnostic mean the audit cannot be certified.
bool writeSceneAssetAudit(
    const odai::importer::bethesda::FalloutAssetSource& assets,
    const odai::importer::bethesda::FalloutLoadOrder& order,
    const std::filesystem::path& scopePath,
    const std::filesystem::path& output, std::string& error);

// Audits every winning NIF in the indexed profile, including unplaced assets.
bool writeMeshAssetAudit(
    const odai::importer::bethesda::FalloutAssetSource& assets,
    const std::filesystem::path& output, std::string& error);
