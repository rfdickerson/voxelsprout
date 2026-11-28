#include "tools/scene_asset_audit.h"
#include "import/dds.h"
#include "import/bethesda/cell_builder.h"
#include "import/bethesda/content_record_index.h"
#include "import/bethesda/nif_scene.h"
#include "import/bethesda/spt_scene.h"
#include "import/bethesda/weather_records.h"
#include <algorithm>
#include <cmath>
#include <bit>
#include <cctype>
#include <stdexcept>
#include <fstream>
#include <map>
#include <set>
#include <nlohmann/json.hpp>

namespace {
using nlohmann::json;
using namespace odai::importer;
using namespace odai::importer::bethesda;
std::string canonical(std::string path) {
    for (char& c : path) c = c == '/' ? '\\' : char(std::tolower(static_cast<unsigned char>(c)));
    return path;
}
void keys(const json& value, std::initializer_list<const char*> allowed) {
    if (!value.is_object()) throw std::runtime_error("scope entry must be an object");
    for (auto it = value.begin(); it != value.end(); ++it) {
        if (std::none_of(allowed.begin(), allowed.end(), [&](const char* k) { return it.key() == k; }))
            throw std::runtime_error("unknown scope field: " + it.key());
    }
}
bool finite(const std::vector<float>& values) {
    return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}
std::uint64_t uvFingerprint(const std::vector<float>& values) {
    std::uint64_t hash = 14695981039346656037ull;
    for (float value : values) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        for (unsigned shift = 0; shift < 32; shift += 8) {
            hash ^= (bits >> shift) & 255u; hash *= 1099511628211ull;
        }
    }
    return hash;
}

}

bool writeSceneAssetAudit(const FalloutAssetSource& assets, const FalloutLoadOrder& order,
                         const std::filesystem::path& scopePath,
                         const std::filesystem::path& output, std::string& error) {
    try {
        if (output.extension() != ".json") throw std::runtime_error("audit output must end in .json");
        std::ifstream input(scopePath);
        json scope;
        input >> scope;
        keys(scope, {"version", "regions", "interior_prefixes", "extra_assets"});
        if (scope.at("version") != 1 || !scope.at("regions").is_array() || scope["regions"].empty())
            throw std::runtime_error("scope requires version 1 and nonempty regions");
        for (const auto& region : scope["regions"]) {
            keys(region, {"worldspace", "grid"});
            if (!region.at("worldspace").is_string() || region["worldspace"].get<std::string>().empty())
                throw std::runtime_error("region worldspace must be nonempty");
            if (region.contains("grid")) {
                const auto& g = region["grid"];
                if (!g.is_array() || g.size() != 4 ||
                    !std::all_of(g.begin(), g.end(), [](const json& v) { return v.is_number_integer(); }) ||
                    g[0].get<int>() > g[1].get<int>() || g[2].get<int>() > g[3].get<int>())
                    throw std::runtime_error("grid must be [minX,maxX,minY,maxY]");
            }
        }
        for (const char* field : {"interior_prefixes", "extra_assets"}) {
            if (scope.contains(field) && (!scope[field].is_array() ||
                !std::all_of(scope[field].begin(), scope[field].end(), [](const json& v) {
                    return v.is_string() && !v.get<std::string>().empty(); })))
                throw std::runtime_error(std::string(field) + " must contain nonempty strings");
        }

        ContentRecordIndex records;
        FalloutWorldTables tables;
        FalloutCellIndex index;
        FalloutWeatherTables weather;
        if (!records.build(order, error) || !buildFalloutWorldTables(order, tables, error) ||
            !buildFalloutCellIndex(order, index, error) || !buildFalloutWeatherTables(order, weather, error))
            return false;
        json report{{"version", 1}, {"scope", scope}, {"loadOrderFingerprint", order.fingerprint()},
                    {"assetLayerFingerprint", assets.modFingerprint()}, {"plugins", json::array()},
                    {"cells", json::array()}, {"assets", json::array()}, {"issues", json::array()},
                    {"exclusions", json::array()}, {"archiveWarnings", assets.warnings()},
                    {"limitations", {"CPU parsing and scene assembly, not GPU/visual certification",
                        "Actors, scripts, quest simulation and full distant LOD are outside this static scene audit",
                        "SPT uses the production billboard fallback; parsing is not full SpeedTree fidelity"}}};
        for (const auto& plugin : order.entries()) report["plugins"].push_back(
            {{"name", plugin.header.fileName}, {"format", static_cast<int>(plugin.header.format)}});
        const auto issue = [&](std::string kind, std::string identity, std::string diagnostic) {
            report["issues"].push_back({{"kind", kind}, {"identity", identity}, {"diagnostic", diagnostic}});
        };
        for (const auto& warning : assets.warnings()) issue("archive", "asset source", warning);
        struct Dependency { std::set<std::string> parents; std::uint32_t treeBase = 0; };
        std::map<std::string, Dependency> dependencies;
        const auto add = [&](std::string path, const std::string& parent, bool texture = false,
                             std::uint32_t treeBase = 0) {
            if (path.empty()) return;
            path = canonical(texture ? normalizeTexturePath(path) : path);
            if (path.ends_with(".nif") && !path.starts_with("meshes\\")) path = "meshes\\" + path;
            auto& dependency = dependencies[path];
            dependency.parents.insert(parent);
            if (treeBase) dependency.treeBase = treeBase;
        };
        std::vector<std::size_t> regionCounts(scope["regions"].size());
        std::vector<std::size_t> interiorCounts(scope.value("interior_prefixes", json::array()).size());
        std::set<std::uint32_t> selected;
        for (const auto& entry : index.cells) {
            bool include = false;
            for (std::size_t i = 0; i < scope["regions"].size(); ++i) {
                const auto& region = scope["regions"][i];
                const auto world = tables.worldspaceFormIdsByEditorId.find(canonical(region["worldspace"]));
                if (world == tables.worldspaceFormIdsByEditorId.end()) continue;
                if (entry.isInterior || entry.worldspaceFormId != world->second) continue;
                if (region.contains("grid")) {
                    const auto& g = region["grid"];
                    if (!entry.hasGridCoords || entry.gridX < g[0].get<int>() || entry.gridX > g[1].get<int>() ||
                        entry.gridZ < g[2].get<int>() || entry.gridZ > g[3].get<int>()) continue;
                }
                ++regionCounts[i]; include = true;
            }
            for (std::size_t i = 0; i < interiorCounts.size(); ++i) {
                if (entry.isInterior && canonical(entry.editorId).starts_with(
                    canonical(scope["interior_prefixes"][i]))) { ++interiorCounts[i]; include = true; }
            }
            if (!include || !selected.insert(entry.cellFormId).second) continue;
            FalloutCellRecord cell;
            std::string diagnostic;
            if (!extractFalloutCellMerged(index, order, entry, cell, diagnostic)) {
                issue("cell_parse", std::to_string(entry.cellFormId), diagnostic); continue;
            }
            json evidence{{"formId", entry.cellFormId}, {"editorId", entry.editorId},
                {"worldspace", entry.worldspaceFormId}, {"grid", {entry.gridX, entry.gridZ}},
                {"interior", entry.isInterior}, {"references", json::array()}};
            for (auto& ref : cell.references) {
                const bool enabled = initialReferenceEnabled(index, ref.formId);
                if (enabled) ref.recordFlags &= ~0x800u;
                else ref.recordFlags |= 0x800u;
                const auto* versions = records.versions(ref.baseFormId);
                const std::string type = versions && !versions->empty() ? versions->back().type : "";
                evidence["references"].push_back({{"formId", ref.formId}, {"base", ref.baseFormId},
                    {"type", type}, {"deleted", ref.isDeleted}, {"disabled", (ref.recordFlags & 0x800u) != 0},
                    {"enableParent", ref.enableParentFormId}, {"enableParentOpposite", ref.enableParentOpposite},
                    {"position", ref.position}, {"rotation", ref.rotationRadians}, {"scale", ref.scale}});
                if (ref.isDeleted) continue;
                if (!std::all_of(std::begin(ref.position), std::end(ref.position), [](float v) { return std::isfinite(v); }) ||
                    !std::all_of(std::begin(ref.rotationRadians), std::end(ref.rotationRadians), [](float v) { return std::isfinite(v); }) ||
                    !std::isfinite(ref.scale))
                    issue("reference_transform", std::to_string(ref.formId), "nonfinite transform");
                if (type.empty()) issue("unresolved_base", std::to_string(ref.formId), "base record absent");
                const auto model = tables.staticModelPaths.find(ref.baseFormId);
                if (model != tables.staticModelPaths.end() && !model->second.empty())
                    add(model->second, "reference:" + std::to_string(ref.formId), false, ref.baseFormId);
                else report["exclusions"].push_back({{"reference", ref.formId}, {"baseType", type},
                    {"reason", type == "NPC_" || type == "CREA" ? "actor presentation outside static scope"
                                                                : "base has no static model"}});
            }
            if (cell.land) {
                const auto& land = *cell.land;
                if (land.hasHeights && (land.heights.size() != std::size_t(land.gridSize*land.gridSize) || !finite(land.heights)))
                    issue("land_geometry", std::to_string(entry.cellFormId), "invalid height grid");
                const auto ltex = [&](std::uint32_t id) {
                    if (!id) return;
                    const auto slots = tables.landTextureSlots.find(id);
                    if (slots != tables.landTextureSlots.end()) {
                        for (const auto& path : slots->second) add(path, "land:" + std::to_string(entry.cellFormId), true);
                    } else {
                        const auto path = tables.landTexturePaths.find(id);
                        if (path != tables.landTexturePaths.end()) add(path->second, "land:" + std::to_string(entry.cellFormId), true);
                        else issue("unresolved_ltex", std::to_string(id), "LAND texture record absent");
                    }
                };
                for (auto id : land.quadrantBaseTextureFormId) ltex(id);
                for (const auto& layer : land.textureLayers) ltex(layer.textureFormId);
            }
            CellSceneBuilder builder(assets, tables);
            // Static assembly acceptance follows the same resolved XESP state
            // as the runtime. Disabled content still receives the asset audit.
            std::erase_if(cell.references, [&](const auto& ref) {
                if ((ref.recordFlags & 0x800u) == 0) return false;
                report["exclusions"].push_back({{"reference",ref.formId},
                    {"reason","initially disabled through authored reference/enable-parent state"}});
                return true;
            });
            builder.addCell(cell);
            ImportedScene scene;
            builder.finish(scene);
            const auto& stats = builder.stats();
            evidence["assembly"] = {{"instances", scene.instances.size()}, {"textures", scene.textures.size()},
                {"collisionTriangles",scene.collisionTriangles.size()},
                {"nodeParseFailures", stats.nodeParseFailures}, {"skippedGeometryShapes", stats.skippedGeometryShapes},
                {"unresolvedMeshes", stats.referencesDroppedMeshUnresolved},
                {"unreadableMeshes", stats.referencesDroppedMeshUnreadable},
                {"unresolvedTextures", std::set<std::string>(stats.unresolvedTexturePaths.begin(), stats.unresolvedTexturePaths.end())}, {"droppedTerrainLayers", stats.droppedTerrainLayers},
                {"textureFailures", std::map<std::string, std::string>(stats.textureFailures.begin(), stats.textureFailures.end())},
                {"effectMeshesSkipped", stats.effectMeshesSkipped}, {"refractionShapesSkipped", stats.refractionShapesSkipped}};
            evidence["assembly"]["failedModels"] = json::array();
            evidence["assembly"]["nonrenderingModels"] = json::array();
            const std::map<std::uint32_t, std::string> nonrendering(
                stats.nonrenderingModelReasons.begin(), stats.nonrenderingModelReasons.end());
            for (const auto& [base, reason] : nonrendering) {
                const auto model = tables.staticModelPaths.find(base);
                const json exclusion{{"cell",entry.cellFormId}, {"baseFormId",base},
                    {"path",model == tables.staticModelPaths.end() ? "" : model->second}, {"reason",reason}};
                evidence["assembly"]["nonrenderingModels"].push_back(exclusion);
                report["exclusions"].push_back(exclusion);
            }
            std::map<std::uint32_t, CellSceneBuilder::StaticDropReason> failedModels(
                builder.failedStatics().begin(), builder.failedStatics().end());
            for (const auto& [base, reason] : failedModels) {
                if (reason != CellSceneBuilder::StaticDropReason::kMeshUnresolved &&
                    reason != CellSceneBuilder::StaticDropReason::kMeshUnreadable) continue;
                const auto model = tables.staticModelPaths.find(base);
                evidence["assembly"]["failedModels"].push_back({{"baseFormId", base},
                    {"path", model == tables.staticModelPaths.end() ? "" : model->second},
                    {"reason", reason == CellSceneBuilder::StaticDropReason::kMeshUnresolved
                        ? "mesh_unresolved" : "mesh_unreadable"}});
            }
            if (stats.nodeParseFailures || stats.skippedGeometryShapes || stats.referencesDroppedMeshUnresolved ||
                stats.referencesDroppedMeshUnreadable || !stats.unresolvedTexturePaths.empty() || stats.droppedTerrainLayers)
                issue("scene_assembly", std::to_string(entry.cellFormId), evidence["assembly"].dump());
            for (const auto& texture : scene.textures) add(texture.sourcePath, "scene:" + std::to_string(entry.cellFormId), true);
            report["cells"].push_back(std::move(evidence));
        }
        for (std::size_t i = 0; i < regionCounts.size(); ++i)
            if (!regionCounts[i]) issue("empty_region", scope["regions"][i].dump(), "no matching cells");
        for (std::size_t i = 0; i < interiorCounts.size(); ++i)
            if (!interiorCounts[i]) issue("empty_interior_prefix", scope["interior_prefixes"][i], "no matching interiors");
        for (const auto& [id, w] : weather.weathers) {
            for (const auto& layer : w.cloudLayers) add(layer.texture, "weather:" + std::to_string(id), true);
        }
        for (const auto& path : scope.value("extra_assets", json::array())) add(path, "manifest");
        // A worklist is required: decoding a model adds paths that can sort
        // before the current path. Never lose those transitive dependencies.
        std::set<std::string> visited;
        while (visited.size() < dependencies.size()) {
            auto it = std::find_if(dependencies.begin(), dependencies.end(),
                [&](const auto& d) { return !visited.contains(d.first); });
            const std::string path = it->first;
            const auto dependency = it->second;
            visited.insert(path);
            FalloutAssetSource::ResolvedAsset resolved;
            std::string diagnostic;
            json result{{"path", path}, {"parents", dependency.parents}};
            const bool found = assets.resolveAssetWithProvider(path, resolved, diagnostic);
            result["resolved"] = found;
            if (!found) {
                issue("missing_asset", path, diagnostic); result["diagnostic"] = diagnostic;
                result["parsed"] = false; report["assets"].push_back(result); continue;
            }
            result["provider"] = resolved.providerName; result["archive"] = resolved.archiveName;
            result["fingerprint"] = resolved.contentFingerprint; result["bytes"] = resolved.bytes.size();
            bool parsed = false;
            if (path.ends_with(".dds")) {
                ImportedSceneTexture texture;
                parsed = loadDdsFromMemory(resolved.bytes.data(), resolved.bytes.size(), texture);
                result["texture"] = {{"width", texture.width}, {"height", texture.height},
                    {"mips", texture.mipLevelCount}, {"layers", texture.arrayLayers}, {"decodedBytes", texture.rgba8.size()}};
                if (!parsed) diagnostic = "DDS parser rejected header, format or payload";
            } else if (path.ends_with(".nif") || path.ends_with(".spt")) {
                NifModel model;
                if (path.ends_with(".spt")) {
                    OblivionSptTree tree;
                    const auto base = tables.treesByFormId.find(dependency.treeBase);
                    const FalloutStaticRecord empty;
                    const auto& record = base != tables.treesByFormId.end() ? base->second : empty;
                    parsed = parseOblivionSpt(resolved.bytes, path, record.treeLeafTexturePath, record.treeSeed,
                        record.treeBillboardWidth, record.treeBillboardHeight, record.treeWind, tree, diagnostic) &&
                        buildOblivionSptModel(tree, model, diagnostic);
                    if (parsed) {
                        add(tree.barkTexturePath, path, true); add(tree.leafTexturePath, path, true);
                        add(tree.billboardTexturePath, path, true);
                    }
                } else {
                    NifBlockSummary blocks;
                    parsed = parseNifBlockSummary(resolved.bytes, blocks, diagnostic) &&
                        parseNifStaticMesh(resolved.bytes, model, diagnostic);
                    result["nifVersion"] = blocks.version; result["blocks"] = blocks.blockTypeNames;
                    result["blockSizes"] = blocks.blockSizes;
                }
                result["geometry"] = {{"shapes", model.shapes.size()}, {"skippedShapes", model.skippedShapeCount},
                    {"editorMarkerSubtrees",model.editorMarkerShapeCount}, {"hiddenSubtrees",model.hiddenShapeCount},
                    {"collisionTriangles",model.collisionTriangles.size()},
                    {"outOfRangeTriangles", model.outOfRangeTriangleCount}, {"nodeParseFailures", model.nodeParseFailedCount},
                    {"unresolvedProperties", model.unresolvedPropertyTypes}};
                if (parsed && (model.skippedShapeCount || model.outOfRangeTriangleCount || model.nodeParseFailedCount))
                    issue("partial_mesh_parse", path, result["geometry"].dump());
                result["uv"] = json::array();
                for (const auto& shape : model.shapes) {
                    std::set<std::uint32_t> referenced(shape.triangleIndices.begin(), shape.triangleIndices.end());
                    std::vector<std::uint32_t> nonfiniteVertices, referencedNonfinite;
                    json affectedTriangles = json::array();
                    for (std::size_t t = 0; t + 2 < shape.triangleIndices.size(); t += 3) {
                        const auto a = shape.triangleIndices[t], b = shape.triangleIndices[t+1], c = shape.triangleIndices[t+2];
                        if (std::size_t(std::max({a,b,c}))*2+1 >= shape.uvs.size()) continue;
                        if (std::isfinite(shape.uvs[a*2]) && std::isfinite(shape.uvs[a*2+1]) &&
                            std::isfinite(shape.uvs[b*2]) && std::isfinite(shape.uvs[b*2+1]) &&
                            std::isfinite(shape.uvs[c*2]) && std::isfinite(shape.uvs[c*2+1])) continue;
                        if (std::size_t(std::max({a,b,c}))*3+2 >= shape.positions.size()) continue;
                        double ab[3], ac[3];
                        for (int axis=0; axis<3; ++axis) {
                            ab[axis]=double(shape.positions[b*3+axis])-shape.positions[a*3+axis];
                            ac[axis]=double(shape.positions[c*3+axis])-shape.positions[a*3+axis];
                        }
                        const double cross[3] = {ab[1]*ac[2]-ab[2]*ac[1], ab[2]*ac[0]-ab[0]*ac[2], ab[0]*ac[1]-ab[1]*ac[0]};
                        affectedTriangles.push_back({{"triangle",t/3}, {"indices",{a,b,c}},
                            {"doubleArea",std::sqrt(cross[0]*cross[0]+cross[1]*cross[1]+cross[2]*cross[2])}});
                    }
                    json minimum = json::array({nullptr, nullptr}), maximum = minimum;
                    for (std::size_t v = 0; v*2 + 1 < shape.uvs.size(); ++v) {
                        if (!std::isfinite(shape.uvs[v*2]) || !std::isfinite(shape.uvs[v*2+1])) {
                            nonfiniteVertices.push_back(static_cast<std::uint32_t>(v));
                            if (referenced.contains(static_cast<std::uint32_t>(v)))
                                referencedNonfinite.push_back(static_cast<std::uint32_t>(v));
                        }
                        if (referenced.contains(static_cast<std::uint32_t>(v))) {
                            for (std::size_t axis = 0; axis < 2; ++axis) {
                                const float value = shape.uvs[v*2+axis];
                                if (!std::isfinite(value)) continue;
                                if (minimum[axis].is_null() || value < minimum[axis].get<float>()) minimum[axis] = value;
                                if (maximum[axis].is_null() || value > maximum[axis].get<float>()) maximum[axis] = value;
                            }
                        }
                    }
                    result["uv"].push_back({{"shape", shape.name}, {"vertices", shape.positions.size()/3},
                        {"uvVertices", shape.uvs.size()/2}, {"selectedSet", shape.baseTextureUvSet},
                        {"fingerprint", uvFingerprint(shape.uvs)},
                        {"sample", std::vector<float>(shape.uvs.begin(), shape.uvs.begin() + std::min<std::size_t>(8, shape.uvs.size()))},
                        {"nonfiniteVertices", nonfiniteVertices},
                        {"referencedNonfiniteVertices", referencedNonfinite}, {"referencedMin", minimum},
                        {"nonfiniteTriangles",affectedTriangles},
                        {"referencedMax", maximum}});
                    if ((!shape.uvs.empty() && shape.uvs.size() != shape.positions.size()/3*2) ||
                        (!shape.diffuseTexturePath.empty() && shape.uvs.empty()))
                        issue("uv_cardinality", path, shape.name + ": texture coordinates missing or mismatched");
                    if (!finite(shape.positions) || !finite(shape.normals) || !finite(shape.uvs) || !finite(shape.colors))
                        issue("nonfinite_geometry", path, json{{"shape", shape.name},
                            {"positionsFinite", finite(shape.positions)}, {"normalsFinite", finite(shape.normals)},
                            {"uvsFinite", finite(shape.uvs)}, {"colorsFinite", finite(shape.colors)}}.dump());
                    add(shape.diffuseTexturePath, path, true); add(shape.normalTexturePath, path, true);
                    add(shape.effectPaletteTexturePath, path, true);
                    for (const auto& texture : shape.lightingMaterial.textures)
                        if (canonical(texture).ends_with(".dds")) add(texture, path, true);
                }
            } else if (path.ends_with(".kf")) {
                KfAnimation animation;
                parsed = parseKfAnimation(resolved.bytes, animation, diagnostic);
                result["animation"] = {{"tracks", animation.tracks.size()}, {"duration", animation.duration()}};
            } else {
                diagnostic = "no production decoder in this static audit for extension";
            }
            result["parsed"] = parsed; result["diagnostic"] = diagnostic;
            if (!parsed) issue("asset_parse", path, diagnostic);
            report["assets"].push_back(std::move(result));
        }
        // Parent evidence can grow after an asset was decoded.
        for (auto& asset : report["assets"]) asset["parents"] = dependencies.at(asset["path"]).parents;
        report["summary"] = {{"cells", report["cells"].size()}, {"assets", report["assets"].size()},
            {"issues", report["issues"].size()}, {"exclusions", report["exclusions"].size()}};
        report["passed"] = report["issues"].empty() && !report["cells"].empty() && !report["assets"].empty();
        if (output.has_parent_path()) std::filesystem::create_directories(output.parent_path());
        std::ofstream out(output);
        out << report.dump(2, ' ', false, json::error_handler_t::replace) << '\n';
        if (!out) throw std::runtime_error("cannot write audit report");
        if (!report["passed"].get<bool>()) {
            error = "scene asset audit failed; inspect " + output.string(); return false;
        }
        error.clear(); return true;
    } catch (const std::exception& e) {
        error = e.what(); return false;
    }
}


bool writeMeshAssetAudit(const FalloutAssetSource& assets,
                        const std::filesystem::path& output, std::string& error) {
    try {
        if (output.extension() != ".json") throw std::runtime_error("audit output must end in .json");
        json report{{"version", 1}, {"scope", "all winning indexed NIF assets"},
            {"assets", json::array()}, {"issues", json::array()}, {"warnings", assets.warnings()},
            {"limitations", {"Static geometry decoding does not certify animation, particles, textures or scene assembly.",
                "Normal agreement is diagnostic; mixed and two-sided faces are not automatically repaired.",
                "Empty static models require separate skeleton, collision or effect interpretation."}}};
        std::size_t parsedCount = 0, emptyCount = 0, triangleCount = 0;
        auto issue = [&](const std::string& path, const std::string& kind, const std::string& detail) {
            report["issues"].push_back({{"path", path}, {"kind", kind}, {"detail", detail}});
        };
        auto paths = assets.virtualPaths();
        std::sort(paths.begin(), paths.end());
        for (const auto& path : paths) {
            if (!canonical(path).ends_with(".nif")) continue;
            FalloutAssetSource::ResolvedAsset resolved;
            NifModel model;
            std::string diagnostic;
            bool parsed = assets.resolveAssetWithProvider(path, resolved, diagnostic);
            NifBlockSummary blocks;
            if (parsed) parsed = parseNifBlockSummary(resolved.bytes, blocks, diagnostic) &&
                parseNifStaticMesh(resolved.bytes, model, diagnostic);
            json result{{"path", path}, {"provider", resolved.providerId},
                {"archive", resolved.archiveName}, {"fingerprint", resolved.contentFingerprint},
                {"parsed", parsed}, {"diagnostic", diagnostic},
                {"nifVersion", blocks.version}, {"blocks", blocks.blockTypeNames},
                {"shapes", json::array()}, {"skippedShapes", model.skippedShapeCount},
                {"nodeParseFailures", model.nodeParseFailedCount},
                {"outOfRangeTriangles", model.outOfRangeTriangleCount},
                {"mirroredShapes", model.mirroredShapeCount},
                {"clockwiseShapes", model.reversedWindingShapeCount},
                {"normalWindingRepairs", model.normalWindingRepairShapeCount},
                {"unresolvedProperties", model.unresolvedPropertyTypes}};
            if (!parsed) issue(path, "parse", diagnostic);
            else {
                ++parsedCount;
                if (model.shapes.empty()) ++emptyCount;
                if (model.skippedShapeCount || model.nodeParseFailedCount || model.outOfRangeTriangleCount)
                    issue(path, "partial_geometry", "geometry or node data was rejected");
                for (const auto& shape : model.shapes) {
                    std::size_t aligned = 0, opposed = 0, unclassified = 0;
                    double alignedArea = 0, opposedArea = 0;
                    const auto vertices = shape.positions.size()/3;
                    bool indicesValid = shape.triangleIndices.size()%3 == 0;
                    for (std::size_t i = 0; i+2 < shape.triangleIndices.size(); i += 3) {
                        const auto a = shape.triangleIndices[i], b = shape.triangleIndices[i+1], c = shape.triangleIndices[i+2];
                        if (a >= vertices || b >= vertices || c >= vertices) { indicesValid = false; continue; }
                        if (shape.normals.size() != shape.positions.size()) { ++unclassified; continue; }
                        double face[3], normal[3], ab[3], ac[3];
                        for (std::size_t axis = 0; axis < 3; ++axis) {
                            ab[axis] = double(shape.positions[b*3+axis]) - shape.positions[a*3+axis];
                            ac[axis] = double(shape.positions[c*3+axis]) - shape.positions[a*3+axis];
                            normal[axis] = double(shape.normals[a*3+axis]) + shape.normals[b*3+axis] + shape.normals[c*3+axis];
                        }
                        for (std::size_t axis = 0; axis < 3; ++axis)
                            face[axis] = ab[(axis+1)%3]*ac[(axis+2)%3] - ab[(axis+2)%3]*ac[(axis+1)%3];
                        const double dot = face[0]*normal[0]+face[1]*normal[1]+face[2]*normal[2];
                        const double area = std::sqrt(face[0]*face[0]+face[1]*face[1]+face[2]*face[2]);
                        if (!std::isfinite(dot) || std::abs(dot) <= 1e-10) ++unclassified;
                        else if (dot > 0) { ++aligned; alignedArea += area; }
                        else { ++opposed; opposedArea += area; }
                    }
                    triangleCount += shape.triangleIndices.size()/3;
                    result["shapes"].push_back({{"name", shape.name}, {"sourceType", shape.sourceBlockType},
                        {"vertices", vertices}, {"triangles", shape.triangleIndices.size()/3},
                        {"sourceTriangles", shape.sourceTriangleCount}, {"rejectedTriangles", shape.rejectedTriangleCount},
                        {"indexSample", std::vector<std::uint32_t>(shape.triangleIndices.begin(),
                            shape.triangleIndices.begin() + std::min<std::size_t>(18, shape.triangleIndices.size()))},
                        {"twoSided", shape.twoSided}, {"alignedTriangles", aligned},
                        {"opposedTriangles", opposed}, {"unclassifiedTriangles", unclassified},
                        {"alignedDoubleArea", alignedArea}, {"opposedDoubleArea", opposedArea}});
                    if (!indicesValid) issue(path, "indices", shape.name);
                    if (!finite(shape.positions) || !finite(shape.normals) || !finite(shape.uvs) || !finite(shape.colors))
                        issue(path, "nonfinite_geometry", json{{"shape", shape.name},
                            {"positionsFinite", finite(shape.positions)}, {"normalsFinite", finite(shape.normals)},
                            {"uvsFinite", finite(shape.uvs)}, {"colorsFinite", finite(shape.colors)}}.dump());
                    // Normal agreement is diagnostic, not a proof of authored front faces.
                    // Mixed/two-sided faces must never be auto-flipped triangle by triangle.
                }
            }
            report["assets"].push_back(std::move(result));
        }
        report["summary"] = {{"nifs", report["assets"].size()}, {"parsed", parsedCount},
            {"emptyStaticModels", emptyCount}, {"triangles", triangleCount}, {"issues", report["issues"].size()}};
        report["passed"] = !report["assets"].empty() && report["issues"].empty() && assets.warnings().empty();
        if (output.has_parent_path()) std::filesystem::create_directories(output.parent_path());
        std::ofstream stream(output);
        stream << report.dump(2, ' ', false, json::error_handler_t::replace) << '\n';
        if (!stream) throw std::runtime_error("cannot write mesh audit report");
        if (!report["passed"].get<bool>()) { error = "mesh audit failed; inspect " + output.string(); return false; }
        error.clear(); return true;
    } catch (const std::exception& exception) { error = exception.what(); return false; }
}
