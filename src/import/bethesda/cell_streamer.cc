#include "render/imported_scene_preparation.h"
#include "import/imported_texture_key.h"
#include "import/bethesda/cell_streamer.h"
#include "import/bethesda/worldspace_composition.h"

#include <algorithm>
#include <limits>
#include <cctype>
#include <cstdlib>
#include <condition_variable>
#include <iterator>
#include <mutex>
#include <map>
#include <system_error>
#include <utility>

#include "core/job_system.h"
#include "import/bethesda/esm_reader.h"
#include "import/bethesda/strings_table.h"
#include "core/log.h"
#include "core/frame_profiler.h"
#include "import/imported_scene.h"
#include "render/renderer.h"

namespace odai::importer::bethesda {

namespace {

std::string cellAxisToken(std::int32_t value) {
    // 'm' rather than '-' so the name is a plain identifier on every
    // filesystem and cannot be mistaken for a command-line flag.
    return (value < 0) ? ("m" + std::to_string(-static_cast<std::int64_t>(value)))
                       : std::to_string(value);
}

std::string toLowerAscii(std::string value) {
    for (char& c : value) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return value;
}

// Identifies the plugin a cache was built from. Folded into a directory name
// rather than checked and deleted: a different or updated plugin simply misses,
// so no cache invalidation ever removes a file.
// Bump whenever CellSceneBuilder's output changes shape or content. It joins
// the cache key, so an old cache directory is simply never consulted again
// rather than silently serving cells built by the previous rules. Cheap to
// bump; forgetting to bump it produces a bug that looks like the new code not
// running at all.
//
// 2 = alpha-blend material flag + effect-only meshes skipped
// 3 = the alpha-cutout heuristic no longer forces alpha test onto blended
//     surfaces (v2 cells have the test bit baked into their packed vertices,
//     and the load-time pass only ever adds flags, so they cannot be repaired)
// 4 = NiStencilProperty DRAW_BOTH read into kImportedSceneMaterialFlagTwoSided
// 5 = ...with the draw-mode bits actually right; v4 never set the flag
// 6 = alpha blend now means blend WITHOUT test; blend+test is a cutout
// 7 = per-surface alpha-test threshold carried on the packed draw
// 8 = LIGH references emitted as ImportedScene lights (cached cells built
//     before this carry none, and ImportedScene::lights is serialized)
// 9 = SCOL (static collection) references placed; their merged mesh is real
//     geometry that every cached cell before this is missing
// v9 -> v10: cell scenes set alphaFlagsAuthored, so the texture-content cutout
// guess no longer forces alpha test onto authored-opaque shapes (Doc Mitchell's
// boarded-up planks). The flag is honoured at load, but v9 caches were PACKED
// with the guessed flags already baked into their vertices, so they must not
// be served.
// v10 -> v11: NIF roots now come from the file's own footer instead of "every
// node nobody claims as a child", and node recognition covers all 31
// NiNode-derived types from nif.xml rather than a hand-written twelve. Subtrees
// under an unrecognized or unparsed parent used to be promoted to roots and
// walked from IDENTITY, which baked their ancestors' translation OUT of the
// vertices -- the meshes seen floating in the sky. Cached cells hold those
// wrong world-space positions baked in, so they cannot be repaired at load and
// must miss.
// 12: NIF properties now inherit down the scene graph (nif_scene.cc), so a
// shape whose NiAlphaProperty or NiStencilProperty sits on a parent NiNode
// finally imports with an alpha mode instead of as fully opaque. Alpha test,
// blend and two-sidedness are baked into a cached cell's packed vertex flags,
// so a cell built before this fix carries the wrong ones and cannot be repaired
// at load -- it has to miss.
// 14: two changes to what a cell contains, both of which a cached cell has
// baked in and neither of which can be repaired at load.
//
// Degenerate triangles are now dropped at NIF parse. Measured across all 20746
// retail FalloutNV meshes: 7163270 of 43435533 triangles -- 16.5% of the
// game's geometry -- name the same vertex twice and rasterize nothing. The
// strip expander had always dropped them, because that is how Bethesda stitches
// strips together; the explicit NiTriShapeData path had no filter at all, and
// every one of those triangles was being submitted to every pass, every frame.
// (Oblivion measures 0, which fits: it is 38372 strip blocks against 1956
// explicit lists.)
//
// And: cells carry their WATER SURFACE (XCLW -> ImportedSceneWaterPatch). A
// cached cell built before this has no water patch in it at all, and nothing at
// load time can invent one -- the height it needs is in the plugin record, not
// in the cooked scene. Without the bump every existing install keeps serving a
// coastline with no sea and the fix looks like it did nothing.
// (13 was this same set mid-flight: the water half landed first and wrote
// caches, and the triangle half then had no way to invalidate them. Bumping
// once per SHIPPED change is the rule; bumping once per editing session is not
// enough, and the symptom is a fix that measures as doing exactly nothing.)
// 15: Morrowind cells become cacheable, and NiAlphaProperty's NiObjectNET
// prefix is now read per generation (readNiObjectNetPrefix). It was open-coded
// as the Fallout spelling only, so an INLINE name had its length read as a name
// index and its bytes as the extra-data count; the parse failed, the shape kept
// its default of opaque, and an alpha-tested leaf rendered as a solid slab.
// Morrowind goes 0 -> 1013 alpha-tested shapes on that fix alone.
//
// Oblivion measured UNCHANGED across it -- 469 alpha-tested shapes before and
// after -- so this bump is not repairing anything there. Said explicitly
// because the obvious reading of "a shared prefix was wrong" is that every
// generation was affected, and that is not what the numbers say.
// 16: RootCollisionNode subtrees are no longer drawn. Morrowind has no Havok --
// a mesh's collision hull is ordinary geometry under a node whose TYPE NAME is
// the whole semantics -- and drawing it put untextured, UV-less slabs a few
// units outside every wall. Across the archive that is 7067 shapes, and it took
// shapes with no diffuse from 7217 to 150.
// 17: NIF 10.1.0.101-10.2.0.0 is read. Oblivion ships a MIX of Gamebryo
// generations and 580 of its meshes are the older one, including
// icpalacetower01.nif -- the White-Gold Tower. +374 meshes, +454494 triangles,
// and zero out-of-range triangles across all 10.2M, which is the check that
// says the field walk is actually right rather than merely terminating.
// 18: Morrowind terrain carries synthesized per-vertex layer weights. VTEX
// names one texture per 512-unit block and nothing else, so the blend between
// blocks has to be invented at build time -- and it lives in the packed vertex,
// which means cached cells keep the hard-edged version until this bumps.
// 19: EditorMarker subtrees are no longer drawn
// 20: BSTriShape (Skyrim) geometry, and build-machine texture paths resolve
// 21: no implied sea level in a worldspace with no LAND record
// 22: skinned BSTriShape geometry (NiSkinPartition) -- banners, cloth
// 23: the game's own sky meshes are no longer placed as world geometry
// 24: initially-disabled references (REFR flag 0x800) are no longer drawn
// 25: NiAVObject-hidden subtrees (flag bit 0) are no longer drawn -- particle
//     emitter source meshes were rendering as a plane over the landscape
// 26: ~760 more Oblivion meshes parse (Havok, skinning and animation blocks
//     the no-size-table walk could not size), so cells containing them stop
//     dropping that geometry
// 27: streamed cells carry their water again -- the cell index never held
//     XCLW, so every river, lake and sea existed only in cooked scenes
// 28: FLOR records place (Whiterun's garlic braids), and TES5 ARMO world
//     models come from MOD2 -- its MODL is a binary armature list that was
//     being read as a path made of formID bytes
// 29: distant-LOD shells (*LOD.nif) draw two-sided -- they are hollow
//     single-sided hulls, and culling ate half of Dragonsreach
// 30: authored VERTEX ALPHA is read and lives in the packed vertex. It is what
//     feathers a placed road, path or dirt patch into the ground under it:
//     Whiterun's WRMainRoadPlains lays an alpha-TESTED grass/moss overlay whose
//     texture alpha is uniform and whose vertex alpha ramps 0->1 across the
//     fringe (108 of 238 vertices on one shape, 269 of 613 on another). Both
//     NIF generations dropped the channel -- the classic reader seeked past it,
//     BSVertexData never looked at its colour nibble -- so the overlay rendered
//     as a hard-edged uniform sheet, which reads as a decal or z-fighting
//     problem rather than as a missing vertex attribute.
// 31: stationary fire-effect NIF placements become procedural emissive
//     particle emitters. Their effect source meshes remain suppressed instead
//     of returning as opaque sheets.
// 32: fire scale widens the emitter footprint without enlarging every lobe;
//     nearby authored LIGH records win, with a flickering clustered fallback
//     only where the game did not place one.
// 33: animated banner skin partitions are settled under Jolt soft-body gravity
//     with their authored top attachment pinned, instead of freezing in the
//     sideways wind-blown bind pose.
// 34: TES3 NiLODNode children are selected and flattened instead of dropping
//     the whole model when its classic NIF has no block-size table.
// 35: packed terrain vertices carry an explicit terrain marker so runtime PBR
//     presets can choose a different terrain roughness from placed objects.
// 40: terrain diffuse UVs are world-phased rather than restarting in every
//     4096-unit TES4 cell, and partial water cells follow the LAND shoreline
//     instead of covering boardwalks with a full-cell cyan rectangle.
// 41: Skyrim's embedded rigid machinery tracks survive cell packing/cache and
//     animate water wheels plus the sawmill work cycle at runtime.
// 42: Morrowind NiBSAnimationNode statics promote their direct keyframe
//     controllers into the same runtime rigid-animation path.
// 43: Skyrim BSEffectShaderProperty source textures are decoded inline, so
//     distant window-glow meshes no longer cache as untextured geometry.
// 44: BSLightingShaderProperty's SLSF2_Double_Sided flag reaches packed
//     materials. Skyrim tree branches carry it there rather than in a stencil
//     property.
// 45: the same property's TreeAnim flag selects wrapped foliage lighting;
//     cached v44 cells have the two-sided geometry but not that material bit.
// 46: streamed scenes serialize resolved door destinations and authored static
//     collision alongside render geometry (ImportedScene v29).
// 47: Skyrim BSLightingShaderProperty's SLSF1_Vertex_Alpha now controls the
//     stored colour-alpha channel. Disabled channels become opaque; enabled
//     partial-alpha rock/ground skirts use the blended draw path instead of
//     covering neighbouring rock faces with opaque transition geometry.
// 48: additive-only city window-glow cards are no longer baked as opaque
//     daytime rectangles while the imported material path lacks additive NIF
//     blend factors.
// 49: Skyrim vertex-alpha transition shapes are partitioned per triangle so
//     their opaque architectural body keeps depth writes while only the faded
//     fringe enters the blended tail.
// 50: TES3 VTEX blocks use constant-layer subpatches so flat texture IDs agree
//     with interpolated weights, and their normalized bilinear weights bypass
//     the TES4/TES5 ordered-opacity noise/sharpen transform.
// 51: NetImmerse 4.0.0.2 NiSwitchNode reads its four-byte initial-child tail
//     instead of the six-byte Skyrim spelling. Existing cells can otherwise
//     retain missing switched architectural subtrees after the importer fix.
// 52: authored collision triangles carry their placed-reference form ID so
//     persistent runtime state can filter a door or activator from Jolt.
// 53: imported instances retain source-reference identity and initial quest
//     visibility for runtime binding.
// 54: TES3 CREA and explicit-model NPC_ placements enter the imported scene.
// 55: nested TES3 editor-marker models (including TR's NPC marker) are no
//     longer serialized as visible world geometry.
// 56: TES3 DODT/DNAM load doors retain their named-cell/exterior transition
//     targets in streamed scenes.
// 57: TES3 placed-reference Euler angles use their generation's negative sign.
//     Cached positive-angle cells leave modular kits such as Balmora's canal
//     walls and bridges rotated into one another after the importer fix.
// 59: Oblivion NiLight-derived blocks are sized, so statue/building NIFs that
// previously failed wholesale must be rebuilt instead of reused from cache.
// 60: pre-20.1 NiStencilProperty's unpacked FaceDrawMode is decoded, restoring
//     two-sided Oblivion wall and floor faces previously removed by culling.
// 66: Oblivion TREE records resolve SPT assets into procedural foliage and
// carry wind/LOD metadata in formerly-reserved packed fields.
// 75: Skyrim TREE records retain their already-rooted NIF paths instead of
// being treated as Oblivion SPT files, and their vertices carry height-anchored
// wind data. Cached cells built before this version are missing those trees.
// 78: clockwise TES4/TES5 transforms, persistent dummy-grid cells, and XESP defaults.
// 79: compound TES4/TES5 rotations retain Bethesda's authored Z-Y-X order.
// 80: Solitude's hinged shop signs use a wall-adjacent static rest pose.
// 81: Angeline's paired façade lantern follows the corrected sign placement.
// 82: remove placement offsets and replace Skyrim NIF root-node transforms.
// 89: authored Skyrim LTEX/GRAS ground cover, owned by streamed cells.
// 90: Preserve normals for height-only grass scaling.
// 91: Authored lighting UV transforms and per-shape normal map identity.
// 92: Apply lighting material opacity independently of vertex-alpha enable.
// 99: canonical base loose-file lookup can resolve previously missed assets.
// 100: respect BSLightingShaderProperty's independent vertex-RGB enable flag.
// 101: LTEX/TXST overrides clear removed and unresolved texture channels.
// 102: typed material animation tracks and unbaked animated UV/opacity.
// 103: admit supported animated effect geometry through the cell filter.
// 104: Skyrim uses authored LIGH emitters only; discard synthetic fire lights.
// 105: preserve authored additive blending for NIF light shafts.
// 108: terrain surface properties, HDR cubes, animated normal/glow frames,
// and capability-based authored particle admission.
// 109: preserve emitter initial color and optional particle modifier defaults.
// 110: never shade scene-refraction normal maps as visible albedo.
// 111: limit neutral refraction fallback to alpha-blended distortion surfaces.
// 112: authored LAND boundary weights and local overflow layer stacks.
// 113: Skyrim compound REFR rotations match NiMatrix3::SetEulerAnglesXYZ.
// 115: TES3 legacy formats, authored UV selection/tint, and full-resolution textures.
// 116: TES4 effect and legacy block sizing; old cached cells retain missing
// models even after their formerly unsupported NIF blocks can be decoded.
// 117: TES4 DATA optics replace generic water appearance in cached patches.
// Fuller experimental near-tree foliage invalidates older sparse crowns.
constexpr int kCellBuildVersion = 124;

// Counts blended packed draws by inspecting the first vertex of each, matching
// how the renderer decides which pipeline a draw goes through. Runs on the
// cache-hit path too, so the number is the same whether a cell was rebuilt or
// loaded.
std::uint64_t countBlendedDraws(const ImportedScene& scene) {
    std::uint64_t blended = 0;
    for (const ImportedScenePackedDraw& draw : scene.packedDraws) {
        if (draw.indexCount == 0u || draw.firstIndex >= scene.packedIndices.size()) {
            continue;
        }
        const std::uint32_t vertexIndex = scene.packedIndices[draw.firstIndex];
        if (vertexIndex < scene.packedVertices.size() &&
            (scene.packedVertices[vertexIndex].flags &
             kImportedSceneMaterialFlagAlphaBlend) != 0u) {
            ++blended;
        }
    }
    return blended;
}

struct ScenePresentationCounts {
    std::uint64_t alphaTestedParts = 0;
    std::uint64_t bannerInstances = 0;
    std::uint64_t vegetationInstances = 0;
    std::uint64_t flowingBowlSignInstances = 0;
    std::uint64_t shipInstances = 0;
    std::uint64_t fireEmitters = 0;
    std::uint64_t localLights = 0;
    std::uint64_t geometryInstances = 0;
};

ScenePresentationCounts scenePresentationCounts(const ImportedScene& scene) {
    ScenePresentationCounts counts;
    counts.fireEmitters = scene.particleEmitters.size();
    counts.localLights = scene.lights.size();
    counts.geometryInstances = scene.instances.size();
    for (const ImportedSceneMesh& mesh : scene.meshes) {
        for (const ImportedSceneMeshPart& part : mesh.parts) {
            counts.alphaTestedParts += part.alphaTest ? 1u : 0u;
        }
    }
    for (const ImportedSceneInstance& instance : scene.instances) {
        const std::string path = toLowerAscii(instance.modelPath);
        if (path.find("banner") != std::string::npos) {
            ++counts.bannerInstances;
        }
        if (path.ends_with(".spt")) {
            ++counts.vegetationInstances;
        }
        if (path.find("signtheflowingbow") != std::string::npos) {
            ++counts.flowingBowlSignInstances;
        }
        if (path.find("ship") != std::string::npos) {
            ++counts.shipInstances;
        }
    }
    return counts;
}

std::vector<FalloutSoundEmitterRecord> extractSoundEmitters(
    const FalloutCellRecord& cell,
    const FalloutWorldTables& tables) {
    std::vector<FalloutSoundEmitterRecord> emitters;
    for (const FalloutPlacedReference& reference : cell.references) {
        if (reference.isDeleted || (reference.recordFlags & 0x0800u) != 0u) {
            continue;
        }
        const auto base = tables.soundDescriptorByBaseFormId.find(reference.baseFormId);
        if (base == tables.soundDescriptorByBaseFormId.end()) {
            continue;
        }
        const auto descriptor = tables.soundDescriptorsByFormId.find(base->second);
        if (descriptor == tables.soundDescriptorsByFormId.end() ||
            !descriptor->second.looping || descriptor->second.filePaths.empty()) {
            continue;
        }
        FalloutSoundEmitterRecord emitter{};
        emitter.referenceFormId = reference.formId;
        emitter.descriptorFormId = base->second;
        const float source[3] = {
            reference.position[0], reference.position[2], -reference.position[1]};
        std::copy(std::begin(source), std::end(source), emitter.position);
        emitters.push_back(emitter);
    }
    return emitters;
}

// `modFingerprint` and `maxTextureSize` join the key for the same reason the
// build version does: a cached cell has its textures baked in, so installing a
// texture pack or changing the mip-drop ceiling has to miss rather than keep
// serving the art the cell was built with. Both are appended only when they are
// non-default, so an unmodded cache directory keeps the name it always had and
// existing caches stay valid.
std::string pluginFingerprint(
    const std::filesystem::path& esmPath,
    const std::string& modFingerprint,
    std::uint32_t maxTextureSize,
    const std::string& loadOrderFingerprint, bool treeBillboardPreview) {
    std::error_code sizeError;
    const auto size = std::filesystem::file_size(esmPath, sizeError);
    std::error_code timeError;
    const auto writeTime = std::filesystem::last_write_time(esmPath, timeError);
    const auto ticks = writeTime.time_since_epoch().count();
    std::string fingerprint =
        std::to_string(sizeError ? 0ull : static_cast<std::uint64_t>(size)) + "_" +
        std::to_string(timeError ? 0ll : static_cast<long long>(ticks)) + "_v" +
        std::to_string(kCellBuildVersion);
    if (maxTextureSize != 512u) {
        fingerprint += "_t" + std::to_string(maxTextureSize);
    }
    if (!modFingerprint.empty()) {
        fingerprint += "_m" + modFingerprint;
    }
    // A cell built against one load order has that order's overrides BAKED in --
    // moved references, replaced terrain. Serving it to a different order is
    // serving another mod list's world.
    if (!loadOrderFingerprint.empty()) {
        fingerprint += "_l" + loadOrderFingerprint;
    }
    if (treeBillboardPreview) fingerprint += "_tree-billboard-preview-v1";
    return fingerprint;
}

}  // namespace

// Loads in flight and their results. Held by shared_ptr so a job still running
// when the streamer is destroyed writes somewhere valid; waitIdle() makes that
// impossible in normal use, but ownership makes it impossible by construction.
struct CellStreamer::Pending {
    struct Result {
        CellCoord cell;
        std::uint64_t sequence = 0;
        ImportedScene scene;
        std::vector<std::string> textureKeys;
        std::optional<render::PreparedImportedSceneGeometry> geometry;
        std::shared_ptr<PreparedCellData> prepared;
        std::vector<FalloutNavMeshRecord> navMeshes;
        std::vector<FalloutSoundEmitterRecord> soundEmitters;
        bool succeeded = false;
        bool fromCache = false;
        bool cacheWriteFailed = false;
        std::string error;
        float buildMs = 0.0f;
        float cacheLoadMs = 0.0f;
        std::uint64_t effectMeshesSkipped = 0;
        std::uint64_t nodeParseFailures = 0;
        std::uint64_t droppedTerrainLayers = 0;
        std::uint64_t waterPatches = 0;
        std::uint64_t blendedParts = 0;
        ScenePresentationCounts presentation;
        enum class Stage { Prepared, Uploading, ActivationReady } stage = Stage::Prepared;
        std::size_t chunkIndex = render::Renderer::kInvalidImportedChunkIndex;
        // Last member: GPU guards unwind before their referenced CPU payload.
        render::ImportedSceneUpload upload;
    };

    std::mutex mutex;
    std::condition_variable idle;
    std::vector<Result> completed;
    std::unique_ptr<Result> active; // owning thread only, one cell continuation
    std::uint64_t nextRequest = 0, nextPublication = 0;
    std::uint32_t inFlight = 0;
};

CellStreamer::CellStreamer() : m_pending(std::make_shared<Pending>()) {}

CellStreamer::~CellStreamer() {
    waitIdle();
}

bool CellStreamer::open(
    const std::filesystem::path& dataFilesPath,
    const std::filesystem::path& pluginFileName,
    const std::string& worldspaceEditorId,
    core::JobSystem& jobs,
    std::string& outError) {
    outError.clear();
    m_availableCells.clear();
    m_composedCells.clear();
    m_composedWorldspaces.clear();
    m_composedSuppressedReferences.clear();
    m_residentChunks.clear();
    m_planner.reset();
    m_jobs = nullptr;
    m_dataFilesPath = dataFilesPath;
    m_esmPath = dataFilesPath / pluginFileName;

    // The streamer also owns runtime weather, regional, and placed ambience,
    // so its one shared archive index must admit authored WAV assets too.
    const std::uint32_t assetMask =
        kBsaContentMeshes | kBsaContentTextures | kBsaContentSounds |
        kBsaContentTrees;
    const bool assetsOpened = m_contentProfile.has_value()
        ? m_assets.open(*m_contentProfile, assetMask)
        : m_assets.open(dataFilesPath, assetMask);
    if (!assetsOpened) {
        outError = "cannot read Fallout data directory " + dataFilesPath.string();
        return false;
    }
    // After open(), which clears the warning list, and before it is drained
    // below, so an unreadable mod directory actually gets reported.
    if (!m_contentProfile.has_value()) {
        for (const std::filesystem::path& modDirectory : m_modDirectories) {
            m_assets.addModDirectory(modDirectory);
        }
    }
    for (const std::string& warning : m_assets.warnings()) {
        VOX_LOGW("streamer") << warning;
    }
    if (m_assets.modDirectoryCount() != 0u) {
        // Archives are reported separately because a mod can ship nothing loose
        // at all -- Nevada Skies is one 330 MB BSA -- and "0 files" next to a
        // working mod is the most confusing thing this log could say.
        VOX_LOGI("streamer") << "mods: " << m_assets.modDirectoryCount() << " directories, "
                             << m_assets.modFileCount() << " loose files, "
                             << m_assets.modArchiveCount() << " archives override the base game";
    }

    // With a load order, base records and cell contents are merged across every
    // plugin in it, later winning. Without one this is the single-plugin path it
    // has always been, and the results are identical -- a load order of one
    // remaps every formID to itself.
    if (m_useLoadOrder) {
        if (!buildFalloutWorldTables(m_loadOrder, m_worldTables, outError)) {
            return false;
        }
        if (!buildFalloutCellIndex(m_loadOrder, m_cellIndex, outError)) {
            return false;
        }
    } else {
        if (!buildFalloutWorldTables(m_esmPath, m_worldTables, outError)) {
            return false;
        }
        if (!buildFalloutCellIndex(m_esmPath, m_cellIndex, outError)) {
            return false;
        }
    }
    resolveLocalizedRegionNames();

    m_jobs = &jobs;
    if (!configureWorldspace(worldspaceEditorId, outError)) {
        m_jobs = nullptr;
        return false;
    }
    VOX_LOGI("streamer") << "streaming " << worldspaceEditorId << " from " << m_esmPath.string()
                         << ": " << m_availableCells.size() << " exterior cells, "
                         << m_worldTables.staticModelPaths.size() << " statics, "
                         << m_assets.archiveCount() << " archives";
    return true;
}

bool CellStreamer::configureWorldspace(
    const std::string& worldspaceEditorId, std::string& outError) {
    outError.clear();
    m_availableCells.clear();
    m_composedCells.clear();
    m_composedWorldspaces.clear();
    m_composedSuppressedReferences.clear();
    m_composedCoordinates.clear();
    m_planner.reset();

    std::string loweredWorldspace = worldspaceEditorId;
    for (char& c : loweredWorldspace) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    const auto worldIt = m_worldTables.worldspaceFormIdsByEditorId.find(loweredWorldspace);
    if (worldIt == m_worldTables.worldspaceFormIdsByEditorId.end()) {
        outError = "no worldspace named \"" + worldspaceEditorId + "\" in " + m_esmPath.string();
        return false;
    }
    m_currentWorldspaceEditorId = worldspaceEditorId;
    m_currentWorldspaceFormId = worldIt->second;
    for (std::size_t i = 0; i < m_cellIndex.cells.size(); ++i) {
        const FalloutCellIndexEntry& entry = m_cellIndex.cells[i];
        if (entry.isInterior || entry.worldspaceFormId != m_currentWorldspaceFormId ||
            entry.childrenGroupSize == 0u) {
            continue;
        }
        if (entry.hasGridCoords) {
            m_availableCells.emplace(CellCoord{entry.gridX, entry.gridZ}, i);
        } else {
            // The persistent CELL owns cross-cell architecture and other
            // always-loaded refs. Dropping it leaves clean rectangular holes
            // at district borders even when the full local ring is resident.
            m_availableCells.emplace(persistentExteriorCellCoord(), i);
        }
    }

    // Version the composition policy independently of ordinary cell caches.
    std::string compositionIdentity = m_composedWorldspaceNames.empty() ? "" : "composition-v2\n";
    std::vector<FalloutPlacedReference> childPlacements;
    std::unordered_set<CellCoord, CellCoordHash> compositionCoordinates;
    for (const auto& name : m_composedWorldspaceNames) {
        const auto found = m_worldTables.worldspaceFormIdsByEditorId.find(toLowerAscii(name));
        const auto* world = found == m_worldTables.worldspaceFormIdsByEditorId.end()
            ? nullptr : m_worldTables.findWorldspace(found->second);
        if (!world || world->parentWorldspaceFormId != m_currentWorldspaceFormId) {
            outError = "composition source is not a direct child of " + worldspaceEditorId + ": " + name;
            return false;
        }
        if (!m_composedWorldspaces.insert(world->formId).second) continue;
        compositionIdentity += toLowerAscii(name) + "\n";
        for (std::size_t i = 0; i < m_cellIndex.cells.size(); ++i) {
            const auto& entry = m_cellIndex.cells[i];
            if (entry.isInterior || entry.worldspaceFormId != world->formId || entry.childrenGroupSize == 0u) continue;
            const CellCoord coord = entry.hasGridCoords ? CellCoord{entry.gridX, entry.gridZ}
                                                       : persistentExteriorCellCoord();
            if (entry.hasGridCoords) compositionCoordinates.insert(coord);
            const bool inserted = m_availableCells.emplace(coord, i).second;
            if (!inserted) m_composedCells[coord].push_back(i);
            EsmReader reader;
            FalloutCellRecord record;
            if (!(m_useLoadOrder ? extractFalloutCellMerged(m_cellIndex, m_loadOrder, entry, record, outError)
                : (reader.open(m_esmPath) && extractFalloutCellAt(reader, entry, record, outError)))) {
                if (outError.empty()) outError = reader.lastError();
                return false;
            }
            for (const auto& ref : record.references) {
                if (!ref.isDeleted && initialReferenceEnabled(m_cellIndex, ref.formId)) {
                    childPlacements.push_back(ref);
                    compositionCoordinates.insert({
                        static_cast<std::int32_t>(std::floor(ref.position[0] / m_cellIndex.cellWorldSize)),
                        static_cast<std::int32_t>(std::floor(ref.position[1] / m_cellIndex.cellWorldSize))});
                }
                if (ref.hasTeleport) {
                    const auto owner = m_cellIndex.cellIndexByReferenceFormId.find(ref.teleportTargetRefFormId);
                    if (owner != m_cellIndex.cellIndexByReferenceFormId.end() &&
                        owner->second < m_cellIndex.cells.size() &&
                        isComposedCityGate(ref, entry, m_cellIndex.cells[owner->second],
                                           m_currentWorldspaceFormId)) {
                        m_composedSuppressedReferences.insert(ref.formId);
                        m_composedSuppressedReferences.insert(ref.teleportTargetRefFormId);
                        if (std::getenv("ODAI_STREAMING_CELL_EVIDENCE") != nullptr) {
                            VOX_LOGI("streamer") << "composition-suppression reason=city-gate world="
                                << entry.worldspaceFormId << " cell=" << entry.cellFormId
                                << " ref=" << ref.formId << " pairedRef=" << ref.teleportTargetRefFormId;
                        }
                    }
                }
            }
        }
    }
    if (!m_composedWorldspaces.empty()) {
        // Stable cache identity includes every content-policy shape exclusion.
        std::vector<std::string> shapeIdentity;
        for (const auto& [model, shapes] : m_composedExcludedShapes) {
            for (const auto& shape : shapes) shapeIdentity.push_back(model + ":" + shape);
        }
        std::sort(shapeIdentity.begin(), shapeIdentity.end());
        for (const auto& identity : shapeIdentity) compositionIdentity += identity + "\n";
        std::vector<std::string> apertureIdentity;
        for (const auto& [model, box] : m_composedApertures) {
            std::string identity = model;
            for (const auto value : box) identity += ":" + std::to_string(value);
            apertureIdentity.push_back(identity);
        }
        std::sort(apertureIdentity.begin(), apertureIdentity.end());
        for (const auto& identity : apertureIdentity) compositionIdentity += identity + "\n";
        std::unordered_set<std::string> proxyModels;
        for (auto path : m_composedProxyModels) {
            std::replace(path.begin(), path.end(), '/', '\\');
            path = toLowerAscii(path);
            proxyModels.insert(path);
            compositionIdentity += path + "\n";
        }
        // Survey parent placements once, including persistent architecture.
        // Exact duplicate source placements and explicitly inventoried proxy
        // models are omitted before geometry, collision or door publication.
        for (const auto& entry : m_cellIndex.cells) {
            if (entry.isInterior || entry.worldspaceFormId != m_currentWorldspaceFormId || entry.childrenGroupSize == 0u) continue;
            if (entry.hasGridCoords && !compositionCoordinates.contains({entry.gridX, entry.gridZ})) continue;
            EsmReader reader;
            FalloutCellRecord record;
            if (!(m_useLoadOrder ? extractFalloutCellMerged(m_cellIndex, m_loadOrder, entry, record, outError)
                : (reader.open(m_esmPath) && extractFalloutCellAt(reader, entry, record, outError)))) {
                if (outError.empty()) outError = reader.lastError();
                return false;
            }
            for (const auto& ref : record.references) {
                const auto model = m_worldTables.staticModelPaths.find(ref.baseFormId);
                const bool proxy = model != m_worldTables.staticModelPaths.end() &&
                    proxyModels.contains(toLowerAscii(model->second));
                const bool duplicate = std::any_of(childPlacements.begin(), childPlacements.end(),
                    [&](const auto& child) { return sameWorldspacePlacement(ref, child); });
                if (proxy || duplicate) {
                    m_composedSuppressedReferences.insert(ref.formId);
                    if (std::getenv("ODAI_STREAMING_CELL_EVIDENCE") != nullptr) {
                        VOX_LOGI("streamer") << "composition-suppression reason=" << (proxy ? "proxy" : "duplicate")
                            << " world=" << entry.worldspaceFormId << " cell=" << entry.cellFormId
                            << " ref=" << ref.formId << " base=" << ref.baseFormId;
                    }
                }
            }
        }
        VOX_LOGI("streamer") << "worldspace composition: children=" << m_composedWorldspaces.size()
            << " childPlacements=" << childPlacements.size()
            << " suppressedRefs=" << m_composedSuppressedReferences.size();
        m_composedCoordinates = std::move(compositionCoordinates);
    }

    // Child-world persistent architecture has no grid coordinate and cannot
    // enter the distance-based load ring. Keep it resident on ordinary launches
    // and door transitions as well as showcase launches.
    setPinnedCells({});

    m_resolvedCacheDirectory.clear();
    if (!m_cacheDirectory.empty()) {
        // Composition has its own cache namespace; ordinary source-world
        // caches and serialized scene layouts remain untouched.
        std::uint64_t compositionHash = 14695981039346656037ull;
        for (const unsigned char byte : compositionIdentity) {
            compositionHash ^= byte;
            compositionHash *= 1099511628211ull;
        }
        const std::string cacheWorld = loweredWorldspace + (compositionIdentity.empty()
            ? std::string() : "-composed-" + std::to_string(compositionHash));
        const std::filesystem::path candidate =
            m_cacheDirectory /
            pluginFingerprint(m_esmPath, m_assets.modFingerprint(), m_maxTextureSize,
                              m_useLoadOrder ? m_loadOrder.fingerprint() : std::string(),
                              m_worldTables.oblivionTreeBillboardPreview) /
            (cacheWorld + (m_worldTables.oblivionTreeMeshPreview ? "-spt-mesh-preview-v11" : ""));
        std::error_code createError;
        std::filesystem::create_directories(candidate, createError);
        if (createError) {
            VOX_LOGW("streamer") << "cell cache disabled: cannot create " << candidate.string()
                                 << ": " << createError.message();
        } else {
            m_resolvedCacheDirectory = candidate;
            VOX_LOGI("streamer") << "cell cache at " << candidate.string();
        }
    }
    return true;
}

bool CellStreamer::selectWorldspace(
    const std::string& worldspaceEditorId,
    render::Renderer& renderer,
    std::string& outError) {
    if (m_jobs == nullptr) {
        outError = "cell streamer is not open";
        return false;
    }
    if (!hasWorldspace(worldspaceEditorId)) {
        outError = "no worldspace named \"" + worldspaceEditorId + "\" in " +
                   m_esmPath.string();
        return false;
    }
    waitIdle();
    {
        std::lock_guard<std::mutex> lock(m_pending->mutex);
        if (m_pending->active && m_pending->active->chunkIndex != render::Renderer::kInvalidImportedChunkIndex)
            renderer.removeImportedSceneChunk(m_pending->active->chunkIndex);
        m_pending->active.reset();
        m_pending->completed.clear();
        m_pending->nextPublication = m_pending->nextRequest;
    }
    for (const auto& [cell, chunk] : m_residentChunks) {
        renderer.removeImportedSceneChunk(chunk);
        if (m_onCellEvicted) {
            m_onCellEvicted(cell);
        }
        if (m_onAmbientEmittersEvicted) {
            m_onAmbientEmittersEvicted(cell);
        }
    }
    m_residentChunks.clear();
    if (!configureWorldspace(worldspaceEditorId, outError)) {
        return false;
    }
    VOX_LOGI("streamer") << "selected worldspace " << worldspaceEditorId << ": "
                         << m_availableCells.size() << " exterior cells";
    return true;
}

bool CellStreamer::hasWorldspace(const std::string& worldspaceEditorId) const {
    std::string lowered = worldspaceEditorId;
    for (char& c : lowered) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return m_worldTables.worldspaceFormIdsByEditorId.contains(lowered);
}

std::vector<std::string> CellStreamer::currentWorldspaceEditorIdAncestry() const {
    return worldspaceEditorIdAncestry(m_worldTables, m_currentWorldspaceFormId);
}

void CellStreamer::setPinnedCells(const std::vector<CellCoord>& cells) {
    std::vector<CellCoord> pinned = cells;
    const FalloutWorldspaceRecord* world =
        m_worldTables.findWorldspace(m_currentWorldspaceFormId);
    if (world != nullptr && (world->parentWorldspaceFormId != 0u || !m_composedWorldspaces.empty()) &&
        m_availableCells.contains(persistentExteriorCellCoord())) {
        pinned.push_back(persistentExteriorCellCoord());
    }
    m_planner.setPinnedCells(pinned);
}

bool CellStreamer::hasChildWorldspaceCellInRange(
    std::int32_t minCellX, std::int32_t minCellZ,
    std::int32_t maxCellX, std::int32_t maxCellZ) const {
    if (m_currentWorldspaceFormId == 0u) {
        return false;
    }
    const std::int32_t rangeMinX = std::min(minCellX, maxCellX);
    const std::int32_t rangeMinZ = std::min(minCellZ, maxCellZ);
    const std::int32_t rangeMaxX = std::max(minCellX, maxCellX);
    const std::int32_t rangeMaxZ = std::max(minCellZ, maxCellZ);

    for (const FalloutCellIndexEntry& cell : m_cellIndex.cells) {
        if (cell.isInterior || !cell.hasGridCoords ||
            cell.gridX < rangeMinX || cell.gridX > rangeMaxX ||
            cell.gridZ < rangeMinZ || cell.gridZ > rangeMaxZ) {
            continue;
        }
        const FalloutWorldspaceRecord* worldspace =
            m_worldTables.findWorldspace(cell.worldspaceFormId);
        if (worldspace != nullptr &&
            worldspace->parentWorldspaceFormId == m_currentWorldspaceFormId) {
            return true;
        }
    }
    return false;
}

bool CellStreamer::referenceBelongsToCurrentWorldspace(
    std::uint32_t referenceFormId) const {
    const auto owner = m_cellIndex.cellIndexByReferenceFormId.find(referenceFormId);
    if (owner == m_cellIndex.cellIndexByReferenceFormId.end() ||
        owner->second >= m_cellIndex.cells.size()) {
        return false;
    }
    const FalloutCellIndexEntry& cell = m_cellIndex.cells[owner->second];
    return !cell.isInterior && !m_composedSuppressedReferences.contains(referenceFormId) &&
        (cell.worldspaceFormId == m_currentWorldspaceFormId || m_composedWorldspaces.contains(cell.worldspaceFormId));
}

bool CellStreamer::referenceBelongsToResidentExteriorCell(
    std::uint32_t referenceFormId) const {
    const auto owner = m_cellIndex.cellIndexByReferenceFormId.find(referenceFormId);
    if (owner == m_cellIndex.cellIndexByReferenceFormId.end() ||
        owner->second >= m_cellIndex.cells.size()) {
        return false;
    }
    const FalloutCellIndexEntry& cell = m_cellIndex.cells[owner->second];
    return !cell.isInterior &&
           (cell.worldspaceFormId == m_currentWorldspaceFormId || m_composedWorldspaces.contains(cell.worldspaceFormId)) &&
           !m_composedSuppressedReferences.contains(referenceFormId) &&
           m_planner.isResident(cell.hasGridCoords ? CellCoord{cell.gridX, cell.gridZ}
                                                 : persistentExteriorCellCoord());
}

bool CellStreamer::referenceBelongsToInterior(
    std::uint32_t referenceFormId, const std::string& interiorEditorId) const {
    const auto owner = m_cellIndex.cellIndexByReferenceFormId.find(referenceFormId);
    if (owner == m_cellIndex.cellIndexByReferenceFormId.end() ||
        owner->second >= m_cellIndex.cells.size()) {
        return false;
    }
    const FalloutCellIndexEntry& cell = m_cellIndex.cells[owner->second];
    return cell.isInterior &&
           toLowerAscii(cell.editorId) == toLowerAscii(interiorEditorId);
}

std::optional<ReferenceCellOwnership> CellStreamer::referenceCellOwnership(
    std::uint32_t referenceFormId) const {
    const auto owner = m_cellIndex.cellIndexByReferenceFormId.find(referenceFormId);
    if (owner == m_cellIndex.cellIndexByReferenceFormId.end() ||
        owner->second >= m_cellIndex.cells.size()) {
        return std::nullopt;
    }
    const FalloutCellIndexEntry& cell = m_cellIndex.cells[owner->second];
    return ReferenceCellOwnership{
        cell.cellFormId, cell.worldspaceFormId, cell.locationFormId,
        cell.gridX, cell.gridZ, cell.hasGridCoords, cell.isInterior,
        cell.editorId};
}

bool CellStreamer::isExteriorCellResident(
    std::uint32_t worldspaceFormId,
    std::int32_t gridX,
    std::int32_t gridZ) const {
    return worldspaceFormId != 0u &&
        worldspaceFormId == m_currentWorldspaceFormId &&
        m_planner.isResident(CellCoord{gridX, gridZ});
}

std::uint32_t CellStreamer::locationFormIdAtFallout(
    float falloutX, float falloutY) const {
    if (!std::isfinite(falloutX) || !std::isfinite(falloutY) ||
        m_cellIndex.cellWorldSize <= 0.0f) {
        return 0u;
    }
    const CellCoord coordinate{
        static_cast<std::int32_t>(std::floor(falloutX / m_cellIndex.cellWorldSize)),
        static_cast<std::int32_t>(std::floor(falloutY / m_cellIndex.cellWorldSize))};
    const auto found = m_availableCells.find(coordinate);
    return found == m_availableCells.end()
        ? 0u : m_cellIndex.cells[found->second].locationFormId;
}

std::uint32_t CellStreamer::cellFormIdAtFallout(
    float falloutX, float falloutY) const {
    if (!std::isfinite(falloutX) || !std::isfinite(falloutY) ||
        m_cellIndex.cellWorldSize <= 0.0f) {
        return 0u;
    }
    const CellCoord coordinate{
        static_cast<std::int32_t>(std::floor(falloutX / m_cellIndex.cellWorldSize)),
        static_cast<std::int32_t>(std::floor(falloutY / m_cellIndex.cellWorldSize))};
    const auto found = m_availableCells.find(coordinate);
    return found == m_availableCells.end()
        ? 0u : m_cellIndex.cells[found->second].cellFormId;
}

std::uint32_t CellStreamer::locationFormIdForInterior(
    const std::string& interiorEditorId) const {
    const std::string wanted = toLowerAscii(interiorEditorId);
    for (const FalloutCellIndexEntry& entry : m_cellIndex.cells) {
        if (entry.isInterior && toLowerAscii(entry.editorId) == wanted) {
            return entry.locationFormId;
        }
    }
    return 0u;
}

std::uint32_t CellStreamer::cellFormIdForInterior(
    const std::string& interiorEditorId) const {
    const std::string wanted = toLowerAscii(interiorEditorId);
    for (const FalloutCellIndexEntry& entry : m_cellIndex.cells) {
        if (entry.isInterior && toLowerAscii(entry.editorId) == wanted) {
            return entry.cellFormId;
        }
    }
    return 0u;
}

std::vector<std::uint32_t> CellStreamer::residentLocationFormIds() const {
    std::vector<std::uint32_t> locations;
    locations.reserve(m_residentChunks.size());
    for (const auto& [coordinate, chunk] : m_residentChunks) {
        (void)chunk;
        const auto available = m_availableCells.find(coordinate);
        if (available == m_availableCells.end()) continue;
        const std::uint32_t location = m_cellIndex.cells[available->second].locationFormId;
        if (location != 0u) locations.push_back(location);
    }
    std::sort(locations.begin(), locations.end());
    locations.erase(std::unique(locations.begin(), locations.end()), locations.end());
    return locations;
}

bool CellStreamer::referencePositionEngineSpace(
    std::uint32_t resolvedReferenceFormId,
    float outPosition[3],
    std::string& outError, bool teleportDestination, float* outYawDegrees) const {
    const auto owner = m_cellIndex.cellIndexByReferenceFormId.find(resolvedReferenceFormId);
    if (owner == m_cellIndex.cellIndexByReferenceFormId.end() ||
        owner->second >= m_cellIndex.cells.size()) {
        outError = "reference has no indexed owning cell";
        return false;
    }
    FalloutCellRecord cell;
    if (m_useLoadOrder) {
        if (!extractFalloutCellMerged(
                m_cellIndex, m_loadOrder, m_cellIndex.cells[owner->second], cell, outError)) {
            return false;
        }
    } else {
        EsmReader reader;
        if (!reader.open(m_esmPath) || !extractFalloutCellAt(
                reader, m_cellIndex.cells[owner->second], cell, outError)) {
            if (outError.empty()) outError = reader.lastError();
            return false;
        }
    }
    const auto found = std::find_if(cell.references.begin(), cell.references.end(),
        [&](const FalloutPlacedReference& reference) {
            return reference.formId == resolvedReferenceFormId;
        });
    if (found == cell.references.end()) {
        outError = "reference is indexed but absent after winning-record merge";
        return false;
    }
    if (teleportDestination && (!found->hasTeleport || found->teleportTargetRefFormId == 0u)) {
        outError = "departure reference has no authored teleport destination";
        return false;
    }
    falloutToEngine(teleportDestination ? found->teleportPosition : found->position, outPosition);
    if (outYawDegrees) *outYawDegrees = -(teleportDestination
        ? found->teleportRotationRadians[2] : found->rotationRadians[2]) * (180.0f / 3.14159265358979323846f);
    outError.clear();
    return true;
}

bool CellStreamer::referenceGameplayData(
    std::uint32_t resolvedReferenceFormId,
    std::uint32_t& outBaseFormId,
    std::vector<std::uint8_t>& outVmadBytes,
    std::size_t& outSourcePluginIndex,
    std::string& outError) const {
    const auto owner = m_cellIndex.cellIndexByReferenceFormId.find(resolvedReferenceFormId);
    if (owner == m_cellIndex.cellIndexByReferenceFormId.end() ||
        owner->second >= m_cellIndex.cells.size()) {
        outError = "reference has no indexed owning cell";
        return false;
    }
    FalloutCellRecord cell;
    if (m_useLoadOrder) {
        if (!extractFalloutCellMerged(
                m_cellIndex, m_loadOrder, m_cellIndex.cells[owner->second], cell, outError)) {
            return false;
        }
    } else {
        EsmReader reader;
        if (!reader.open(m_esmPath) || !extractFalloutCellAt(
                reader, m_cellIndex.cells[owner->second], cell, outError)) {
            if (outError.empty()) outError = reader.lastError();
            return false;
        }
    }
    const auto found = std::find_if(cell.references.begin(), cell.references.end(),
        [&](const FalloutPlacedReference& reference) {
            return reference.formId == resolvedReferenceFormId;
        });
    if (found == cell.references.end()) {
        outError = "reference is indexed but absent after winning-record merge";
        return false;
    }
    outBaseFormId = found->baseFormId;
    outVmadBytes = found->vmadBytes;
    outSourcePluginIndex = found->sourcePluginIndex;
    outError.clear();
    return true;
}

void CellStreamer::update(
    render::Renderer& renderer, const float position[3], const float velocity[3],
    core::PublicationBudget* publicationBudget) {
    const core::Stopwatch updateTimer;
    m_stats.lastUpdateMs = 0.0f;
    m_stats.lastUploadMs = 0.0f;
    m_stats.lastCallbacksMs = 0.0f;
    m_stats.lastEvictionMs = 0.0f;
    m_stats.lastRendererRemoveMs = 0.0f;
    m_stats.lastEvictionCallbacksMs = 0.0f;
    if (m_jobs == nullptr) {
        m_stats.lastApplyMs = 0.0f;
        return;
    }

    // Update the centre before accepting completed work. A teleport or a fast
    // boundary crossing can make a result obsolete since the previous frame;
    // accepting it against the old centre uploads a chunk only to evict it
    // immediately below, causing an avoidable main-thread stall.
    m_planner.update(position, velocity);
    const core::Stopwatch evictionTimer;
    for (const CellCoord& cell : m_planner.cellsToEvict()) {
        core::PublicationBudget::Slice publicationSlice(publicationBudget, core::PublicationStage::Retirement);
        if (!publicationSlice) break;
        const auto resident = m_residentChunks.find(cell);
        if (resident != m_residentChunks.end()) {
            const core::Stopwatch removeTimer;
            renderer.removeImportedSceneChunk(resident->second);
            m_stats.lastRendererRemoveMs += removeTimer.elapsedMs();
            m_residentChunks.erase(resident);
        }
        // Empty geometry cells can still own NAVM records and therefore never
        // get a renderer chunk. Eviction must retire their navigation too.
        const core::Stopwatch callbackTimer;
        if (m_onCellEvicted) {
            m_onCellEvicted(cell);
        }
        if (m_onAmbientEmittersEvicted) {
            m_onAmbientEmittersEvicted(cell);
        }
        m_stats.lastEvictionCallbacksMs += callbackTimer.elapsedMs();
        m_planner.markEvicted(cell);
        if (std::getenv("ODAI_STREAMING_CELL_EVIDENCE") != nullptr) {
            const auto available = m_availableCells.find(cell);
            if (available != m_availableCells.end()) {
                const auto& entry = m_cellIndex.cells[available->second];
                VOX_LOGI("streamer") << "cell-evidence event=evicted world=" << entry.worldspaceFormId
                                     << " cell=" << entry.cellFormId << " x=" << cell.x << " z=" << cell.z;
                if (const auto sources = m_composedCells.find(cell); sources != m_composedCells.end()) {
                    for (const auto index : sources->second) {
                        const auto& source = m_cellIndex.cells[index];
                        VOX_LOGI("streamer") << "cell-evidence event=evicted world=" << source.worldspaceFormId
                            << " cell=" << source.cellFormId << " x=" << cell.x << " z=" << cell.z;
                    }
                }
            }
        }
    }
    m_stats.lastEvictionMs = evictionTimer.elapsedMs();

    // Retire before admitting arrivals so continuous loading cannot starve
    // release of old resources. Replan after publication frees loading slots.
    applyCompletedLoads(renderer, publicationBudget);
    m_planner.update(position, velocity);

    for (const CellCoord& cell : m_planner.cellsToLoad()) {
        const auto available = m_availableCells.find(cell);
        if (available == m_availableCells.end()) {
            // No scene for this cell: the worldspace is not a rectangle. Record
            // it so the planner never proposes it again.
            m_planner.markUnavailable(cell);
            continue;
        }

        m_planner.markLoadStarted(cell);
        const FalloutCellIndexEntry entry = m_cellIndex.cells[available->second];
        std::vector<FalloutCellIndexEntry> compositionEntries;
        if (const auto extra = m_composedCells.find(cell); extra != m_composedCells.end()) {
            for (const auto index : extra->second) compositionEntries.push_back(m_cellIndex.cells[index]);
        }
        const auto suppressedReferences = m_composedSuppressedReferences;
        const auto excludedShapes = m_composedExcludedShapes;
        const auto modelApertures = m_composedApertures;
        const auto publicationWorldspace = m_currentWorldspaceFormId;
        const auto compositionCoordinates = m_composedCoordinates;
        const auto cellWorldSize = m_cellIndex.cellWorldSize;
        const std::filesystem::path esmPath = m_esmPath;
        // Both are copied per job rather than referenced: the streamer can be
        // destroyed while jobs are still in flight, and these are small (a path
        // list and a per-plugin index remap table).
        const FalloutCellIndex* cellIndex = &m_cellIndex;
        const FalloutLoadOrder* loadOrder = m_useLoadOrder ? &m_loadOrder : nullptr;
        const FalloutAssetSource* assets = &m_assets;
        const FalloutWorldTables* tables = &m_worldTables;
        std::shared_ptr<Pending> pending = m_pending;
        {
            std::lock_guard<std::mutex> lock(pending->mutex);
            ++pending->inFlight;
        }
        std::filesystem::path cachePath;
        if (!m_resolvedCacheDirectory.empty()) {
            cachePath = m_resolvedCacheDirectory /
                        ("cell_" + cellAxisToken(cell.x) + "_" + cellAxisToken(cell.z) + ".bin");
        }
        DecodedTextureCache* textureCache = &m_textureCache;
        const std::uint32_t maxTextureSize = m_maxTextureSize;
        const CellPreparation prepareCell = m_prepareCell;
        const auto sequence = m_pending->nextRequest++;
        m_jobs->enqueue([sequence, prepareCell, pending, esmPath, entry, compositionEntries,
                         suppressedReferences, publicationWorldspace, cell, assets, tables, cachePath, textureCache,
                         compositionCoordinates, excludedShapes, modelApertures, cellWorldSize, maxTextureSize, cellIndex, loadOrder]() {
            const core::Stopwatch buildTimer;
            Pending::Result result;
            result.cell = cell;
            result.sequence = sequence;

            // Navigation is record data rather than rendered scene data, so it
            // is deliberately not baked into the geometry cache. Even a warm
            // cell does this cheap record extraction; it still skips the costly
            // NIF parsing and DDS decode that make up almost all build time.
            EsmReader reader;
            FalloutCellRecord record;
            const bool needBaseReader = loadOrder == nullptr;
            bool extracted = false;
            if (needBaseReader && !reader.open(esmPath)) {
                result.error = reader.lastError();
            } else {
                extracted = (loadOrder != nullptr)
                    ? extractFalloutCellMerged(
                          *cellIndex, *loadOrder, entry, record, result.error)
                    : extractFalloutCellAt(reader, entry, record, result.error);
            }
            if (extracted && !suppressedReferences.empty()) {
                filterComposedWorldspaceReferences(record, suppressedReferences);
            }
            if (extracted && !compositionCoordinates.empty() && !entry.hasGridCoords &&
                entry.worldspaceFormId == publicationWorldspace) {
                // Parent persistent references span the whole province. Only
                // carry those in the composed child's footprint into its
                // pinned persistent chunk, rather than preloading all Tamriel.
                std::erase_if(record.references, [&](const auto& ref) {
                    return !compositionCoordinates.contains({
                        static_cast<std::int32_t>(std::floor(ref.position[0] / cellWorldSize)),
                        static_cast<std::int32_t>(std::floor(ref.position[1] / cellWorldSize))});
                });
            }
            for (const auto& extra : compositionEntries) {
                if (!extracted) break;
                FalloutCellRecord child;
                extracted = loadOrder != nullptr
                    ? extractFalloutCellMerged(*cellIndex, *loadOrder, extra, child, result.error)
                    : extractFalloutCellAt(reader, extra, child, result.error);
                if (extracted) {
                    filterComposedWorldspaceReferences(child, suppressedReferences);
                    appendComposedWorldspaceCell(record, std::move(child));
                }
            }
            record.worldspaceFormId = publicationWorldspace;
            if (extracted) {
                result.soundEmitters = extractSoundEmitters(record, *tables);
            }

            if (extracted && !tables->morrowind) {
                for (auto& ref : record.references) {
                    if (!ref.hasEnableParent) continue;
                    if (initialReferenceEnabled(*cellIndex, ref.formId)) ref.recordFlags &= ~0x800u;
                    else ref.recordFlags |= 0x800u;
                }
            }
            if (extracted && !cachePath.empty()) {
                std::error_code existsError;
                if (std::filesystem::exists(cachePath, existsError) && !existsError) {
                    const core::Stopwatch cacheTimer;
                    if (loadImportedScene(cachePath, result.scene)) {
                        result.navMeshes = std::move(record.navMeshes);
                        result.succeeded = true;
                        result.fromCache = true;
                        result.cacheLoadMs = cacheTimer.elapsedMs();
                        result.buildMs = buildTimer.elapsedMs();
                        result.blendedParts = countBlendedDraws(result.scene);
                        result.presentation = scenePresentationCounts(result.scene);
                        // Counted from the loaded scene, like blendedParts
                        // above: this stat is the log line's whole evidence
                        // that water exists, and counting it only on the build
                        // path made every warm-cache run report waterCells=0
                        // while the water rendered fine -- which reads as the
                        // fix having regressed, twenty minutes after it
                        // demonstrably worked.
                        result.waterPatches = result.scene.waterPatches.size();
                        if (prepareCell) {
                            result.prepared = prepareCell(result.scene, record, result.error);
                            result.succeeded = result.prepared != nullptr;
                        }
                        if (result.succeeded) {
                            prepareImportedSceneVertexEncodings(result.scene);
                            result.textureKeys = prepareImportedTextureKeys(result.scene.textures);
                            result.geometry = render::prepareImportedSceneGeometry(result.scene, importedSceneSourceTagIsInterior(result.scene.sourceTag));
                        }
                        result.buildMs = buildTimer.elapsedMs();
                        std::lock_guard<std::mutex> lock(pending->mutex);
                        pending->completed.push_back(std::move(result));
                        if (pending->inFlight > 0u) {
                            --pending->inFlight;
                        }
                        if (pending->inFlight == 0u) {
                            pending->idle.notify_all();
                        }
                        return;
                    }
                    // A cache file that will not load is treated as a miss and
                    // overwritten below rather than reported as an error.
                    result.scene = ImportedScene{};
                }
            }

            if (extracted) {
                    CellSceneBuilder builder(*assets, *tables, textureCache);
                    builder.setMaxTextureSize(maxTextureSize);
                    builder.setExcludedModelShapes(excludedShapes);
                    builder.setModelApertures(modelApertures);
                    const std::vector<const FalloutCellRecord*> single{&record};
                    // A single cell is all the evidence there is for what the
                    // worldspace default ground texture should be; the cooker
                    // gets to survey a whole region for this.
                    builder.setFallbackLandTexture(builder.dominantLandTexture(single));
                    builder.addCellTerrain(record);
                    builder.addCellStatics(record);
                    builder.finish(result.scene);
                    appendResolvedDoors(record, *cellIndex, result.scene);
                    result.navMeshes = std::move(record.navMeshes);
                    result.succeeded = true;
                    result.effectMeshesSkipped = builder.stats().effectMeshesSkipped;
                    result.nodeParseFailures = builder.stats().nodeParseFailures;
                    result.droppedTerrainLayers = builder.stats().droppedTerrainLayers;
                    result.waterPatches = builder.stats().waterPatchesEmitted;
                    result.blendedParts = countBlendedDraws(result.scene);
                    result.presentation = scenePresentationCounts(result.scene);

                    if (!cachePath.empty()) {
                        // Write to a temporary and rename, so a crash or a second
                        // process mid-write cannot leave a truncated scene that a
                        // later run would load as real geometry.
                        const std::filesystem::path tempPath =
                            cachePath.string() + ".tmp" + std::to_string(
                                reinterpret_cast<std::uintptr_t>(&result));
                        if (saveImportedScene(result.scene, tempPath)) {
                            std::error_code renameError;
                            std::filesystem::rename(tempPath, cachePath, renameError);
                            if (renameError) {
                                std::error_code removeError;
                                std::filesystem::remove(tempPath, removeError);
                                result.cacheWriteFailed = true;
                            }
                        } else {
                            result.cacheWriteFailed = true;
                        }
                    }
            }
            if (result.succeeded && prepareCell) {
                result.prepared = prepareCell(result.scene, record, result.error);
                result.succeeded = result.prepared != nullptr;
            }
            if (result.succeeded) {
                prepareImportedSceneVertexEncodings(result.scene);
                result.textureKeys = prepareImportedTextureKeys(result.scene.textures);
                result.geometry = render::prepareImportedSceneGeometry(result.scene, importedSceneSourceTagIsInterior(result.scene.sourceTag));
            }
            result.buildMs = buildTimer.elapsedMs();

            std::lock_guard<std::mutex> lock(pending->mutex);
            pending->completed.push_back(std::move(result));
            if (pending->inFlight > 0u) {
                --pending->inFlight;
            }
            if (pending->inFlight == 0u) {
                pending->idle.notify_all();
            }
        });
    }
    m_stats.lastUpdateMs = updateTimer.elapsedMs();
}

void CellStreamer::applyCompletedLoads(render::Renderer& renderer, core::PublicationBudget* publicationBudget) {
    const core::Stopwatch applyTimer;
    std::size_t activated = 0;
    // A finite admission count also bounds work with a coarse or synthetic clock.
    for (std::size_t step = 0; step < 128; ++step) {
        core::PublicationBudget::Slice slice(publicationBudget, core::PublicationStage::Cell);
        if (!slice) break;
        if (!m_pending->active) {
            std::lock_guard<std::mutex> lock(m_pending->mutex);
            // Commit in request order, independent of worker completion order.
            const auto ready = std::find_if(m_pending->completed.begin(), m_pending->completed.end(),
                [&](const auto& result) { return result.sequence == m_pending->nextPublication; });
            if (ready == m_pending->completed.end()) break;
            m_pending->active = std::make_unique<Pending::Result>(std::move(*ready));
            m_pending->completed.erase(ready);
        }
        auto& result = *m_pending->active;
        const auto retire = [&]() {
            result.upload.reset(); // Vulkan guards must run on the renderer owner.
            auto retired = std::shared_ptr<Pending::Result>(std::move(m_pending->active));
            m_jobs->enqueue([retired = std::move(retired)] {});
            ++m_pending->nextPublication;
        };
        if (!result.succeeded || !m_planner.canPublish(result.cell)) {
            if (result.chunkIndex != render::Renderer::kInvalidImportedChunkIndex)
                renderer.removeImportedSceneChunk(result.chunkIndex);
            if (!result.succeeded) {
                ++m_stats.loadFailures;
                m_planner.markUnavailable(result.cell);
            } else m_planner.discardLoad(result.cell);
            retire();
            continue;
        }
        if (result.stage == Pending::Result::Stage::Prepared) {
            m_stats.lastBuildMs = result.buildMs;
            m_stats.worstBuildMs = std::max(m_stats.worstBuildMs, result.buildMs);
            if (result.fromCache) { ++m_stats.cacheHits; m_stats.lastCacheLoadMs = result.cacheLoadMs; }
            else ++m_stats.cacheMisses;
            m_stats.cacheWriteFailures += result.cacheWriteFailed;
            if (m_scenePresentationOverride) {
                m_scenePresentationOverride(result.scene);
                if (result.prepared) result.prepared->scenePresentationChanged = true;
                result.textureKeys.clear();
                result.geometry.reset();
                result.presentation = scenePresentationCounts(result.scene);
            }
            if (result.scene.packedIndices.empty()) {
                ++m_stats.emptyScenes;
                result.stage = Pending::Result::Stage::ActivationReady;
            } else {
                result.upload = renderer.beginImportedSceneChunk(result.scene, result.textureKeys,
                    result.geometry ? &*result.geometry : nullptr);
                result.stage = Pending::Result::Stage::Uploading;
            }
            continue;
        }
        if (result.stage == Pending::Result::Stage::Uploading) {
            const core::Stopwatch timer;
            const auto progress = renderer.advanceImportedSceneChunk(result.upload);
            m_stats.lastUploadMs += timer.elapsedMs();
            using Stage = core::PublicationStage;
            switch (progress.stage) {
            case render::ImportedUploadStage::Textures: slice.setStage(Stage::CellTextures); break;
            case render::ImportedUploadStage::Vertices: slice.setStage(Stage::CellVertices); break;
            case render::ImportedUploadStage::Draws: slice.setStage(Stage::CellDraws); break;
            case render::ImportedUploadStage::Geometry: slice.setStage(Stage::CellGeometry); break;
            case render::ImportedUploadStage::Arena: slice.setStage(Stage::CellArena); break;
            case render::ImportedUploadStage::AwaitGpu: slice.setStage(Stage::CellAwaitGpu); break;
            case render::ImportedUploadStage::Publish: slice.setStage(Stage::CellPublish); break;
            }
            if (progress.status == render::ImportedUploadStatus::Failed) {
                result.succeeded = false;
                continue;
            }
            if (progress.status == render::ImportedUploadStatus::Pending) {
                if (progress.stage == render::ImportedUploadStage::AwaitGpu) break;
                continue;
            }
            result.chunkIndex = progress.chunkIndex;
            result.stage = Pending::Result::Stage::ActivationReady;
            continue;
        }
        // Collision/gameplay dependencies must exist before the planner reports
        // residency, including cells with no renderable geometry. Callback work
        // remains measured even when an indivisible callback overruns its slice.
        slice.setStage(core::PublicationStage::CellActivation);
        const core::Stopwatch callbackTimer;
        if (m_prepareActivation && !m_prepareActivation(result.cell, result.prepared)) {
            m_stats.lastCallbacksMs += callbackTimer.elapsedMs();
            break;
        }
        if (m_publishPreparedCell && result.prepared)
            m_publishPreparedCell(result.cell, std::move(result.prepared));
        if (m_onCellResident) m_onCellResident(result.cell, result.scene, result.navMeshes);
        if (m_onAmbientEmittersResident) m_onAmbientEmittersResident(result.cell, result.soundEmitters);
        m_stats.lastCallbacksMs += callbackTimer.elapsedMs();
        m_planner.markLoadFinished(result.cell);
        if (std::getenv("ODAI_STREAMING_CELL_EVIDENCE") != nullptr) {
            const auto available = m_availableCells.find(result.cell);
            if (available != m_availableCells.end()) {
                const auto& entry = m_cellIndex.cells[available->second];
                VOX_LOGI("streamer") << "cell-evidence event=resident world=" << entry.worldspaceFormId
                                     << " cell=" << entry.cellFormId << " x=" << result.cell.x << " z=" << result.cell.z
                                     << " renderable=" << (result.chunkIndex != render::Renderer::kInvalidImportedChunkIndex);
                if (const auto sources = m_composedCells.find(result.cell); sources != m_composedCells.end()) {
                    for (const auto index : sources->second) {
                        const auto& source = m_cellIndex.cells[index];
                        VOX_LOGI("streamer") << "cell-evidence event=resident world=" << source.worldspaceFormId
                            << " cell=" << source.cellFormId << " x=" << result.cell.x << " z=" << result.cell.z
                            << " renderable=" << (result.chunkIndex != render::Renderer::kInvalidImportedChunkIndex);
                    }
                }
            }
        }
        if (result.chunkIndex != render::Renderer::kInvalidImportedChunkIndex) {
            m_residentChunks.emplace(result.cell, result.chunkIndex);
            ++m_stats.scenesLoaded;
            m_stats.effectMeshesSkipped += result.effectMeshesSkipped;
            m_stats.nodeParseFailures += result.nodeParseFailures;
            m_stats.droppedTerrainLayers += result.droppedTerrainLayers;
            m_stats.waterPatchesLoaded += result.waterPatches;
            m_stats.blendedPartsLoaded += result.blendedParts;
            m_stats.alphaTestedPartsLoaded += result.presentation.alphaTestedParts;
            m_stats.bannerInstancesLoaded += result.presentation.bannerInstances;
            m_stats.vegetationInstancesLoaded += result.presentation.vegetationInstances;
            m_stats.flowingBowlSignInstancesLoaded +=
                result.presentation.flowingBowlSignInstances;
            m_stats.shipInstancesLoaded += result.presentation.shipInstances;
            m_stats.fireEmittersLoaded += result.presentation.fireEmitters;
            m_stats.localLightsLoaded += result.presentation.localLights;
            m_stats.geometryInstancesLoaded += result.presentation.geometryInstances;
        }
        retire();
        if (++activated >= std::max<std::size_t>(1u, m_planner.config().maxChunkAppliesPerFrame)) break;
    }
    m_stats.lastApplyMs = applyTimer.elapsedMs();
    m_stats.worstApplyMs = std::max(m_stats.worstApplyMs, m_stats.lastApplyMs);
}

namespace {

// Case-insensitive lookup of a cell by EditorID. Interiors are the only cells
// that reliably have one.
const FalloutCellIndexEntry* findCellByEditorId(
    const FalloutCellIndex& index, const std::string& editorId
) {
    std::string wanted = editorId;
    for (char& c : wanted) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    for (const FalloutCellIndexEntry& entry : index.cells) {
        if (entry.editorId.empty()) {
            continue;
        }
        std::string lowered = entry.editorId;
        for (char& c : lowered) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (lowered == wanted) {
            return &entry;
        }
    }
    return nullptr;
}

}  // namespace

bool CellStreamer::buildInteriorScene(
    const std::string& interiorEditorId,
    ImportedScene& outScene,
    InteriorScene& outInterior,
    std::string& outError
) {
    outScene = ImportedScene{};
    outInterior = InteriorScene{};
    outError.clear();

    const FalloutCellIndexEntry* entry = findCellByEditorId(m_cellIndex, interiorEditorId);
    if (entry == nullptr) {
        outError = "no cell named \"" + interiorEditorId + "\"";
        return false;
    }

    EsmReader reader;
    if (!m_useLoadOrder && !reader.open(m_esmPath)) {
        outError = reader.lastError();
        return false;
    }
    FalloutCellRecord record;
    const bool extracted = m_useLoadOrder
        ? extractFalloutCellMerged(m_cellIndex, m_loadOrder, *entry, record, outError)
        : extractFalloutCellAt(reader, *entry, record, outError);
    if (!extracted) {
        return false;
    }

    // The same builder the streaming jobs use, so an interior cannot drift from
    // how an exterior cell is made. No terrain pass and no fallback land
    // texture: an interior has no LAND record at all.
    CellSceneBuilder builder(m_assets, m_worldTables, &m_textureCache);
    builder.setMaxTextureSize(m_maxTextureSize);
    builder.addCellStatics(record);
    builder.finish(outScene);
    // The renderer uses this scene identity to retain interior geometry for
    // its world-space GI occupancy cache. The builder deliberately knows only
    // about geometry, so publish the cell kind at the streamer boundary.
    outScene.sourceTag = m_worldTables.morrowind ? "morrowind_interior" : "fnv_interior";
    appendResolvedDoors(record, m_cellIndex, outScene);
    outInterior.navMeshes = record.navMeshes;

    outInterior.hasLighting = record.hasLighting;
    outInterior.cellFlags = record.cellFlags;
    outInterior.showSky = (record.cellFlags & kCellFlagShowSky) != 0u;
    outInterior.useSkyLighting = (record.cellFlags & kCellFlagUseSkyLighting) != 0u;
    for (int channel = 0; channel < 3; ++channel) {
        outInterior.ambientColor[channel] = record.ambientColor[channel];
        outInterior.directionalColor[channel] = record.directionalColor[channel];
        outInterior.fogColor[channel] = record.fogColor[channel];
    }
    outInterior.fogNear = record.fogNear;
    outInterior.fogFar = record.fogFar;

    // Somewhere inside to stand: THE BIGGEST TRIANGLE OF THE ROOM'S OWN NAVMESH.
    //
    // Fallout authored a navmesh for every interior, and it is the exact answer
    // to "where can a person stand in here" -- no guessing, no clearance test.
    // The largest triangle is open floor rather than the strip behind a door or
    // the gap beside a bed, which is what makes its centroid a sane place to put
    // somebody.
    //
    // The first attempt stepped inward from the teleport door toward the
    // centroid of every reference in the cell, and it put the player's face
    // against a wall: a house is several rooms, so the average of its contents
    // is not reliably inside any of them, and the line to it crosses walls.
    const FalloutNavMeshRecord* bestMesh = nullptr;
    std::size_t bestTriangle = 0;
    double bestArea = 0.0;
    for (const FalloutNavMeshRecord& mesh : record.navMeshes) {
        const std::size_t vertexCount = mesh.vertices.size() / 3u;
        for (std::size_t t = 0; t < mesh.triangles.size(); ++t) {
            const FalloutNavMeshTriangle& tri = mesh.triangles[t];
            if (tri.vertex[0] >= vertexCount || tri.vertex[1] >= vertexCount ||
                tri.vertex[2] >= vertexCount) {
                continue;
            }
            const float* a = &mesh.vertices[static_cast<std::size_t>(tri.vertex[0]) * 3u];
            const float* b = &mesh.vertices[static_cast<std::size_t>(tri.vertex[1]) * 3u];
            const float* c = &mesh.vertices[static_cast<std::size_t>(tri.vertex[2]) * 3u];
            // Twice the area in the ground plane, which is all the comparison
            // needs -- Fallout's floors are flat enough that the horizontal
            // projection ranks them the same way the true area would.
            const double area = std::abs(
                (static_cast<double>(b[0] - a[0]) * static_cast<double>(c[1] - a[1])) -
                (static_cast<double>(c[0] - a[0]) * static_cast<double>(b[1] - a[1])));
            if (area > bestArea) {
                bestArea = area;
                bestMesh = &mesh;
                bestTriangle = t;
            }
        }
    }
    if (bestMesh != nullptr) {
        const FalloutNavMeshTriangle& tri = bestMesh->triangles[bestTriangle];
        float fallout[3] = {0.0f, 0.0f, 0.0f};
        for (int corner = 0; corner < 3; ++corner) {
            const float* v = &bestMesh->vertices[static_cast<std::size_t>(tri.vertex[corner]) * 3u];
            for (int axis = 0; axis < 3; ++axis) {
                fallout[axis] += v[axis] / 3.0f;
            }
        }
        falloutToEngine(fallout, outInterior.spawnPosition);
        // Face the room's teleport door, so the way out is the first thing in
        // view. Failing that, keep the default heading rather than inventing one.
        for (const FalloutPlacedReference& ref : record.references) {
            if (!ref.hasTeleport) {
                continue;
            }
            const float toDoorX = ref.position[0] - fallout[0];
            const float toDoorY = ref.position[1] - fallout[1];
            if ((toDoorX * toDoorX) + (toDoorY * toDoorY) > 1.0f) {
                // Engine space is (x, y, z) -> (x, z, -y), so a Fallout +y step
                // is an engine -z one; the yaw is measured in engine space
                // because that is what the camera reads.
                outInterior.spawnYawDegrees =
                    std::atan2(-toDoorY, toDoorX) * (180.0f / 3.14159265358979323846f);
            }
            break;
        }
        outInterior.hasSpawn = true;
    }

    // Some rooms have no usable authored NAVM even though both TES4's split
    // arrays and TES5's packed NVNM prefix are supported. The fallback is the
    // built geometry's own bounds: horizontally centred and low in the vertical
    // span so the camera starts near the ground floor rather than in the
    // rafters. Gravity and collision settle it onto the floor on the first tick.
    if (!outInterior.hasSpawn && !outScene.packedVertices.empty()) {
        outInterior.spawnPosition[0] = (outScene.boundsMin[0] + outScene.boundsMax[0]) * 0.5f;
        outInterior.spawnPosition[2] = (outScene.boundsMin[2] + outScene.boundsMax[2]) * 0.5f;
        outInterior.spawnPosition[1] =
            outScene.boundsMin[1] + ((outScene.boundsMax[1] - outScene.boundsMin[1]) * 0.15f);
        outInterior.hasSpawn = true;
        outInterior.spawnFromBounds = true;
    }

    const CellBuildStats& buildStats = builder.stats();
    const std::size_t droppedReferences =
        buildStats.referencesDroppedBaseNotFound +
        buildStats.referencesDroppedBaseHasNoModel +
        buildStats.referencesDroppedMeshUnresolved +
        buildStats.referencesDroppedMeshUnreadable;
    VOX_LOGI("streamer") << "interior " << interiorEditorId << ": " << record.references.size()
                         << " refs, " << outScene.packedVertices.size() << " verts, ambient ("
                         << static_cast<int>(outInterior.ambientColor[0] * 255.0f) << ","
                         << static_cast<int>(outInterior.ambientColor[1] * 255.0f) << ","
                         << static_cast<int>(outInterior.ambientColor[2] * 255.0f) << ")"
                         << ", XCLL=" << (outInterior.hasLighting ? "applied" : "absent")
                         << ", showSky=" << (outInterior.showSky ? "yes" : "no")
                         << ", useSkyLighting=" << (outInterior.useSkyLighting ? "yes" : "no")
                         << ", droppedRefs=" << droppedReferences
                         << ", skippedShapes=" << buildStats.skippedGeometryShapes
                         << ", particleEmitters=" << buildStats.particleEmittersPlaced
                         << ", gravityCloth=" << buildStats.clothMeshesSettled
                         << ", nodeParseFailures=" << buildStats.nodeParseFailures
                         << ", unresolvedTextures=" << buildStats.unresolvedTexturePaths.size()
                         << (outInterior.hasSpawn
                                 ? (outInterior.spawnFromBounds
                                        ? ", spawn from geometry bounds (no navmesh)"
                                        : ", spawn from navmesh")
                                 : ", NO spawn -- camera left where it was")
                         << (outInterior.hasSpawn
                                 ? (" at engine (" + std::to_string(outInterior.spawnPosition[0]) +
                                    ", " + std::to_string(outInterior.spawnPosition[1]) + ", " +
                                    std::to_string(outInterior.spawnPosition[2]) + ")")
                                 : std::string())
                         << " bounds engine x[" << outScene.boundsMin[0] << ", "
                         << outScene.boundsMax[0] << "] y[" << outScene.boundsMin[1] << ", "
                         << outScene.boundsMax[1] << "] z[" << outScene.boundsMin[2] << ", "
                         << outScene.boundsMax[2] << "]";
    return true;
}

bool CellStreamer::hasInterior(const std::string& interiorEditorId) const {
    const FalloutCellIndexEntry* entry = findCellByEditorId(m_cellIndex, interiorEditorId);
    return entry != nullptr && entry->isInterior;
}

bool CellStreamer::spawnAtInteriorDoorEngineSpace(
    const std::string& interiorEditorId, float outPosition[3]) const {
    std::string wanted = interiorEditorId;
    for (char& c : wanted) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }

    const FalloutCellIndexEntry* interior = nullptr;
    for (const FalloutCellIndexEntry& entry : m_cellIndex.cells) {
        if (entry.editorId.empty()) {
            continue;
        }
        std::string lowered = entry.editorId;
        for (char& c : lowered) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (lowered == wanted) {
            interior = &entry;
            break;
        }
    }
    if (interior == nullptr) {
        VOX_LOGW("streamer") << "spawn: no cell named \"" << interiorEditorId << "\"";
        return false;
    }

    FalloutCellRecord record;
    std::string error;
    EsmReader reader;
    const bool extracted = m_useLoadOrder
        ? extractFalloutCellMerged(m_cellIndex, m_loadOrder, *interior, record, error)
        : (reader.open(m_esmPath) && extractFalloutCellAt(reader, *interior, record, error));
    if (!extracted) {
        VOX_LOGW("streamer") << "spawn: could not read " << interiorEditorId << ": " << error;
        return false;
    }

    for (const FalloutPlacedReference& ref : record.references) {
        if (!ref.hasTeleport) {
            continue;
        }
        // XTEL's position is where the player arrives on the FAR side, i.e.
        // outside. Lift it to eye height: the recorded point is floor level.
        constexpr float kEyeHeightUnits = 120.0f;
        const float fallout[3] = {
            ref.teleportPosition[0], ref.teleportPosition[1],
            ref.teleportPosition[2] + kEyeHeightUnits};
        falloutToEngine(fallout, outPosition);
        VOX_LOGI("streamer") << "spawn: doorstep of " << interiorEditorId << " at Fallout ("
                             << fallout[0] << ", " << fallout[1] << ", " << fallout[2] << ")";
        return true;
    }
    VOX_LOGW("streamer") << "spawn: " << interiorEditorId << " has no teleport door";
    return false;
}

bool CellStreamer::spawnAtWorldspaceEntranceEngineSpace(
    const std::string& parentWorldspaceEditorId,
    const std::string& childWorldspaceEditorId,
    float outPosition[3], float& outYawDegrees) const {
    FalloutWorldspaceEntrance entrance;
    std::string error;
    const bool found = m_useLoadOrder
        ? findFalloutWorldspaceEntrance(
              m_cellIndex, m_worldTables, m_loadOrder,
              parentWorldspaceEditorId, childWorldspaceEditorId,
              entrance, error)
        : findFalloutWorldspaceEntrance(
              m_cellIndex, m_worldTables, m_esmPath,
              parentWorldspaceEditorId, childWorldspaceEditorId,
              entrance, error);
    if (!found) {
        VOX_LOGW("streamer") << "spawn: " << error;
        return false;
    }

    constexpr float kEyeHeightUnits = 120.0f;
    const float arrival[3] = {
        entrance.arrivalPosition[0], entrance.arrivalPosition[1],
        entrance.arrivalPosition[2] + kEyeHeightUnits};
    falloutToEngine(arrival, outPosition);
    constexpr float kRadiansToDegrees = 57.29577951308232f;
    outYawDegrees = -entrance.arrivalRotationRadians[2] * kRadiansToDegrees;
    VOX_LOGI("streamer") << "spawn: " << parentWorldspaceEditorId << " -> "
                          << childWorldspaceEditorId << " through paired refs 0x"
                          << std::hex << entrance.parentDoorFormId << "/0x"
                          << entrance.childDoorFormId << std::dec;
    return true;
}

void CellStreamer::engineToFallout(const float enginePosition[3], float outFallout[3]) {
    // Inverse of (x, y, z) -> (x, z, -y).
    outFallout[0] = enginePosition[0];
    outFallout[1] = -enginePosition[2];
    outFallout[2] = enginePosition[1];  // engine Y is the up axis
}

void CellStreamer::falloutToEngine(const float falloutPosition[3], float outEngine[3]) {
    outEngine[0] = falloutPosition[0];
    outEngine[1] = falloutPosition[2];  // Fallout Z is the up axis
    outEngine[2] = -falloutPosition[1];
}

bool CellStreamer::isStreamingIdle() const {
    if (!m_pending) {
        return true;
    }
    std::lock_guard<std::mutex> lock(m_pending->mutex);
    return m_pending->inFlight == 0u && m_pending->completed.empty() && !m_pending->active;
}

bool CellStreamer::buildOblivionDistantObjects(const OblivionDistantRequest& request,
    ImportedScene& scene, OblivionDistantStats& stats, std::string& error) const {
    return buildOblivionDistantScene(m_assets, m_worldTables, m_cellIndex,
        m_useLoadOrder ? &m_loadOrder : nullptr, m_esmPath, request, scene, stats, error);
}

bool CellStreamer::buildWaterGuardScene(
    const float enginePosition[3], int outerRadius,
    ImportedScene& outScene, std::string& outError) const {
    outScene = ImportedScene{};
    outScene.sourceTag = "water-guard:" + m_currentWorldspaceEditorId;
    outError.clear();
    if (m_jobs == nullptr || m_cellIndex.cellWorldSize <= 0.0f || outerRadius < 0) {
        outError = "water guard requires an open exterior streamer and a non-negative radius";
        return false;
    }
    float fallout[3] = {};
    engineToFallout(enginePosition, fallout);
    const CellCoord center{
        static_cast<std::int32_t>(std::floor(fallout[0] / m_cellIndex.cellWorldSize)),
        static_cast<std::int32_t>(std::floor(fallout[1] / m_cellIndex.cellWorldSize))};
    const int innerRadius = std::max(0, m_planner.config().loadRadius);
    CellSceneBuilder waterBuilder(m_assets, m_worldTables);
    std::size_t extractedCells = 0u;
    for (int dz = -outerRadius; dz <= outerRadius; ++dz) {
        for (int dx = -outerRadius; dx <= outerRadius; ++dx) {
            if (std::max(std::abs(dx), std::abs(dz)) <= innerRadius) continue;
            const CellCoord coordinate{center.x + dx, center.z + dz};
            const auto available = m_availableCells.find(coordinate);
            if (available == m_availableCells.end()) continue;
            const FalloutCellIndexEntry& entry = m_cellIndex.cells[available->second];
            FalloutCellRecord record;
            std::string extractError;
            const bool extracted = m_useLoadOrder
                ? extractFalloutCellMerged(
                      m_cellIndex, m_loadOrder, entry, record, extractError)
                : [&]() {
                      EsmReader reader;
                      return reader.open(m_esmPath) &&
                          extractFalloutCellAt(reader, entry, record, extractError);
                  }();
            if (!extracted) {
                outError = "water guard cell " + std::to_string(coordinate.x) + "," +
                    std::to_string(coordinate.z) + " failed: " + extractError;
                return false;
            }
            ++extractedCells;
            waterBuilder.addCellWater(record);
        }
    }
    waterBuilder.finish(outScene);
    outScene.sourceTag = "water-guard:" + m_currentWorldspaceEditorId;
    if (outScene.waterPatches.empty()) {
        outError = "water guard found no authored wet cells in " +
            std::to_string(extractedCells) + " candidates";
        return false;
    }
    return true;
}

bool CellStreamer::advanceWorldMapTerrain(WorldMapTerrain& terrain, std::string& error) const {
    constexpr int samples = 8;
    if (terrain.complete) return true;
    const auto cachePath = m_resolvedCacheDirectory / "world-map-v1.bin";
    if (terrain.cells.empty()) {
        terrain.started = std::chrono::steady_clock::now();
        if (!m_resolvedCacheDirectory.empty() && loadWorldMapRaster(cachePath, terrain)) {
            terrain.complete = true;
            VOX_LOGI("map") << "loaded cached landscape in " << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - terrain.started).count() << " ms: " << cachePath.string();
            return true;
        }
        int maxX = -100000, maxY = -100000;
        terrain.minX = terrain.minY = 100000;
        for (const auto& [cell, index] : m_availableCells) {
            (void)index;
            if (cell == persistentExteriorCellCoord()) continue;
            terrain.cells.push_back(cell);
            terrain.minX = std::min(terrain.minX, cell.x);
            terrain.minY = std::min(terrain.minY, cell.z);
            maxX = std::max(maxX, cell.x); maxY = std::max(maxY, cell.z);
        }
        terrain.cellsX = maxX - terrain.minX + 1; terrain.cellsY = maxY - terrain.minY + 1;
        if (terrain.cells.empty() || terrain.cellsX > 256 || terrain.cellsY > 256) {
            error = "World map landscape bounds are empty or exceed 256 cells.";
            terrain.complete = true;
            return false;
        }
        terrain.width = terrain.cellsX * samples; terrain.height = terrain.cellsY * samples;
        terrain.heights.assign(std::size_t(terrain.width) * terrain.height, -32000.f);
        terrain.water.assign(terrain.heights.size(), 0);
    }
    EsmReader reader;
    if (!m_useLoadOrder && !reader.open(m_esmPath)) { error = reader.lastError(); return false; }
    std::map<std::size_t, std::unique_ptr<EsmReader>> readers;
    const auto end = std::min(terrain.cells.size(), terrain.cursor + 64);
    for (; terrain.cursor < end; ++terrain.cursor) {
        const auto cell = terrain.cells[terrain.cursor];
        const auto& entry = m_cellIndex.cells[m_availableCells.at(cell)];
        FalloutCellRecord record;
        std::string detail;
        bool ok = true;
        if (m_useLoadOrder) {
            // Only the last contribution containing LAND wins. Reference-only
            // overrides need not instantiate thousands of placed objects.
            for (auto contribution = entry.contributions.rbegin(); contribution != entry.contributions.rend(); ++contribution) {
                if (contribution->pluginIndex >= m_cellIndex.pluginPaths.size()) continue;
                auto& source = readers[contribution->pluginIndex];
                if (!source) {
                    source = std::make_unique<EsmReader>();
                    if (!source->open(m_cellIndex.pluginPaths[contribution->pluginIndex])) { ok = false; break; }
                }
                auto single = entry;
                single.childrenGroupOffset = contribution->childrenGroupOffset;
                single.childrenGroupSize = contribution->childrenGroupSize;
                single.landRecordOffset = contribution->landRecordOffset;
                single.landRecordSize = contribution->landRecordSize;
                ok = extractFalloutLandscapeAt(*source, single, record, detail);
                if (!ok || record.land) break;
            }
        } else ok = extractFalloutLandscapeAt(reader, entry, record, detail);
        if (!ok) { error = "Map landscape read failed: " + detail; return false; }
        if (!record.land || !record.land->hasHeights) continue;
        const auto& land = *record.land;
        for (int y = 0; y < samples; ++y) for (int x = 0; x < samples; ++x) {
            const int sx = (x * (land.gridSize - 1)) / samples, sy = (y * (land.gridSize - 1)) / samples;
            const int px = (cell.x - terrain.minX) * samples + x;
            const int py = terrain.height - 1 - ((cell.z - terrain.minY) * samples + y);
            const auto pixel = std::size_t(py) * terrain.width + px;
            terrain.heights[pixel] = land.heights[sy * land.gridSize + sx];
            terrain.water[pixel] = entry.hasWater && terrain.heights[pixel] < entry.waterHeight;
        }
    }
    terrain.complete = terrain.cursor == terrain.cells.size();
    if (terrain.complete && !m_resolvedCacheDirectory.empty()) {
        if (saveWorldMapRaster(cachePath, terrain)) VOX_LOGI("map") << "cached landscape after " << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - terrain.started).count() << " ms: " << cachePath.string();
        else VOX_LOGW("map") << "could not cache landscape " << cachePath.string();
    }
    return true;
}

bool CellStreamer::suggestedSpawnEngineSpace(float outPosition[3]) const {
    if (m_availableCells.empty()) {
        return false;
    }
    std::int64_t sumX = 0;
    std::int64_t sumZ = 0;
    std::int64_t count = 0;
    for (const auto& [cell, entryIndex] : m_availableCells) {
        (void)entryIndex;
        if (cell == persistentExteriorCellCoord()) continue;
        ++count;
        sumX += cell.x;
        sumZ += cell.z;
    }
    if (count == 0) return false;
    CellCoord centre{
        static_cast<std::int32_t>(sumX / count), static_cast<std::int32_t>(sumZ / count)};

    // Walk outward from the centroid for a cell that has BOTH a scene and a
    // LAND record. Neither is guaranteed: the streamable set is sparse, and
    // plenty of exterior cells carry references but no terrain at all. Spawning
    // on the centroid regardless is how the camera ended up under the map --
    // the height fell back to a guess while the surrounding cells were
    // thousands of units higher.
    EsmReader reader;
    const bool readerOpen = m_useLoadOrder || reader.open(m_esmPath);
    if (!readerOpen) {
        VOX_LOGW("streamer") << "spawn: cannot open plugin: " << reader.lastError();
    }

    constexpr std::int32_t kMaxSpawnSearchRings = 24;
    CellCoord chosen = centre;
    float terrainHeight = 0.0f;
    bool haveHeight = false;
    float contentHeight = 0.0f;
    bool haveContentHeight = false;
    // Keep looking until a cell with something PLACED in it turns up, keeping
    // the first cell that merely had terrain as a fallback. Stopping at the
    // first terrain is what put the Megaton spawn in an empty edge cell whose
    // ground is nine thousand units below the town.
    bool haveContent = false;
    for (std::int32_t ring = 0; ring <= kMaxSpawnSearchRings && !haveContent; ++ring) {
        for (std::int32_t dz = -ring; dz <= ring && !haveContent; ++dz) {
            for (std::int32_t dx = -ring; dx <= ring && !haveContent; ++dx) {
                // Only the ring's perimeter; the interior was covered already.
                if (ring != 0 && std::abs(dx) != ring && std::abs(dz) != ring) {
                    continue;
                }
                const CellCoord candidate{centre.x + dx, centre.z + dz};
                const auto found = m_availableCells.find(candidate);
                if (found == m_availableCells.end() || !readerOpen) {
                    continue;
                }
                FalloutCellRecord record;
                std::string error;
                const bool extracted = m_useLoadOrder
                    ? extractFalloutCellMerged(
                          m_cellIndex, m_loadOrder, m_cellIndex.cells[found->second], record, error)
                    : extractFalloutCellAt(
                          reader, m_cellIndex.cells[found->second], record, error);
                if (!extracted ||
                    record.land == nullptr || !record.land->hasHeights) {
                    continue;
                }
                const float candidatePeak = *std::max_element(
                    std::begin(record.land->heights), std::end(record.land->heights));
                // WHAT IS PLACED IN THE CELL, not just what the terrain does.
                // Megaton is a town built inside a crater out of scrap: its
                // LAND peaks at 2872 while the town itself sits at ~12900, so
                // spawning above the terrain put the camera nine thousand units
                // underneath everything and looking at a bare white hill.
                //
                // The MEDIAN reference height rather than the maximum, because
                // a worldspace is entitled to one marker parked in the sky and
                // the maximum would follow it. Where content sits on the ground
                // -- the Capital Wasteland, the Mojave -- the median lands at
                // ground level and the terrain peak still wins, so this changes
                // nothing there.
                std::vector<float> referenceHeights;
                referenceHeights.reserve(record.references.size());
                for (const FalloutPlacedReference& reference : record.references) {
                    referenceHeights.push_back(reference.position[2]);
                }
                if (referenceHeights.empty()) {
                    // Terrain but nothing on it: remember it and keep looking.
                    if (!haveHeight) {
                        chosen = candidate;
                        terrainHeight = candidatePeak;
                        haveHeight = true;
                    }
                    continue;
                }
                const std::size_t middle = referenceHeights.size() / 2u;
                std::nth_element(
                    referenceHeights.begin(), referenceHeights.begin() + middle,
                    referenceHeights.end());
                chosen = candidate;
                terrainHeight = candidatePeak;
                contentHeight = referenceHeights[middle];
                haveHeight = true;
                haveContentHeight = true;
                haveContent = true;
            }
        }
    }

    if (!haveHeight) {
        VOX_LOGW("streamer") << "spawn: no cell with terrain within " << kMaxSpawnSearchRings
                             << " rings of the centre; falling back to a guessed height";
    } else {
        VOX_LOGI("streamer") << "spawn: cell " << chosen.x << "," << chosen.z
                             << " peak terrain height " << terrainHeight
                             << (haveContentHeight
                                     ? (", median placed height " + std::to_string(contentHeight))
                                     : std::string(", nothing placed"));
    }

    const float cellSize = m_planner.config().cellSize;
    float fallout[3] = {
        (static_cast<float>(chosen.x) + 0.5f) * cellSize,
        (static_cast<float>(chosen.z) + 0.5f) * cellSize,
        0.0f};
    // Clear of the cell's HIGHEST post, not its average, so a ridge running
    // through the cell does not swallow the camera.
    constexpr float kSpawnClearanceUnits = 600.0f;
    float groundHeight = haveHeight ? terrainHeight : 12000.0f;
    if (haveContentHeight) {
        groundHeight = std::max(groundHeight, contentHeight);
    }
    fallout[2] = groundHeight + kSpawnClearanceUnits;

    falloutToEngine(fallout, outPosition);
    return true;
}

void CellStreamer::waitIdle() {
    if (m_pending == nullptr) {
        return;
    }
    std::unique_lock<std::mutex> lock(m_pending->mutex);
    m_pending->idle.wait(lock, [this]() { return m_pending->inFlight == 0u; });
}

void CellStreamer::resolveLocalizedRegionNames() {
    const bool haveLocalizedMarkers = std::any_of(
        m_cellIndex.mapMarkers.begin(), m_cellIndex.mapMarkers.end(),
        [](const FalloutMapMarkerRecord& marker) { return marker.nameStringId != 0u; });
    if (m_worldTables.regionNameStringIdsByFormId.empty() && !haveLocalizedMarkers) {
        return;  // no plugin here stores its region names as string IDs
    }
    // Which plugin a region came from decides which table to look it up in:
    // string IDs are local to the file that stored them, exactly like a
    // formID's mod index. After remapping, the formID's high byte IS the global
    // load-order position, so it names the plugin directly.
    const auto pluginFileNameFor = [this](std::uint32_t formId) -> std::string {
        if (!m_useLoadOrder) {
            return m_esmPath.filename().string();
        }
        const FalloutLoadOrderEntry* entry = m_loadOrder.ownerOf(formId);
        return entry != nullptr && entry->header.isLocalized
            ? entry->header.fileName
            : std::string();
    };
    if (!m_useLoadOrder) {
        // The single-plugin path never reads a TES4 header, so ask for one.
        // Cheap: a few hundred bytes at the front of the file.
        FalloutPluginHeader header{};
        std::string headerError;
        if (!readFalloutPluginHeader(m_esmPath, header, headerError) || !header.isLocalized) {
            return;
        }
    }

    std::unordered_map<std::string, FalloutStringTable> tablesByPlugin;
    const auto tableFor = [&](const std::string& pluginFileName) -> FalloutStringTable* {
        auto table = tablesByPlugin.find(pluginFileName);
        if (table == tablesByPlugin.end()) {
            FalloutStringTable loaded;
            std::string tableError;
            if (!loadFalloutStringTable(
                    m_assets, pluginFileName, falloutStringLanguage(),
                    FalloutStringFileKind::Strings, loaded, tableError)) {
                VOX_LOGW("streamer")
                    << "localized plugin " << pluginFileName << " has no readable "
                    << falloutStringLanguage() << " string table (" << tableError << ")";
                table = tablesByPlugin.emplace(pluginFileName, FalloutStringTable{}).first;
            } else {
                table = tablesByPlugin.emplace(pluginFileName, std::move(loaded)).first;
            }
        }
        return &table->second;
    };
    std::size_t resolved = 0;
    std::size_t missing = 0;
    for (const auto& [formId, stringId] : m_worldTables.regionNameStringIdsByFormId) {
        const std::string pluginFileName = pluginFileNameFor(formId);
        if (pluginFileName.empty()) {
            continue;
        }
        const std::string* text = tableFor(pluginFileName)->find(stringId);
        if (text == nullptr || text->empty()) {
            ++missing;
            continue;
        }
        VOX_LOGD("streamer") << "region " << std::hex << formId << std::dec << " string "
                             << stringId << " -> \"" << *text << "\"";
        m_worldTables.regionNamesByFormId[formId] = *text;
        ++resolved;
    }
    std::size_t markerResolved = 0u;
    std::size_t markerMissing = 0u;
    for (FalloutMapMarkerRecord& marker : m_cellIndex.mapMarkers) {
        if (marker.nameStringId == 0u) {
            continue;
        }
        const std::string pluginFileName = pluginFileNameFor(marker.referenceFormId);
        if (pluginFileName.empty()) {
            ++markerMissing;
            continue;
        }
        const std::string* text = tableFor(pluginFileName)->find(marker.nameStringId);
        if (text == nullptr || text->empty()) {
            ++markerMissing;
            continue;
        }
        marker.name = *text;
        ++markerResolved;
    }
    // A localized plugin whose table never loaded would otherwise announce "h"
    // at the player with nothing in the log to say why.
    VOX_LOGI("streamer") << "localized region names: " << resolved << " resolved, " << missing
                         << " unresolved across " << tablesByPlugin.size() << " plugin(s)";
    VOX_LOGI("streamer") << "localized map markers: " << markerResolved << " resolved, "
                         << markerMissing << " unresolved";
}

std::vector<std::string> CellStreamer::regionNamesAtEngineSpace(
    const float enginePosition[3]) const {
    std::vector<std::string> names;
    float fallout[3] = {};
    engineToFallout(enginePosition, fallout);

    // Which cell the position is in. Floors toward negative infinity: cell -1
    // spans [-4096, 0), so truncating would put every position in the strip
    // between -4096 and 0 into cell 0 and report the wrong region there.
    const auto cellOf = [this](float world) {
        return static_cast<std::int32_t>(std::floor(world / m_cellIndex.cellWorldSize));
    };
    const CellCoord coord{cellOf(fallout[0]), cellOf(fallout[1])};

    const auto found = m_availableCells.find(coord);
    if (found == m_availableCells.end() || found->second >= m_cellIndex.cells.size()) {
        return names;
    }
    for (const std::uint32_t regionFormId : m_cellIndex.cells[found->second].regionFormIds) {
        const auto named = m_worldTables.regionNamesByFormId.find(regionFormId);
        if (named != m_worldTables.regionNamesByFormId.end()) {
            names.push_back(named->second);
        }
    }
    return names;
}

std::vector<FalloutRegionRecord::Sound> CellStreamer::regionSoundsAtEngineSpace(
    const float enginePosition[3]) const {
    float fallout[3] = {};
    engineToFallout(enginePosition, fallout);

    const auto cellOf = [this](float world) {
        return static_cast<std::int32_t>(std::floor(world / m_cellIndex.cellWorldSize));
    };
    const CellCoord coord{cellOf(fallout[0]), cellOf(fallout[1])};
    const auto foundCell = m_availableCells.find(coord);
    const FalloutCellIndexEntry* cell =
        (foundCell != m_availableCells.end() && foundCell->second < m_cellIndex.cells.size())
        ? &m_cellIndex.cells[foundCell->second]
        : nullptr;

    const auto pointInside = [x = fallout[0], y = fallout[1]](
                                 const FalloutRegionRecord::Polygon& polygon) {
        const std::size_t count = polygon.points.size() / 2u;
        if (count < 3u) {
            return false;
        }
        bool inside = false;
        for (std::size_t i = 0, j = count - 1u; i < count; j = i++) {
            const float xi = polygon.points[i * 2u];
            const float yi = polygon.points[i * 2u + 1u];
            const float xj = polygon.points[j * 2u];
            const float yj = polygon.points[j * 2u + 1u];
            const bool crosses = ((yi > y) != (yj > y)) &&
                (x < (xj - xi) * (y - yi) / (yj - yi) + xi);
            inside = crosses ? !inside : inside;
        }
        return inside;
    };

    std::unordered_map<std::uint32_t, FalloutRegionRecord::Sound> unique;
    for (const auto& [regionFormId, region] : m_worldTables.regionAudioByFormId) {
        if (region.worldspaceFormId != 0u &&
            region.worldspaceFormId != m_currentWorldspaceFormId) {
            continue;
        }
        bool active = false;
        if (!region.polygons.empty()) {
            active = std::any_of(region.polygons.begin(), region.polygons.end(), pointInside);
        } else if (cell != nullptr) {
            active = std::find(
                cell->regionFormIds.begin(), cell->regionFormIds.end(), regionFormId) !=
                cell->regionFormIds.end();
        }
        if (!active) {
            continue;
        }
        for (const FalloutRegionRecord::Sound& sound : region.sounds) {
            auto [it, inserted] = unique.emplace(sound.descriptorFormId, sound);
            if (!inserted) {
                it->second.weatherFlags |= sound.weatherFlags;
                it->second.chance = std::max(it->second.chance, sound.chance);
            }
        }
    }

    std::vector<FalloutRegionRecord::Sound> sounds;
    sounds.reserve(unique.size());
    for (const auto& entry : unique) {
        sounds.push_back(entry.second);
    }
    std::sort(sounds.begin(), sounds.end(), [](const auto& a, const auto& b) {
        return a.descriptorFormId < b.descriptorFormId;
    });
    return sounds;
}

const FalloutSoundDescriptorRecord* CellStreamer::soundDescriptor(
    std::uint32_t formId) const {
    const auto found = m_worldTables.soundDescriptorsByFormId.find(formId);
    return found != m_worldTables.soundDescriptorsByFormId.end() ? &found->second : nullptr;
}

const FalloutSoundOutputModelRecord* CellStreamer::soundOutputModel(
    std::uint32_t formId) const {
    const auto found = m_worldTables.soundOutputModelsByFormId.find(formId);
    return found != m_worldTables.soundOutputModelsByFormId.end() ? &found->second : nullptr;
}

CellStreamerStats CellStreamer::stats() const {
    CellStreamerStats snapshot = m_stats;
    snapshot.residency = m_planner.stats();
    snapshot.residentChunks = m_residentChunks.size();
    return snapshot;
}

}  // namespace odai::importer::bethesda
