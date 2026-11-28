#include "import/bethesda/fallout_records.h"

#include <iostream>
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace odai::importer::bethesda {

namespace {

std::string toLowerAsciiCopy(std::string text) {
    for (char& c : text) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return text;
}

std::uint16_t readU16(const std::uint8_t* bytes) {
    std::uint16_t value = 0;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}

std::uint32_t readU32(const std::uint8_t* bytes) {
    std::uint32_t value = 0;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}

std::int32_t readI32(const std::uint8_t* bytes) {
    std::int32_t value = 0;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}

float readF32(const std::uint8_t* bytes) {
    float value = 0.0f;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}

// Subrecord text fields are NUL-terminated in the plugin; trim the
// terminator rather than including it in the extracted string.
std::string subrecordString(const EsmSubrecordView& sub) {
    std::size_t length = sub.size;
    if (length > 0 && sub.data[length - 1] == '\0') {
        length -= 1;
    }
    return std::string(reinterpret_cast<const char*>(sub.data), length);
}

// Base record types that place a model in the world and carry EDID + MODL in
// the same shape as STAT.
//
// Handling only STAT dropped 20-37% of the references in a typical Goodsprings
// cell -- measured with `odai_bethesda_probe --floaters`. The visible symptom is
// not a missing object so much as a floating one: road segments rest on
// embankment and fill pieces that are MSTT/ACTI, and with those gone the road
// hangs in the air over the terrain.
//
// SCOL (static collection) IS here, and the reason is worth recording because
// the opposite was assumed for a long time. The comment that used to sit here
// said SCOL was "a container of transformed sub-statics, not an EDID+MODL
// record", and that placing it as a model would land its origin marker rather
// than its contents. Both halves are wrong, checked against retail data:
//
//   * All 98 SCOL records in FalloutNV.esm carry exactly one MODL, and 88 of
//     them resolve to a real mesh. The 10 that do not are SCOLtest01..10 --
//     unshipped developer records, which fail to resolve exactly like any other
//     missing mesh and land in m_failedStatics.
//   * That mesh is the MERGED geometry, not a marker. meshes\scol\
//     scolgoodpringsfenceb01.nif is 126 KB holding two textured shapes of 1486
//     and 58 vertices, and its bounds (x -793..7) match the part positions in
//     the record's own DATA subrecords.
//
// The ONAM/DATA container is authoring data: ONAM names a sub-static and DATA
// is an array of 28-byte {pos[3], rotationRadians[3], scale} placements, which
// is what the GECK consumes to BAKE the merged NIF. The game ships the bake, so
// reading the container at runtime would rebuild geometry that already exists.
// (423 DATA subrecords across the 98 records, every size a multiple of 28,
// which is what pins the stride.)
bool isModelBearingBaseType(std::string_view type) {
    // Diagnostic: narrow placement back to STAT alone, which is what this
    // importer did before the other base types were added. Bisects "is this
    // artifact coming from a type we only recently started placing?".
    // Read once -- this runs per record.
    static const bool statOnly = std::getenv("ODAI_FNV_STAT_ONLY") != nullptr;
    if (statOnly) {
        return type == "STAT";
    }
    return type == "STAT" || type == "MSTT" || type == "ACTI" || type == "DOOR" ||
           type == "CONT" || type == "FURN" || type == "TREE" || type == "MISC" ||
           type == "TERM" || type == "LIGH" || type == "BOOK" || type == "KEYM" ||
           type == "ALCH" || type == "AMMO" || type == "WEAP" || type == "ARMO" ||
           type == "NOTE" || type == "IMOD" || type == "CCRD" || type == "CHIP" ||
           type == "CMNY" || type == "SCOL" ||
           // FLOR is the TES harvestable-plant record (Skyrim hangs Whiterun's
           // garlic braids and gourds from it; Oblivion uses it for every
           // ingredient plant). It is an ordinary MODL carrier, and leaving it
           // out of this list read as "plants randomly missing" rather than as
           // a type filter.
           type == "FLOR";
    // PWAT (placeable water) is deliberately excluded: it belongs to the water
    // render path, and going through the opaque static path draws it as a solid
    // pale slab lying across the scene.
}

// TES3 stores actor placements in the same inline FRMR stream as every other
// placed object. CREA always carries a complete authored NIF, and a small
// number of NPC_ records carry an explicit model (corpses and other special
// actors). Later plugin generations have dedicated ACRE/ACHR presentation and
// must not enter the static scene path, so this widening is deliberately
// confined to the Morrowind extractor.
bool isMorrowindPlacedModelType(std::string_view type) {
    return isModelBearingBaseType(type) || type == "CREA" || type == "NPC_";
}

// True when the bytes read as a model path a filesystem could hold: printable
// ASCII, NUL-terminated or not. SKYRIM'S ARMO REPURPOSED "MODL" -- in TES5 that
// subrecord holds the ARMA armature formID LIST, four binary bytes per entry,
// and the world model moved to MOD2/MOD4. Reading it as a string hands the
// asset source a path made of formID bytes, which fails with a warning whose
// "name" is line noise -- memorable, but only after an evening of staring at
// it. FNV's ARMO MODL is a real string, so the discriminator has to be the
// SHAPE of the payload, not the record type.
bool looksLikeModelPath(const std::string& text) {
    if (text.empty()) {
        return false;
    }
    for (const char c : text) {
        const auto byte = static_cast<unsigned char>(c);
        if (byte < 0x20u || byte >= 0x7fu) {
            return false;
        }
    }
    return true;
}

void parseStatRecord(const EsmRecordView& record, FalloutSceneData& scene) {
    FalloutStaticRecord entry{};
    entry.formId = record.formId;
    entry.recordType = record.type;
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "EDID") {
            entry.editorId = subrecordString(sub);
        } else if (sub.type == "MODL") {
            const std::string candidate = subrecordString(sub);
            if (looksLikeModelPath(candidate)) {
                entry.modelPath = candidate;
            }
        } else if (sub.type == "MOD2" && entry.modelPath.empty()) {
            // TES5 ARMO's male world model. Taken only when MODL yielded
            // nothing, so every earlier generation -- where MOD2 does not
            // exist on the records this reads -- is untouched.
            const std::string candidate = subrecordString(sub);
            if (looksLikeModelPath(candidate)) {
                entry.modelPath = candidate;
            }
        } else if (record.type == "TREE" && sub.type == "ICON") {
            entry.treeLeafTexturePath = subrecordString(sub);
        } else if (record.type == "TREE" && sub.type == "SNAM" && sub.size >= 4u) {
            entry.treeSeed = readU32(sub.data);
        } else if (record.type == "TREE" && sub.type == "BNAM" && sub.size >= 8u) {
            entry.treeBillboardWidth = readF32(sub.data);
            entry.treeBillboardHeight = readF32(sub.data + 4u);
        } else if (record.type == "TREE" && sub.type == "CNAM") {
            const std::size_t count = std::min<std::size_t>(8u, sub.size / 4u);
            for (std::size_t i = 0; i < count; ++i) {
                entry.treeWind[i] = readF32(sub.data + (i * 4u));
            }
        }
    }
    // Oblivion TREE records name SpeedTree assets relative to meshes\trees and
    // textures\trees. Skyrim reused TREE for ordinary NIF models whose MODL
    // is already rooted (for example Landscape\Trees\TreePineForest01.nif).
    // Prefixing those paths made every Skyrim tree resolve as
    // trees\landscape\..., silently removing the near forest.
    std::string loweredTreeModel = entry.modelPath;
    std::transform(
        loweredTreeModel.begin(), loweredTreeModel.end(), loweredTreeModel.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (record.type == "TREE" && loweredTreeModel.ends_with(".spt")) {
        const auto treeRootedPath = [](std::string path, std::string_view folder) {
            while (!path.empty() && (path.front() == '\\' || path.front() == '/')) {
                path.erase(path.begin());
            }
            std::string lowered = path;
            std::transform(lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char c) {
                return c == '/' ? '\\' : static_cast<char>(std::tolower(c));
            });
            if (lowered.rfind(folder, 0u) != 0u) {
                path = std::string(folder) + path;
            }
            return path;
        };
        entry.modelPath = treeRootedPath(std::move(entry.modelPath), "trees\\");
        entry.treeLeafTexturePath = treeRootedPath(
            std::move(entry.treeLeafTexturePath), "trees\\");
    }
    scene.statics.push_back(std::move(entry));
}

// LIGH's light parameters. Layout and the reasoning behind every field is in
// FalloutLightRecord's comment in the header -- it was read off the file, not
// taken from documentation.
//
// A LIGH is parsed TWICE on purpose: once by parseStatRecord, because 29 of the
// 501 carry a MODL and a lamp is a visible object, and once here for the light
// itself. The two are additive, not alternatives.
constexpr std::size_t kLightDataSize = 32u;

void parseLightRecord(const EsmRecordView& record, FalloutSceneData& scene) {
    FalloutLightRecord entry{};
    entry.formId = record.formId;
    bool haveData = false;
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "EDID") {
            entry.editorId = subrecordString(sub);
        } else if (sub.type == "MODL") {
            entry.modelPath = subrecordString(sub);
        } else if (sub.type == "DATA" && sub.size >= kLightDataSize) {
            // Every retail DATA is exactly 32 bytes; >= rather than == so a
            // longer one from a mod is read rather than dropped.
            entry.radius = static_cast<float>(readU32(sub.data + 4));
            entry.color[0] = static_cast<float>(sub.data[8]) / 255.0f;
            entry.color[1] = static_cast<float>(sub.data[9]) / 255.0f;
            entry.color[2] = static_cast<float>(sub.data[10]) / 255.0f;
            entry.flags = readU32(sub.data + 12);
            entry.falloffExponent = readF32(sub.data + 16);
            haveData = true;
        } else if (sub.type == "FNAM" && sub.size >= sizeof(float)) {
            entry.fadeValue = readF32(sub.data);
        }
    }
    if (!haveData) {
        return;  // no DATA means nothing to light with; not an error
    }
    scene.lights.push_back(std::move(entry));
}

// REGN display identity, coverage polygons, and authored ambient sound entries.
void parseRegionRecord(const EsmRecordView& record, FalloutSceneData& scene) {
    FalloutRegionRecord entry{};
    entry.formId = record.formId;
    entry.deleted = (record.flags & 0x00000020u) != 0u;
    std::uint32_t regionDataType = 0u;
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "EDID") {
            entry.editorId = subrecordString(sub);
        } else if (sub.type == "RDMP") {
            entry.mapName = subrecordString(sub);
            // A localized plugin writes a four-byte string ID here instead of
            // the text. Recorded rather than decided on, because this parser
            // never sees the TES4 header that says which the plugin is; see
            // FalloutRegionRecord::mapNameStringId.
            if (sub.size == 4u) {
                entry.mapNameStringId = readU32(sub.data);
            }
        } else if (sub.type == "WNAM" && sub.size >= 4u) {
            entry.worldspaceFormId = readU32(sub.data);
        } else if (sub.type == "RPLI") {
            entry.polygons.emplace_back();
        } else if (sub.type == "RPLD" && sub.size >= 8u) {
            if (entry.polygons.empty()) {
                entry.polygons.emplace_back();
            }
            FalloutRegionRecord::Polygon& polygon = entry.polygons.back();
            polygon.points.resize((sub.size / 8u) * 2u);
            std::memcpy(polygon.points.data(), sub.data,
                        polygon.points.size() * sizeof(float));
        } else if (sub.type == "RDAT" && sub.size >= 4u) {
            regionDataType = readU32(sub.data);
        } else if (sub.type == "RDSA" && regionDataType == 7u) {
            for (std::size_t offset = 0u; offset + 12u <= sub.size; offset += 12u) {
                FalloutRegionRecord::Sound sound;
                sound.descriptorFormId = readU32(sub.data + offset);
                sound.weatherFlags = readU32(sub.data + offset + 4u);
                sound.chance = static_cast<float>(readU32(sub.data + offset + 8u));
                entry.sounds.push_back(sound);
            }
        }
    }
    scene.regions.push_back(std::move(entry));
}

void parseSoundOutputModelRecord(const EsmRecordView& record, FalloutSceneData& scene) {
    FalloutSoundOutputModelRecord entry;
    entry.formId = record.formId;
    entry.deleted = (record.flags & 0x00000020u) != 0u;
    for (const EsmSubrecordView& sub : record.subrecords) {
        // Skyrim SOPM.ANAM is 20 bytes. The two floats at 4/8 are the
        // min/max distances (SOMStereoRad04000 measures 150/4000).
        if (sub.type == "ANAM" && sub.size >= 12u) {
            std::memcpy(&entry.minDistance, sub.data + 4u, sizeof(float));
            std::memcpy(&entry.maxDistance, sub.data + 8u, sizeof(float));
        }
    }
    scene.soundOutputModels.push_back(entry);
}

void parseSoundDescriptorRecord(const EsmRecordView& record, FalloutSceneData& scene) {
    FalloutSoundDescriptorRecord entry;
    entry.formId = record.formId;
    entry.deleted = (record.flags & 0x00000020u) != 0u;
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "EDID") {
            entry.editorId = subrecordString(sub);
        } else if (sub.type == "ANAM") {
            entry.filePaths.push_back(subrecordString(sub));
        } else if (sub.type == "ONAM" && sub.size >= 4u) {
            entry.outputModelFormId = readU32(sub.data);
        } else if (sub.type == "BNAM" && sub.size >= 4u) {
            entry.flags = readU32(sub.data);
        }
    }
    // BSISoundDescriptor::BNAM bit 23 is the authored looping flag. This is
    // present on continuous water/wind beds and absent on regional bird calls.
    entry.looping = (entry.flags & 0x00800000u) != 0u;
    scene.soundDescriptors.push_back(std::move(entry));
}

void parseSoundBaseRecord(const EsmRecordView& record, FalloutSceneData& scene) {
    FalloutSoundBaseRecord entry;
    entry.formId = record.formId;
    entry.deleted = (record.flags & 0x00000020u) != 0u;
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "SDSC" && sub.size >= 4u) {
            entry.descriptorFormId = readU32(sub.data);
        }
    }
    scene.soundBases.push_back(entry);
}

void parseWaterRecord(const EsmRecordView& record, FalloutSceneData& scene,
                      EsmPluginFormat format) {
    FalloutWaterRecord entry{};
    entry.formId = record.formId;
    entry.deleted = (record.flags & 0x20u) != 0u;
    for (const auto& sub : record.subrecords) {
        if (sub.type == "EDID") entry.editorId = subrecordString(sub);
        else if (sub.type == "ANAM" && sub.size >= 1u) entry.opacity = sub.data[0];
        else if (sub.type == "FNAM" && sub.size >= 1u) entry.flags = sub.data[0];
        else if (format == EsmPluginFormat::kOblivion && sub.type == "DATA" &&
                 sub.size >= 62u && sub.size <= 102u) {
            // TES4 DATA has eleven floats, three RGBA colors, texture blend,
            // optional rain/displacement fields and damage. Normalize the
            // supported optical fields to the existing engine material slots.
            // TNAM is a surface texture, not Skyrim's NAM2 normal map.
            entry.hasVisualData = true;
            const float windVelocity = readF32(sub.data);
            const float windDirection = readF32(sub.data + 4u);
            const float waveAmplitude = readF32(sub.data + 8u);
            const float waveFrequency = readF32(sub.data + 12u);
            entry.visual[4] = readF32(sub.data + 16u); // sun power
            entry.visual[6] = readF32(sub.data + 24u); // Fresnel amount
            entry.visual[8] = readF32(sub.data + 36u); // fog near (can be negative)
            entry.visual[9] = readF32(sub.data + 40u); // fog far
            entry.visual[25] = windDirection;
            entry.visual[26] = windDirection + 38.0f;
            entry.visual[27] = windDirection - 42.0f;
            entry.visual[28] = windVelocity;
            entry.visual[29] = windVelocity * 1.25f;
            entry.visual[30] = windVelocity * 0.75f;
            entry.visual[33] = 1.0f; // TES4 has no separate fog amount
            entry.visual[39] = entry.visual[4];
            entry.visual[42] = 1.0f;
            entry.visual[43] = 1024.0f / std::max(waveFrequency, 0.1f);
            entry.visual[44] = 512.0f / std::max(waveFrequency, 0.1f);
            entry.visual[45] = 256.0f / std::max(waveFrequency, 0.1f);
            entry.visual[46] = waveAmplitude;
            entry.visual[47] = waveAmplitude * 0.70f;
            entry.visual[48] = waveAmplitude * 0.45f;
            entry.visual[49] = readF32(sub.data + 20u);
            entry.visual[51] = 0.85f;
            for (std::size_t i = 0; i < 3; ++i)
                entry.colors[i] = readU32(sub.data + 44u + i * 4u);
        }
        // Skyrim LE/SSE DNAM only; older games have different layouts.
        else if (sub.type == "DNAM" && (sub.size == 228u || sub.size == 232u)) {
            entry.hasVisualData = true;
            for (std::size_t i = 0; i < entry.visual.size(); ++i)
                entry.visual[i] = readF32(sub.data + i * 4u);
            for (std::size_t i = 0; i < 3; ++i)
                entry.colors[i] = readU32(sub.data + 40u + i * 4u);
        } else if (sub.type == "NAM2") entry.normalTextures[0] = subrecordString(sub);
        else if (sub.type == "NAM3") entry.normalTextures[1] = subrecordString(sub);
        else if (sub.type == "NAM4") entry.normalTextures[2] = subrecordString(sub);
    }
    if (format == EsmPluginFormat::kOblivion && (entry.flags & 2u) == 0u)
        entry.visual[49] = 0.0f;
    scene.waters.push_back(std::move(entry));
}

void parseWorldspaceRecord(const EsmRecordView& record, FalloutSceneData& scene) {
    FalloutWorldspaceRecord entry{};
    entry.formId = record.formId;
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "EDID") {
            entry.editorId = subrecordString(sub);
        } else if (sub.type == "DNAM" && sub.size >= 8u) {
            // Two floats: default land height, then default water height.
            entry.hasDefaultHeights = true;
            entry.defaultLandHeight = readF32(sub.data);
            entry.defaultWaterHeight = readF32(sub.data + 4);
        } else if (sub.type == "WNAM" && sub.size >= 4u) {
            entry.parentWorldspaceFormId = readU32(sub.data);
        } else if (sub.type == "NAM2" && sub.size >= 4u) {
            entry.waterFormId = readU32(sub.data);
        } else if (sub.type == "PNAM" && sub.size >= 1u) {
            entry.parentFlags = sub.data[0];
        } else if (sub.type == "DATA" && sub.size >= 1u) {
            entry.noGrass = (sub.data[0] & 0x80u) != 0u;
        }
    }
    scene.worldspaces.push_back(std::move(entry));
}

void parseCellRecord(const EsmRecordView& record, std::uint32_t currentWorldspaceFormId, FalloutSceneData& scene) {
    FalloutCellRecord entry{};
    entry.formId = record.formId;
    entry.worldspaceFormId = currentWorldspaceFormId;
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "EDID") {
            entry.editorId = subrecordString(sub);
        } else if (sub.type == "DATA" && sub.size >= 1u) {
            entry.cellFlags = sub.data[0];
            if (sub.size >= 2u) {
                entry.cellFlags |= static_cast<std::uint16_t>(sub.data[1]) << 8u;
            }
            entry.isInterior = (entry.cellFlags & kCellFlagInterior) != 0u;
        } else if (sub.type == "XCLC" && sub.size >= 8u) {
            entry.hasGridCoords = true;
            entry.gridX = readI32(sub.data);
            entry.gridZ = readI32(sub.data + 4);
        } else if (sub.type == "XLCN" && sub.size >= 4u) {
            entry.locationFormId = readU32(sub.data);
        } else if (sub.type == "XCLL" && sub.size >= 20u) {
            // Bytes are sRGB as authored; the renderer works in linear, and the
            // decode belongs with the consumer rather than here, so these stay
            // 0..1 sRGB and are converted where they are used.
            entry.hasLighting = true;
            for (int channel = 0; channel < 3; ++channel) {
                entry.ambientColor[channel] =
                    static_cast<float>(sub.data[channel]) / 255.0f;
                entry.directionalColor[channel] =
                    static_cast<float>(sub.data[4 + channel]) / 255.0f;
                entry.fogColor[channel] = static_cast<float>(sub.data[8 + channel]) / 255.0f;
            }
            std::memcpy(&entry.fogNear, sub.data + 12, sizeof(entry.fogNear));
            std::memcpy(&entry.fogFar, sub.data + 16, sizeof(entry.fogFar));
        } else if (sub.type == "XCWT" && sub.size >= 4u) {
            entry.waterFormId = readU32(sub.data);
        } else if (sub.type == "XCLW" && sub.size >= 4u) {
            // Presence is not the test -- see FalloutCellRecord::hasWater. The
            // threshold only has to separate the one sentinel Bethesda writes
            // (-2.147e9) from a real water height; the deepest authored water
            // in either game is thousands of units, not billions.
            // Two sentinels, not one. -2.147e9 is "no water"; FLT_MAX
            // (0x7F7FFFFF) is Skyrim's "use the worldspace default height",
            // which the old lower-bound-only guard read as water 3.4e38 units
            // up. Leaving hasWater false hands the cell to the same implied-
            // height path an absent XCLW takes, which resolves the worldspace
            // default -- exactly what the sentinel means.
            const float height = readF32(sub.data);
            if (std::isfinite(height) && height > -1.0e9f && height < 1.0e9f) {
                entry.hasWater = true;
                entry.waterHeight = height;
            }
        } else if (sub.type == "XCLR") {
            // A packed array of REGN formIDs. Every retail size is a multiple
            // of 4 (measured: 4, 8, 12, 16, 20 and one 24), which is what pins
            // the stride; the loop tolerates a trailing partial anyway rather
            // than reading past the subrecord.
            for (std::uint32_t offset = 0; offset + 4u <= sub.size; offset += 4u) {
                entry.regionFormIds.push_back(readU32(sub.data + offset));
            }
        }
    }
    // Persistent exterior CELLs can carry a dummy XCLC (0,0), as Solitude
    // does. They own world-wide references, not the ordinary origin grid cell.
    if (!entry.isInterior && (record.flags & 0x00000400u) != 0u) {
        entry.hasGridCoords = false;
    }
    scene.cells.push_back(std::move(entry));
}

void parseReferenceRecord(const EsmRecordView& record, FalloutCellRecord* currentCell) {
    if (currentCell == nullptr) {
        return;  // REFR outside any tracked CELL context; nothing to attach it to.
    }
    FalloutPlacedReference ref{};
    ref.formId = record.formId;
    ref.recordFlags = record.flags;
    ref.isDeleted = (record.flags & 0x00000020u) != 0u;
    ref.scale = 1.0f;
    bool hasData = false;
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "NAME" && sub.size >= 4u) {
            ref.baseFormId = readU32(sub.data);
        } else if (sub.type == "DATA" && sub.size >= 24u) {
            ref.position[0] = readF32(sub.data);
            ref.position[1] = readF32(sub.data + 4);
            ref.position[2] = readF32(sub.data + 8);
            ref.rotationRadians[0] = readF32(sub.data + 12);
            ref.rotationRadians[1] = readF32(sub.data + 16);
            ref.rotationRadians[2] = readF32(sub.data + 20);
            hasData = true;
        } else if (sub.type == "XSCL" && sub.size >= 4u) {
            ref.scale = readF32(sub.data);
        } else if (sub.type == "XRGD") {
            constexpr std::uint32_t kBonePoseSize = 28u;
            for (std::uint32_t offset = 0u;
                 offset + kBonePoseSize <= sub.size; offset += kBonePoseSize) {
                FalloutRagdollBonePose pose;
                pose.boneId = sub.data[offset];
                for (std::size_t axis = 0u; axis < 3u; ++axis) {
                    pose.position[axis] = readF32(
                        sub.data + offset + 4u + static_cast<std::uint32_t>(axis * 4u));
                    pose.rotationRadians[axis] = readF32(
                        sub.data + offset + 16u + static_cast<std::uint32_t>(axis * 4u));
                }
                ref.ragdollPose.push_back(pose);
            }
        } else if (sub.type == "VMAD") {
            ref.vmadBytes.assign(sub.data, sub.data + sub.size);
        } else if (sub.type == "XESP" && sub.size >= 8u) {
            // Enable parent: this reference's enabled state follows another
            // reference's, optionally inverted (flag bit 0). Bethesda uses it to
            // ship two versions of a thing in the same spot and let quest state
            // pick one.
            ref.hasEnableParent = true;
            ref.enableParentFormId = readU32(sub.data);
            ref.enableParentOpposite = (readU32(sub.data + 4) & 0x00000001u) != 0u;
        } else if (sub.type == "XTEL" && sub.size >= 28u) {
            // formID of the destination door reference, then the arrival
            // position and rotation in that door's cell.
            ref.hasTeleport = true;
            ref.teleportTargetRefFormId = readU32(sub.data);
            ref.teleportPosition[0] = readF32(sub.data + 4);
            ref.teleportPosition[1] = readF32(sub.data + 8);
            ref.teleportPosition[2] = readF32(sub.data + 12);
            ref.teleportRotationRadians[0] = readF32(sub.data + 16);
            ref.teleportRotationRadians[1] = readF32(sub.data + 20);
            ref.teleportRotationRadians[2] = readF32(sub.data + 24);
        } else if (sub.type == "XLOC" && sub.size >= 1u) {
            ref.isLocked = true;
            ref.lockLevel = sub.data[0];
        } else if (sub.type == "XMRK") {
            ref.isMapMarker = true;
        } else if (sub.type == "FULL") {
            ref.mapMarkerName = subrecordString(sub);
            if (sub.size == 4u) {
                ref.mapMarkerNameStringId = readU32(sub.data);
            }
        } else if (sub.type == "FNAM" && sub.size >= 1u) {
            ref.mapMarkerFlags = sub.data[0];
        } else if (sub.type == "TNAM" && sub.size >= 2u) {
            std::memcpy(&ref.mapMarkerType, sub.data, sizeof(ref.mapMarkerType));
        }
    }
    if ((hasData && ref.baseFormId != 0u) || ref.isDeleted) {
        currentCell->references.push_back(ref);
    }
}

// NAVM. Layout measured from FalloutNV.esm, not taken from documentation:
//
//   DATA  u32 cellFormId, u32 vertexCount, u32 triangleCount, then fields this
//         reader does not use.
//   NVVX  vertexCount * 3 floats, Bethesda space.
//   NVTR  triangleCount * 16 bytes: 3 u16 vertex indices, 3 u16 neighbouring
//         triangle indices (0xFFFF = border), u16 flags, u16 cover.
//   NVDP  8 bytes each: u32 door reference formID, u16 triangle index, u16 pad.
//
// The counts are cross-checked against the subrecord sizes rather than trusted:
// a DATA that disagrees with its own NVVX/NVTR means the layout assumption is
// wrong, and silently reading a wrong number of triangles would produce a
// plausible mesh with garbage adjacency. Mismatches drop the record.
void parseNavMeshRecord(const EsmRecordView& record, FalloutCellRecord* currentCell) {
    if (currentCell == nullptr) {
        return;
    }
    constexpr std::size_t kNavMeshVertexBytes = 12u;
    constexpr std::size_t kNavMeshTriangleBytes = 16u;
    constexpr std::size_t kNavMeshDoorPortalBytes = 8u;

    FalloutNavMeshRecord navMesh{};
    navMesh.formId = record.formId;
    std::uint32_t declaredVertexCount = 0;
    std::uint32_t declaredTriangleCount = 0;
    const EsmSubrecordView* vertexData = nullptr;
    const EsmSubrecordView* triangleData = nullptr;
    const EsmSubrecordView* doorPortalData = nullptr;
    const EsmSubrecordView* skyrimData = nullptr;

    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "DATA" && sub.size >= 12u) {
            navMesh.cellFormId = readU32(sub.data);
            declaredVertexCount = readU32(sub.data + 4);
            declaredTriangleCount = readU32(sub.data + 8);
        } else if (sub.type == "NVVX") {
            vertexData = &sub;
        } else if (sub.type == "NVTR") {
            triangleData = &sub;
        } else if (sub.type == "NVDP") {
            doorPortalData = &sub;
        } else if (sub.type == "NVNM") {
            skyrimData = &sub;
        }
    }

    // TES5 packs the complete navmesh into one NVNM subrecord. The prefix is:
    //
    //   u32 version, u32 location, FormID worldspace,
    //   (i16 gridY, i16 gridX) for Tamriel OR FormID cell,
    //   u32 vertexCount, float3 vertices[], u32 triangleCount,
    //   16-byte triangles[]
    //
    // Later arrays describe cross-mesh connections, doors, cover and spatial
    // lookup bins. Navigation within a resident mesh needs only this prefix;
    // stopping after the triangles also keeps the reader independent of those
    // versioned tail fields. All offsets are bounds checked before use because
    // one bad count would otherwise turn a malformed record into an enormous
    // allocation on a streaming worker.
    if (skyrimData != nullptr) {
        constexpr std::uint32_t kTamrielWorldspaceFormId = 0x0000003cu;
        const std::uint8_t* bytes = skyrimData->data;
        const std::size_t size = skyrimData->size;
        std::size_t offset = 0u;
        const auto takeU32 = [&](std::uint32_t& out) {
            if (offset + 4u > size) {
                return false;
            }
            out = readU32(bytes + offset);
            offset += 4u;
            return true;
        };

        std::uint32_t version = 0u;
        std::uint32_t location = 0u;
        std::uint32_t worldspaceFormId = 0u;
        if (!takeU32(version) || !takeU32(location) || !takeU32(worldspaceFormId)) {
            return;
        }
        (void)version;
        (void)location;
        if (worldspaceFormId == kTamrielWorldspaceFormId) {
            if (offset + 4u > size) {
                return;
            }
            offset += 4u;  // two signed 16-bit exterior grid coordinates
            navMesh.cellFormId = currentCell->formId;
        } else {
            if (!takeU32(navMesh.cellFormId)) {
                return;
            }
        }

        if (!takeU32(declaredVertexCount) ||
            declaredVertexCount > ((size - offset) / kNavMeshVertexBytes)) {
            return;
        }
        navMesh.vertices.resize(static_cast<std::size_t>(declaredVertexCount) * 3u);
        for (std::uint32_t i = 0; i < declaredVertexCount * 3u; ++i) {
            navMesh.vertices[i] = readF32(bytes + offset);
            offset += sizeof(float);
        }

        if (!takeU32(declaredTriangleCount) ||
            declaredTriangleCount > ((size - offset) / kNavMeshTriangleBytes)) {
            return;
        }
        navMesh.triangles.resize(declaredTriangleCount);
        for (std::uint32_t i = 0; i < declaredTriangleCount; ++i) {
            const std::uint8_t* entry = bytes + offset;
            offset += kNavMeshTriangleBytes;
            FalloutNavMeshTriangle& triangle = navMesh.triangles[i];
            for (int corner = 0; corner < 3; ++corner) {
                triangle.vertex[corner] = readU16(entry + (corner * 2));
                if (triangle.vertex[corner] >= declaredVertexCount) {
                    return;
                }
            }
            for (int edge = 0; edge < 3; ++edge) {
                const std::uint16_t neighbour = readU16(entry + 6 + (edge * 2));
                triangle.neighbour[edge] =
                    neighbour < declaredTriangleCount ? neighbour : kNavMeshNoNeighbour;
            }
            triangle.flags = readU16(entry + 12);       // cover marker in TES5
            triangle.coverFlags = readU16(entry + 14);  // cover flags in TES5
        }

        if (!navMesh.triangles.empty()) {
            currentCell->navMeshes.push_back(std::move(navMesh));
        }
        return;
    }

    if (vertexData == nullptr || triangleData == nullptr) {
        return;
    }
    if (vertexData->size != declaredVertexCount * kNavMeshVertexBytes ||
        triangleData->size != declaredTriangleCount * kNavMeshTriangleBytes) {
        return;  // DATA disagrees with the arrays it describes
    }

    navMesh.vertices.resize(static_cast<std::size_t>(declaredVertexCount) * 3u);
    for (std::uint32_t i = 0; i < declaredVertexCount * 3u; ++i) {
        navMesh.vertices[i] = readF32(vertexData->data + (static_cast<std::size_t>(i) * 4u));
    }

    navMesh.triangles.resize(declaredTriangleCount);
    for (std::uint32_t i = 0; i < declaredTriangleCount; ++i) {
        const std::uint8_t* entry = triangleData->data + (static_cast<std::size_t>(i) * kNavMeshTriangleBytes);
        FalloutNavMeshTriangle& triangle = navMesh.triangles[i];
        bool indicesValid = true;
        for (int corner = 0; corner < 3; ++corner) {
            triangle.vertex[corner] = readU16(entry + (corner * 2));
            if (triangle.vertex[corner] >= declaredVertexCount) {
                indicesValid = false;
            }
        }
        for (int edge = 0; edge < 3; ++edge) {
            const std::uint16_t neighbour = readU16(entry + 6 + (edge * 2));
            // Anything out of range becomes a border rather than a wild index:
            // a neighbour link is dereferenced during pathfinding, so a bad one
            // is a crash rather than a cosmetic fault.
            triangle.neighbour[edge] =
                (neighbour < declaredTriangleCount) ? neighbour : kNavMeshNoNeighbour;
        }
        triangle.flags = readU16(entry + 12);
        triangle.coverFlags = readU16(entry + 14);
        if (!indicesValid) {
            return;  // a triangle indexing past its own vertex array is not salvageable
        }
    }

    if (doorPortalData != nullptr) {
        const std::size_t portalCount = doorPortalData->size / kNavMeshDoorPortalBytes;
        navMesh.doorPortals.reserve(portalCount);
        for (std::size_t i = 0; i < portalCount; ++i) {
            const std::uint8_t* entry = doorPortalData->data + (i * kNavMeshDoorPortalBytes);
            FalloutNavMeshDoorPortal portal{};
            portal.doorRefFormId = readU32(entry);
            portal.triangleIndex = readU16(entry + 4);
            if (portal.triangleIndex < declaredTriangleCount) {
                navMesh.doorPortals.push_back(portal);
            }
        }
    }

    currentCell->navMeshes.push_back(std::move(navMesh));
}

// Reconstructs the 33x33 absolute height grid from VHGT's delta encoding:
// each row's first post continues accumulating from the previous row's
// first post, and each subsequent post in a row accumulates from the
// previous post in that same row.
void decodeLandHeights(const std::uint8_t* vhgtData, FalloutLandRecord& land) {
    const float baseOffset = readF32(vhgtData);
    const auto* deltas = reinterpret_cast<const std::int8_t*>(vhgtData + 4);

    // The height scale multiplies the accumulated total INCLUDING the VHGT
    // offset, not just the deltas: height = (offset + sum(deltas)) * 8. So
    // accumulate in raw units and scale once on store.
    //
    // Scaling only the deltas (what this did before) leaves the whole cell
    // displaced by 7 * offset. Measured against real data: across 3531 placed
    // references in the Goodsprings area, the old formula put every object a
    // median of 7566 units — about 108 m — above the terrain, with 0% of them
    // resting on it; this one gives a median of -2.0 units with 96.1% sitting
    // within [-200, +600] of the ground beneath them. Objects sitting on the
    // terrain they were authored against is the check, and it is what the
    // cell-edge continuity test could not see, being scale-invariant.
    land.heights.assign(static_cast<std::size_t>(land.vertexCount()), 0.0f);
    const int gridSize = land.gridSize;
    float rowStart = baseOffset;
    for (int row = 0; row < gridSize; ++row) {
        float current = rowStart;
        for (int col = 0; col < gridSize; ++col) {
            const std::int8_t delta = deltas[(row * gridSize) + col];
            if (!(row == 0 && col == 0)) {
                current += static_cast<float>(delta);
            }
            land.heights[(row * gridSize) + col] = current * kLandHeightScale;
            if (col == 0) {
                rowStart = current;
            }
        }
    }
    land.hasHeights = true;
}

void decodeLandNormals(const std::uint8_t* vnmlData, FalloutLandRecord& land) {
    const int count = land.vertexCount();
    land.normals.assign(static_cast<std::size_t>(count) * 3u, 0.0f);
    for (int i = 0; i < count; ++i) {
        const auto* signedBytes = reinterpret_cast<const std::int8_t*>(vnmlData + (i * 3));
        float x = static_cast<float>(signedBytes[0]) / 127.0f;
        float y = static_cast<float>(signedBytes[1]) / 127.0f;
        float z = static_cast<float>(signedBytes[2]) / 127.0f;
        const float length = std::sqrt((x * x) + (y * y) + (z * z));
        if (length > 1e-6f) {
            x /= length;
            y /= length;
            z /= length;
        } else {
            x = 0.0f;
            y = 0.0f;
            z = 1.0f;
        }
        land.normals[(i * 3) + 0] = x;
        land.normals[(i * 3) + 1] = y;
        land.normals[(i * 3) + 2] = z;
    }
    land.hasNormals = true;
}

// VCLR is one unsigned RGB triple per post, same row-major order as VHGT/VNML.
// Unlike VNML these are unsigned: 255 is neutral (leave the texture alone), not
// a signed component, so they scale straight to [0,1] rather than [-1,1].
void decodeLandColors(const std::uint8_t* vclrData, FalloutLandRecord& land) {
    const int count = land.vertexCount() * 3;
    land.colors.assign(static_cast<std::size_t>(count), 1.0f);
    for (int i = 0; i < count; ++i) {
        land.colors[i] = static_cast<float>(vclrData[i]) / 255.0f;
    }
    land.hasColors = true;
}

// TXST holds a texture set; TX00 is its diffuse slot. Collected separately
// because an LTEX only names the TXST by formID, and the TXST may appear
// either before or after it in the file.
void parseTextureSetRecord(const EsmRecordView& record,
    std::unordered_map<std::uint32_t, std::array<std::string, 8>>& outPaths,
    std::unordered_map<std::uint32_t, std::uint16_t>& outFlags) {
    auto& paths=outPaths[record.formId];
    outFlags[record.formId] = 0;
    // Records replace whole texture sets; omitted slots do not inherit from
    // an earlier occurrence (including an earlier record in the same file).
    paths = {};
    if ((record.flags & 0x20u)!=0u) { paths={}; return; }
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type.size()==4 && sub.type.substr(0,3)=="TX0" &&
            sub.type[3]>='0' && sub.type[3]<='7' && sub.size>0u)
            paths[sub.type[3]-'0']=subrecordString(sub);
        if (sub.type == "DNAM" && sub.size == 2u)
            outFlags[record.formId] = std::uint16_t(sub.data[0]) | (std::uint16_t(sub.data[1]) << 8u);
    }
}

// Oblivion's LTEX names its texture DIRECTLY in ICON, with no TXST in between:
// the TNAM -> TXST -> TX00 indirection is a Fallout 3-era addition. Reading
// only TNAM on an Oblivion plugin resolves no land textures at all and the
// whole terrain shades untextured -- silently, because an LTEX with no path is
// not an error anywhere downstream.
//
// ICON is relative to "textures\landscape\", not to "textures\", so the prefix
// has to be added here: normalizeTexturePath() only prepends "textures\" and
// would produce "textures\Dementia\DementiaMoss01.dds", which resolves to
// nothing. Measured over all 229 LTEX records in Oblivion.esm: 226 resolve
// under textures\landscape\, 0 under textures\ directly, and the 3 that resolve
// nowhere name assets the game does not ship (CHRock01.dds and two others).
//
// Fallout plugins carry no ICON on an LTEX, so this branch never fires for
// them and their TNAM path is untouched.
constexpr std::string_view kOblivionLandTextureFolder = "landscape\\";

void parseLandTextureRecord(const EsmRecordView& record, FalloutSceneData& outScene) {
    FalloutLandTextureRecord landTexture{};
    landTexture.formId = record.formId;
    landTexture.deleted = (record.flags & 0x20u) != 0u;
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "EDID") {
            landTexture.editorId = subrecordString(sub);
        } else if (sub.type == "TNAM" && sub.size >= 4u) {
            landTexture.textureSetFormId = readU32(sub.data);
        } else if (sub.type == "SNAM" && sub.size == 1u) {
            landTexture.specularExponent = sub.data[0];
            landTexture.hasSpecularExponent = true;
        } else if (sub.type == "GNAM" && sub.size == 4u) {
            landTexture.grassFormIds.push_back(readU32(sub.data));
        } else if (sub.type == "ICON" && sub.size > 0u) {
            landTexture.diffuseTexturePath =
                std::string(kOblivionLandTextureFolder) + subrecordString(sub);
        }
    }
    outScene.landTextures.push_back(std::move(landTexture));
}

// TES5 GRAS DATA, as defined by xEdit's wbDefinitionsTES5.pas (32 bytes).
void parseGrassRecord(const EsmRecordView& record, FalloutSceneData& scene) {
    FalloutGrassRecord grass{};
    grass.formId = record.formId;
    grass.deleted = (record.flags & 0x20u) != 0u;
    for (const auto& sub : record.subrecords) {
        if (sub.type == "MODL") grass.modelPath = subrecordString(sub);
        if (sub.type != "DATA" || sub.size < 32u) continue;
        grass.density = std::min<std::uint8_t>(sub.data[0], 100u);
        grass.minSlope = sub.data[1];
        grass.maxSlope = sub.data[2];
        grass.waterDistance = std::uint16_t(sub.data[4]) | (std::uint16_t(sub.data[5]) << 8u);
        grass.waterMode = readU32(sub.data + 8);
        grass.positionRange = readF32(sub.data + 12);
        grass.heightRange = readF32(sub.data + 16);
        grass.colorRange = readF32(sub.data + 20);
        grass.wavePeriod = readF32(sub.data + 24);
        grass.flags = sub.data[28];
        grass.valid = grass.minSlope <= grass.maxSlope && grass.maxSlope <= 90 &&
            grass.waterMode <= 7 && std::isfinite(grass.positionRange) &&
            std::isfinite(grass.heightRange) && std::isfinite(grass.colorRange) &&
            std::isfinite(grass.wavePeriod);
    }
    scene.grasses.push_back(std::move(grass));
}

// ---------------------------------------------------------------------------
// Morrowind (TES3) records.
//
// Every difference here is a consequence of the same two facts: there are no
// formIDs, and there is no GRUP tree. Records are keyed by a string id, and a
// CELL carries its own references INLINE as a run of subrecords rather than in
// a child group -- so "extract this cell" is parsing one record, not walking a
// byte range of the file.
//
// Synthetic formIDs are assigned to base records as they are scanned, and a
// reference keeps its base's NAME text until the world tables can turn it into
// one. Hashing the string was the obvious alternative and is wrong at this
// scale: ~50k ids through a 32-bit hash carries a ~29% chance of at least one
// collision, and a collision here silently places the wrong object.

void parseMorrowindStatRecord(
    const EsmRecordView& record, std::string_view recordType, FalloutSceneData& scene) {
    FalloutStaticRecord entry{};
    entry.recordType = std::string(recordType);
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "NAME") {
            entry.editorId = subrecordString(sub);
        } else if (sub.type == "MODL") {
            entry.modelPath = subrecordString(sub);
        }
    }
    if (entry.editorId.empty()) {
        return;
    }
    scene.statics.push_back(std::move(entry));
}

void parseMorrowindLightRecord(const EsmRecordView& record, FalloutSceneData& scene) {
    FalloutLightRecord light{};
    bool hasData = false;
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "NAME") {
            light.editorId = subrecordString(sub);
        } else if (sub.type == "MODL") {
            light.modelPath = subrecordString(sub);
        } else if (sub.type == "LHDT" && sub.size >= 24u) {
            // TES3 LHDT: weight, value, duration, radius, RGBA, flags.
            light.radius = static_cast<float>(readI32(sub.data + 12u));
            for (int channel = 0; channel < 3; ++channel) {
                light.color[channel] = static_cast<float>(sub.data[16u + channel]) / 255.0f;
            }
            light.flags = readU32(sub.data + 20u);
            hasData = true;
        }
    }
    if (hasData && !light.editorId.empty()) {
        scene.lights.push_back(std::move(light));
    }
}

void parseMorrowindLandTextureRecord(const EsmRecordView& record, FalloutSceneData& outScene) {
    FalloutLandTextureRecord entry{};
    bool haveIndex = false;
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "NAME") {
            entry.editorId = subrecordString(sub);
        } else if (sub.type == "INTV" && sub.size >= 4u) {
            // The palette index VTEX refers to -- PLUS ONE, when it gets there.
            entry.formId = readU32(sub.data) + 1u;
            haveIndex = true;
        } else if (sub.type == "DATA") {
            entry.diffuseTexturePath = subrecordString(sub);
        }
    }
    if (!haveIndex || entry.diffuseTexturePath.empty()) {
        return;
    }
    outScene.landTextures.push_back(std::move(entry));
}

// A TES3 LAND. 65x65 posts over an 8192-unit cell, so the same 128-unit post
// spacing as every later game -- the CELL is bigger, not the sampling.
void parseMorrowindLandRecord(const EsmRecordView& record, FalloutCellRecord* currentCell) {
    if (currentCell == nullptr) {
        return;
    }
    auto land = std::make_unique<FalloutLandRecord>();
    land->gridSize = kMorrowindLandGridSize;
    const int vertexCount = land->vertexCount();
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "VHGT" &&
            sub.size >= 4u + static_cast<std::uint32_t>(vertexCount)) {
            decodeLandHeights(sub.data, *land);
        } else if (sub.type == "VNML" &&
                   sub.size >= static_cast<std::uint32_t>(vertexCount * 3)) {
            decodeLandNormals(sub.data, *land);
        } else if (sub.type == "VCLR" &&
                   sub.size >= static_cast<std::uint32_t>(vertexCount * 3)) {
            decodeLandColors(sub.data, *land);
        } else if (sub.type == "VTEX" &&
                   sub.size >= static_cast<std::uint32_t>(
                       kMorrowindTextureGridSize * kMorrowindTextureGridSize * 2)) {
            // VTEX IS SWIZZLED. It is stored as 4x4 blocks of 4x4 entries, not
            // in row-major order, so reading it straight gives a texture layout
            // that is subtly scrambled rather than obviously wrong -- patches
            // land in the right cell and the wrong quarter of it.
            land->morrowindTextureGrid.assign(
                static_cast<std::size_t>(kMorrowindTextureGridSize * kMorrowindTextureGridSize), 0u);
            std::size_t readPos = 0;
            for (int blockRow = 0; blockRow < 4; ++blockRow) {
                for (int blockCol = 0; blockCol < 4; ++blockCol) {
                    for (int row = 0; row < 4; ++row) {
                        for (int col = 0; col < 4; ++col) {
                            const int outRow = (blockRow * 4) + row;
                            const int outCol = (blockCol * 4) + col;
                            land->morrowindTextureGrid
                                [static_cast<std::size_t>((outRow * kMorrowindTextureGridSize) + outCol)] =
                                readU16(sub.data + (readPos * 2u));
                            ++readPos;
                        }
                    }
                }
            }
        }
    }
    if (land->hasHeights) {
        currentCell->land = std::move(land);
    }
}

// A TES3 CELL, references and all. The reference block is a flat run of
// subrecords with no count: a new reference starts at every FRMR.
void parseMorrowindCellRecord(
    const EsmRecordView& record, FalloutCellRecord& outCell) {
    bool inReference = false;
    FalloutPlacedReference current{};
    const auto flushReference = [&]() {
        if (inReference && (!current.baseEditorId.empty() || current.isDeleted)) {
            outCell.references.push_back(current);
        }
        current = FalloutPlacedReference{};
    };
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "FRMR") {
            flushReference();
            inReference = true;
            if (sub.size >= 4u) {
                current.formId = readU32(sub.data);
            }
            continue;
        }
        if (!inReference) {
            // Cell header, which ends at the first FRMR.
            if (sub.type == "NAME") {
                outCell.editorId = subrecordString(sub);
            } else if (sub.type == "DATA" && sub.size >= 12u) {
                const std::uint32_t flags = readU32(sub.data);
                outCell.isInterior = (flags & 0x1u) != 0u;
                outCell.cellFlags = static_cast<std::uint16_t>(flags & 0xffffu);
                outCell.gridX = readI32(sub.data + 4);
                outCell.gridZ = readI32(sub.data + 8);
                outCell.hasGridCoords = !outCell.isInterior;
            } else if (sub.type == "AMBI" && sub.size >= 16u) {
                // TES3 AMBI: ambient, sunlight and fog RGB packed in three
                // four-byte colours, followed by fog density. Keep colour in
                // authored sRGB here; the runtime lighting adapter linearizes.
                outCell.hasLighting = true;
                for (int channel = 0; channel < 3; ++channel) {
                    outCell.ambientColor[channel] = sub.data[channel] / 255.0f;
                    outCell.directionalColor[channel] = sub.data[4 + channel] / 255.0f;
                    outCell.fogColor[channel] = sub.data[8 + channel] / 255.0f;
                }
            } else if (sub.type == "WHGT" && sub.size >= 4u) {
                outCell.hasWater = true;
                outCell.waterHeight = readF32(sub.data);
            }
            continue;
        }
        if (sub.type == "NAME") {
            current.baseEditorId = subrecordString(sub);
        } else if (sub.type == "DATA" && sub.size >= 24u) {
            // Position then Euler rotation in radians, six floats.
            current.position[0] = readF32(sub.data);
            current.position[1] = readF32(sub.data + 4);
            current.position[2] = readF32(sub.data + 8);
            current.rotationRadians[0] = readF32(sub.data + 12);
            current.rotationRadians[1] = readF32(sub.data + 16);
            current.rotationRadians[2] = readF32(sub.data + 20);
        } else if (sub.type == "XSCL" && sub.size >= 4u) {
            current.scale = readF32(sub.data);
        } else if (sub.type == "DODT" && sub.size >= 24u) {
            current.hasTeleport = true;
            for (std::size_t axis = 0u; axis < 3u; ++axis) {
                current.teleportPosition[axis] = readF32(sub.data + (axis * 4u));
                current.teleportRotationRadians[axis] =
                    readF32(sub.data + 12u + (axis * 4u));
            }
        } else if (sub.type == "DNAM") {
            current.teleportTargetCellEditorId = subrecordString(sub);
        } else if (sub.type == "DELE") {
            current.isDeleted = true;
        }
    }
    flushReference();
    // An exterior with no water height still has water, at sea level -- which
    // for Morrowind is 0 and is where the whole Bitter Coast sits.
    if (!outCell.isInterior && !outCell.hasWater) {
        outCell.hasWater = true;
        outCell.waterHeight = 0.0f;
    }
}

void parseLandRecord(const EsmRecordView& record, FalloutCellRecord* currentCell) {
    if (currentCell == nullptr) {
        return;
    }
    // Built directly in its final heap home so the ~17 KB record is never
    // copied: previously this filled a stack temporary and then copied it into
    // the cell.
    auto land = std::make_unique<FalloutLandRecord>();
    land->cellFormId = currentCell->formId;
    for (const EsmSubrecordView& sub : record.subrecords) {
        if (sub.type == "VHGT" && sub.size >= 4u + kLandVertexCount) {
            decodeLandHeights(sub.data, *land);
        } else if (sub.type == "VNML" && sub.size >= static_cast<std::uint32_t>(kLandVertexCount * 3)) {
            decodeLandNormals(sub.data, *land);
        } else if (sub.type == "VCLR" && sub.size >= static_cast<std::uint32_t>(kLandVertexCount * 3)) {
            decodeLandColors(sub.data, *land);
        } else if (sub.type == "BTXT" && sub.size >= 8u) {
            const std::uint32_t textureFormId = readU32(sub.data);
            const std::uint8_t quadrant = sub.data[4];
            if (quadrant < 4u) {
                land->quadrantBaseTextureFormId[quadrant] = textureFormId;
            }
        } else if (sub.type == "ATXT" && sub.size >= 8u) {
            // ATXT opens a layer; the VTXT that follows fills its opacity map.
            // Same 8-byte shape as BTXT: formID, quadrant, pad, then a u16 that
            // is the layer index here rather than BTXT's unused field.
            FalloutLandTextureLayer layer{};
            layer.textureFormId = readU32(sub.data);
            layer.quadrant = sub.data[4];
            layer.layerIndex = static_cast<std::uint16_t>(sub.data[6] | (sub.data[7] << 8));
            if (layer.quadrant < 4u) {
                land->textureLayers.push_back(layer);
            }
        } else if (sub.type == "VTXT" && sub.size >= 8u) {
            // Applies to the most recent ATXT. A VTXT with no ATXT before it is
            // malformed; skip rather than guessing which layer it belongs to.
            if (land->textureLayers.empty()) {
                continue;
            }
            FalloutLandTextureLayer& layer = land->textureLayers.back();
            // 8-byte entries: u16 post position, u16 unused, float opacity.
            const std::uint32_t entryCount = sub.size / 8u;
            for (std::uint32_t entry = 0; entry < entryCount; ++entry) {
                const std::uint8_t* entryData = sub.data + (static_cast<std::size_t>(entry) * 8u);
                const std::uint16_t position =
                    static_cast<std::uint16_t>(entryData[0] | (entryData[1] << 8));
                if (position >= static_cast<std::uint16_t>(kLandQuadrantVertexCount)) {
                    continue;
                }
                float opacity = 0.0f;
                std::memcpy(&opacity, entryData + 4, sizeof(float));
                if (!std::isfinite(opacity)) {
                    continue;
                }
                layer.opacity[position] = std::clamp(opacity, 0.0f, 1.0f);
            }
        }
    }
    // ATXT's layer index is authoritative for blend order, and subrecord order
    // is not guaranteed to match it. stable_sort so layers that declare the same
    // index keep the order the file listed them in.
    std::stable_sort(
        land->textureLayers.begin(),
        land->textureLayers.end(),
        [](const FalloutLandTextureLayer& a, const FalloutLandTextureLayer& b) {
            return a.layerIndex < b.layerIndex;
        });
    if (land->hasHeights) {
        currentCell->land = std::move(land);
    }
}

}  // namespace

// Indexes a TES3 plugin. Flat walk, two record types, joined by grid.
//
// Morrowind has no worldspace record either, so one is synthesized: every
// exterior cell belongs to "Vvardenfell" with formID 1. Callers select a
// worldspace by name and there has to be a name to select.
bool buildMorrowindCellIndex(
    EsmReader& reader, FalloutCellIndex& outIndex, std::string& outError) {
    constexpr std::uint32_t kVvardenfellFormId = 1u;
    outIndex.cellWorldSize =
        kLandPostSpacing * static_cast<float>(kMorrowindLandGridSize - 1);  // 8192

    // grid -> index into outIndex.cells, so a LAND record can find its cell
    // whichever order the two appear in.
    std::unordered_map<std::uint64_t, std::size_t> cellByGrid;
    const auto gridKey = [](std::int32_t x, std::int32_t z) {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(x)) << 32) |
               static_cast<std::uint32_t>(z);
    };
    struct PendingLand {
        std::uint64_t offset = 0;
        std::uint32_t size = 0;
    };
    std::unordered_map<std::uint64_t, PendingLand> landByGrid;

    std::uint64_t pendingOffset = 0;
    std::uint32_t pendingSize = 0;
    EsmReader::Visitor visitor{};
    visitor.onRecordHeader = [&](const EsmRecordHeaderView& header) {
        pendingOffset = header.fileOffset;
        // The FULL extent, header included, because these offsets are handed to
        // walkRange as a byte range to re-read the record from.
        pendingSize = static_cast<std::uint32_t>(
            esmRecordHeaderSize(EsmPluginFormat::kMorrowind)) + header.dataSize;
        return header.type == "CELL" || header.type == "LAND";
    };
    visitor.onRecord = [&](const EsmRecordView& record) {
        if (record.type == "LAND") {
            // INTV carries the grid, not DATA -- the opposite of every later
            // generation, where DATA is the grid and INTV is a water level.
            for (const EsmSubrecordView& sub : record.subrecords) {
                if (sub.type == "INTV" && sub.size >= 8u) {
                    landByGrid[gridKey(readI32(sub.data), readI32(sub.data + 4))] =
                        PendingLand{pendingOffset, pendingSize};
                    break;
                }
            }
            return;
        }
        FalloutCellRecord parsed{};
        parseMorrowindCellRecord(record, parsed);
        FalloutCellIndexEntry entry{};
        entry.cellFormId = static_cast<std::uint32_t>(outIndex.cells.size()) + 2u;
        entry.editorId = parsed.editorId;
        entry.isInterior = parsed.isInterior;
        entry.cellFlags = parsed.cellFlags;
        entry.hasLighting = parsed.hasLighting;
        for (int channel = 0; channel < 3; ++channel) {
            entry.ambientColor[channel] = parsed.ambientColor[channel];
            entry.directionalColor[channel] = parsed.directionalColor[channel];
            entry.fogColor[channel] = parsed.fogColor[channel];
        }
        entry.hasWater = parsed.hasWater;
        entry.waterHeight = parsed.waterHeight;
        entry.waterFormId = parsed.waterFormId;
        entry.hasGridCoords = parsed.hasGridCoords;
        entry.gridX = parsed.gridX;
        entry.gridZ = parsed.gridZ;
        entry.worldspaceFormId = parsed.isInterior ? 0u : kVvardenfellFormId;
        entry.cellRecordOffset = pendingOffset;
        // The references live in the CELL record itself, so the "children" range
        // this index hands to the extractor IS the record.
        entry.childrenGroupOffset = pendingOffset;
        entry.childrenGroupSize = pendingSize;
        const std::size_t cellSlot = outIndex.cells.size();
        if (entry.hasGridCoords) {
            cellByGrid[gridKey(entry.gridX, entry.gridZ)] = cellSlot;
        }
        for (const FalloutPlacedReference& reference : parsed.references) {
            outIndex.cellIndexByReferenceFormId[reference.formId] = cellSlot;
        }
        outIndex.cells.push_back(std::move(entry));
    };
    if (!reader.walk(visitor)) {
        outError = reader.lastError();
        return false;
    }
    for (const auto& [key, land] : landByGrid) {
        const auto it = cellByGrid.find(key);
        if (it != cellByGrid.end()) {
            outIndex.cells[it->second].landRecordOffset = land.offset;
            outIndex.cells[it->second].landRecordSize = land.size;
            continue;
        }
        // A terrain-only override is legal: its CELL metadata and references
        // still come from a master. Keep a contribution keyed by the LAND grid
        // so the load-order merger can attach it to that master cell.
        FalloutCellIndexEntry entry{};
        entry.cellFormId = static_cast<std::uint32_t>(outIndex.cells.size()) + 2u;
        entry.hasGridCoords = true;
        entry.gridX = static_cast<std::int32_t>(key >> 32u);
        entry.gridZ = static_cast<std::int32_t>(key & 0xffffffffu);
        entry.worldspaceFormId = kVvardenfellFormId;
        entry.isInterior = false;
        entry.hasWater = true;
        entry.waterHeight = 0.0f;
        entry.landRecordOffset = land.offset;
        entry.landRecordSize = land.size;
        cellByGrid[key] = outIndex.cells.size();
        outIndex.cells.push_back(std::move(entry));
    }
    for (FalloutCellIndexEntry& entry : outIndex.cells) {
        entry.contributions.clear();
        entry.contributions.push_back(FalloutCellContribution{
            0u, entry.childrenGroupOffset, entry.childrenGroupSize,
            entry.landRecordOffset, entry.landRecordSize});
    }
    FalloutWorldspaceRecord vvardenfell{};
    vvardenfell.formId = kVvardenfellFormId;
    vvardenfell.editorId = "Vvardenfell";
    outIndex.worldspaces.push_back(std::move(vvardenfell));
    return true;
}

bool buildFalloutCellIndex(
    const std::filesystem::path& esmPath, FalloutCellIndex& outIndex, std::string& outError) {
    outIndex = FalloutCellIndex{};
    outIndex.pluginPaths.push_back(esmPath);
    EsmReader reader;
    if (!reader.open(esmPath)) {
        outError = reader.lastError();
        return false;
    }
    if (reader.pluginFormat() == EsmPluginFormat::kMorrowind) {
        return buildMorrowindCellIndex(reader, outIndex, outError);
    }

    // Group type 6 is a cell-children group; its label is the owning CELL's
    // formID. That group is the unit this index addresses -- everything a cell
    // owns (persistent, temporary and visible-distant children) is inside it.
    constexpr std::int32_t kTopLevelGroup = 0;
    constexpr std::int32_t kWorldChildrenGroup = 1;
    constexpr std::int32_t kCellChildrenGroup = 6;

    std::vector<std::uint32_t> worldspaceStack;
    std::size_t currentCellIndex = 0;
    bool hasCurrentCell = false;
    // Cell index by formID, so a children group can be attributed to its cell
    // without assuming the group immediately follows the record.
    std::unordered_map<std::uint32_t, std::size_t> cellIndexByFormId;
    // Scratch scene used only to reuse parseCellRecord/parseWorldspaceRecord;
    // its cells are converted into index entries and then discarded.
    FalloutSceneData scratch;

    EsmReader::Visitor visitor{};
    // onRecordHeader fires before onRecord for the same record, so this carries
    // the CELL's file offset across to where the entry is built.
    std::uint64_t pendingCellRecordOffset = 0;
    visitor.onRecordHeader = [&](const EsmRecordHeaderView& header) {
        if ((header.type == "REFR" || header.type == "ACRE" || header.type == "ACHR") &&
            hasCurrentCell) {
            outIndex.cellIndexByReferenceFormId.emplace(header.formId, currentCellIndex);
        }
        if (header.type == "CELL") {
            pendingCellRecordOffset = header.fileOffset;
        }
        // Parse REFR only far enough to retain the tiny XMRK subset. LAND and
        // every other cell payload remain skipped/compressed.
        return header.type == "CELL" || header.type == "WRLD" || header.type == "REFR";
    };
    visitor.onGroupEnter = [&](const EsmGroupView& group) {
        if (group.groupType == kTopLevelGroup && group.rawLabel.size() == 4u) {
            if (group.rawLabel != "WRLD" && group.rawLabel != "CELL") {
                return false;
            }
        }
        if (group.groupType == kWorldChildrenGroup && group.rawLabel.size() == 4u) {
            std::uint32_t formId = 0;
            std::memcpy(&formId, group.rawLabel.data(), 4u);
            worldspaceStack.push_back(formId);
        }
        if (group.groupType == kCellChildrenGroup && group.rawLabel.size() == 4u) {
            std::uint32_t cellFormId = 0;
            std::memcpy(&cellFormId, group.rawLabel.data(), 4u);
            const auto found = cellIndexByFormId.find(cellFormId);
            if (found != cellIndexByFormId.end()) {
                FalloutCellIndexEntry& entry = outIndex.cells[found->second];
                entry.childrenGroupOffset = group.fileOffset;
                entry.childrenGroupSize = group.groupSize;
                // The same range, expressed the way the merged reader wants it,
                // so a single-plugin index is just a load order of one.
                entry.contributions.clear();
                entry.contributions.push_back(
                    FalloutCellContribution{0u, group.fileOffset, group.groupSize});
            }
            // Descend anyway: the REFR headers inside are what build
            // cellIndexByReferenceFormId, and headers are cheap.
            currentCellIndex = (found != cellIndexByFormId.end()) ? found->second : currentCellIndex;
            hasCurrentCell = found != cellIndexByFormId.end();
        }
        return true;
    };
    visitor.onGroupExit = [&](const EsmGroupView& group) {
        if (group.groupType != kWorldChildrenGroup || worldspaceStack.empty() ||
            group.rawLabel.size() != 4u) {
            return;
        }
        std::uint32_t formId = 0;
        std::memcpy(&formId, group.rawLabel.data(), 4u);
        if (worldspaceStack.back() == formId) {
            worldspaceStack.pop_back();
        }
    };
    visitor.onRecord = [&](const EsmRecordView& record) {
        const std::uint32_t currentWorldspace = worldspaceStack.empty() ? 0u : worldspaceStack.back();
        if (record.type == "WRLD") {
            parseWorldspaceRecord(record, scratch);
            outIndex.worldspaces = scratch.worldspaces;
            return;
        }
        if (record.type == "REFR") {
            if (!hasCurrentCell || currentCellIndex >= outIndex.cells.size()) {
                return;
            }
            FalloutCellRecord markerCell;
            parseReferenceRecord(record, &markerCell);
            if (!markerCell.references.empty()) {
                const auto& ref = markerCell.references.front();
                if (ref.hasEnableParent || ref.isDeleted || (ref.recordFlags & 0x800u)) {
                    outIndex.referenceEnableStates[ref.formId] = {
                        ref.hasEnableParent ? ref.enableParentFormId : 0u,
                        ref.enableParentOpposite, (ref.recordFlags & 0x800u) != 0u,
                        ref.isDeleted};
                }
            }
            if (markerCell.references.empty() ||
                (!markerCell.references.front().isMapMarker &&
                 !markerCell.references.front().isDeleted)) {
                return;
            }
            const FalloutPlacedReference& ref = markerCell.references.front();
            const FalloutCellIndexEntry& cell = outIndex.cells[currentCellIndex];
            FalloutMapMarkerRecord marker{};
            marker.referenceFormId = ref.formId;
            marker.cellFormId = cell.cellFormId;
            marker.worldspaceFormId = cell.worldspaceFormId;
            marker.name = ref.mapMarkerName;
            marker.nameStringId = ref.mapMarkerNameStringId;
            std::copy(std::begin(ref.position), std::end(ref.position), marker.position);
            marker.flags = ref.mapMarkerFlags;
            marker.type = ref.mapMarkerType;
            marker.initiallyDisabled = (ref.recordFlags & 0x00000800u) != 0u;
            marker.deleted = ref.isDeleted;
            outIndex.mapMarkers.push_back(std::move(marker));
            return;
        }
        if (record.type != "CELL") {
            return;
        }
        scratch.cells.clear();
        parseCellRecord(record, currentWorldspace, scratch);
        if (scratch.cells.empty()) {
            return;
        }
        const FalloutCellRecord& parsed = scratch.cells.back();
        FalloutCellIndexEntry entry{};
        entry.cellFormId = parsed.formId;
        entry.editorId = parsed.editorId;
        entry.worldspaceFormId = parsed.worldspaceFormId;
        entry.locationFormId = parsed.locationFormId;
        entry.gridX = parsed.gridX;
        entry.gridZ = parsed.gridZ;
        entry.hasGridCoords = parsed.hasGridCoords;
        entry.isInterior = parsed.isInterior;
        entry.cellFlags = parsed.cellFlags;
        entry.hasLighting = parsed.hasLighting;
        for (int channel = 0; channel < 3; ++channel) {
            entry.ambientColor[channel] = parsed.ambientColor[channel];
            entry.directionalColor[channel] = parsed.directionalColor[channel];
            entry.fogColor[channel] = parsed.fogColor[channel];
        }
        entry.fogNear = parsed.fogNear;
        entry.fogFar = parsed.fogFar;
        entry.hasWater = parsed.hasWater;
        entry.waterHeight = parsed.waterHeight;
        entry.waterFormId = parsed.waterFormId;
        entry.regionFormIds = parsed.regionFormIds;
        entry.cellRecordOffset = pendingCellRecordOffset;
        outIndex.cells.push_back(entry);
        cellIndexByFormId[parsed.formId] = outIndex.cells.size() - 1u;
        currentCellIndex = outIndex.cells.size() - 1u;
        hasCurrentCell = true;
    };

    if (!reader.walk(visitor)) {
        outError = reader.lastError();
        return false;
    }
    return true;
}

bool buildFalloutCellIndex(
    const FalloutLoadOrder& order, FalloutCellIndex& outIndex, std::string& outError) {
    outIndex = FalloutCellIndex{};
    if (order.empty()) {
        outError = "empty load order";
        return false;
    }
    for (const FalloutLoadOrderEntry& entry : order.entries()) {
        outIndex.pluginPaths.push_back(entry.path);
    }

    const bool morrowind =
        order.entries().front().header.format == EsmPluginFormat::kMorrowind;
    for (const FalloutLoadOrderEntry& entry : order.entries()) {
        if ((entry.header.format == EsmPluginFormat::kMorrowind) != morrowind) {
            outError = "cannot mix TES3 and TES4 plugins in one load order";
            return false;
        }
    }

    if (morrowind) {
        outIndex.cellWorldSize =
            kLandPostSpacing * static_cast<float>(kMorrowindLandGridSize - 1);
        FalloutWorldspaceRecord vvardenfell{};
        vvardenfell.formId = 1u;
        vvardenfell.editorId = "Vvardenfell";
        outIndex.worldspaces.push_back(std::move(vvardenfell));

        // TES3 CELL records have no formID. Their persistent identity is the
        // exterior grid or the case-insensitive interior name.
        std::unordered_map<std::string, std::size_t> entryByIdentity;
        const auto identity = [](const FalloutCellIndexEntry& cell,
                                 std::size_t pluginIndex) {
            if (cell.hasGridCoords && !cell.isInterior) {
                return std::string("e:") + std::to_string(cell.gridX) + ":" +
                    std::to_string(cell.gridZ);
            }
            if (!cell.editorId.empty()) {
                return std::string("i:") + toLowerAsciiCopy(cell.editorId);
            }
            return std::string("anonymous:") + std::to_string(pluginIndex) + ":" +
                std::to_string(cell.cellRecordOffset);
        };
        std::uint32_t nextCellFormId = 2u;

        for (std::size_t pluginIndex = 0; pluginIndex < order.entries().size(); ++pluginIndex) {
            FalloutCellIndex single;
            std::string error;
            if (!buildFalloutCellIndex(order.entries()[pluginIndex].path, single, error)) {
                std::cerr << "[bethesda] cell index: skipping "
                          << order.entries()[pluginIndex].header.fileName << ": " << error << "\n";
                continue;
            }
            std::vector<std::size_t> singleToMerged(single.cells.size(), 0u);
            for (std::size_t singleSlot = 0; singleSlot < single.cells.size(); ++singleSlot) {
                FalloutCellIndexEntry cell = std::move(single.cells[singleSlot]);
                const std::string key = identity(cell, pluginIndex);
                std::vector<FalloutCellContribution> contributions;
                if (cell.childrenGroupSize != 0u || cell.landRecordSize != 0u) {
                    contributions.push_back(FalloutCellContribution{
                        pluginIndex, cell.childrenGroupOffset, cell.childrenGroupSize,
                        cell.landRecordOffset, cell.landRecordSize});
                }
                const auto existing = entryByIdentity.find(key);
                if (existing == entryByIdentity.end()) {
                    cell.cellFormId = nextCellFormId++;
                    cell.worldspaceFormId = cell.isInterior ? 0u : 1u;
                    cell.contributions = std::move(contributions);
                    const std::size_t mergedSlot = outIndex.cells.size();
                    entryByIdentity.emplace(key, mergedSlot);
                    singleToMerged[singleSlot] = mergedSlot;
                    outIndex.cells.push_back(std::move(cell));
                    continue;
                }

                const std::size_t mergedSlot = existing->second;
                singleToMerged[singleSlot] = mergedSlot;
                FalloutCellIndexEntry& merged = outIndex.cells[mergedSlot];
                merged.contributions.insert(
                    merged.contributions.end(), contributions.begin(), contributions.end());
                // A LAND-only contribution has no CELL metadata to replace.
                if (cell.childrenGroupSize == 0u) {
                    continue;
                }
                // These compatibility fields still drive streamability checks
                // and single-file diagnostics. If this identity first appeared
                // as a LAND-only contribution, leaving the zero range behind
                // would hide the later, now-complete cell from the streamer.
                merged.cellRecordOffset = cell.cellRecordOffset;
                merged.childrenGroupOffset = cell.childrenGroupOffset;
                merged.childrenGroupSize = cell.childrenGroupSize;
                if (!cell.editorId.empty()) {
                    merged.editorId = cell.editorId;
                }
                merged.isInterior = cell.isInterior;
                merged.cellFlags = cell.cellFlags;
                merged.hasGridCoords = cell.hasGridCoords;
                merged.gridX = cell.gridX;
                merged.gridZ = cell.gridZ;
                merged.worldspaceFormId = cell.isInterior ? 0u : 1u;
                merged.hasWater = cell.hasWater;
                merged.waterHeight = cell.waterHeight;
            }
            for (const auto& [referenceFormId, singleSlot] :
                 single.cellIndexByReferenceFormId) {
                if (singleSlot < singleToMerged.size()) {
                    outIndex.cellIndexByReferenceFormId[
                        order.remapFormId(pluginIndex, referenceFormId)] =
                        singleToMerged[singleSlot];
                }
            }
        }
        return true;
    }

    // Cells merge by their REMAPPED formID: the same cell described by the base
    // game and by a patch is one cell with two contributions, not two cells.
    std::unordered_map<std::uint32_t, std::size_t> entryByCellFormId;
    std::unordered_map<std::uint32_t, FalloutMapMarkerRecord> markerByReferenceFormId;
    std::unordered_map<std::uint32_t, FalloutWorldspaceRecord> worldspaceByFormId;

    for (std::size_t pluginIndex = 0; pluginIndex < order.entries().size(); ++pluginIndex) {
        FalloutCellIndex single;
        std::string error;
        if (!buildFalloutCellIndex(order.entries()[pluginIndex].path, single, error)) {
            // Same rule as the world tables: a patch that will not read costs
            // its own records, not the base game's.
            std::cerr << "[bethesda] cell index: skipping "
                      << order.entries()[pluginIndex].header.fileName << ": " << error << "\n";
            continue;
        }
        const auto remap = [&](std::uint32_t formId) {
            return formId == 0u ? 0u : order.remapFormId(pluginIndex, formId);
        };
        for (FalloutCellIndexEntry& cell : single.cells) {
            const std::uint32_t cellFormId = remap(cell.cellFormId);
            cell.cellFormId = cellFormId;
            cell.worldspaceFormId = remap(cell.worldspaceFormId);
            cell.locationFormId = remap(cell.locationFormId);
            cell.waterFormId = remap(cell.waterFormId);
            for (std::uint32_t& regionFormId : cell.regionFormIds) {
                regionFormId = remap(regionFormId);
            }
            // Point this plugin's contribution at ITS file, whatever the
            // single-plugin builder recorded (index 0, meaning itself).
            std::vector<FalloutCellContribution> contributions;
            if (cell.childrenGroupSize != 0u) {
                contributions.push_back(FalloutCellContribution{
                    pluginIndex, cell.childrenGroupOffset, cell.childrenGroupSize,
                    cell.landRecordOffset, cell.landRecordSize});
            }
            const auto existing = entryByCellFormId.find(cellFormId);
            if (existing == entryByCellFormId.end()) {
                cell.contributions = std::move(contributions);
                entryByCellFormId.emplace(cellFormId, outIndex.cells.size());
                outIndex.cells.push_back(std::move(cell));
                continue;
            }
            // A later plugin's CELL record replaces the earlier one's metadata,
            // but its contributions ACCUMULATE -- the base game still supplies
            // every reference the patch did not mention.
            FalloutCellIndexEntry& merged = outIndex.cells[existing->second];
            std::vector<FalloutCellContribution> combined = std::move(merged.contributions);
            combined.insert(combined.end(), contributions.begin(), contributions.end());
            if (!cell.editorId.empty()) {
                merged.editorId = cell.editorId;
            }
            if (cell.hasGridCoords) {
                merged.gridX = cell.gridX;
                merged.gridZ = cell.gridZ;
                merged.hasGridCoords = true;
            }
            if (!cell.regionFormIds.empty()) {
                merged.regionFormIds = cell.regionFormIds;
            }
            merged.isInterior = cell.isInterior;
            merged.cellFlags = cell.cellFlags;
            merged.locationFormId = cell.locationFormId;
            merged.hasLighting = cell.hasLighting;
            for (int channel = 0; channel < 3; ++channel) {
                merged.ambientColor[channel] = cell.ambientColor[channel];
                merged.directionalColor[channel] = cell.directionalColor[channel];
                merged.fogColor[channel] = cell.fogColor[channel];
            }
            merged.fogNear = cell.fogNear;
            merged.fogFar = cell.fogFar;
            merged.contributions = std::move(combined);
        }
        for (const auto& [referenceFormId, cellSlot] : single.cellIndexByReferenceFormId) {
            if (cellSlot >= single.cells.size()) {
                continue;
            }
            const auto found = entryByCellFormId.find(single.cells[cellSlot].cellFormId);
            if (found != entryByCellFormId.end()) {
                outIndex.cellIndexByReferenceFormId[remap(referenceFormId)] = found->second;
                const auto state = single.referenceEnableStates.find(referenceFormId);
                if (state == single.referenceEnableStates.end()) {
                    outIndex.referenceEnableStates.erase(remap(referenceFormId));
                } else {
                    auto value = state->second;
                    value.parent = remap(value.parent);
                    outIndex.referenceEnableStates[remap(referenceFormId)] = value;
                }
            }
        }
        for (FalloutMapMarkerRecord marker : single.mapMarkers) {
            marker.referenceFormId = remap(marker.referenceFormId);
            marker.cellFormId = remap(marker.cellFormId);
            marker.worldspaceFormId = remap(marker.worldspaceFormId);
            if (marker.deleted) {
                markerByReferenceFormId.erase(marker.referenceFormId);
            } else {
                markerByReferenceFormId.insert_or_assign(
                    marker.referenceFormId, std::move(marker));
            }
        }
        for (FalloutWorldspaceRecord worldspace : single.worldspaces) {
            worldspace.formId = remap(worldspace.formId);
            worldspace.waterFormId = remap(worldspace.waterFormId);
            worldspace.parentWorldspaceFormId = remap(worldspace.parentWorldspaceFormId);
            worldspaceByFormId.insert_or_assign(worldspace.formId, std::move(worldspace));
        }
    }
    outIndex.mapMarkers.reserve(markerByReferenceFormId.size());
    for (auto& [unused, marker] : markerByReferenceFormId) {
        (void)unused;
        outIndex.mapMarkers.push_back(std::move(marker));
    }
    std::sort(
        outIndex.mapMarkers.begin(), outIndex.mapMarkers.end(),
        [](const FalloutMapMarkerRecord& a, const FalloutMapMarkerRecord& b) {
            return a.referenceFormId < b.referenceFormId;
        });
    outIndex.worldspaces.reserve(worldspaceByFormId.size());
    for (auto& [unused, worldspace] : worldspaceByFormId) {
        (void)unused;
        outIndex.worldspaces.push_back(std::move(worldspace));
    }
    return true;
}

// Rewrites every formID a cell carries from `pluginIndex`'s local mod-index
// space into the load order's global one.
//
// The list is exhaustive on purpose: a formID left un-remapped does not fail, it
// silently addresses a DIFFERENT record -- the base a reference places, the LTEX
// a terrain layer paints with, the door a teleport leads to. Missing one is the
// class of bug that renders as the wrong mesh in the right place.
void remapCellFormIds(const FalloutLoadOrder& order, std::size_t pluginIndex,
                      FalloutCellRecord& cell) {
    const auto remap = [&](std::uint32_t formId) {
        return formId == 0u ? 0u : order.remapFormId(pluginIndex, formId);
    };
    cell.formId = remap(cell.formId);
    cell.worldspaceFormId = remap(cell.worldspaceFormId);
    cell.locationFormId = remap(cell.locationFormId);
    cell.waterFormId = remap(cell.waterFormId);
    for (std::uint32_t& regionFormId : cell.regionFormIds) {
        regionFormId = remap(regionFormId);
    }
    for (FalloutPlacedReference& ref : cell.references) {
        ref.sourcePluginIndex = pluginIndex;
        ref.formId = remap(ref.formId);
        ref.baseFormId = remap(ref.baseFormId);
        ref.teleportTargetRefFormId = remap(ref.teleportTargetRefFormId);
        ref.enableParentFormId = remap(ref.enableParentFormId);
    }
    if (cell.land != nullptr) {
        cell.land->sourcePluginIndex = pluginIndex;
        cell.land->cellFormId = remap(cell.land->cellFormId);
        for (std::uint32_t& baseTexture : cell.land->quadrantBaseTextureFormId) {
            baseTexture = remap(baseTexture);
        }
        for (FalloutLandTextureLayer& layer : cell.land->textureLayers) {
            layer.textureFormId = remap(layer.textureFormId);
        }
    }
    for (FalloutNavMeshRecord& navMesh : cell.navMeshes) {
        navMesh.cellFormId = remap(navMesh.cellFormId);
    }
}

bool extractFalloutCellMerged(
    const FalloutCellIndex& index,
    const FalloutLoadOrder& order,
    const FalloutCellIndexEntry& entry,
    FalloutCellRecord& outCell,
    std::string& outError) {
    outCell = FalloutCellRecord{};
    outCell.formId = entry.cellFormId;
    outCell.editorId = entry.editorId;
    outCell.worldspaceFormId = entry.worldspaceFormId;
    outCell.locationFormId = entry.locationFormId;
    outCell.gridX = entry.gridX;
    outCell.gridZ = entry.gridZ;
    outCell.hasGridCoords = entry.hasGridCoords;
    outCell.isInterior = entry.isInterior;
    outCell.cellFlags = entry.cellFlags;
    outCell.regionFormIds = entry.regionFormIds;
    outCell.hasLighting = entry.hasLighting;
    for (int channel = 0; channel < 3; ++channel) {
        outCell.ambientColor[channel] = entry.ambientColor[channel];
        outCell.directionalColor[channel] = entry.directionalColor[channel];
        outCell.fogColor[channel] = entry.fogColor[channel];
    }
    outCell.fogNear = entry.fogNear;
    outCell.fogFar = entry.fogFar;
    outCell.hasWater = entry.hasWater;
    outCell.waterHeight = entry.waterHeight;
    outCell.waterFormId = entry.waterFormId;

    // References keyed by formID, remembering the order they were first seen so
    // the merged list is deterministic rather than hash-ordered. A later
    // plugin's version REPLACES an earlier one in place: that is what moving or
    // retexturing a placement looks like on disk.
    std::unordered_map<std::uint32_t, std::size_t> referenceSlotByFormId;

    for (const FalloutCellContribution& contribution : entry.contributions) {
        if ((contribution.childrenGroupSize == 0u && contribution.landRecordSize == 0u) ||
            contribution.pluginIndex >= index.pluginPaths.size()) {
            continue;
        }
        EsmReader reader;
        if (!reader.open(index.pluginPaths[contribution.pluginIndex])) {
            // A plugin that will not open costs its overrides, not the cell.
            continue;
        }
        FalloutCellIndexEntry single = entry;
        single.childrenGroupOffset = contribution.childrenGroupOffset;
        single.childrenGroupSize = contribution.childrenGroupSize;
        single.landRecordOffset = contribution.landRecordOffset;
        single.landRecordSize = contribution.landRecordSize;
        FalloutCellRecord part;
        std::string error;
        if (!extractFalloutCellAt(reader, single, part, error)) {
            outError = error;
            return false;
        }
        remapCellFormIds(order, contribution.pluginIndex, part);

        for (FalloutPlacedReference& ref : part.references) {
            const auto slot = referenceSlotByFormId.find(ref.formId);
            if (slot == referenceSlotByFormId.end()) {
                referenceSlotByFormId.emplace(ref.formId, outCell.references.size());
                outCell.references.push_back(std::move(ref));
            } else {
                outCell.references[slot->second] = std::move(ref);
            }
        }
        // Terrain and navmesh are whole-record overrides: a plugin either ships
        // a LAND for this cell or says nothing about it. Only replace when it
        // actually supplied one, or a patch that touches only references would
        // erase the terrain under them.
        if (part.land != nullptr) {
            outCell.land = std::move(part.land);
        }
        if (!part.navMeshes.empty()) {
            outCell.navMeshes = std::move(part.navMeshes);
        }
    }
    outCell.references.erase(
        std::remove_if(
            outCell.references.begin(), outCell.references.end(),
            [](const FalloutPlacedReference& reference) { return reference.isDeleted; }),
        outCell.references.end());
    return true;
}

// A TES3 cell is one record: its references are inline, and its terrain is a
// sibling LAND the index already located by grid.
bool extractMorrowindCellAt(
    EsmReader& reader,
    const FalloutCellIndexEntry& entry,
    FalloutCellRecord& outCell,
    std::string& outError) {
    EsmReader::Visitor visitor{};
    visitor.onRecord = [&](const EsmRecordView& record) {
        if (record.type == "CELL") {
            parseMorrowindCellRecord(record, outCell);
        } else if (record.type == "LAND") {
            parseMorrowindLandRecord(record, &outCell);
        }
    };
    if (entry.childrenGroupSize != 0u &&
        !reader.walkRange(entry.childrenGroupOffset,
                          entry.childrenGroupOffset + entry.childrenGroupSize, visitor)) {
        outError = reader.lastError();
        return false;
    }
    if (entry.landRecordSize != 0u &&
        !reader.walkRange(entry.landRecordOffset,
                          entry.landRecordOffset + entry.landRecordSize, visitor)) {
        outError = reader.lastError();
        return false;
    }
    return true;
}

bool initialReferenceEnabled(const FalloutCellIndex& index, std::uint32_t referenceFormId) {
    std::array<std::uint32_t, 64> visited{};
    std::size_t count = 0u;
    bool invert = false;
    while (count < visited.size()) {
        if (std::find(visited.begin(), visited.begin() + count, referenceFormId) !=
            visited.begin() + count) return false;
        visited[count++] = referenceFormId;
        const auto found = index.referenceEnableStates.find(referenceFormId);
        if (found == index.referenceEnableStates.end()) return !invert;
        const auto& state = found->second;
        if (state.deleted) return false;
        if (state.parent == 0u || !index.cellIndexByReferenceFormId.contains(state.parent)) {
            return (!state.disabled) != invert;
        }
        invert = invert != state.opposite;
        referenceFormId = state.parent;
    }
    return false;
}

bool extractFalloutLandscapeAt(EsmReader& reader, const FalloutCellIndexEntry& entry,
                              FalloutCellRecord& outCell, std::string& outError) {
    outCell = {};
    if (reader.pluginFormat() == EsmPluginFormat::kMorrowind) {
        // World maps currently use TES4+ cells; preserve the TES3 sibling path.
        return extractMorrowindCellAt(reader, entry, outCell, outError);
    }
    if (!entry.childrenGroupSize) return true;
    EsmReader::Visitor visitor;
    visitor.onRecordHeader = [](const EsmRecordHeaderView& record) { return record.type == "LAND"; };
    visitor.onRecord = [&](const EsmRecordView& record) { parseLandRecord(record, &outCell); };
    if (!reader.walkRange(entry.childrenGroupOffset, entry.childrenGroupOffset + entry.childrenGroupSize, visitor)) {
        outError = reader.lastError(); return false;
    }
    return true;
}

bool extractFalloutCellAt(
    EsmReader& reader,
    const FalloutCellIndexEntry& entry,
    FalloutCellRecord& outCell,
    std::string& outError) {
    outCell = FalloutCellRecord{};
    outCell.formId = entry.cellFormId;
    outCell.isInterior = entry.isInterior;
    outCell.cellFlags = entry.cellFlags;
    outCell.hasGridCoords = entry.hasGridCoords;
    if (reader.pluginFormat() == EsmPluginFormat::kMorrowind) {
        outCell.gridX = entry.gridX;
        outCell.gridZ = entry.gridZ;
        outCell.editorId = entry.editorId;
        outCell.worldspaceFormId = entry.worldspaceFormId;
        return extractMorrowindCellAt(reader, entry, outCell, outError);
    }
    outCell.gridX = entry.gridX;
    outCell.gridZ = entry.gridZ;
    outCell.worldspaceFormId = entry.worldspaceFormId;
    outCell.locationFormId = entry.locationFormId;
    outCell.hasLighting = entry.hasLighting;
    for (int channel = 0; channel < 3; ++channel) {
        outCell.ambientColor[channel] = entry.ambientColor[channel];
        outCell.directionalColor[channel] = entry.directionalColor[channel];
        outCell.fogColor[channel] = entry.fogColor[channel];
    }
    outCell.fogNear = entry.fogNear;
    outCell.fogFar = entry.fogFar;
    outCell.hasWater = entry.hasWater;
    outCell.waterHeight = entry.waterHeight;
    outCell.waterFormId = entry.waterFormId;

    if (entry.childrenGroupSize == 0u) {
        return true;  // a cell with no children group simply has no contents
    }

    EsmReader::Visitor visitor{};
    visitor.onRecord = [&](const EsmRecordView& record) {
        if (record.type == "REFR") {
            parseReferenceRecord(record, &outCell);
        } else if (record.type == "LAND") {
            parseLandRecord(record, &outCell);
        } else if (record.type == "NAVM") {
            parseNavMeshRecord(record, &outCell);
        }
    };

    if (!reader.walkRange(
            entry.childrenGroupOffset,
            entry.childrenGroupOffset + entry.childrenGroupSize,
            visitor)) {
        outError = reader.lastError();
        return false;
    }
    return true;
}

bool extractFalloutScene(const std::filesystem::path& esmPath, FalloutSceneData& outScene, std::string& outError) {
    return extractFalloutScene(esmPath, FalloutExtractFilter{}, outScene, outError);
}

bool extractFalloutScene(
    const std::filesystem::path& esmPath,
    const FalloutExtractFilter& filter,
    FalloutSceneData& outScene,
    std::string& outError
) {
    outScene = FalloutSceneData{};
    EsmReader reader;
    if (!reader.open(esmPath)) {
        outError = reader.lastError();
        return false;
    }
    if (reader.pluginFormat() == EsmPluginFormat::kMorrowind) {
        // Flat walk, and synthetic formIDs handed out in scan order. Sequential
        // rather than hashed on purpose: ~50k string ids through a 32-bit hash
        // carries a ~29% chance of at least one collision, and a collision here
        // places the wrong object rather than failing.
        std::uint32_t nextFormId = 0x01000000u;
        EsmReader::Visitor visitor{};
        visitor.onRecordHeader = [](const EsmRecordHeaderView& header) {
            return isMorrowindPlacedModelType(header.type) || header.type == "LTEX" ||
                   header.type == "STAT";
        };
        visitor.onRecord = [&](const EsmRecordView& record) {
            if (record.type == "LTEX") {
                parseMorrowindLandTextureRecord(record, outScene);
                return;
            }
            parseMorrowindStatRecord(record, record.type, outScene);
            if (record.type == "LIGH") {
                parseMorrowindLightRecord(record, outScene);
            }
            if (!outScene.statics.empty() && outScene.statics.back().formId == 0u) {
                outScene.statics.back().formId = nextFormId++;
            }
        };
        if (!reader.walk(visitor)) {
            outError = reader.lastError();
            return false;
        }
        // TES3 has no WRLD record at all: every exterior cell simply is the
        // outdoors. One is synthesized so callers can select a worldspace by
        // name, and it must match buildMorrowindCellIndex's -- a cell index and
        // a world table that disagree about the formID resolve to no cells.
        FalloutWorldspaceRecord vvardenfell{};
        vvardenfell.formId = 1u;
        vvardenfell.editorId = "Vvardenfell";
        outScene.worldspaces.push_back(std::move(vvardenfell));
        return true;
    }

    // TXST diffuse paths, resolved into landTextures after the walk since an
    // LTEX may be parsed before the TXST it names.
    auto& textureSetPaths = outScene.textureSets;

    std::vector<std::uint32_t> worldspaceStack;
    // Index (not formID) into outScene.cells, re-resolved to a pointer on
    // every lookup so it stays valid across the vector's own reallocations
    // as later cells are pushed — O(1) instead of a per-record linear scan.
    std::size_t currentCellIndex = 0;
    bool hasCurrentCell = false;
    // Whether the filter accepted the cell we are currently inside. When it
    // did not, that cell's LAND and REFR records are rejected from the header
    // callback and never decompressed or parsed at all.
    bool wantCurrentCellContents = true;

    auto findCurrentCell = [&]() -> FalloutCellRecord* {
        return hasCurrentCell ? &outScene.cells[currentCellIndex] : nullptr;
    };

    EsmReader::Visitor visitor{};
    // Runs for every record whether or not its contents are wanted, which is
    // what makes the door index affordable: a teleport's XTEL names the door
    // reference on the far side and nothing about which cell that is, so the
    // mapping has to cover references in cells this cook never parses. Reading
    // it from the header costs a hash insert per REFR instead of a full
    // subrecord walk.
    visitor.onRecordHeader = [&](const EsmRecordHeaderView& header) {
        if ((header.type == "REFR" || header.type == "ACRE" || header.type == "ACHR") &&
            hasCurrentCell) {
            outScene.cellIndexByReferenceFormId.emplace(header.formId, currentCellIndex);
        }
        if (filter.wantCellContents &&
            (header.type == "LAND" || header.type == "REFR" || header.type == "ACRE" ||
             header.type == "ACHR" || header.type == "NAVM")) {
            return wantCurrentCellContents;
        }
        return true;
    };
    visitor.onGroupEnter = [&](const EsmGroupView& group) {
        constexpr std::int32_t kTopLevelGroup = 0;
        constexpr std::int32_t kWorldChildrenGroup = 1;

        // A top-level group's label is the record type it contains. This
        // function extracts a narrow set, so every other top group — DIAL,
        // INFO, NAVM, SCPT, PACK, SOUN and the rest, which together are most of
        // the record count — can be seeked past without being read.
        // Unconditional rather than caller-controlled: parsing them would
        // produce nothing either way.
        //
        // THIS LIST IS A SECOND GATE, and forgetting it is silent. A record
        // type reaching the dispatch below still yields nothing unless its top
        // group is admitted here — REGN was added to the dispatch first and
        // parsed exactly zero records, because its group was seeked past before
        // any record header was ever read. Add types in both places.
        if (group.groupType == kTopLevelGroup && group.rawLabel.size() == 4u) {
            if (!isModelBearingBaseType(group.rawLabel) && group.rawLabel != "WRLD" &&
                group.rawLabel != "CELL" && group.rawLabel != "LTEX" &&
                group.rawLabel != "TXST" && group.rawLabel != "REGN" &&
                group.rawLabel != "SOUN" && group.rawLabel != "SNDR" &&
                group.rawLabel != "SOPM" && group.rawLabel != "WATR" && group.rawLabel != "GRAS") {
                return false;
            }
        }

        if (group.groupType == kWorldChildrenGroup && group.rawLabel.size() == 4u) {
            std::uint32_t formId = 0;
            std::memcpy(&formId, group.rawLabel.data(), 4u);
            if (filter.wantWorldspace && !filter.wantWorldspace(formId)) {
                // Refuse before pushing: onGroupExit still fires for a skipped
                // group, and it must not pop a worldspace we never pushed.
                return false;
            }
            worldspaceStack.push_back(formId);
        }
        return true;
    };
    visitor.onGroupExit = [&](const EsmGroupView& group) {
        constexpr std::int32_t kWorldChildrenGroup = 1;
        if (group.groupType != kWorldChildrenGroup || worldspaceStack.empty() || group.rawLabel.size() != 4u) {
            return;
        }
        // onGroupExit also fires for groups onGroupEnter refused, which were
        // never pushed. Pop only when the top actually is this group.
        std::uint32_t formId = 0;
        std::memcpy(&formId, group.rawLabel.data(), 4u);
        if (worldspaceStack.back() == formId) {
            worldspaceStack.pop_back();
        }
    };
    visitor.onRecord = [&](const EsmRecordView& record) {
        const std::uint32_t currentWorldspace = worldspaceStack.empty() ? 0u : worldspaceStack.back();
        if (isModelBearingBaseType(record.type)) {
            parseStatRecord(record, outScene);
            // Not an "else": a LIGH is both a (usually absent) model and a
            // light source, and both halves are wanted.
            if (record.type == "LIGH") {
                parseLightRecord(record, outScene);
            }
        } else if (record.type == "REGN") {
            parseRegionRecord(record, outScene);
        } else if (record.type == "SOUN") {
            parseSoundBaseRecord(record, outScene);
        } else if (record.type == "SNDR") {
            parseSoundDescriptorRecord(record, outScene);
        } else if (record.type == "SOPM") {
            parseSoundOutputModelRecord(record, outScene);
        } else if (record.type == "LTEX") {
            parseLandTextureRecord(record, outScene);
        } else if (record.type == "GRAS") {
            parseGrassRecord(record, outScene);
        } else if (record.type == "TXST") {
            parseTextureSetRecord(record, textureSetPaths, outScene.textureSetFlags);
        } else if (record.type == "WATR") {
            parseWaterRecord(record, outScene, reader.pluginFormat());
        } else if (record.type == "WRLD") {
            parseWorldspaceRecord(record, outScene);
        } else if (record.type == "CELL") {
            parseCellRecord(record, currentWorldspace, outScene);
            currentCellIndex = outScene.cells.size() - 1u;
            hasCurrentCell = true;
            wantCurrentCellContents =
                !filter.wantCellContents || filter.wantCellContents(outScene.cells[currentCellIndex]);
        } else if (record.type == "REFR") {
            parseReferenceRecord(record, findCurrentCell());
        } else if (record.type == "LAND") {
            parseLandRecord(record, findCurrentCell());
        } else if (record.type == "NAVM") {
            parseNavMeshRecord(record, findCurrentCell());
        }
    };

    if (!reader.walk(visitor)) {
        outError = reader.lastError();
        return false;
    }

    // Only fills a path that is still empty, so an Oblivion LTEX's own ICON is
    // not clobbered by a coincidental TXST match on formID 0.
    for (FalloutLandTextureRecord& landTexture : outScene.landTextures) {
        if (landTexture.deleted) {
            landTexture.texturePaths = {};
            landTexture.diffuseTexturePath.clear();
            continue;
        }
        if (!landTexture.diffuseTexturePath.empty()) {
            continue;
        }
        if (landTexture.textureSetFormId == 0u) continue;
        const auto it = textureSetPaths.find(landTexture.textureSetFormId);
        if (it != textureSetPaths.end()) {
            landTexture.texturePaths = it->second;
            landTexture.diffuseTexturePath = it->second[0];
        }
    }
    return true;
}

}  // namespace odai::importer::bethesda
