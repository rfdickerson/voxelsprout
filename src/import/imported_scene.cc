#include "import/imported_scene.h"
#include "import/dds.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

namespace odai::importer {

namespace {

constexpr std::uint32_t kImportedSceneMagic = 0x4E435356u;  // VSCN
// Current cooked format; the previous unchanged raw layout remains readable.
//
// Raw vertex and part layouts must stay compatible with the supported floor.
// Appended sections can use neutral defaults for older files. Changes to raw
// strides require an explicit migration or a raised minimum version, together
// with a cell-cache semantic version bump.
// v26 appends placed particle emitters after the alpha-authored byte. They are
// field-written (not raw-blitted) so the renderer-facing preset can evolve
// without inheriting a platform ABI.
// v29 resolves streamed door destinations and appends authored static
// collision triangles. Cell caches carrying the old cooked-scene-only door
// shape cannot be interpreted as the new one, so this is a real format bump.
// v30 attributes each authored collision triangle to its placed reference so
// runtime object state can suppress collision without mutating ImportedScene.
// v31 gives every placed instance an explicit source-reference identity and
// initial visibility. Initially-disabled quest objects remain in the cache and
// can be materialized by runtime state instead of disappearing at cook time.
// v32 assigns semantics to ImportedScenePackedDraw's reserved bytes for
// vegetation LOD. The raw stride is unchanged, but old caches cannot promise
// those bytes were initialized by every historical writer.
// v34 carries authored WATR appearance and layer texture indices on water patches.
constexpr std::uint32_t kImportedSceneVersion = 41u;
// v35 appends typed terrain normal bindings; v34 loads with neutral defaults.
constexpr std::uint32_t kMinSupportedImportedSceneVersion = 34u;
constexpr std::uint8_t kImportedSceneMaxTextureFormat =
    static_cast<std::uint8_t>(TextureFormat::BC6HSfloat);

// pageRanges are serialized as a raw array, so the layout must stay packed.
static_assert(sizeof(ImportedScenePageRange) == 36u);
// Both vertex structs are blitted to disk as raw arrays, so a size change
// silently reinterprets every existing file. With no legacy expansion paths
// left, these asserts are the ONLY thing standing between widening a struct and
// serving every cached cell at the wrong stride -- so widening one means
// bumping kImportedSceneVersion, kMinSupportedImportedSceneVersion and
// kCellBuildVersion together, and these numbers are what force the question.
static_assert(sizeof(ImportedScenePackedVertex) == 76u);
static_assert(sizeof(ImportedSceneVertex) == 80u);
static_assert(sizeof(ImportedScenePackedDraw) == 16u);

// Materials are NOT raw-blitted -- ImportedSceneMaterial holds a std::string --
// so they are written field by field. Both loaders must stay in step with this.
bool readString(std::istream& input, std::string& out);
void writeSceneMaterials(std::ostream& output, const std::vector<ImportedSceneMaterial>& materials);
void writeSceneDoors(std::ostream& output, const std::vector<ImportedSceneDoor>& doors);
bool readSceneDoors(std::istream& input, std::vector<ImportedSceneDoor>& out);
void writeSceneCollision(
    std::ostream& output, const std::vector<ImportedSceneCollisionTriangle>& triangles);
bool readSceneCollision(
    std::istream& input, std::vector<ImportedSceneCollisionTriangle>& out);
void writeSceneParticleEmitters(
    std::ostream& output, const std::vector<ImportedSceneParticleEmitter>& emitters);
bool readSceneParticleEmitters(
    std::istream& input, std::vector<ImportedSceneParticleEmitter>& out, std::uint32_t version);
void writeSceneRigidAnimations(
    std::ostream& output, const std::vector<ImportedSceneRigidAnimation>& animations);
bool readSceneRigidAnimations(
    std::istream& input, std::vector<ImportedSceneRigidAnimation>& out);
bool readSceneMaterials(std::istream& input, std::vector<ImportedSceneMaterial>& out);

std::string g_lastImportedSceneError;

void setLastImportedSceneError(std::string message) {
    g_lastImportedSceneError = std::move(message);
}

struct DebugBounds {
    std::array<float, 3> min{
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max()
    };
    std::array<float, 3> max{
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest()
    };
    bool valid = false;
};

[[maybe_unused]] void expandBounds(DebugBounds& bounds, const std::array<float, 3>& point) {
    bounds.valid = true;
    for (int axis = 0; axis < 3; ++axis) {
        bounds.min[axis] = std::min(bounds.min[axis], point[axis]);
        bounds.max[axis] = std::max(bounds.max[axis], point[axis]);
    }
}

struct PackedRenderColor {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
};

PackedRenderColor packedRenderColorFromHash(std::string_view key) {
    std::uint32_t hash = 2166136261u;
    for (const char ch : key) {
        hash ^= static_cast<std::uint8_t>(ch);
        hash *= 16777619u;
    }
    PackedRenderColor color{};
    color.r = 0.30f + (static_cast<float>((hash >> 0) & 0xffu) / 255.0f) * 0.55f;
    color.g = 0.28f + (static_cast<float>((hash >> 8) & 0xffu) / 255.0f) * 0.52f;
    color.b = 0.25f + (static_cast<float>((hash >> 16) & 0xffu) / 255.0f) * 0.50f;
    return color;
}

PackedRenderColor packedTerrainColor(float height) {
    PackedRenderColor color{};
    const float normalized = std::clamp((height + 256.0f) / 1024.0f, 0.0f, 1.0f);
    color.r = 0.22f + (normalized * 0.32f);
    color.g = 0.24f + (normalized * 0.34f);
    color.b = 0.18f + (normalized * 0.14f);
    return color;
}


// Decodes the 8-byte BC3/BC5-style alpha block palette and folds each texel's
// alpha into the transparent/visible presence flags.
// Verdict for the bimodality test below: a cutout mask is mostly fully
// transparent or fully opaque, with few texels in between. A specular mask --
// which is what Bethesda puts in the diffuse alpha of ordinary building
// surfaces -- sits in the middle and is nearly all "in between".
struct AlphaBandCounts {
    std::size_t low = 0;   // < 32, effectively transparent
    std::size_t mid = 0;   // the rest
    std::size_t high = 0;  // > 224, effectively opaque

    void add(std::uint8_t alpha) {
        if (alpha < 32u) {
            ++low;
        } else if (alpha > 224u) {
            ++high;
        } else {
            ++mid;
        }
    }

    // A cutout needs BOTH a real transparent region and a mid band small
    // enough to be just the antialiased rim between the two.
    //
    // The old test was "any texel below 250 and any above 8", which a flat
    // 0.5 alpha satisfies trivially -- and that is exactly the value a
    // specular mask holds. Every ordinary wall and roof therefore had alpha
    // test forced on at the default 0.5 threshold, and tore into ragged holes
    // wherever the mask crossed it. That is the "missing parts of the
    // building" symptom, and it is this heuristic, not the shader.
    [[nodiscard]] bool looksLikeCutout() const {
        const std::size_t total = low + mid + high;
        if (total == 0u) {
            return false;
        }
        constexpr double kMinTransparentFraction = 0.01;  // at least 1% cut away
        constexpr double kMaxMidFraction = 0.20;          // rim, not a gradient
        const double lowFraction = static_cast<double>(low) / static_cast<double>(total);
        const double midFraction = static_cast<double>(mid) / static_cast<double>(total);
        return lowFraction >= kMinTransparentFraction && midFraction <= kMaxMidFraction;
    }
};

// Folds one BC1 block's 16 texels into the transparent/opaque bands.
//
// BC1 alpha is one bit and it is a SIDE EFFECT OF THE ENCODING MODE, not an
// authored channel: a block signals 3-colour mode with color0 <= color1, and
// index 3 in that mode is transparent black. Encoders choose that mode whenever
// a block needs only three colours, and Fallout's encoder emits index-3 texels
// for near-black pixels in textures that are entirely opaque.
//
// So "this block has a transparent texel" says almost nothing on its own, and
// the counts are what matter. See the caller.
void bc1BlockBands(const std::uint8_t* block, AlphaBandCounts& bands) {
    const std::uint16_t color0 = static_cast<std::uint16_t>(block[0] | (block[1] << 8));
    const std::uint16_t color1 = static_cast<std::uint16_t>(block[2] | (block[3] << 8));
    const bool punchThrough = color0 <= color1;
    for (int byteIndex = 4; byteIndex < 8; ++byteIndex) {
        std::uint8_t bits = block[byteIndex];
        for (int texel = 0; texel < 4; ++texel) {
            const bool transparent = punchThrough && ((bits & 0x3u) == 0x3u);
            // One bit of alpha: there is no mid band to land in.
            bands.add(transparent ? 0u : 255u);
            bits >>= 2;
        }
    }
}

void bc3AlphaBlockBands(const std::uint8_t* block, AlphaBandCounts& bands) {
    const std::uint8_t alpha0 = block[0];
    const std::uint8_t alpha1 = block[1];
    std::uint8_t palette[8] = {alpha0, alpha1};
    if (alpha0 > alpha1) {
        for (int step = 1; step <= 6; ++step) {
            palette[1 + step] = static_cast<std::uint8_t>(((7 - step) * alpha0 + step * alpha1) / 7);
        }
    } else {
        for (int step = 1; step <= 4; ++step) {
            palette[1 + step] = static_cast<std::uint8_t>(((5 - step) * alpha0 + step * alpha1) / 5);
        }
        palette[6] = 0u;
        palette[7] = 255u;
    }
    std::uint64_t indexBits = 0;
    for (int byteIndex = 0; byteIndex < 6; ++byteIndex) {
        indexBits |= static_cast<std::uint64_t>(block[2 + byteIndex]) << (8 * byteIndex);
    }
    for (int texel = 0; texel < 16; ++texel) {
        bands.add(palette[(indexBits >> (3 * texel)) & 0x7u]);
    }
}

// Fills `bands` with the texture's alpha histogram. False means the format
// carries no readable colour alpha (BC4/BC5) or the blob is short -- callers
// must then fall back to whatever the source authored rather than guess.
//
// Split out of textureUsesAlphaCutout so demoteFalseAlphaBlendFlags can ask a
// different question of the same histogram instead of re-deriving it.
bool collectTextureAlphaBands(const ImportedSceneTexture& texture, AlphaBandCounts& bands) {
    if (texture.width == 0u || texture.height == 0u) {
        return false;
    }
    const std::size_t baseBlockCount =
        (static_cast<std::size_t>(texture.width) + 3u) / 4u *
        ((static_cast<std::size_t>(texture.height) + 3u) / 4u);
    switch (texture.format) {
        case TextureFormat::RGBA8:
        case TextureFormat::RGBA8Srgb: {
            const std::size_t basePixelCount = static_cast<std::size_t>(texture.width) * texture.height;
            const std::size_t baseByteCount = basePixelCount * 4u;
            if (texture.rgba8.size() < baseByteCount) {
                return false;
            }
            for (std::size_t pixelIndex = 0; pixelIndex < basePixelCount; ++pixelIndex) {
                bands.add(texture.rgba8[(pixelIndex * 4u) + 3u]);
            }
            return true;
        }
        case TextureFormat::BC1:
        case TextureFormat::BC1Linear: {
            if (texture.rgba8.size() < baseBlockCount * 8u) {
                return false;
            }
            // This used to return true on the FIRST block holding a
            // transparent texel, which is the same indefensible "any texel"
            // test the bimodal rewrite removed from the other formats -- BC1
            // was simply missed. Because BC1's transparency is an artifact of
            // the block encoding mode, a handful of dark blocks in an opaque
            // wall texture were enough to classify the whole thing as a cutout,
            // and every one of those texels was then discarded. That is the
            // ragged holes in Goodsprings' buildings: they cluster in the dark
            // regions because that is where the encoder chose 3-colour mode.
            for (std::size_t blockIndex = 0; blockIndex < baseBlockCount; ++blockIndex) {
                bc1BlockBands(texture.rgba8.data() + (blockIndex * 8u), bands);
            }
            return true;
        }
        case TextureFormat::BC2: {
            // BC2 stores 16 explicit 4-bit alpha values in the first 8 bytes
            // of each 16-byte block, so this needs no decode at all.
            if (texture.rgba8.size() < baseBlockCount * 16u) {
                return false;
            }
            for (std::size_t blockIndex = 0; blockIndex < baseBlockCount; ++blockIndex) {
                const std::uint8_t* alphaBytes = texture.rgba8.data() + (blockIndex * 16u);
                for (std::size_t byteIndex = 0; byteIndex < 8u; ++byteIndex) {
                    const std::uint8_t packed = alphaBytes[byteIndex];
                    for (const std::uint8_t nibble : {static_cast<std::uint8_t>(packed & 0x0Fu),
                                                      static_cast<std::uint8_t>(packed >> 4u)}) {
                        // 4-bit alpha widened to 8 so one band test serves
                        // every format.
                        bands.add(static_cast<std::uint8_t>(nibble * 17u));
                    }
                }
            }
            return true;
        }
        case TextureFormat::BC3: {
            if (texture.rgba8.size() < baseBlockCount * 16u) {
                return false;
            }
            for (std::size_t blockIndex = 0; blockIndex < baseBlockCount; ++blockIndex) {
                bc3AlphaBlockBands(texture.rgba8.data() + (blockIndex * 16u), bands);
            }
            return true;
        }
        // BC4/BC5 carry no color alpha; BC7 alpha needs a full per-mode decode,
        // so a BC7 cook that wants cutout must set the part flag explicitly.
        default:
            return false;
    }
}

bool textureUsesAlphaCutout(const ImportedSceneTexture& texture) {
    AlphaBandCounts bands;
    return collectTextureAlphaBands(texture, bands) && bands.looksLikeCutout();
}

std::vector<bool> buildTextureAlphaCutoutMask(const std::vector<ImportedSceneTexture>& textures) {
    std::vector<bool> mask(textures.size(), false);
    for (std::size_t textureIndex = 0; textureIndex < textures.size(); ++textureIndex) {
        mask[textureIndex] = textureUsesAlphaCutout(textures[textureIndex]);
    }
    return mask;
}

bool textureIndexUsesAlphaCutout(const std::vector<bool>& mask, std::uint32_t textureIndex) {
    return textureIndex < mask.size() && mask[textureIndex];
}

// Infers alpha test from texture CONTENT, for importers that do not tell us.
// It is a guess, and a deliberately eager one: any texture holding both a
// transparent and a visible texel counts.
//
// It must not fire on a surface whose source format stated its own blend mode.
// A blended surface's alpha is a coverage ramp, not a cutout mask, and running
// it through a 0.5 discard throws away exactly the part that was supposed to
// blend -- glass at a flat alpha of 0.3 discards entirely and disappears, and a
// dust sheet keeps only its opaque half with a hard edge where the gradient
// was. On Fallout's Goodsprings this hit 554 of 557 blended draws, so the
// blended pass had almost nothing left to draw by the time it ran.
//
// So alphaBlend vetoes the guess. It does NOT veto alphaTest set by the
// importer itself: NiAlphaProperty can legitimately set both bits, and that
// surface still wants its own threshold applied.
// The other direction: a surface the SOURCE marked alpha-blended whose texture
// holds no gradient to blend. Only ever demotes, never promotes.
//
// Fallout ships stray NiAlphaProperties. Goodsprings' water tank
// (nv_watertank.nif) is three shapes, and two of them -- the tank body and the
// concrete pad it stands on -- are authored blend=1/test=0 while their textures
// are 97% fully opaque. Drawn through the blended pipeline that reads as a
// faintly see-through tank, and worse than the look: the blended pass writes no
// depth and is skipped by the shadow and normal-depth passes, so the tank also
// casts no shadow and contributes nothing to AO.
//
// Three-way on the same alpha histogram the cutout classifier already builds:
//
//   no transparent texels at all  -> the blend is a no-op, make it OPAQUE
//   bimodal (transparent + opaque, thin rim) -> it is a cutout, make it TESTED
//   anything with a real mid-range gradient  -> genuine transparency, keep it
//
// The last branch is what keeps glass and dust sheets working, and it is why
// this is safe where the old content guess was not: that one FORCED alpha test
// onto opaque geometry sharing a cutout's texture (554 of 557 blended draws on
// this same map). This only ever takes work away from the blended pass, and a
// flat-alpha pane -- low=0, mid=100% -- matches neither demotion branch.
enum class BlendDemotion { Keep, ToAlphaTest, ToOpaque };

BlendDemotion classifyAuthoredBlend(const ImportedSceneTexture& texture) {
    AlphaBandCounts bands;
    if (!collectTextureAlphaBands(texture, bands)) {
        return BlendDemotion::Keep;  // format we cannot read -- trust the author
    }
    const std::size_t total = bands.low + bands.mid + bands.high;
    if (total == 0u) {
        return BlendDemotion::Keep;
    }
    const double lowFraction = static_cast<double>(bands.low) / static_cast<double>(total);
    const double midFraction = static_cast<double>(bands.mid) / static_cast<double>(total);
    // Nothing meaningfully transparent and no gradient: blending this composites
    // the surface over the background at ~1.0 and is pure cost.
    if (lowFraction < 0.001 && midFraction < 0.02) {
        return BlendDemotion::ToOpaque;
    }
    if (bands.looksLikeCutout()) {
        return BlendDemotion::ToAlphaTest;
    }
    return BlendDemotion::Keep;
}

void demoteFalseAlphaBlendFlags(ImportedScene& scene) {
    // Only for importers that state the mode per shape. Where the mode was
    // itself inferred there is nothing authored to disagree with.
    if (!scene.alphaFlagsAuthored || scene.textures.empty()) {
        return;
    }
    std::vector<BlendDemotion> perTexture(scene.textures.size(), BlendDemotion::Keep);
    for (std::size_t i = 0; i < scene.textures.size(); ++i) {
        perTexture[i] = classifyAuthoredBlend(scene.textures[i]);
    }
    // Texture alpha alone cannot classify vertex fades or effect palettes.
    // Their opacity is authored outside the diffuse image. Preserve the blend
    // for every use of that texture to keep shared/provoking vertices consistent.
    for (const auto& mesh : scene.meshes) {
        for (const auto& part : mesh.parts) {
            if (!part.alphaBlend || part.textureIndex >= perTexture.size()) continue;
            const auto end = std::min(mesh.indices.size(),
                std::size_t(part.firstIndex) + part.indexCount);
            for (std::size_t i = part.firstIndex; i < end; ++i) {
                if (mesh.indices[i] >= mesh.vertices.size()) continue;
                const auto& vertex = mesh.vertices[mesh.indices[i]];
                if (vertex.colorAlpha < 0.999f ||
                    vertex.layerTextureIndex[2] != kImportedSceneNoTerrainLayer) {
                    perTexture[part.textureIndex] = BlendDemotion::Keep;
                    break;
                }
            }
        }
    }
    for (const auto& vertex : scene.packedVertices) {
        if (vertex.textureIndex < perTexture.size() &&
            (vertex.flags & kImportedSceneMaterialFlagAlphaBlend) != 0u &&
            (vertex.colorAlpha < 0.999f ||
             vertex.layerTextureIndex[2] != kImportedSceneNoTerrainLayer)) {
            perTexture[vertex.textureIndex] = BlendDemotion::Keep;
        }
    }
    const auto verdictFor = [&](std::uint32_t textureIndex) {
        return textureIndex < perTexture.size() ? perTexture[textureIndex] : BlendDemotion::Keep;
    };
    for (ImportedSceneMesh& mesh : scene.meshes) {
        // Terrain continuation coverage comes from LAND layer opacities,
        // independently of the diffuse image's alpha.
        if (mesh.name == "terrain") continue;
        for (ImportedSceneMeshPart& part : mesh.parts) {
            if (!part.alphaBlend) {
                continue;
            }
            switch (verdictFor(part.textureIndex)) {
                case BlendDemotion::ToOpaque:
                    part.alphaBlend = false;
                    break;
                case BlendDemotion::ToAlphaTest:
                    part.alphaBlend = false;
                    part.alphaTest = true;
                    break;
                case BlendDemotion::Keep:
                    break;
            }
        }
    }
    // Runs on load as well as on build, so a cell coming back from the disk
    // cache is corrected the same way -- the flags are packed into the vertex
    // there, which is the only copy that survives.
    for (ImportedScenePackedVertex& vertex : scene.packedVertices) {
        if ((vertex.flags & kImportedSceneMaterialFlagTerrainSlopeBlend) != 0u) continue;
        if ((vertex.flags & kImportedSceneMaterialFlagAlphaBlend) == 0u) {
            continue;
        }
        switch (verdictFor(vertex.textureIndex)) {
            case BlendDemotion::ToOpaque:
                vertex.flags &= ~kImportedSceneMaterialFlagAlphaBlend;
                break;
            case BlendDemotion::ToAlphaTest:
                vertex.flags &= ~kImportedSceneMaterialFlagAlphaBlend;
                vertex.flags |= kImportedSceneMaterialFlagAlphaTest;
                break;
            case BlendDemotion::Keep:
                break;
        }
    }
}

void applyTextureAlphaCutoutFlags(ImportedScene& scene) {
    // A scene whose importer authored the alpha mode per shape (FNV NIFs)
    // never gets the content guess: a texture can be a real cutout for one
    // shape and plain opaque decoration for another, and only the source
    // format knows which is which. Overriding it here forced alpha test onto
    // authored-opaque geometry that shared a cutout's texture -- see the
    // field's comment in imported_scene.h.
    if (scene.alphaFlagsAuthored) {
        return;
    }
    const std::vector<bool> textureAlphaCutoutMask = buildTextureAlphaCutoutMask(scene.textures);
    for (ImportedSceneMesh& mesh : scene.meshes) {
        for (ImportedSceneMeshPart& part : mesh.parts) {
            if (!part.alphaBlend &&
                textureIndexUsesAlphaCutout(textureAlphaCutoutMask, part.textureIndex)) {
                part.alphaTest = true;
            }
        }
    }
    // Runs on load as well as on build, so a cell coming back from the disk
    // cache has to be filtered the same way -- the flag is already packed into
    // the vertex there, which is what makes the veto checkable at all.
    for (ImportedScenePackedVertex& vertex : scene.packedVertices) {
        if ((vertex.flags & kImportedSceneMaterialFlagAlphaBlend) != 0u) {
            continue;
        }
        if (textureIndexUsesAlphaCutout(textureAlphaCutoutMask, vertex.textureIndex)) {
            vertex.flags |= kImportedSceneMaterialFlagAlphaTest;
        }
    }
}

bool readExact(std::istream& input, void* dst, std::size_t size) {
    input.read(static_cast<char*>(dst), static_cast<std::streamsize>(size));
    return input.good();
}

bool skipExact(std::istream& input, std::size_t size) {
    input.seekg(static_cast<std::streamoff>(size), std::ios::cur);
    return input.good();
}

template <typename T>
bool readValue(std::istream& input, T& out) {
    static_assert(std::is_trivially_copyable_v<T>);
    return readExact(input, &out, sizeof(T));
}

template <typename T>
void writeValue(std::ostream& output, const T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    output.write(reinterpret_cast<const char*>(&value), static_cast<std::streamsize>(sizeof(T)));
}

void writeString(std::ostream& output, const std::string& value) {
    const std::uint32_t size = static_cast<std::uint32_t>(value.size());
    writeValue(output, size);
    if (!value.empty()) {
        output.write(value.data(), static_cast<std::streamsize>(value.size()));
    }
}

void writeSceneMaterials(std::ostream& output,
                         const std::vector<ImportedSceneMaterial>& materials) {
    writeValue(output, static_cast<std::uint32_t>(materials.size()));
    for (const ImportedSceneMaterial& m : materials) {
        writeString(output, m.name);
        writeValue(output, m.baseColorTint[0]);
        writeValue(output, m.baseColorTint[1]);
        writeValue(output, m.baseColorTint[2]);
        writeValue(output, m.metallic);
        writeValue(output, m.roughness);
        writeValue(output, m.emissive[0]);
        writeValue(output, m.emissive[1]);
        writeValue(output, m.emissive[2]);
        writeValue(output, m.emissiveStrength);
    }
}

bool readSceneMaterials(std::istream& input, std::vector<ImportedSceneMaterial>& out) {
    std::uint32_t count = 0;
    if (!readValue(input, count)) {
        return false;
    }
    if (count > kImportedSceneMaterialTableCapacity) {
        // Refuse rather than truncate: the vertex indices in this same file
        // reference these slots, so silently dropping entries would repaint
        // whatever geometry pointed past the cut.
        setLastImportedSceneError("Material table has " + std::to_string(count) +
                                  " entries, more than the " +
                                  std::to_string(kImportedSceneMaterialTableCapacity) +
                                  "-slot capacity");
        return false;
    }
    out.resize(count);
    for (ImportedSceneMaterial& m : out) {
        if (!readString(input, m.name) || !readValue(input, m.baseColorTint[0]) ||
            !readValue(input, m.baseColorTint[1]) || !readValue(input, m.baseColorTint[2]) ||
            !readValue(input, m.metallic) || !readValue(input, m.roughness) ||
            !readValue(input, m.emissive[0]) || !readValue(input, m.emissive[1]) ||
            !readValue(input, m.emissive[2]) || !readValue(input, m.emissiveStrength)) {
            return false;
        }
    }
    // Slot 0 is the reserved sentinel; a file claiming otherwise is malformed.
    // Normalise rather than reject -- the geometry is still good, and every
    // consumer already treats index 0 as "no library material".
    if (!out.empty() && !out[0].name.empty()) {
        out[0] = ImportedSceneMaterial{};
    }
    return true;
}

// Doors are written field by field, not blitted: ImportedSceneDoor holds a
// std::string. Same treatment materials already get.
void writeSceneDoors(std::ostream& output, const std::vector<ImportedSceneDoor>& doors) {
    writeValue(output, static_cast<std::uint32_t>(doors.size()));
    for (const ImportedSceneDoor& door : doors) {
        output.write(reinterpret_cast<const char*>(door.position), sizeof(door.position));
        output.write(reinterpret_cast<const char*>(door.arrivalPosition), sizeof(door.arrivalPosition));
        writeValue(output, door.arrivalYawDegrees);
        writeString(output, door.targetCellEditorId);
        writeValue(output, door.sourceReferenceFormId);
        writeValue(output, door.targetCellFormId);
        writeValue(output, door.targetWorldspaceFormId);
        writeString(output, door.targetWorldspaceEditorId);
        writeValue(output, static_cast<std::uint8_t>(door.targetKind));
        writeValue(output, static_cast<std::uint8_t>(door.locked ? 1u : 0u));
        writeValue(output, door.lockLevel);
    }
}

bool readSceneDoors(std::istream& input, std::vector<ImportedSceneDoor>& out) {
    std::uint32_t count = 0;
    if (!readValue(input, count)) {
        return false;
    }
    out.resize(count);
    for (ImportedSceneDoor& door : out) {
        if (!readExact(input, door.position, sizeof(door.position)) ||
            !readExact(input, door.arrivalPosition, sizeof(door.arrivalPosition)) ||
            !readValue(input, door.arrivalYawDegrees) ||
            !readString(input, door.targetCellEditorId) ||
            !readValue(input, door.sourceReferenceFormId) ||
            !readValue(input, door.targetCellFormId) ||
            !readValue(input, door.targetWorldspaceFormId) ||
            !readString(input, door.targetWorldspaceEditorId)) {
            return false;
        }
        std::uint8_t kind = 0u;
        std::uint8_t locked = 0u;
        if (!readValue(input, kind) ||
            kind > static_cast<std::uint8_t>(ImportedSceneDoorTargetKind::Exterior) ||
            !readValue(input, locked) || !readValue(input, door.lockLevel)) {
            return false;
        }
        door.targetKind = static_cast<ImportedSceneDoorTargetKind>(kind);
        door.locked = locked != 0u;
    }
    return true;
}

void writeSceneCollision(
    std::ostream& output, const std::vector<ImportedSceneCollisionTriangle>& triangles) {
    writeValue(output, static_cast<std::uint32_t>(triangles.size()));
    for (const ImportedSceneCollisionTriangle& triangle : triangles) {
        output.write(
            reinterpret_cast<const char*>(triangle.vertices), sizeof(triangle.vertices));
        writeValue(output, triangle.sourceReferenceFormId);
    }
}

bool readSceneCollision(
    std::istream& input, std::vector<ImportedSceneCollisionTriangle>& out) {
    std::uint32_t count = 0u;
    if (!readValue(input, count) || count > 100000000u) {
        return false;
    }
    out.resize(count);
    for (ImportedSceneCollisionTriangle& triangle : out) {
        if (!readExact(input, triangle.vertices, sizeof(triangle.vertices)) ||
            !readValue(input, triangle.sourceReferenceFormId)) {
            return false;
        }
    }
    return true;
}

void writeSceneParticleEmitters(
    std::ostream& output, const std::vector<ImportedSceneParticleEmitter>& emitters) {
    writeValue(output, static_cast<std::uint32_t>(emitters.size()));
    for (const ImportedSceneParticleEmitter& emitter : emitters) {
        writeString(output, emitter.sourceId);
        writeValue(output, static_cast<std::uint32_t>(emitter.effect));
        output.write(reinterpret_cast<const char*>(emitter.position), sizeof(emitter.position));
        output.write(reinterpret_cast<const char*>(emitter.color), sizeof(emitter.color));
        writeValue(output, emitter.intensity);
        writeValue(output, emitter.spawnRadius);
        writeValue(output, emitter.particleLifetime);
        writeValue(output, emitter.upwardSpeed);
        writeValue(output, emitter.particleSize);
        writeValue(output, emitter.particleCount);
        writeValue(output, emitter.seed);
        writeValue(output, emitter.textureIndex);
        for(float v:emitter.mistTransform) writeValue(output,v);
        const auto bytes=emitter.mist ? bethesda::encodeNifMist(*emitter.mist) : std::vector<std::uint8_t>{};
        writeValue(output,std::uint32_t(bytes.size()));
        output.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
    }
}

bool readSceneParticleEmitters(
    std::istream& input, std::vector<ImportedSceneParticleEmitter>& out, std::uint32_t version) {
    std::uint32_t count = 0;
    if (!readValue(input, count) || count > 65536u) {
        return false;
    }
    out.resize(count);
    for (ImportedSceneParticleEmitter& emitter : out) {
        std::uint32_t effect = 0u;
        if (!readString(input, emitter.sourceId) || !readValue(input, effect) ||
            (effect != 1u && (version < 38 || effect != 2u)) ||
            !readExact(input, emitter.position, sizeof(emitter.position)) ||
            !readExact(input, emitter.color, sizeof(emitter.color)) ||
            !readValue(input, emitter.intensity) ||
            !readValue(input, emitter.spawnRadius) ||
            !readValue(input, emitter.particleLifetime) ||
            !readValue(input, emitter.upwardSpeed) ||
            !readValue(input, emitter.particleSize) ||
            !readValue(input, emitter.particleCount) ||
            !readValue(input, emitter.seed)) {
            return false;
        }
        if(version>=38) {
            std::uint32_t count=0;
            if(!readValue(input,emitter.textureIndex)||!readExact(input,emitter.mistTransform.data(),48)||
               !readValue(input,count)||count>1024*1024) return false;
            std::vector<std::uint8_t> bytes(count);
            if(!readExact(input,bytes.data(),bytes.size())) return false;
            if(count) {emitter.mist.emplace();if(!bethesda::decodeNifMist(bytes,*emitter.mist))return false;}
            if((effect==2)!=emitter.mist.has_value())return false;
        }
        emitter.effect = static_cast<ImportedParticleEffect>(effect);
    }
    return true;
}

void writeSceneRigidAnimations(
    std::ostream& output, const std::vector<ImportedSceneRigidAnimation>& animations) {
    writeValue(output, static_cast<std::uint32_t>(animations.size()));
    for (const ImportedSceneRigidAnimation& animation : animations) {
        writeString(output, animation.nodeName);
        writeValue(output, animation.duration);
        writeValue(output, animation.cycleType);
        output.write(
            reinterpret_cast<const char*>(animation.parentTransform),
            sizeof(animation.parentTransform));
        output.write(
            reinterpret_cast<const char*>(animation.bindTransform),
            sizeof(animation.bindTransform));
        writeValue(output, static_cast<std::uint32_t>(animation.translationKeys.size()));
        writeValue(output, static_cast<std::uint32_t>(animation.rotationKeys.size()));
        writeValue(output, static_cast<std::uint32_t>(animation.scaleKeys.size()));
        if (!animation.translationKeys.empty()) {
            output.write(
                reinterpret_cast<const char*>(animation.translationKeys.data()),
                static_cast<std::streamsize>(
                    animation.translationKeys.size() * sizeof(ImportedSceneVectorKey)));
        }
        if (!animation.rotationKeys.empty()) {
            output.write(
                reinterpret_cast<const char*>(animation.rotationKeys.data()),
                static_cast<std::streamsize>(
                    animation.rotationKeys.size() * sizeof(ImportedSceneQuaternionKey)));
        }
        if (!animation.scaleKeys.empty()) {
            output.write(
                reinterpret_cast<const char*>(animation.scaleKeys.data()),
                static_cast<std::streamsize>(
                    animation.scaleKeys.size() * sizeof(ImportedSceneVectorKey)));
        }
    }
}

bool readSceneRigidAnimations(
    std::istream& input, std::vector<ImportedSceneRigidAnimation>& out) {
    std::uint32_t count = 0u;
    if (!readValue(input, count) || count > 65536u) {
        return false;
    }
    out.resize(count);
    for (ImportedSceneRigidAnimation& animation : out) {
        std::uint32_t translationCount = 0u;
        std::uint32_t rotationCount = 0u;
        std::uint32_t scaleCount = 0u;
        if (!readString(input, animation.nodeName) ||
            !readValue(input, animation.duration) ||
            !readValue(input, animation.cycleType) ||
            !readExact(input, animation.parentTransform, sizeof(animation.parentTransform)) ||
            !readExact(input, animation.bindTransform, sizeof(animation.bindTransform)) ||
            !readValue(input, translationCount) ||
            !readValue(input, rotationCount) ||
            !readValue(input, scaleCount) || translationCount > 100000u ||
            rotationCount > 100000u || scaleCount > 100000u) {
            return false;
        }
        animation.translationKeys.resize(translationCount);
        animation.rotationKeys.resize(rotationCount);
        animation.scaleKeys.resize(scaleCount);
        if ((translationCount != 0u &&
             !readExact(
                 input, animation.translationKeys.data(),
                 animation.translationKeys.size() * sizeof(ImportedSceneVectorKey))) ||
            (rotationCount != 0u &&
             !readExact(
                 input, animation.rotationKeys.data(),
                 animation.rotationKeys.size() * sizeof(ImportedSceneQuaternionKey))) ||
            (scaleCount != 0u &&
             !readExact(
                 input, animation.scaleKeys.data(),
                 animation.scaleKeys.size() * sizeof(ImportedSceneVectorKey)))) {
            return false;
        }
    }
    return true;
}

bool readString(std::istream& input, std::string& out) {
    std::uint32_t size = 0;
    if (!readValue(input, size)) {
        return false;
    }
    out.resize(size);
    return size == 0 || readExact(input, out.data(), size);
}

// A count read out of a scene file is UNTRUSTED. A cache file truncated by a
// killed process or a full disk still parses a valid header, and every count
// after the truncation point is then whatever bytes happened to be on disk --
// which is how a 15 MB cached cell came to claim 608,890,047 vertices and kill
// the streaming worker with std::bad_alloc instead of simply rebuilding.
//
// Bounding by the bytes the stream can still supply, BEFORE allocating, turns
// that into a clean parse failure that the caller already handles. The element
// size passed is the SMALLEST the on-disk record can be across every supported
// version, so the check never rejects a file it should accept.
[[nodiscard]] bool countFitsInStream(
    std::istream& input, std::uint32_t count, std::size_t minBytesPerElement) {
    if (count == 0u) {
        return true;
    }
    const std::streampos here = input.tellg();
    if (here < 0) {
        return true;  // not seekable; nothing to check against
    }
    input.seekg(0, std::ios::end);
    const std::streampos end = input.tellg();
    input.seekg(here, std::ios::beg);
    if (!input || end < here) {
        return false;
    }
    const auto remaining = static_cast<std::uintmax_t>(end - here);
    return (static_cast<std::uintmax_t>(count) * minBytesPerElement) <= remaining;
}

// Both vertex arrays are plain blits now that the supported range is a single
// version. See kMinSupportedImportedSceneVersion for why the expansion paths
// are gone; the static_asserts on the struct sizes are what keep this honest.
bool readMeshVertexArray(std::istream& input, std::vector<ImportedSceneVertex>& out) {
    if (out.empty()) {
        return true;
    }
    return readExact(input, out.data(), out.size() * sizeof(ImportedSceneVertex));
}


bool readPackedDrawArray(std::istream& input, std::vector<ImportedScenePackedDraw>& out) {
    if (out.empty()) {
        return true;
    }
    return readExact(input, out.data(), out.size() * sizeof(ImportedScenePackedDraw));
}

bool readPackedVertexArray(std::istream& input, std::vector<ImportedScenePackedVertex>& out) {
    if (out.empty()) {
        return true;
    }
    return readExact(input, out.data(), out.size() * sizeof(ImportedScenePackedVertex));
}

bool skipString(std::istream& input) {
    std::uint32_t size = 0;
    if (!readValue(input, size)) {
        return false;
    }
    return size == 0 || skipExact(input, size);
}

std::array<float, 3> transformPoint(
    const std::array<float, 16>& matrix,
    const std::array<float, 3>& point
) {
    return {
        (matrix[0] * point[0]) + (matrix[1] * point[1]) + (matrix[2] * point[2]) + matrix[3],
        (matrix[4] * point[0]) + (matrix[5] * point[1]) + (matrix[6] * point[2]) + matrix[7],
        (matrix[8] * point[0]) + (matrix[9] * point[1]) + (matrix[10] * point[2]) + matrix[11]
    };
}

std::array<float, 3> transformDirection(
    const std::array<float, 16>& matrix,
    const std::array<float, 3>& direction
) {
    return {
        (matrix[0] * direction[0]) + (matrix[1] * direction[1]) + (matrix[2] * direction[2]),
        (matrix[4] * direction[0]) + (matrix[5] * direction[1]) + (matrix[6] * direction[2]),
        (matrix[8] * direction[0]) + (matrix[9] * direction[1]) + (matrix[10] * direction[2])
    };
}

std::array<float, 16> multiplyMatrix(
    const std::array<float, 16>& a,
    const float b[16]
) {
    std::array<float, 16> out{};
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            for (int k = 0; k < 4; ++k) {
                out[(row * 4) + col] += a[(row * 4) + k] * b[(k * 4) + col];
            }
        }
    }
    return out;
}

bool invertAffineMatrix(const float matrix[16], std::array<float, 16>& out) {
    const float a = matrix[0], b = matrix[1], c = matrix[2];
    const float d = matrix[4], e = matrix[5], f = matrix[6];
    const float g = matrix[8], h = matrix[9], i = matrix[10];
    const float det =
        (a * ((e * i) - (f * h))) -
        (b * ((d * i) - (f * g))) +
        (c * ((d * h) - (e * g)));
    if (std::fabs(det) < 1.0e-8f) {
        return false;
    }
    const float invDet = 1.0f / det;
    out = {
        ((e * i) - (f * h)) * invDet,
        ((c * h) - (b * i)) * invDet,
        ((b * f) - (c * e)) * invDet,
        0.0f,
        ((f * g) - (d * i)) * invDet,
        ((a * i) - (c * g)) * invDet,
        ((c * d) - (a * f)) * invDet,
        0.0f,
        ((d * h) - (e * g)) * invDet,
        ((b * g) - (a * h)) * invDet,
        ((a * e) - (b * d)) * invDet,
        0.0f,
        0.0f, 0.0f, 0.0f, 1.0f};
    const float tx = matrix[3], ty = matrix[7], tz = matrix[11];
    out[3] = -((out[0] * tx) + (out[1] * ty) + (out[2] * tz));
    out[7] = -((out[4] * tx) + (out[5] * ty) + (out[6] * tz));
    out[11] = -((out[8] * tx) + (out[9] * ty) + (out[10] * tz));
    return true;
}

std::array<float, 3> normalizeVector(std::array<float, 3> value) {
    const float length = std::sqrt(
        (value[0] * value[0]) +
        (value[1] * value[1]) +
        (value[2] * value[2]));
    if (length > 1e-6f) {
        value[0] /= length;
        value[1] /= length;
        value[2] /= length;
    }
    return value;
}

}  // namespace

bool sampleImportedSceneRigidAnimation(
    const ImportedSceneRigidAnimation& animation,
    float timeSeconds,
    float outDeltaTransform[16]
) {
    if (animation.duration <= 0.0f) {
        return false;
    }
    std::array<float, 16> inverseParent{};
    std::array<float, 16> inverseBind{};
    if (!invertAffineMatrix(animation.parentTransform, inverseParent) ||
        !invertAffineMatrix(animation.bindTransform, inverseBind)) {
        return false;
    }
    std::array<float, 16> parent{};
    std::copy(
        std::begin(animation.parentTransform), std::end(animation.parentTransform),
        parent.begin());
    const std::array<float, 16> baseLocal =
        multiplyMatrix(inverseParent, animation.bindTransform);

    float localTime = std::max(timeSeconds, 0.0f);
    if (animation.cycleType == 0u) {
        localTime = std::fmod(localTime, animation.duration);
    } else {
        localTime = std::min(localTime, animation.duration);
    }

    const auto sampleVector = [&](const std::vector<ImportedSceneVectorKey>& keys,
                                  const float fallback[3], float out[3]) {
        if (keys.empty()) {
            std::copy(fallback, fallback + 3, out);
            return;
        }
        if (keys.size() == 1u || localTime <= keys.front().time) {
            std::copy(std::begin(keys.front().value), std::end(keys.front().value), out);
            return;
        }
        if (localTime >= keys.back().time) {
            std::copy(std::begin(keys.back().value), std::end(keys.back().value), out);
            return;
        }
        const auto upper = std::lower_bound(
            keys.begin() + 1, keys.end(), localTime,
            [](const ImportedSceneVectorKey& key, float time) { return key.time < time; });
        const auto lower = upper - 1;
        const float span = upper->time - lower->time;
        const float alpha = span > 0.0f ? (localTime - lower->time) / span : 0.0f;
        for (int axis = 0; axis < 3; ++axis) {
            out[axis] = std::lerp(lower->value[axis], upper->value[axis], alpha);
        }
    };

    float baseTranslation[3] = {baseLocal[3], baseLocal[7], baseLocal[11]};
    float baseScale[3] = {
        std::sqrt((baseLocal[0] * baseLocal[0]) + (baseLocal[4] * baseLocal[4]) +
                  (baseLocal[8] * baseLocal[8])),
        std::sqrt((baseLocal[1] * baseLocal[1]) + (baseLocal[5] * baseLocal[5]) +
                  (baseLocal[9] * baseLocal[9])),
        std::sqrt((baseLocal[2] * baseLocal[2]) + (baseLocal[6] * baseLocal[6]) +
                  (baseLocal[10] * baseLocal[10]))};
    for (float& value : baseScale) {
        value = value > 1.0e-6f ? value : 1.0f;
    }

    // Matrix -> quaternion after removing scale. Standard row-major branch.
    const float r00 = baseLocal[0] / baseScale[0];
    const float r01 = baseLocal[1] / baseScale[1];
    const float r02 = baseLocal[2] / baseScale[2];
    const float r10 = baseLocal[4] / baseScale[0];
    const float r11 = baseLocal[5] / baseScale[1];
    const float r12 = baseLocal[6] / baseScale[2];
    const float r20 = baseLocal[8] / baseScale[0];
    const float r21 = baseLocal[9] / baseScale[1];
    const float r22 = baseLocal[10] / baseScale[2];
    float rotation[4] = {};
    const float trace = r00 + r11 + r22;
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        rotation[3] = 0.25f * s;
        rotation[0] = (r21 - r12) / s;
        rotation[1] = (r02 - r20) / s;
        rotation[2] = (r10 - r01) / s;
    } else if (r00 > r11 && r00 > r22) {
        const float s = std::sqrt(1.0f + r00 - r11 - r22) * 2.0f;
        rotation[3] = (r21 - r12) / s;
        rotation[0] = 0.25f * s;
        rotation[1] = (r01 + r10) / s;
        rotation[2] = (r02 + r20) / s;
    } else if (r11 > r22) {
        const float s = std::sqrt(1.0f + r11 - r00 - r22) * 2.0f;
        rotation[3] = (r02 - r20) / s;
        rotation[0] = (r01 + r10) / s;
        rotation[1] = 0.25f * s;
        rotation[2] = (r12 + r21) / s;
    } else {
        const float s = std::sqrt(1.0f + r22 - r00 - r11) * 2.0f;
        rotation[3] = (r10 - r01) / s;
        rotation[0] = (r02 + r20) / s;
        rotation[1] = (r12 + r21) / s;
        rotation[2] = 0.25f * s;
    }

    if (!animation.rotationKeys.empty()) {
        const auto& keys = animation.rotationKeys;
        const ImportedSceneQuaternionKey* a = &keys.front();
        const ImportedSceneQuaternionKey* b = a;
        float alpha = 0.0f;
        if (keys.size() > 1u && localTime > keys.front().time) {
            if (localTime >= keys.back().time) {
                a = b = &keys.back();
            } else {
                const auto upper = std::lower_bound(
                    keys.begin() + 1, keys.end(), localTime,
                    [](const ImportedSceneQuaternionKey& key, float time) {
                        return key.time < time;
                    });
                b = &*upper;
                a = &*(upper - 1);
                const float span = b->time - a->time;
                alpha = span > 0.0f ? (localTime - a->time) / span : 0.0f;
            }
        }
        float bx = b->value[0], by = b->value[1], bz = b->value[2], bw = b->value[3];
        float dot = (a->value[0] * bx) + (a->value[1] * by) +
                    (a->value[2] * bz) + (a->value[3] * bw);
        if (dot < 0.0f) {
            dot = -dot;
            bx = -bx; by = -by; bz = -bz; bw = -bw;
        }
        float wa = 1.0f - alpha;
        float wb = alpha;
        if (dot < 0.9995f) {
            const float angle = std::acos(std::clamp(dot, -1.0f, 1.0f));
            const float invSin = 1.0f / std::sin(angle);
            wa = std::sin((1.0f - alpha) * angle) * invSin;
            wb = std::sin(alpha * angle) * invSin;
        }
        rotation[0] = (wa * a->value[0]) + (wb * bx);
        rotation[1] = (wa * a->value[1]) + (wb * by);
        rotation[2] = (wa * a->value[2]) + (wb * bz);
        rotation[3] = (wa * a->value[3]) + (wb * bw);
        const float length = std::sqrt(
            (rotation[0] * rotation[0]) + (rotation[1] * rotation[1]) +
            (rotation[2] * rotation[2]) + (rotation[3] * rotation[3]));
        if (length > 1.0e-6f) {
            for (float& value : rotation) {
                value /= length;
            }
        }
    }

    float translation[3] = {};
    float scale[3] = {};
    sampleVector(animation.translationKeys, baseTranslation, translation);
    sampleVector(animation.scaleKeys, baseScale, scale);
    const float x = rotation[0], y = rotation[1], z = rotation[2], w = rotation[3];
    const float rotationMatrix[9] = {
        1.0f - (2.0f * ((y * y) + (z * z))), 2.0f * ((x * y) - (z * w)),
        2.0f * ((x * z) + (y * w)),
        2.0f * ((x * y) + (z * w)), 1.0f - (2.0f * ((x * x) + (z * z))),
        2.0f * ((y * z) - (x * w)),
        2.0f * ((x * z) - (y * w)), 2.0f * ((y * z) + (x * w)),
        1.0f - (2.0f * ((x * x) + (y * y)))};
    float local[16] = {
        rotationMatrix[0] * scale[0], rotationMatrix[1] * scale[1], rotationMatrix[2] * scale[2], translation[0],
        rotationMatrix[3] * scale[0], rotationMatrix[4] * scale[1], rotationMatrix[5] * scale[2], translation[1],
        rotationMatrix[6] * scale[0], rotationMatrix[7] * scale[1], rotationMatrix[8] * scale[2], translation[2],
        0.0f, 0.0f, 0.0f, 1.0f};
    const std::array<float, 16> animatedWorld = multiplyMatrix(parent, local);
    const std::array<float, 16> delta = multiplyMatrix(animatedWorld, inverseBind.data());
    std::copy(delta.begin(), delta.end(), outDeltaTransform);
    return true;
}

void prepareImportedSceneVertexEncodings(ImportedScene& scene) {
    scene.vertexEncodings.resize(scene.packedVertices.size());
    for (std::size_t i = 0; i < scene.packedVertices.size(); ++i) {
        const ImportedScenePackedVertex& vertex = scene.packedVertices[i];
        scene.vertexEncodings[i] = {
            packImportedVertexNormal(vertex.normal),
            packImportedVertexColor(vertex.color, vertex.colorAlpha)};
    }
}

void buildImportedScenePackedRenderData(ImportedScene& scene) {
    scene.vertexEncodings.clear();
    applyTextureAlphaCutoutFlags(scene);
    // Paired with the call above: that one infers a mode where none was
    // authored, this one corrects one that was authored wrong. Exactly one
    // of the two does anything for any given scene (they test
    // alphaFlagsAuthored in opposite senses).
    demoteFalseAlphaBlendFlags(scene);
    scene.packedVertices.clear();
    scene.packedTerrainNormals.clear();
    scene.packedLightingMaterialIndices.clear();
    scene.packedIndices.clear();
    scene.packedDraws.clear();
    scene.rigidAnimations.clear();
    scene.boundsMin[0] = std::numeric_limits<float>::max();
    scene.boundsMin[1] = std::numeric_limits<float>::max();
    scene.boundsMin[2] = std::numeric_limits<float>::max();
    scene.boundsMax[0] = std::numeric_limits<float>::lowest();
    scene.boundsMax[1] = std::numeric_limits<float>::lowest();
    scene.boundsMax[2] = std::numeric_limits<float>::lowest();

    auto expandBounds = [&](const ImportedScenePackedVertex& vertex) {
        scene.boundsMin[0] = std::min(scene.boundsMin[0], vertex.position[0]);
        scene.boundsMin[1] = std::min(scene.boundsMin[1], vertex.position[1]);
        scene.boundsMin[2] = std::min(scene.boundsMin[2], vertex.position[2]);
        scene.boundsMax[0] = std::max(scene.boundsMax[0], vertex.position[0]);
        scene.boundsMax[1] = std::max(scene.boundsMax[1], vertex.position[1]);
        scene.boundsMax[2] = std::max(scene.boundsMax[2], vertex.position[2]);
    };

    std::uint16_t nextVegetationGroup = 1u;
    auto appendMesh = [&](const ImportedSceneMesh& mesh,
                          const std::array<float, 16>& transform,
                          const PackedRenderColor& color) {
        if (mesh.vertices.empty() || mesh.indices.empty()) {
            return;
        }
        const std::uint32_t firstIndex = static_cast<std::uint32_t>(scene.packedIndices.size());
        const bool vegetationMesh = std::any_of(
            mesh.parts.begin(), mesh.parts.end(),
            [](const ImportedSceneMeshPart& part) { return part.vegetationLod != 0u; });
        const std::uint16_t vegetationGroup = vegetationMesh ? nextVegetationGroup++ : 0u;
        std::vector<std::uint32_t> packedAnimationIndices;
        packedAnimationIndices.reserve(mesh.rigidAnimations.size());
        for (const ImportedSceneRigidAnimation& source : mesh.rigidAnimations) {
            ImportedSceneRigidAnimation placed = source;
            const std::array<float, 16> placedParent =
                multiplyMatrix(transform, source.parentTransform);
            const std::array<float, 16> placedBind =
                multiplyMatrix(transform, source.bindTransform);
            std::copy(placedParent.begin(), placedParent.end(), placed.parentTransform);
            std::copy(placedBind.begin(), placedBind.end(), placed.bindTransform);
            packedAnimationIndices.push_back(
                static_cast<std::uint32_t>(scene.rigidAnimations.size()));
            scene.rigidAnimations.push_back(std::move(placed));
        }
        const auto appendVertex = [&](const ImportedSceneVertex& srcVertex,
                                      std::uint32_t textureIndex,
                                      std::uint32_t flags) {
            ImportedScenePackedVertex dstVertex{};
            const std::array<float, 3> localPosition{
                srcVertex.position[0],
                srcVertex.position[1],
                srcVertex.position[2]
            };
            std::array<float, 3> localNormal{
                srcVertex.normal[0],
                srcVertex.normal[1],
                srcVertex.normal[2]
            };
            const std::array<float, 3> worldPosition = transformPoint(transform, localPosition);
            if ((flags & kImportedSceneMaterialFlagGrass) != 0u) {
                // Grass may vary only its height. For orthogonal rotation/scale
                // columns this produces the inverse-transpose normal transform.
                for (int column = 0; column < 3; ++column) {
                    const float lengthSquared = transform[column]*transform[column] +
                        transform[4+column]*transform[4+column] +
                        transform[8+column]*transform[8+column];
                    localNormal[column] /= std::max(lengthSquared, 1e-12f);
                }
            }
            const std::array<float, 3> worldNormal = normalizeVector(transformDirection(transform, localNormal));
            dstVertex.position[0] = worldPosition[0];
            dstVertex.position[1] = worldPosition[1];
            dstVertex.position[2] = worldPosition[2];
            dstVertex.normal[0] = worldNormal[0];
            dstVertex.normal[1] = worldNormal[1];
            dstVertex.normal[2] = worldNormal[2];
            dstVertex.color[0] = color.r;
            dstVertex.color[1] = color.g;
            dstVertex.color[2] = color.b;
            if (srcVertex.color[0] != 1.0f || srcVertex.color[1] != 1.0f ||
                srcVertex.color[2] != 1.0f) {
                std::copy_n(srcVertex.color, 3u, dstVertex.color);
                flags |= kImportedSceneMaterialFlagVertexColorTint;
            }
            // Carried through even though the RGB above is a per-model
            // stand-in: alpha is authored data whether or not the colour beside
            // it is. See ImportedSceneVertex::colorAlpha.
            dstVertex.colorAlpha = srcVertex.colorAlpha;
            dstVertex.uv[0] = srcVertex.uv[0];
            dstVertex.uv[1] = srcVertex.uv[1];
            dstVertex.textureIndex = textureIndex;
            dstVertex.flags = flags;
            if ((flags & kImportedSceneMaterialFlagGrass) != 0u) {
                const float height = std::max(0.0f, worldPosition[1] - transform[7]);
                const auto heightBits = std::uint32_t(std::clamp(height * 4.0f, 0.0f, 65535.0f));
                dstVertex.layerWeights = heightBits << 16u;
            }
            if (srcVertex.layerTextureIndex[3] == kImportedSceneFoliageWindMarker) {
                const float windPayload[4] = {
                    srcVertex.layerWeight[0], srcVertex.layerWeight[1], 0.0f, 0.0f};
                dstVertex.layerWeights = (dstVertex.layerWeights & 0xffff0000u) |
                    (packImportedSceneTerrainLayerWeights(windPayload) & 0xffffu);
                dstVertex.flags |= kImportedSceneMaterialFlagFoliageWind;
            }
            // Static Bethesda materials use layer slot 0 as a runtime normal
            // map sidecar. Terrain owns these slots only when its layer flag is
            // set, so the two meanings cannot overlap. The field already lives
            // in the packed, serialized vertex; no scene format change is
            // needed and older scenes retain the invalid sentinel.
            if ((flags & kImportedSceneMaterialFlagTerrainLayers) == 0u) {
                if (srcVertex.layerTextureIndex[2] != kImportedSceneNoTerrainLayer) {
                    dstVertex.layerTextureIndex[2] = srcVertex.layerTextureIndex[2];
                    dstVertex.layerWeights = packImportedSceneTerrainLayerWeights(srcVertex.layerWeight);
                }
                const auto normalIt = scene.normalTextureByDiffuseIndex.find(textureIndex);
                if (srcVertex.layerTextureIndex[0] != kImportedSceneNoTerrainLayer) {
                    dstVertex.layerTextureIndex[0] = srcVertex.layerTextureIndex[0];
                } else if (normalIt != scene.normalTextureByDiffuseIndex.end()) {
                    dstVertex.layerTextureIndex[0] = normalIt->second;
                }
            }
            const std::uint32_t packedVertexIndex = static_cast<std::uint32_t>(scene.packedVertices.size());
            scene.packedVertices.push_back(dstVertex);
            expandBounds(dstVertex);
            return packedVertexIndex;
        };

        // One draw per PART, not per mesh.
        //
        // A part is one source shape, and material state that cannot live on
        // the vertex -- the alpha-test threshold -- is per part. An importer
        // routinely builds one mesh out of many shapes (a Fallout house is
        // walls plus glass plus trim in a single NIF), so collapsing them into
        // one draw would force all of them to share one threshold.
        //
        // This does not inflate what the GPU sees: the renderer's upload merges
        // adjacent draws that agree on every piece of state it cares about, so
        // parts that genuinely match are recombined there, and only parts that
        // actually differ stay apart.
        const auto emitDraw = [&](std::uint32_t drawFirstIndex,
                                  std::uint8_t alphaThreshold,
                                  std::uint32_t rigidAnimationIndex,
                                  std::uint8_t vegetationLod,
                                  ImportedBlendMode blendMode = ImportedBlendMode::Alpha) {
            const std::uint32_t indexCount =
                static_cast<std::uint32_t>(scene.packedIndices.size() - drawFirstIndex);
            if (indexCount == 0u) {
                return;
            }
            ImportedScenePackedDraw draw{};
            draw.firstIndex = drawFirstIndex;
            draw.indexCount = indexCount;
            draw.alphaThreshold = alphaThreshold;
            draw.rigidAnimationIndex = rigidAnimationIndex;
            if (vegetationLod != 0u) {
                draw.reserved[0] = static_cast<std::uint8_t>(
                    kImportedSceneVegetationDraw | (vegetationLod & 0x03u));
                draw.reserved[1] = static_cast<std::uint8_t>(vegetationGroup & 0xffu);
                draw.reserved[2] = static_cast<std::uint8_t>(vegetationGroup >> 8u);
            }
            draw.setBlendMode(blendMode);
            scene.packedDraws.push_back(draw);
        };

        if (mesh.parts.empty()) {
            const std::uint32_t invalidTextureIndex = std::numeric_limits<std::uint32_t>::max();
            std::vector<std::uint32_t> remappedVertexIndices(
                mesh.vertices.size(),
                std::numeric_limits<std::uint32_t>::max());
            for (const std::uint32_t index : mesh.indices) {
                if (index >= mesh.vertices.size()) {
                    continue;
                }
                std::uint32_t& remappedIndex = remappedVertexIndices[index];
                if (remappedIndex == std::numeric_limits<std::uint32_t>::max()) {
                    remappedIndex = appendVertex(mesh.vertices[index], invalidTextureIndex, 0u);
                }
                scene.packedIndices.push_back(remappedIndex);
            }
            // No part, so no authored alpha mode; the neutral default applies
            // and this draw never alpha-tests anyway.
            emitDraw(firstIndex, 128u, 0xffffffffu, 0u);
        } else {
            for (const ImportedSceneMeshPart& part : mesh.parts) {
                if (part.indexCount == 0u || part.firstIndex >= mesh.indices.size()) {
                    continue;
                }
                const std::uint32_t partDrawFirstIndex =
                    static_cast<std::uint32_t>(scene.packedIndices.size());
                std::vector<std::uint32_t> remappedVertexIndices(
                    mesh.vertices.size(),
                    std::numeric_limits<std::uint32_t>::max());
                const std::size_t firstPartIndex = static_cast<std::size_t>(part.firstIndex);
                const std::size_t lastPartIndex = std::min(
                    firstPartIndex + static_cast<std::size_t>(part.indexCount),
                    mesh.indices.size());
                const std::uint32_t partFlags =
                    (part.alphaTest ? kImportedSceneMaterialFlagAlphaTest : 0u) |
                    (part.alphaBlend ? kImportedSceneMaterialFlagAlphaBlend : 0u) |
                    (part.twoSided ? kImportedSceneMaterialFlagTwoSided : 0u) |
                    (part.unlit ? kImportedSceneMaterialFlagUnlit : 0u) |
                    ((part.vegetationReserved[0] &
                      kImportedSceneMeshPartDistantLodTessellation) != 0u
                         ? kImportedSceneMaterialFlagDistantLodTessellation
                         : 0u) |
                    ((part.vegetationReserved[0] &
                      kImportedSceneMeshPartDistantLodSnow) != 0u
                         ? kImportedSceneMaterialFlagDistantLodSnow
                         : 0u) |
                    ((part.vegetationReserved[0] & kImportedSceneMeshPartGrass) != 0u
                         ? kImportedSceneMaterialFlagGrass : 0u) |
                    ((part.vegetationReserved[0] & kImportedSceneMeshPartTreeLod) != 0u
                         ? kImportedSceneMaterialFlagTreeLod : 0u);
                for (std::size_t indexOffset = firstPartIndex; indexOffset < lastPartIndex; ++indexOffset) {
                    const std::uint32_t index = mesh.indices[indexOffset];
                    if (index >= mesh.vertices.size()) {
                        continue;
                    }
                    std::uint32_t& remappedIndex = remappedVertexIndices[index];
                    if (remappedIndex == std::numeric_limits<std::uint32_t>::max()) {
                        remappedIndex = appendVertex(mesh.vertices[index], part.textureIndex, partFlags);
                        scene.packedLightingMaterialIndices.resize(scene.packedVertices.size(), 0xffffffffu);
                        const auto partIndex = static_cast<std::size_t>(&part - mesh.parts.data());
                        if (partIndex < mesh.lightingMaterialIndices.size())
                            scene.packedLightingMaterialIndices[remappedIndex] = mesh.lightingMaterialIndices[partIndex];
                    }
                    scene.packedIndices.push_back(remappedIndex);
                }
                const std::uint32_t animationIndex =
                    part.rigidAnimationIndex < packedAnimationIndices.size()
                        ? packedAnimationIndices[part.rigidAnimationIndex]
                        : 0xffffffffu;
                emitDraw(
                    partDrawFirstIndex, part.alphaThreshold, animationIndex,
                    part.vegetationLod, part.blendMode);
            }
        }
    };

    const bool hasTerrainMesh = !scene.meshes.empty() && scene.meshes.front().name == "terrain";
    if (hasTerrainMesh) {
        const ImportedSceneMesh& terrainMesh = scene.meshes.front();
        if (!terrainMesh.vertices.empty() && !terrainMesh.indices.empty()) {
            for (const ImportedSceneMeshPart& part : terrainMesh.parts) {
                if (part.indexCount == 0u || part.firstIndex >= terrainMesh.indices.size()) {
                    continue;
                }
                const std::uint32_t firstIndex = static_cast<std::uint32_t>(scene.packedIndices.size());
                std::vector<std::uint32_t> remappedVertexIndices(
                    terrainMesh.vertices.size(),
                    std::numeric_limits<std::uint32_t>::max());
                const std::size_t firstPartIndex = static_cast<std::size_t>(part.firstIndex);
                const std::size_t lastPartIndex = std::min(
                    firstPartIndex + static_cast<std::size_t>(part.indexCount),
                    terrainMesh.indices.size());
                for (std::size_t indexOffset = firstPartIndex; indexOffset < lastPartIndex; ++indexOffset) {
                    const std::uint32_t index = terrainMesh.indices[indexOffset];
                    if (index >= terrainMesh.vertices.size()) {
                        continue;
                    }
                    std::uint32_t& remappedIndex = remappedVertexIndices[index];
                    if (remappedIndex == std::numeric_limits<std::uint32_t>::max()) {
                        const ImportedSceneVertex& srcVertex = terrainMesh.vertices[index];
                        ImportedScenePackedVertex dstVertex{};
                        const std::array<float, 3> worldNormal = normalizeVector({
                            srcVertex.normal[0],
                            srcVertex.normal[1],
                            srcVertex.normal[2]
                        });
                        // An authored vertex colour tints the texture; the
                        // height ramp is only a stand-in for geometry that has
                        // none, and it is not something to multiply a real
                        // texture by -- it would stripe the terrain by altitude.
                        const bool hasAuthoredColor =
                            srcVertex.color[0] != 1.0f ||
                            srcVertex.color[1] != 1.0f ||
                            srcVertex.color[2] != 1.0f;
                        const PackedRenderColor color = hasAuthoredColor
                            ? PackedRenderColor{srcVertex.color[0], srcVertex.color[1], srcVertex.color[2]}
                            : packedTerrainColor(srcVertex.position[1]);
                        dstVertex.position[0] = srcVertex.position[0];
                        dstVertex.position[1] = srcVertex.position[1];
                        dstVertex.position[2] = srcVertex.position[2];
                        dstVertex.normal[0] = worldNormal[0];
                        dstVertex.normal[1] = worldNormal[1];
                        dstVertex.normal[2] = worldNormal[2];
                        dstVertex.color[0] = color.r;
                        dstVertex.color[1] = color.g;
                        dstVertex.color[2] = color.b;
                        dstVertex.colorAlpha = srcVertex.colorAlpha;
                        dstVertex.uv[0] = srcVertex.uv[0];
                        dstVertex.uv[1] = srcVertex.uv[1];
                        dstVertex.textureIndex = part.textureIndex;
                        dstVertex.flags = kImportedSceneMaterialFlagTerrainSlopeBlend;
                        if (part.alphaBlend) dstVertex.flags |= kImportedSceneMaterialFlagAlphaBlend;
                        if (hasAuthoredColor) {
                            dstVertex.flags |= kImportedSceneMaterialFlagVertexColorTint;
                        }
                        // Terrain layers ride through untouched; the flag opts
                        // in only when a layer is actually present, so a scene
                        // whose cooker never filled these reads exactly as
                        // before.
                        bool hasTerrainLayer = false;
                        bool hasNormalizedTerrainLayers = false;
                        float layerWeights[kImportedSceneMaxTerrainLayers] = {};
                        for (int layer = 0; layer < kImportedSceneMaxTerrainLayers; ++layer) {
                            const std::uint32_t sourceTexture = srcVertex.layerTextureIndex[layer];
                            if (sourceTexture == kImportedSceneTerrainNormalizedBlendMarker) {
                                // A build-time semantic, not a real texture.
                                // Consume it here so packed/cooked scenes never
                                // retain the sentinel as a bindless index.
                                dstVertex.layerTextureIndex[layer] = kImportedSceneNoTerrainLayer;
                                layerWeights[layer] = 0.0f;
                                hasNormalizedTerrainLayers = true;
                                continue;
                            }
                            dstVertex.layerTextureIndex[layer] = sourceTexture;
                            layerWeights[layer] = srcVertex.layerWeight[layer];
                            // Layer IDs and the enabled flag are flat shader
                            // inputs while weights interpolate. A layer declared
                            // by the patch must therefore keep the flag set even
                            // at a corner whose own weight is zero; otherwise a
                            // provoking zero corner disables the blend across
                            // the whole triangle.
                            if (srcVertex.layerTextureIndex[layer] !=
                                kImportedSceneNoTerrainLayer) {
                                hasTerrainLayer = true;
                            }
                        }
                        dstVertex.layerWeights = packImportedSceneTerrainLayerWeights(layerWeights);
                        if (hasTerrainLayer) {
                            dstVertex.flags |= kImportedSceneMaterialFlagTerrainLayers;
                            if (hasNormalizedTerrainLayers) {
                                dstVertex.flags |=
                                    kImportedSceneMaterialFlagTerrainNormalizedLayers;
                            }
                        }
                        remappedIndex = static_cast<std::uint32_t>(scene.packedVertices.size());
                        scene.packedVertices.push_back(dstVertex);
                        scene.packedTerrainNormals.resize(scene.packedVertices.size());
                        const auto partIndex=static_cast<std::size_t>(&part-terrainMesh.parts.data());
                        if (partIndex<terrainMesh.terrainNormals.size())
                            scene.packedTerrainNormals.back()=terrainMesh.terrainNormals[partIndex];
                        expandBounds(dstVertex);
                    }
                    scene.packedIndices.push_back(remappedIndex);
                }
                const std::uint32_t indexCount =
                    static_cast<std::uint32_t>(scene.packedIndices.size() - firstIndex);
                if (indexCount != 0u) {
                    ImportedScenePackedDraw draw{};
                    draw.firstIndex = firstIndex;
                    draw.indexCount = indexCount;
                    draw.alphaThreshold = part.alphaThreshold;
                    draw.setBlendMode(part.blendMode);
                    scene.packedDraws.push_back(draw);
                }
            }
        }

    }

    for (const ImportedSceneInstance& instance : scene.instances) {
        if (!instance.initiallyVisible) continue;
        if ((hasTerrainMesh && instance.meshIndex == 0u) || instance.meshIndex >= scene.meshes.size()) {
            continue;
        }
        std::array<float, 16> transform{};
        std::copy(std::begin(instance.transform), std::end(instance.transform), transform.begin());
        appendMesh(
            scene.meshes[instance.meshIndex],
            transform,
            packedRenderColorFromHash(instance.modelPath));
    }

    if (scene.packedVertices.empty()) {
        scene.boundsMin[0] = 0.0f;
        scene.boundsMin[1] = 0.0f;
        scene.boundsMin[2] = 0.0f;
        scene.boundsMax[0] = 0.0f;
        scene.boundsMax[1] = 0.0f;
        scene.boundsMax[2] = 0.0f;
    }
}

void computeImportedSceneBoundsFromPackedData(ImportedScene& scene) {
    if (scene.packedVertices.empty()) {
        scene.boundsMin[0] = 0.0f;
        scene.boundsMin[1] = 0.0f;
        scene.boundsMin[2] = 0.0f;
        scene.boundsMax[0] = 0.0f;
        scene.boundsMax[1] = 0.0f;
        scene.boundsMax[2] = 0.0f;
        return;
    }
    scene.boundsMin[0] = std::numeric_limits<float>::max();
    scene.boundsMin[1] = std::numeric_limits<float>::max();
    scene.boundsMin[2] = std::numeric_limits<float>::max();
    scene.boundsMax[0] = std::numeric_limits<float>::lowest();
    scene.boundsMax[1] = std::numeric_limits<float>::lowest();
    scene.boundsMax[2] = std::numeric_limits<float>::lowest();
    for (const ImportedScenePackedVertex& vertex : scene.packedVertices) {
        scene.boundsMin[0] = std::min(scene.boundsMin[0], vertex.position[0]);
        scene.boundsMin[1] = std::min(scene.boundsMin[1], vertex.position[1]);
        scene.boundsMin[2] = std::min(scene.boundsMin[2], vertex.position[2]);
        scene.boundsMax[0] = std::max(scene.boundsMax[0], vertex.position[0]);
        scene.boundsMax[1] = std::max(scene.boundsMax[1], vertex.position[1]);
        scene.boundsMax[2] = std::max(scene.boundsMax[2], vertex.position[2]);
    }
}

void buildImportedScenePageRanges(ImportedScene& scene, float pageSize) {
    scene.pageRanges.clear();
    const std::size_t drawCount = scene.packedDraws.size();
    if (drawCount == 0u || pageSize <= 0.0f || scene.packedIndices.empty()) {
        return;
    }

    // Mirror the renderer's terrain classification: exterior scenes treat the
    // leading one-draw-per-landscape-cell range as terrain, interiors have none.
    const bool isInterior = importedSceneSourceTagIsInterior(scene.sourceTag);
    const std::uint32_t landscapeCellCount = !scene.landscapeCells.empty()
        ? static_cast<std::uint32_t>(scene.landscapeCells.size())
        : scene.sourceLandscapeCellCount;
    const std::uint32_t terrainDrawCount = isInterior
        ? 0u
        : std::min<std::uint32_t>(landscapeCellCount, static_cast<std::uint32_t>(drawCount));

    struct DrawPageInfo {
        std::uint32_t drawIndex = 0;
        std::int32_t cellX = 0;
        std::int32_t cellZ = 0;
        bool terrain = false;
        bool hasBounds = false;
        std::array<float, 3> boundsMin{
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max()};
        std::array<float, 3> boundsMax{
            std::numeric_limits<float>::lowest(),
            std::numeric_limits<float>::lowest(),
            std::numeric_limits<float>::lowest()};
    };

    std::vector<DrawPageInfo> infos(drawCount);
    for (std::size_t drawIndex = 0; drawIndex < drawCount; ++drawIndex) {
        DrawPageInfo& info = infos[drawIndex];
        info.drawIndex = static_cast<std::uint32_t>(drawIndex);
        info.terrain = drawIndex < terrainDrawCount;
        const ImportedScenePackedDraw& draw = scene.packedDraws[drawIndex];
        const std::size_t firstIndex = std::min(
            static_cast<std::size_t>(draw.firstIndex), scene.packedIndices.size());
        const std::size_t lastIndex = std::min(
            firstIndex + static_cast<std::size_t>(draw.indexCount), scene.packedIndices.size());
        for (std::size_t indexOffset = firstIndex; indexOffset < lastIndex; ++indexOffset) {
            const std::uint32_t vertexIndex = scene.packedIndices[indexOffset];
            if (vertexIndex >= scene.packedVertices.size()) {
                continue;
            }
            const ImportedScenePackedVertex& vertex = scene.packedVertices[vertexIndex];
            for (int axis = 0; axis < 3; ++axis) {
                info.boundsMin[axis] = std::min(info.boundsMin[axis], vertex.position[axis]);
                info.boundsMax[axis] = std::max(info.boundsMax[axis], vertex.position[axis]);
            }
            info.hasBounds = true;
        }
        if (info.hasBounds) {
            const float centerX = (info.boundsMin[0] + info.boundsMax[0]) * 0.5f;
            const float centerZ = (info.boundsMin[2] + info.boundsMax[2]) * 0.5f;
            info.cellX = static_cast<std::int32_t>(std::floor(centerX / pageSize));
            info.cellZ = static_cast<std::int32_t>(std::floor(centerZ / pageSize));
        }
    }

    // Terrain first (so the [0, terrainDrawCount) invariant survives), then by
    // XZ tile so page members become contiguous. Terrain and statics never mix
    // in one page. Stable ordering keeps output deterministic.
    std::stable_sort(
        infos.begin(),
        infos.end(),
        [](const DrawPageInfo& a, const DrawPageInfo& b) {
            if (a.terrain != b.terrain) {
                return a.terrain;
            }
            if (a.cellZ != b.cellZ) {
                return a.cellZ < b.cellZ;
            }
            return a.cellX < b.cellX;
        });

    std::vector<std::uint32_t> newIndices;
    newIndices.reserve(scene.packedIndices.size());
    std::vector<ImportedScenePackedDraw> newDraws;
    newDraws.reserve(drawCount);
    std::vector<ImportedScenePageRange> pages;
    bool pageHasBounds = false;
    bool lastTerrain = false;
    std::int32_t lastCellX = 0;
    std::int32_t lastCellZ = 0;
    for (const DrawPageInfo& info : infos) {
        const ImportedScenePackedDraw& srcDraw = scene.packedDraws[info.drawIndex];
        const std::size_t firstIndex = std::min(
            static_cast<std::size_t>(srcDraw.firstIndex), scene.packedIndices.size());
        const std::size_t lastIndex = std::min(
            firstIndex + static_cast<std::size_t>(srcDraw.indexCount), scene.packedIndices.size());

        ImportedScenePackedDraw dstDraw = srcDraw;
        dstDraw.firstIndex = static_cast<std::uint32_t>(newIndices.size());
        dstDraw.indexCount = static_cast<std::uint32_t>(lastIndex - firstIndex);
        dstDraw.alphaThreshold = srcDraw.alphaThreshold;
        newIndices.insert(
            newIndices.end(),
            scene.packedIndices.begin() + static_cast<std::ptrdiff_t>(firstIndex),
            scene.packedIndices.begin() + static_cast<std::ptrdiff_t>(lastIndex));

        const bool startNewPage = pages.empty() ||
            lastTerrain != info.terrain ||
            lastCellX != info.cellX ||
            lastCellZ != info.cellZ;
        lastTerrain = info.terrain;
        lastCellX = info.cellX;
        lastCellZ = info.cellZ;
        if (startNewPage) {
            ImportedScenePageRange page{};
            page.firstDraw = static_cast<std::uint32_t>(newDraws.size());
            pages.push_back(page);
            pageHasBounds = false;
        }
        ImportedScenePageRange& page = pages.back();
        ++page.drawCount;
        if (info.terrain) {
            ++page.terrainDrawCount;
        }
        if (info.hasBounds) {
            if (!pageHasBounds) {
                for (int axis = 0; axis < 3; ++axis) {
                    page.boundsMin[axis] = info.boundsMin[axis];
                    page.boundsMax[axis] = info.boundsMax[axis];
                }
                pageHasBounds = true;
            } else {
                for (int axis = 0; axis < 3; ++axis) {
                    page.boundsMin[axis] = std::min(page.boundsMin[axis], info.boundsMin[axis]);
                    page.boundsMax[axis] = std::max(page.boundsMax[axis], info.boundsMax[axis]);
                }
            }
        }
        newDraws.push_back(dstDraw);
    }

    scene.packedIndices = std::move(newIndices);
    scene.packedDraws = std::move(newDraws);
    scene.pageRanges = std::move(pages);
}

bool importedSceneSourceTagIsInterior(std::string_view sourceTag) {
    return sourceTag == "morrowind_interior" || sourceTag == "fnv_interior";
}

std::string importedSceneInteriorFileName(
    const std::string& exteriorStem, const std::string& cellEditorId
) {
    return exteriorStem + "_" + cellEditorId + ".bin";
}

const std::string& getImportedSceneLastError() {
    return g_lastImportedSceneError;
}

namespace {
bool readCubeSection(std::istream& input, ImportedScene& scene) {
    std::uint32_t count;
    if (!readValue(input,count) || count != scene.textures.size()) return false;
    for (auto& texture : scene.textures) {
        if (!readValue(input,texture.arrayLayers) ||
            (texture.arrayLayers != 1 && texture.arrayLayers != 6) ||
            (texture.arrayLayers == 6 && (ddsCubeByteCount(texture) == 0 || texture.rgba8.size() != ddsCubeByteCount(texture)))) return false;
    }
    if (!readValue(input,count) || count != scene.lightingMaterials.size()) return false;
    for (auto& material : scene.lightingMaterials)
        if (!readValue(input,material.environmentScale) || !std::isfinite(material.environmentScale) || material.environmentScale < 0) return false;
    return true;
}
// v39: explicit per-material animation tracks, appended after v37 cube data.
bool readEffectSequences(std::istream& in, ImportedScene& scene) {
    std::uint32_t count;
    if (!readValue(in, count) || count != scene.lightingMaterials.size()) return false;
    for (auto& m : scene.lightingMaterials) {
        if (!readValue(in, m.animationReference) || !readValue(in, count) || count != m.animations.size()) return false;
        for (auto& value : m.effectFalloff) if (!readValue(in, value) || !std::isfinite(value)) return false;
        for (auto& t : m.animations) if (!readString(in, t.sequence) || t.sequence.size() > 1024) return false;
    }
    return true;
}
void writeEffectSequences(std::ostream& out, const ImportedScene& scene) {
    writeValue(out, std::uint32_t(scene.lightingMaterials.size()));
    for (const auto& m : scene.lightingMaterials) {
        writeValue(out, m.animationReference);
        writeValue(out, std::uint32_t(m.animations.size()));
        for (auto value : m.effectFalloff) writeValue(out, value);
        for (const auto& t : m.animations) writeString(out, t.sequence);
    }
}
void writeMaterialAnimations(std::ostream& out, const ImportedScene& scene) {
    writeValue(out,std::uint32_t(scene.lightingMaterials.size()));
    for(const auto& m:scene.lightingMaterials) {
        writeValue(out,std::uint32_t(m.animations.size()));
        for(const auto& t:m.animations) {
            writeValue(out,std::uint32_t(t.target));writeValue(out,t.interpolation);writeValue(out,t.cycle);
            writeValue(out,t.frequency);writeValue(out,t.phase);writeValue(out,t.start);writeValue(out,t.stop);
            writeValue(out,std::uint32_t(t.backwards));writeValue(out,std::uint32_t(t.keys.size()));
            for(const auto& k:t.keys) {writeValue(out,k.time);writeValue(out,k.value);writeValue(out,k.forward);writeValue(out,k.backward);
                writeValue(out,k.tension);writeValue(out,k.bias);writeValue(out,k.continuity);}
            writeValue(out,std::uint32_t(t.textures.size()));
            for(std::size_t i=0;i<t.textures.size();++i) {
                writeValue(out,t.textures[i]);writeString(out,i<t.texturePaths.size()?t.texturePaths[i]:std::string{});
            }
        }
    }
}
bool readMaterialAnimations(std::istream& in, ImportedScene& scene) {
    std::uint32_t n;
    if(!readValue(in,n)||n!=scene.lightingMaterials.size())return false;
    std::size_t totalKeys=0,totalTracks=0,totalFrames=0;
    for(auto& m:scene.lightingMaterials) {
        if(!readValue(in,n)||n>256||(totalTracks+=n)>65536)return false;
        m.animations.resize(n);
        for(auto& t:m.animations) {
            std::uint32_t target,backwards,count;
            if(!readValue(in,target)||!readValue(in,t.interpolation)||!readValue(in,t.cycle)||
                !readValue(in,t.frequency)||!readValue(in,t.phase)||!readValue(in,t.start)||!readValue(in,t.stop)||
                !readValue(in,backwards)||backwards>1||!readValue(in,count)||count>65536||
                (totalKeys+=count)>4000000)return false;
            t.target=MaterialAnimatedValue(target);t.backwards=backwards!=0;t.keys.resize(count);
            for(auto& k:t.keys) if(!readValue(in,k.time)||!readValue(in,k.value)||
                !readValue(in,k.forward)||!readValue(in,k.backward)||!readValue(in,k.tension)||
                !readValue(in,k.bias)||!readValue(in,k.continuity))return false;
            if(!validMaterialAnimationTrack(t)||!readValue(in,count)||count>4096||(totalFrames+=count)>65536)return false;
            t.textures.resize(count);t.texturePaths.resize(count);
            for(std::size_t i=0;i<count;++i) if(!readValue(in,t.textures[i])||
                (t.textures[i]!=0xffffffffu&&t.textures[i]>=scene.textures.size())||!readString(in,t.texturePaths[i]))return false;
        }
    }
    return true;
}
void writeLightingSection(std::ostream& output, const ImportedScene& scene) {
    writeValue(output,static_cast<std::uint32_t>(scene.textures.size()));
    for (const auto& texture : scene.textures) { writeValue(output,std::uint8_t(texture.linearData)); writeValue(output,texture.clampMode); }
    writeValue(output, static_cast<std::uint32_t>(scene.lightingMaterials.size()));
    for (const auto& m : scene.lightingMaterials) {
        writeValue(output,m.shaderType); writeValue(output,m.flags1); writeValue(output,m.flags2);
        writeValue(output,m.valid);
        writeValue(output,m.textureClampMode); writeValue(output,m.refractionStrength);
        for (auto x : m.uvOffset) writeValue(output,x);
        for (auto x : m.uvScale) writeValue(output,x);
        for (auto x : m.emissive) writeValue(output,x);
        writeValue(output,m.emissiveMultiplier);
        for (auto x : m.specular) writeValue(output,x);
        writeValue(output,m.specularStrength); writeValue(output,m.glossiness); writeValue(output,m.alpha);
        for (auto x : m.textures) writeValue(output,x);
        for (const auto& path : m.texturePaths) writeString(output,path);
    }
    const auto indices = [&](const auto& values) {
        writeValue(output,static_cast<std::uint32_t>(values.size()));
        for (auto x : values) writeValue(output,x);
    };
    indices(scene.packedLightingMaterialIndices);
    writeValue(output,static_cast<std::uint32_t>(scene.meshes.size()));
    for (const auto& mesh : scene.meshes) indices(mesh.lightingMaterialIndices);
}
bool readLightingSection(std::istream& input, ImportedScene& scene, std::size_t sourceMeshCount) {
    std::uint32_t textureCount = 0;
    if (!readValue(input,textureCount) || textureCount != scene.textures.size()) return false;
    for (auto& texture : scene.textures) {
        std::uint8_t linear = 0;
        if (!readValue(input,linear) || linear > 1) return false;
        texture.linearData = linear != 0;
        if (!readValue(input,texture.clampMode) || texture.clampMode > 3) return false;
    }
    std::uint32_t count = 0;
    if (!readValue(input,count) || count > (1u << 20)) return false;
    scene.lightingMaterials.resize(count);
    const auto number = [&](float& value) { return readValue(input,value) && std::isfinite(value); };
    for (auto& m : scene.lightingMaterials) {
        if (!readValue(input,m.shaderType) || !readValue(input,m.flags1) ||
            !readValue(input,m.flags2) || !readValue(input,m.valid) || m.valid > 1) return false;
        if (!readValue(input,m.textureClampMode) || m.textureClampMode > 3 || !number(m.refractionStrength)) return false;
        for (auto& x : m.uvOffset) if (!number(x)) return false;
        for (auto& x : m.uvScale) if (!number(x)) return false;
        for (auto& x : m.emissive) if (!number(x)) return false;
        if (!number(m.emissiveMultiplier)) return false;
        for (auto& x : m.specular) if (!number(x)) return false;
        if (!number(m.specularStrength) || !number(m.glossiness) || !number(m.alpha)) return false;
        for (auto& x : m.textures)
            if (!readValue(input,x) || (x != 0xffffffffu && x >= scene.textures.size())) return false;
        for (auto& path : m.texturePaths) if (!readString(input,path)) return false;
    }
    const auto indices = [&](std::vector<std::uint32_t>& values, std::size_t maximum) {
        std::uint32_t size = 0;
        if (!readValue(input,size) || size > maximum) return false;
        values.resize(size);
        for (auto& x : values)
            if (!readValue(input,x) || (x != 0xffffffffu && x >= count)) return false;
        return true;
    };
    if (!indices(scene.packedLightingMaterialIndices,scene.packedVertices.size())) return false;
    std::uint32_t meshes = 0;
    if (!readValue(input,meshes) || meshes != sourceMeshCount) return false;
    for (std::size_t i = 0; i < meshes; ++i) {
        std::vector<std::uint32_t> ignored;
        if (!indices(scene.meshes.empty() ? ignored : scene.meshes[i].lightingMaterialIndices,
            scene.meshes.empty() ? (1u << 20) : scene.meshes[i].parts.size())) return false;
    }
    return true;
}
void writeTerrainSurfaceSection(std::ostream& output, const ImportedScene& scene) {
    const auto write = [&](const auto& bindings) {
        writeValue(output, std::uint32_t(bindings.size()));
        for (const auto& b : bindings) for (auto v : b.surfaceProperties) writeValue(output, v);
    };
    write(scene.packedTerrainNormals);
    writeValue(output, std::uint32_t(scene.meshes.size()));
    for (const auto& mesh : scene.meshes) write(mesh.terrainNormals);
}
bool readTerrainSurfaceSection(std::istream& input, ImportedScene& scene, std::uint32_t meshCount) {
    const auto read = [&](auto& bindings, bool retain) {
        std::uint32_t count = 0;
        if (!readValue(input, count) || count > (1u << 24) ||
            (retain && count != bindings.size())) return false;
        for (std::uint32_t i = 0; i < count; ++i) for (int j = 0; j < 5; ++j) {
            std::uint16_t value = 0;
            if (!readValue(input, value) || (value & 0x7800u)) return false;
            if (retain) bindings[i].surfaceProperties[j] = value;
        }
        return true;
    };
    if (!read(scene.packedTerrainNormals, true)) return false;
    std::uint32_t count = 0;
    if (!readValue(input, count) || count != meshCount) return false;
    for (std::uint32_t i = 0; i < count; ++i) {
        std::vector<ImportedTerrainNormalBinding> ignored;
        if (!read(scene.meshes.empty() ? ignored : scene.meshes[i].terrainNormals,
                  !scene.meshes.empty())) return false;
    }
    return true;
}
void writeTerrainNormalBindings(std::ostream& output,
    const std::vector<ImportedTerrainNormalBinding>& bindings) {
    writeValue(output,static_cast<std::uint32_t>(bindings.size()));
    for (const auto& binding : bindings)
        for (auto texture : binding.textures) writeValue(output,texture);
}
bool readTerrainNormalBindings(std::istream& input,
    std::vector<ImportedTerrainNormalBinding>& bindings, std::size_t maximum,
    std::size_t textureCount) {
    std::uint32_t count=0;
    if (!readValue(input,count) || count>maximum) return false;
    bindings.resize(count);
    for (auto& binding : bindings) for (auto& texture : binding.textures) {
        if (!readValue(input,texture) || (texture!=0xffffffffu && texture>=textureCount)) return false;
    }
    return true;
}
bool readTerrainNormalSection(std::istream& input, ImportedScene& scene,
    std::size_t sourceMeshCount, bool keepMeshes) {
    if (!readTerrainNormalBindings(input,scene.packedTerrainNormals,
            scene.packedVertices.size(),scene.textures.size())) return false;
    std::uint32_t meshCount=0;
    if (!readValue(input,meshCount) || meshCount!=sourceMeshCount) return false;
    for (std::size_t i=0;i<meshCount;++i) {
        std::vector<ImportedTerrainNormalBinding> ignored;
        auto& bindings=keepMeshes ? scene.meshes[i].terrainNormals : ignored;
        const auto maximum=keepMeshes ? scene.meshes[i].parts.size() : std::size_t(1u<<20);
        if (!readTerrainNormalBindings(input,bindings,maximum,scene.textures.size())) return false;
    }
    return true;
}
}

bool saveImportedScene(const ImportedScene& scene, const std::filesystem::path& outputPath) {
    g_lastImportedSceneError.clear();
    const std::filesystem::path parentPath = outputPath.parent_path();
    if (!parentPath.empty()) {
        std::error_code mkdirError;
        std::filesystem::create_directories(parentPath, mkdirError);
        if (mkdirError) {
            setLastImportedSceneError(
                "Failed to create output directory " + parentPath.string() + ": " + mkdirError.message());
            return false;
        }
    }

    std::ofstream output(outputPath, std::ios::binary | std::ios::trunc);
    if (!output) {
        setLastImportedSceneError("Failed to open output file for writing: " + outputPath.string());
        return false;
    }

    writeValue(output, kImportedSceneMagic);
    writeValue(output, kImportedSceneVersion);
    writeString(output, scene.sourceTag);

    const std::uint32_t textureCount = static_cast<std::uint32_t>(scene.textures.size());
    const std::uint32_t meshCount = static_cast<std::uint32_t>(scene.meshes.size());
    const std::uint32_t instanceCount = static_cast<std::uint32_t>(scene.instances.size());
    const std::uint32_t landscapeCellCount = static_cast<std::uint32_t>(scene.landscapeCells.size());
    const std::uint32_t waterPatchCount = static_cast<std::uint32_t>(scene.waterPatches.size());
    const std::uint32_t lightCount = static_cast<std::uint32_t>(scene.lights.size());
    const std::uint32_t unresolvedRefCount = static_cast<std::uint32_t>(scene.unresolvedRefs.size());
    const std::uint32_t packedVertexCount = static_cast<std::uint32_t>(scene.packedVertices.size());
    const std::uint32_t packedIndexCount = static_cast<std::uint32_t>(scene.packedIndices.size());
    const std::uint32_t packedDrawCount = static_cast<std::uint32_t>(scene.packedDraws.size());
    writeValue(output, textureCount);
    writeValue(output, meshCount);
    writeValue(output, instanceCount);
    writeValue(output, landscapeCellCount);
    writeValue(output, waterPatchCount);
    writeValue(output, lightCount);
    writeValue(output, unresolvedRefCount);
    writeValue(output, packedVertexCount);
    writeValue(output, packedIndexCount);
    writeValue(output, packedDrawCount);
    output.write(reinterpret_cast<const char*>(scene.boundsMin), static_cast<std::streamsize>(sizeof(scene.boundsMin)));
    output.write(reinterpret_cast<const char*>(scene.boundsMax), static_cast<std::streamsize>(sizeof(scene.boundsMax)));

    for (const ImportedSceneTexture& texture : scene.textures) {
        writeString(output, texture.sourcePath);
        writeValue(output, texture.width);
        writeValue(output, texture.height);
        writeValue(output, texture.mipLevelCount);
        writeValue(output, static_cast<std::uint8_t>(texture.format));
        const std::uint32_t rgbaSize = static_cast<std::uint32_t>(texture.rgba8.size());
        writeValue(output, rgbaSize);
        if (!texture.rgba8.empty()) {
            output.write(reinterpret_cast<const char*>(texture.rgba8.data()), static_cast<std::streamsize>(texture.rgba8.size()));
        }
    }

    for (const ImportedSceneMesh& mesh : scene.meshes) {
        writeString(output, mesh.name);
        const std::uint32_t vertexCount = static_cast<std::uint32_t>(mesh.vertices.size());
        const std::uint32_t indexCount = static_cast<std::uint32_t>(mesh.indices.size());
        const std::uint32_t partCount = static_cast<std::uint32_t>(mesh.parts.size());
        writeValue(output, vertexCount);
        writeValue(output, indexCount);
        writeValue(output, partCount);
        if (!mesh.vertices.empty()) {
            output.write(reinterpret_cast<const char*>(mesh.vertices.data()),
                         static_cast<std::streamsize>(mesh.vertices.size() * sizeof(ImportedSceneVertex)));
        }
        if (!mesh.indices.empty()) {
            output.write(reinterpret_cast<const char*>(mesh.indices.data()),
                         static_cast<std::streamsize>(mesh.indices.size() * sizeof(std::uint32_t)));
        }
        if (!mesh.parts.empty()) {
            output.write(reinterpret_cast<const char*>(mesh.parts.data()),
                         static_cast<std::streamsize>(mesh.parts.size() * sizeof(ImportedSceneMeshPart)));
        }
    }

    for (const ImportedSceneInstance& instance : scene.instances) {
        writeValue(output, instance.meshIndex);
        output.write(reinterpret_cast<const char*>(instance.transform), static_cast<std::streamsize>(sizeof(instance.transform)));
        writeString(output, instance.sourceId);
        writeString(output, instance.modelPath);
        writeValue(output, instance.sourceReferenceFormId);
        writeString(output, instance.sourceReferenceIdentity);
        writeValue(output, static_cast<std::uint8_t>(instance.initiallyVisible ? 1u : 0u));
    }

    for (const ImportedSceneLandscapeCell& cell : scene.landscapeCells) {
        writeValue(output, cell.gridX);
        writeValue(output, cell.gridY);
        const std::uint32_t heightCount = static_cast<std::uint32_t>(cell.heights.size());
        const std::uint32_t textureIndexCount = static_cast<std::uint32_t>(cell.textureIndices.size());
        writeValue(output, heightCount);
        writeValue(output, textureIndexCount);
        if (!cell.heights.empty()) {
            output.write(reinterpret_cast<const char*>(cell.heights.data()),
                         static_cast<std::streamsize>(cell.heights.size() * sizeof(float)));
        }
        if (!cell.textureIndices.empty()) {
            output.write(reinterpret_cast<const char*>(cell.textureIndices.data()),
                         static_cast<std::streamsize>(cell.textureIndices.size() * sizeof(std::uint16_t)));
        }
    }

    if (!scene.waterPatches.empty()) {
        output.write(
            reinterpret_cast<const char*>(scene.waterPatches.data()),
            static_cast<std::streamsize>(scene.waterPatches.size() * sizeof(ImportedSceneWaterPatch)));
    }

    for (const ImportedSceneLight& light : scene.lights) {
        writeString(output, light.sourceId);
        output.write(reinterpret_cast<const char*>(light.position), static_cast<std::streamsize>(sizeof(light.position)));
        output.write(reinterpret_cast<const char*>(light.color), static_cast<std::streamsize>(sizeof(light.color)));
        writeValue(output, light.radius);
        writeValue(output, light.intensity);
        writeValue(output, light.flags);
    }

    for (const ImportedSceneCellRef& ref : scene.unresolvedRefs) {
        writeString(output, ref.refId);
        writeString(output, ref.modelPath);
        output.write(reinterpret_cast<const char*>(ref.position), static_cast<std::streamsize>(sizeof(ref.position)));
        output.write(reinterpret_cast<const char*>(ref.rotationRadians), static_cast<std::streamsize>(sizeof(ref.rotationRadians)));
        writeValue(output, ref.scale);
    }

    if (!scene.packedVertices.empty()) {
        output.write(
            reinterpret_cast<const char*>(scene.packedVertices.data()),
            static_cast<std::streamsize>(scene.packedVertices.size() * sizeof(ImportedScenePackedVertex)));
    }
    if (!scene.packedIndices.empty()) {
        output.write(
            reinterpret_cast<const char*>(scene.packedIndices.data()),
            static_cast<std::streamsize>(scene.packedIndices.size() * sizeof(std::uint32_t)));
    }
    if (!scene.packedDraws.empty()) {
        output.write(
            reinterpret_cast<const char*>(scene.packedDraws.data()),
            static_cast<std::streamsize>(scene.packedDraws.size() * sizeof(ImportedScenePackedDraw)));
    }

    const std::uint32_t pageRangeCount = static_cast<std::uint32_t>(scene.pageRanges.size());
    writeValue(output, pageRangeCount);
    if (!scene.pageRanges.empty()) {
        output.write(
            reinterpret_cast<const char*>(scene.pageRanges.data()),
            static_cast<std::streamsize>(scene.pageRanges.size() * sizeof(ImportedScenePageRange)));
    }

    // v18: named material library. Last section, so older readers that stop
    // after pageRanges are unaffected by its presence.
    writeSceneMaterials(output, scene.materials);
    writeSceneDoors(output, scene.doors);
    // v24: whether alpha flags were authored by the importer (see header).
    writeValue(output, static_cast<std::uint8_t>(scene.alphaFlagsAuthored ? 1u : 0u));
    // v26: lightweight procedural effect emitters (fire today).
    writeSceneParticleEmitters(output, scene.particleEmitters);
    // v28: placed rigid environmental machinery tracks.
    writeSceneRigidAnimations(output, scene.rigidAnimations);
    // v29: authored static collision, already transformed to scene space.
    writeSceneCollision(output, scene.collisionTriangles);
    // v35 appends explicit terrain material texture bindings. v34 readers in
    // this build retain neutral defaults; historic vertex/part strides stay fixed.
    writeTerrainNormalBindings(output,scene.packedTerrainNormals);
    writeValue(output,static_cast<std::uint32_t>(scene.meshes.size()));
    for (const auto& mesh : scene.meshes) writeTerrainNormalBindings(output,mesh.terrainNormals);
    writeLightingSection(output,scene);
    writeValue(output,static_cast<std::uint32_t>(scene.textures.size()));
    for (const auto& texture : scene.textures) writeValue(output,texture.arrayLayers);
    writeValue(output,static_cast<std::uint32_t>(scene.lightingMaterials.size()));
    for (const auto& material : scene.lightingMaterials) writeValue(output,material.environmentScale);
    writeMaterialAnimations(output,scene);
    writeTerrainSurfaceSection(output,scene);
    writeEffectSequences(output,scene);

    if (!output.good()) {
        setLastImportedSceneError("Failed while writing output file: " + outputPath.string());
        return false;
    }
    return true;
}

bool loadImportedScene(const std::filesystem::path& inputPath, ImportedScene& outScene) {
    g_lastImportedSceneError.clear();
    std::ifstream input(inputPath, std::ios::binary);
    if (!input) {
        setLastImportedSceneError("Failed to open imported scene file: " + inputPath.string());
        return false;
    }

    std::uint32_t magic = 0;
    std::uint32_t version = 0;
    if (!readValue(input, magic) || !readValue(input, version) || magic != kImportedSceneMagic) {
        setLastImportedSceneError("Invalid imported scene file header: " + inputPath.string());
        return false;
    }
    if (version < kMinSupportedImportedSceneVersion || version > kImportedSceneVersion) {
        setLastImportedSceneError(
            "Imported scene file version " + std::to_string(version) +
            " is unsupported; recook with the current odai_balmora_cooker (supported versions " +
            std::to_string(kMinSupportedImportedSceneVersion) + "-" +
            std::to_string(kImportedSceneVersion) + ")");
        return false;
    }

    ImportedScene scene{};
    scene.sourceFileVersion = version;
    if (!readString(input, scene.sourceTag)) {
        setLastImportedSceneError("Failed to read imported scene source tag: " + inputPath.string());
        return false;
    }

    std::uint32_t textureCount = 0;
    std::uint32_t meshCount = 0;
    std::uint32_t instanceCount = 0;
    std::uint32_t landscapeCellCount = 0;
    std::uint32_t waterPatchCount = 0;
    std::uint32_t lightCount = 0;
    std::uint32_t unresolvedRefCount = 0;
    std::uint32_t packedVertexCount = 0;
    std::uint32_t packedIndexCount = 0;
    std::uint32_t packedDrawCount = 0;
    if (!readValue(input, textureCount) ||
        !readValue(input, meshCount) ||
        !readValue(input, instanceCount) ||
        !readValue(input, landscapeCellCount) ||
        !readValue(input, waterPatchCount) ||
        !readValue(input, lightCount) ||
        !readValue(input, unresolvedRefCount)) {
        return false;
    }
    if (!readValue(input, packedVertexCount) ||
        !readValue(input, packedIndexCount) ||
        !readValue(input, packedDrawCount)) {
        return false;
    }
    if (!readExact(input, scene.boundsMin, sizeof(scene.boundsMin)) ||
        !readExact(input, scene.boundsMax, sizeof(scene.boundsMax))) {
        return false;
    }
    scene.sourceTextureCount = textureCount;
    scene.sourceMeshCount = meshCount;
    scene.sourceInstanceCount = instanceCount;
    scene.sourceLandscapeCellCount = landscapeCellCount;
    scene.sourceWaterPatchCount = waterPatchCount;
    scene.sourceLightCount = lightCount;
    scene.sourceUnresolvedRefCount = unresolvedRefCount;

    if (!countFitsInStream(input, textureCount, 12u)) {
        return false;
    }
    scene.textures.resize(textureCount);
    for (ImportedSceneTexture& texture : scene.textures) {
        if (!readString(input, texture.sourcePath) ||
            !readValue(input, texture.width) ||
            !readValue(input, texture.height) ||
            !readValue(input, texture.mipLevelCount)) {
            return false;
        }
        std::uint8_t formatValue = 0;
        if (!readValue(input, formatValue) || formatValue > kImportedSceneMaxTextureFormat) {
            setLastImportedSceneError(
                "Invalid texture format in imported scene file: " + inputPath.string());
            return false;
        }
        texture.format = static_cast<TextureFormat>(formatValue);
        std::uint32_t rgbaSize = 0;
        if (!readValue(input, rgbaSize)) {
            return false;
        }
        if (!countFitsInStream(input, static_cast<std::uint32_t>(rgbaSize), 1u)) {
            return false;
        }
        texture.rgba8.resize(rgbaSize);
        if (rgbaSize != 0 && !readExact(input, texture.rgba8.data(), rgbaSize)) {
            return false;
        }
    }

    if (!countFitsInStream(input, meshCount, 16u)) {
        return false;
    }
    scene.meshes.resize(meshCount);
    for (ImportedSceneMesh& mesh : scene.meshes) {
        std::uint32_t vertexCount = 0;
        std::uint32_t indexCount = 0;
        std::uint32_t partCount = 0;
        if (!readString(input, mesh.name) ||
            !readValue(input, vertexCount) ||
            !readValue(input, indexCount) ||
            !readValue(input, partCount)) {
            return false;
        }
        // 32 bytes is the pre-v19 vertex (8 floats); v21+ records are larger.
        if (!countFitsInStream(input, vertexCount, 32u) ||
            !countFitsInStream(input, indexCount, 4u) ||
            !countFitsInStream(input, partCount, 12u)) {
            return false;
        }
        mesh.vertices.resize(vertexCount);
        mesh.indices.resize(indexCount);
        mesh.parts.resize(partCount);
        if (!readMeshVertexArray(input, mesh.vertices)) {
            return false;
        }
        if (indexCount != 0 &&
            !readExact(input, mesh.indices.data(), mesh.indices.size() * sizeof(std::uint32_t))) {
            return false;
        }
        if (partCount != 0 &&
            !readExact(input, mesh.parts.data(), mesh.parts.size() * sizeof(ImportedSceneMeshPart))) {
            return false;
        }
    }

    scene.instances.resize(instanceCount);
    for (ImportedSceneInstance& instance : scene.instances) {
        std::uint8_t initiallyVisible = 1u;
        if (!readValue(input, instance.meshIndex) ||
            !readExact(input, instance.transform, sizeof(instance.transform)) ||
            !readString(input, instance.sourceId) ||
            !readString(input, instance.modelPath) ||
            !readValue(input, instance.sourceReferenceFormId) ||
            !readString(input, instance.sourceReferenceIdentity) ||
            !readValue(input, initiallyVisible) || initiallyVisible > 1u) {
            return false;
        }
        instance.initiallyVisible = initiallyVisible != 0u;
    }

    scene.landscapeCells.resize(landscapeCellCount);
    for (ImportedSceneLandscapeCell& cell : scene.landscapeCells) {
        std::uint32_t heightCount = 0;
        std::uint32_t textureIndexCount = 0;
        if (!readValue(input, cell.gridX) ||
            !readValue(input, cell.gridY) ||
            !readValue(input, heightCount) ||
            !readValue(input, textureIndexCount)) {
            return false;
        }
        cell.heights.resize(heightCount);
        cell.textureIndices.resize(textureIndexCount);
        if (heightCount != 0 &&
            !readExact(input, cell.heights.data(), cell.heights.size() * sizeof(float))) {
            return false;
        }
        if (textureIndexCount != 0 &&
            !readExact(input, cell.textureIndices.data(), cell.textureIndices.size() * sizeof(std::uint16_t))) {
            return false;
        }
    }

    scene.waterPatches.resize(waterPatchCount);
    if (waterPatchCount != 0 &&
        !readExact(input, scene.waterPatches.data(), scene.waterPatches.size() * sizeof(ImportedSceneWaterPatch))) {
        return false;
    }

    scene.lights.resize(lightCount);
    for (ImportedSceneLight& light : scene.lights) {
        if (!readString(input, light.sourceId) ||
            !readExact(input, light.position, sizeof(light.position)) ||
            !readExact(input, light.color, sizeof(light.color)) ||
            !readValue(input, light.radius) ||
            !readValue(input, light.intensity) ||
            !readValue(input, light.flags)) {
            return false;
        }
    }

    scene.unresolvedRefs.resize(unresolvedRefCount);
    for (ImportedSceneCellRef& ref : scene.unresolvedRefs) {
        if (!readString(input, ref.refId) ||
            !readString(input, ref.modelPath) ||
            !readExact(input, ref.position, sizeof(ref.position)) ||
            !readExact(input, ref.rotationRadians, sizeof(ref.rotationRadians)) ||
            !readValue(input, ref.scale)) {
            return false;
        }
    }

    if (!countFitsInStream(input, packedVertexCount, 32u) ||
        !countFitsInStream(input, packedIndexCount, 4u) ||
        !countFitsInStream(input, packedDrawCount, sizeof(ImportedScenePackedDraw))) {
        return false;
    }
    scene.packedVertices.resize(packedVertexCount);
    scene.packedIndices.resize(packedIndexCount);
    scene.packedDraws.resize(packedDrawCount);
    if (!readPackedVertexArray(input, scene.packedVertices)) {
        return false;
    }
    if (packedIndexCount != 0 &&
        !readExact(input, scene.packedIndices.data(), scene.packedIndices.size() * sizeof(std::uint32_t))) {
        return false;
    }
    if (packedDrawCount != 0 && !readPackedDrawArray(input, scene.packedDraws)) {
        return false;
    }

    std::uint32_t pageRangeCount = 0;
    if (!readValue(input, pageRangeCount)) {
        return false;
    }
    scene.pageRanges.resize(pageRangeCount);
    if (pageRangeCount != 0 &&
        !readExact(input, scene.pageRanges.data(), scene.pageRanges.size() * sizeof(ImportedScenePageRange))) {
        return false;
    }
    if (scene.pageRanges.empty() && scene.packedDraws.size() > 1u) {
        // A cook that skipped paging draws the whole scene every frame; rebuild
        // the culling pages so it still gets per-page frustum culling.
        buildImportedScenePageRanges(scene);
    }

    if (!readSceneMaterials(input, scene.materials)) {
        return false;
    }
    // After materials, matching the write order in saveImportedScene.
    if (!readSceneDoors(input, scene.doors)) {
        setLastImportedSceneError("Failed to read imported scene doors: " + inputPath.string());
        return false;
    }
    std::uint8_t authored = 0;
    if (!readValue(input, authored)) {
        setLastImportedSceneError(
            "Failed to read imported scene alpha-authored flag: " + inputPath.string());
        return false;
    }
    scene.alphaFlagsAuthored = authored != 0u;
    if (!readSceneParticleEmitters(input, scene.particleEmitters, version)) {
        setLastImportedSceneError(
            "Failed to read imported scene particle emitters: " + inputPath.string());
        return false;
    }
    scene.sourceParticleEmitterCount =
        static_cast<std::uint32_t>(scene.particleEmitters.size());
    if (!readSceneRigidAnimations(input, scene.rigidAnimations)) {
        setLastImportedSceneError(
            "Failed to read imported-scene rigid animations: " + inputPath.string());
        return false;
    }
    if (!readSceneCollision(input, scene.collisionTriangles)) {
        setLastImportedSceneError(
            "Failed to read imported scene collision: " + inputPath.string());
        return false;
    }

    if (version>=35u && !readTerrainNormalSection(input,scene,meshCount,!scene.meshes.empty())) {
        setLastImportedSceneError("Invalid terrain normal bindings: " + inputPath.string());
        return false;
    }
    if (version >= 36u && !readLightingSection(input,scene,meshCount)) {
        g_lastImportedSceneError = "invalid NIF lighting material section";
        return false;
    }
    if (version >= 37u && !readCubeSection(input,scene)) {
        setLastImportedSceneError("Invalid cubemap section"); return false;
    }
    if (version >= 39u && !readMaterialAnimations(input,scene)) {
        setLastImportedSceneError("Invalid material animation section"); return false;
    }

    if (version >= 40u && !readTerrainSurfaceSection(input, scene, meshCount)) {
        setLastImportedSceneError("Invalid terrain surface section"); return false;
    }
    if (version >= 41u && !readEffectSequences(input, scene)) {
        setLastImportedSceneError("Invalid effect sequence section"); return false;
    }
    applyTextureAlphaCutoutFlags(scene);
    // Paired with the call above: that one infers a mode where none was
    // authored, this one corrects one that was authored wrong. Exactly one
    // of the two does anything for any given scene (they test
    // alphaFlagsAuthored in opposite senses).
    demoteFalseAlphaBlendFlags(scene);
    outScene = std::move(scene);
    return true;
}

bool loadImportedSceneRuntime(const std::filesystem::path& inputPath, ImportedScene& outScene) {
    g_lastImportedSceneError.clear();
    std::ifstream input(inputPath, std::ios::binary);
    if (!input) {
        setLastImportedSceneError("Failed to open imported scene file: " + inputPath.string());
        return false;
    }

    std::uint32_t magic = 0;
    std::uint32_t version = 0;
    if (!readValue(input, magic) || !readValue(input, version) || magic != kImportedSceneMagic) {
        setLastImportedSceneError("Invalid imported scene file header: " + inputPath.string());
        return false;
    }
    if (version < kMinSupportedImportedSceneVersion || version > kImportedSceneVersion) {
        setLastImportedSceneError(
            "Imported scene file version " + std::to_string(version) +
            " is unsupported; recook with the current odai_balmora_cooker (supported versions " +
            std::to_string(kMinSupportedImportedSceneVersion) + "-" +
            std::to_string(kImportedSceneVersion) + ")");
        return false;
    }

    ImportedScene scene{};
    scene.sourceFileVersion = version;
    if (!readString(input, scene.sourceTag)) {
        return false;
    }

    std::uint32_t textureCount = 0;
    std::uint32_t meshCount = 0;
    std::uint32_t instanceCount = 0;
    std::uint32_t landscapeCellCount = 0;
    std::uint32_t waterPatchCount = 0;
    std::uint32_t lightCount = 0;
    std::uint32_t unresolvedRefCount = 0;
    std::uint32_t packedVertexCount = 0;
    std::uint32_t packedIndexCount = 0;
    std::uint32_t packedDrawCount = 0;
    if (!readValue(input, textureCount) ||
        !readValue(input, meshCount) ||
        !readValue(input, instanceCount) ||
        !readValue(input, landscapeCellCount) ||
        !readValue(input, waterPatchCount) ||
        !readValue(input, lightCount) ||
        !readValue(input, unresolvedRefCount) ||
        !readValue(input, packedVertexCount) ||
        !readValue(input, packedIndexCount) ||
        !readValue(input, packedDrawCount)) {
        return false;
    }
    if (!readExact(input, scene.boundsMin, sizeof(scene.boundsMin)) ||
        !readExact(input, scene.boundsMax, sizeof(scene.boundsMax))) {
        return false;
    }
    scene.sourceTextureCount = textureCount;
    scene.sourceMeshCount = meshCount;
    scene.sourceInstanceCount = instanceCount;
    scene.sourceLandscapeCellCount = landscapeCellCount;
    scene.sourceWaterPatchCount = waterPatchCount;
    scene.sourceLightCount = lightCount;
    scene.sourceUnresolvedRefCount = unresolvedRefCount;

    if (!countFitsInStream(input, textureCount, 12u)) {
        return false;
    }
    scene.textures.resize(textureCount);
    for (ImportedSceneTexture& texture : scene.textures) {
        if (!readString(input, texture.sourcePath) ||
            !readValue(input, texture.width) ||
            !readValue(input, texture.height) ||
            !readValue(input, texture.mipLevelCount)) {
            return false;
        }
        std::uint8_t formatValue = 0;
        if (!readValue(input, formatValue) || formatValue > kImportedSceneMaxTextureFormat) {
            setLastImportedSceneError(
                "Invalid texture format in imported scene file: " + inputPath.string());
            return false;
        }
        texture.format = static_cast<TextureFormat>(formatValue);
        std::uint32_t rgbaSize = 0;
        if (!readValue(input, rgbaSize)) {
            return false;
        }
        if (!countFitsInStream(input, static_cast<std::uint32_t>(rgbaSize), 1u)) {
            return false;
        }
        texture.rgba8.resize(rgbaSize);
        if (rgbaSize != 0 &&
            !readExact(input, texture.rgba8.data(), texture.rgba8.size())) {
            return false;
        }
    }

    for (std::uint32_t i = 0; i < meshCount; ++i) {
        std::uint32_t vertexCount = 0;
        std::uint32_t indexCount = 0;
        std::uint32_t partCount = 0;
        if (!skipString(input) ||
            !readValue(input, vertexCount) ||
            !readValue(input, indexCount) ||
            !readValue(input, partCount)) {
            return false;
        }
        // The on-disk width and sizeof(ImportedSceneVertex) are the same thing
        // now that only one version is supported. They were not while older
        // layouts were readable, and getting it wrong here does not error -- it
        // over-skips and desyncs every section after the mesh block.
        const std::size_t vertexBytes =
            static_cast<std::size_t>(vertexCount) * sizeof(ImportedSceneVertex);
        const std::size_t indexBytes = static_cast<std::size_t>(indexCount) * sizeof(std::uint32_t);
        const std::size_t partBytes = static_cast<std::size_t>(partCount) * sizeof(ImportedSceneMeshPart);
        if ((vertexBytes != 0 && !skipExact(input, vertexBytes)) ||
            (indexBytes != 0 && !skipExact(input, indexBytes)) ||
            (partBytes != 0 && !skipExact(input, partBytes))) {
            return false;
        }
    }

    for (std::uint32_t i = 0; i < instanceCount; ++i) {
        std::uint32_t meshIndex = 0;
        std::uint32_t sourceReferenceFormId = 0u;
        std::uint8_t initiallyVisible = 1u;
        float transform[16] = {};
        if (!readValue(input, meshIndex) ||
            !readExact(input, transform, sizeof(transform)) ||
            !skipString(input) ||
            !skipString(input) ||
            !readValue(input, sourceReferenceFormId) ||
            !skipString(input) ||
            !readValue(input, initiallyVisible) || initiallyVisible > 1u) {
            return false;
        }
    }

    for (std::uint32_t i = 0; i < landscapeCellCount; ++i) {
        int gridX = 0;
        int gridY = 0;
        std::uint32_t heightCount = 0;
        std::uint32_t textureIndexCount = 0;
        if (!readValue(input, gridX) ||
            !readValue(input, gridY) ||
            !readValue(input, heightCount) ||
            !readValue(input, textureIndexCount)) {
            return false;
        }
        const std::size_t heightBytes = static_cast<std::size_t>(heightCount) * sizeof(float);
        const std::size_t textureIndexBytes = static_cast<std::size_t>(textureIndexCount) * sizeof(std::uint16_t);
        if ((heightBytes != 0 && !skipExact(input, heightBytes)) ||
            (textureIndexBytes != 0 && !skipExact(input, textureIndexBytes))) {
            return false;
        }
    }

    scene.waterPatches.resize(waterPatchCount);
    if (waterPatchCount != 0 &&
        !readExact(input, scene.waterPatches.data(), scene.waterPatches.size() * sizeof(ImportedSceneWaterPatch))) {
        return false;
    }

    scene.lights.resize(lightCount);
    for (ImportedSceneLight& light : scene.lights) {
        if (!readString(input, light.sourceId) ||
            !readExact(input, light.position, sizeof(light.position)) ||
            !readExact(input, light.color, sizeof(light.color)) ||
            !readValue(input, light.radius) ||
            !readValue(input, light.intensity) ||
            !readValue(input, light.flags)) {
            return false;
        }
    }

    for (std::uint32_t i = 0; i < unresolvedRefCount; ++i) {
        float position[3] = {};
        float rotation[3] = {};
        float scale = 1.0f;
        if (!skipString(input) ||
            !skipString(input) ||
            !readExact(input, position, sizeof(position)) ||
            !readExact(input, rotation, sizeof(rotation)) ||
            !readValue(input, scale)) {
            return false;
        }
    }

    if (!countFitsInStream(input, packedVertexCount, 32u) ||
        !countFitsInStream(input, packedIndexCount, 4u) ||
        !countFitsInStream(input, packedDrawCount, sizeof(ImportedScenePackedDraw))) {
        return false;
    }
    scene.packedVertices.resize(packedVertexCount);
    scene.packedIndices.resize(packedIndexCount);
    scene.packedDraws.resize(packedDrawCount);
    if (!readPackedVertexArray(input, scene.packedVertices)) {
        return false;
    }
    if ((packedIndexCount != 0 &&
         !readExact(input, scene.packedIndices.data(), scene.packedIndices.size() * sizeof(std::uint32_t))) ||
        (packedDrawCount != 0 &&
         !readExact(input, scene.packedDraws.data(), scene.packedDraws.size() * sizeof(ImportedScenePackedDraw)))) {
        return false;
    }
    std::uint32_t pageRangeCount = 0;
    if (!readValue(input, pageRangeCount)) {
        return false;
    }
    scene.pageRanges.resize(pageRangeCount);
    if (pageRangeCount != 0 &&
        !readExact(input, scene.pageRanges.data(), scene.pageRanges.size() * sizeof(ImportedScenePageRange))) {
        return false;
    }
    if (scene.pageRanges.empty() && scene.packedDraws.size() > 1u) {
        buildImportedScenePageRanges(scene);
    }
    if (!readSceneMaterials(input, scene.materials)) {
        return false;
    }
    // After materials, matching the write order in saveImportedScene.
    if (!readSceneDoors(input, scene.doors)) {
        setLastImportedSceneError("Failed to read imported scene doors: " + inputPath.string());
        return false;
    }
    std::uint8_t authored = 0;
    if (!readValue(input, authored)) {
        setLastImportedSceneError(
            "Failed to read imported scene alpha-authored flag: " + inputPath.string());
        return false;
    }
    scene.alphaFlagsAuthored = authored != 0u;
    if (!readSceneParticleEmitters(input, scene.particleEmitters, version)) {
        setLastImportedSceneError(
            "Failed to read imported scene particle emitters: " + inputPath.string());
        return false;
    }
    scene.sourceParticleEmitterCount =
        static_cast<std::uint32_t>(scene.particleEmitters.size());
    if (!readSceneRigidAnimations(input, scene.rigidAnimations)) {
        setLastImportedSceneError(
            "Failed to read imported-scene rigid animations: " + inputPath.string());
        return false;
    }
    if (!readSceneCollision(input, scene.collisionTriangles)) {
        setLastImportedSceneError(
            "Failed to read imported scene collision: " + inputPath.string());
        return false;
    }

    if (version>=35u && !readTerrainNormalSection(input,scene,meshCount,!scene.meshes.empty())) {
        setLastImportedSceneError("Invalid terrain normal bindings: " + inputPath.string());
        return false;
    }
    if (version >= 36u && !readLightingSection(input,scene,meshCount)) {
        g_lastImportedSceneError = "invalid NIF lighting material section";
        return false;
    }
    if (version >= 37u && !readCubeSection(input,scene)) {
        setLastImportedSceneError("Invalid cubemap section"); return false;
    }
    if (version >= 39u && !readMaterialAnimations(input,scene)) {
        setLastImportedSceneError("Invalid material animation section"); return false;
    }

    if (version >= 40u && !readTerrainSurfaceSection(input, scene, meshCount)) {
        setLastImportedSceneError("Invalid terrain surface section"); return false;
    }
    if (version >= 41u && !readEffectSequences(input, scene)) {
        setLastImportedSceneError("Invalid effect sequence section"); return false;
    }
    applyTextureAlphaCutoutFlags(scene);
    // Paired with the call above: that one infers a mode where none was
    // authored, this one corrects one that was authored wrong. Exactly one
    // of the two does anything for any given scene (they test
    // alphaFlagsAuthored in opposite senses).
    demoteFalseAlphaBlendFlags(scene);
    outScene = std::move(scene);
    return true;
}

bool exportImportedSceneTerrainObj(const ImportedScene& scene, const std::filesystem::path& outputObjPath) {
    g_lastImportedSceneError.clear();
    if (scene.meshes.empty()) {
        setLastImportedSceneError("Scene does not contain any meshes to export");
        return false;
    }
    const ImportedSceneMesh& mesh = scene.meshes.front();
    const std::filesystem::path parentPath = outputObjPath.parent_path();
    if (!parentPath.empty()) {
        std::error_code mkdirError;
        std::filesystem::create_directories(parentPath, mkdirError);
        if (mkdirError) {
            setLastImportedSceneError(
                "Failed to create OBJ output directory " + parentPath.string() + ": " + mkdirError.message());
            return false;
        }
    }
    std::ofstream output(outputObjPath, std::ios::trunc);
    if (!output) {
        setLastImportedSceneError("Failed to open OBJ output file for writing: " + outputObjPath.string());
        return false;
    }
    output << "o terrain\n";
    for (const ImportedSceneVertex& vertex : mesh.vertices) {
        output << "v " << vertex.position[0] << " " << vertex.position[1] << " " << vertex.position[2] << "\n";
    }
    for (const ImportedSceneVertex& vertex : mesh.vertices) {
        output << "vn " << vertex.normal[0] << " " << vertex.normal[1] << " " << vertex.normal[2] << "\n";
    }
    for (const ImportedSceneVertex& vertex : mesh.vertices) {
        output << "vt " << vertex.uv[0] << " " << (1.0f - vertex.uv[1]) << "\n";
    }
    for (const ImportedSceneMeshPart& part : mesh.parts) {
        output << "g terrain_part_" << part.textureIndex << "_" << part.firstIndex << "\n";
        for (std::uint32_t i = 0; i + 2u < part.indexCount; i += 3u) {
            const std::uint32_t i0 = mesh.indices[part.firstIndex + i] + 1u;
            const std::uint32_t i1 = mesh.indices[part.firstIndex + i + 1u] + 1u;
            const std::uint32_t i2 = mesh.indices[part.firstIndex + i + 2u] + 1u;
            output << "f "
                   << i0 << "/" << i0 << "/" << i0 << " "
                   << i1 << "/" << i1 << "/" << i1 << " "
                   << i2 << "/" << i2 << "/" << i2 << "\n";
        }
    }
    if (!output.good()) {
        setLastImportedSceneError("Failed while writing OBJ output file: " + outputObjPath.string());
        return false;
    }
    return true;
}


}  // namespace odai::importer
