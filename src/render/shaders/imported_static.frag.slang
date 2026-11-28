#include "../foliage_lighting_policy.h"
import camera_uniform;
import chunk_push_constants;
import pbr;
import sh_lighting;
import light_clusters;

[[vk::binding(0, 1)]]
Sampler2D<float4> bindlessTextures[];
[[vk::binding(1, 1)]]
SamplerCube<float4> bindlessCubes[];

// Fixed bindless slot for the fog-of-war R8 texture.
static const int kBindlessIndexFogMap = 10;

[[vk::binding(4, 0)]]
Sampler2DShadow shadowMap;

[[vk::binding(7, 0)]]
Sampler2D<float4> ssaoBlurTexture;

[[vk::binding(9, 0)]]
Sampler3D<float4> voxelGiVolume;

[[vk::binding(11, 0)]]
Sampler3D<float4> voxelGiOccupancyVolume;

// Clustered light culling: one 64-bit mask per cluster, written by
// light_cluster_cull.comp. See light_clusters.slang.
[[vk::binding(15, 0)]]
StructuredBuffer<uint2> clusterLightMask;

// One bit per uploaded local light, produced by the half-resolution contact
// trace and bilateral full-resolution resolve. The camera flag keeps mapped,
// RT and legacy scenes from reading stale data when the pass did not run.
[[vk::binding(16, 0)]]
StructuredBuffer<uint2> contactShadowMask;

// Quarter-resolution incident radiance plus the representative receiver guide.
// The main pass performs the bilateral gather so there is no full-resolution
// GI resolve buffer or extra bandwidth pass.
[[vk::binding(17, 0)]]
StructuredBuffer<uint4> screenSpaceGiRecords;

#ifdef ODAI_RT_SHADOWS
[[vk::binding(12, 0)]]
RaytracingAccelerationStructure shadowScene;
#endif

// Mirrors the packed material layout in src/import/imported_scene.h; change
// both together. Geometry cooked before materials existed has flags == 0, so
// the PBR bit stays clear and shading falls back to the legacy diffuse chain.
static const uint kImportedMaterialFlagAlphaTest = 1u;
static const uint kImportedMaterialFlagTerrain = 2u;
static const uint kImportedMaterialFlagPbr = 4u;
static const uint kImportedMaterialFlagVertexColorTint = 8u;
static const uint kImportedMaterialFlagTerrainLayers = 16u;
// Bits 5 and 6 never affect shading -- the CPU resolves them into a pipeline
// choice (blend state, cull mode) before the draw is issued, so nothing below
// reads them. They are declared here only so the MaterialFlags debug view can
// show what the importer decided, which is the whole question when a surface
// renders as a black slab where it should be transparent.
static const uint kImportedMaterialFlagAlphaBlend = 32u;
static const uint kImportedMaterialFlagTwoSided = 64u;
// kImportedSceneMaterialFlagUnlit -- BSShaderNoLightingProperty.
static const uint kImportedMaterialFlagUnlit = 128u;
// Context-dependent bit 8: terrain never sets PBR, so it can identify TES3's
// normalized VTEX reconstruction without consuming serialized flag space.
static const uint kImportedMaterialFlagTerrainNormalizedLayers = 256u;
static const uint kImportedMaterialFlagDistantLodTessellation = (1u << 10u);
static const uint kImportedMaterialFlagDistantLodSnow = (1u << 11u);
static const uint kImportedMaterialRoughnessShift = 8u;
static const uint kImportedMaterialMetallicShift = 16u;
static const uint kImportedMaterialChannelMask = 0xffu;
static const uint kInvalidImportedTextureIndex = 0xffffffffu;

// Named material library. Bits 24-31 of the flags word index this table; 0 means
// "no library material" and the legacy bits 8-23 are used instead. Mirrored from
// src/import/imported_material.h -- the shared struct must stay 160 bytes and keep
// this field order, because the CPU side memcpys the whole table in.
//
// Slot 0 is a reserved sentinel and is never read: it exists so the index stored
// in the vertex flags and the index into this array are the same number, with no
// -1 to reproduce identically here, in the packer and in the loader.
static const uint kImportedMaterialIndexShift = 24u;
static const uint kImportedMaterialIndexMask = 0xffu;

import imported_material_table;

uint importedMaterialIndex(uint flags)
{
    return (flags >> kImportedMaterialIndexShift) & kImportedMaterialIndexMask;
}

bool importedMaterialHasPbr(uint flags)
{
    return (flags & kImportedMaterialFlagPbr) != 0u;
}

PbrSurface unpackImportedMaterial(uint flags)
{
    PbrSurface surface;
    surface.metallic = 0.0;
    surface.roughness = 1.0;
    if (!importedMaterialHasPbr(flags))
    {
        return surface;
    }
    surface.roughness =
        float((flags >> kImportedMaterialRoughnessShift) & kImportedMaterialChannelMask) / 255.0;
    surface.metallic =
        float((flags >> kImportedMaterialMetallicShift) & kImportedMaterialChannelMask) / 255.0;
    return surface;
}

// Resolves a surface through the material library when the flags carry an index,
// and through the legacy per-vertex bits otherwise. The packer forces the PBR bit
// whenever it writes a nonzero index, so callers can keep testing
// importedMaterialHasPbr() as the single "is this PBR" condition.
PbrSurface resolveImportedMaterial(uint flags, out float3 baseColorTint, out float3 emissive)
{
    baseColorTint = float3(1.0, 1.0, 1.0);
    emissive = float3(0.0, 0.0, 0.0);

    const uint index = importedMaterialIndex(flags);
    if (index == 0u)
    {
        return unpackImportedMaterial(flags);
    }

    const GpuImportedMaterial entry = importedMaterials[index];
    baseColorTint = entry.baseColorMetallic.rgb;
    emissive = entry.emissiveRoughness.rgb;

    PbrSurface surface;
    surface.metallic = saturate(entry.baseColorMetallic.w);
    surface.roughness = saturate(entry.emissiveRoughness.w);
    return surface;
}

// Applies a renderer preset only to the legacy path. An authored material is a
// stronger statement than a global look and must never be overwritten.
PbrSurface resolveImportedMaterialWithDefaults(
    uint flags, out float3 baseColorTint, out float3 emissive, out bool usePbr)
{
    PbrSurface surface = resolveImportedMaterial(flags, baseColorTint, emissive);
    usePbr = importedMaterialHasPbr(flags);
    const bool authoredNoSpecular = (flags & ((1u << 15u) | 4u)) == (1u << 15u);
    if (!usePbr && !authoredNoSpecular && camera.importedPbrConfig.w > 0.5)
    {
        const bool terrain = (flags & kImportedMaterialFlagTerrain) != 0u;
        surface.roughness = saturate(terrain
            ? camera.importedPbrConfig.y
            : camera.importedPbrConfig.x);
        surface.metallic = saturate(camera.importedPbrConfig.z);
        usePbr = true;
    }
    return surface;
}

struct FragmentInput
{
    float4 inScreenPosition : SV_Position;
    float3 inWorldPosition : TEXCOORD0;
    float3 inWorldNormal : TEXCOORD1;
    // .rgb the authored linear tint, .a the authored vertex alpha. See
    // ImportedSceneVertex::colorAlpha -- the alpha is what feathers a placed
    // road into the ground under it, and it multiplies the texture's own alpha
    // BEFORE the alpha test below.
    float4 inColor : TEXCOORD2;
    float2 inUv : TEXCOORD3;
    nointerpolation uint inTextureIndex : TEXCOORD4;
    nointerpolation uint inFlags : TEXCOORD5;
    nointerpolation uint4 inLayerTextures : TEXCOORD6;
    float4 inLayerWeights : TEXCOORD7;
    nointerpolation uint4 terrainNormals : TEXCOORD8;
    nointerpolation uint terrainNormal4 : TEXCOORD9;
    nointerpolation uint lightingMaterial : TEXCOORD10;
    nointerpolation uint4 terrainSurface : TEXCOORD11;
    nointerpolation uint terrainSurface4 : TEXCOORD12;
    float3 modelBasisX : TEXCOORD13;
    float3 modelBasisY : TEXCOORD14;
    float3 modelBasisZ : TEXCOORD15;
};

// Shared by albedo and normal blending so boundaries stay aligned.
float authoredTerrainLayerWeight(FragmentInput input, uint layer)
{
    const float raw = saturate(input.inLayerWeights[layer]);
    if ((input.inFlags & kImportedMaterialFlagTerrainNormalizedLayers) != 0u)
        return raw;
    const float2 uv = input.inWorldPosition.xz;
    const float noise = terrainBlendNoise(uv / max(camera.terrainBlendConfig.y, 1.0)) * 0.65
        + terrainBlendNoise(uv / max(camera.terrainBlendConfig.z, 1.0)) * 0.35 - 0.5;
    const float perturbed = saturate(raw + noise * max(camera.terrainBlendConfig.w, 0.0)
        * (1.0 - abs(raw * 2.0 - 1.0)));
    return lerp(perturbed, smoothstep(0.22, 0.78, perturbed), saturate(camera.terrainBlendConfig.x));
}

float3 sampleAuthoredNormal(uint textureIndex, float2 uv)
{
    if (textureIndex == kInvalidImportedTextureIndex) return float3(0.0, 0.0, 1.0);
    const float2 xy = bindlessTextures[textureIndex].Sample(uv).xy * 2.0 - 1.0;
    return normalize(float3(xy, max(sqrt(saturate(1.0 - dot(xy, xy))), 0.001)));
}

// Bethesda static NIFs provide tangent-space normals in BSShaderTextureSet
// slot 1, but the imported vertex stream intentionally carries no tangent.
// Reconstruct the cotangent frame from position/UV derivatives in the fragment
// instead. This is stable across instancing and rigid animation, and lets the
// static normal-map slot use the non-terrain layer field. Terrain has an
// explicit base-plus-overlay normal binding alongside its albedo layers.
float3 sampleTerrainNormal(uint textureIndex, uint properties, float2 uv,
    float3 tangent, float3 bitangent, float3 geometricNormal)
{
    if (textureIndex == kInvalidImportedTextureIndex) return float3(0, 0, 1);
    if ((properties & 0x400u) == 0u) return sampleAuthoredNormal(textureIndex, uv);
    // LAND is in world coordinates: Bethesda model-space normal XYZ is Z-up.
    const float3 source = bindlessTextures[NonUniformResourceIndex(textureIndex)].Sample(uv).rgb * 2.0 - 1.0;
    const float3 world = normalize(float3(source.x, source.z, -source.y));
    return float3(dot(world, tangent), dot(world, bitangent), dot(world, geometricNormal));
}

float3 applyAuthoredStaticNormalMap(FragmentInput input, float3 geometricNormal, float2 surfaceUv)
{
    if ((input.inFlags & ((1u << 14u) | 4u)) == (1u << 14u) && input.inLayerTextures.x != kInvalidImportedTextureIndex) {
        // Skyrim MSN uses image axes (X, -Z, Y), not NIF XYZ. Decode into
        // NIF model space before applying the imported, animated basis.
        // Treating RGB as XYZ tilted the back/leg normals toward the ground.
        const float3 n = bindlessTextures[NonUniformResourceIndex(input.inLayerTextures.x)].Sample(input.inUv).rgb * 2.0 - 1.0;
        const float3 modelNormal = float3(n.x, n.z, -n.y);
        const float3 world = input.modelBasisX * modelNormal.x +
            input.modelBasisY * modelNormal.y + input.modelBasisZ * modelNormal.z;
        return dot(world, world) > 1e-8 ? normalize(world) : geometricNormal;
    }

    if (input.lightingMaterial != kInvalidImportedTextureIndex &&
        (importedMaterials[input.lightingMaterial].sourceFlags.x & (1u << 12u)) != 0u)
        return geometricNormal; // model-space maps require an authored basis path

    const uint staticNormalTexture = input.lightingMaterial != kInvalidImportedTextureIndex
        ? importedMaterials[input.lightingMaterial].textures.x : input.inLayerTextures[0];
    const bool terrain = any(input.terrainNormals != uint4(kInvalidImportedTextureIndex)) ||
        input.terrainNormal4 != kInvalidImportedTextureIndex;
    if (!terrain && ((input.inFlags & kImportedMaterialFlagTerrainLayers) != 0u ||
        staticNormalTexture == kInvalidImportedTextureIndex))
    {
        return geometricNormal;
    }

    const float3 dpdx = ddx(input.inWorldPosition);
    const float3 dpdy = ddy(input.inWorldPosition);
    const float2 duvdx = ddx(input.inUv);
    const float2 duvdy = ddy(input.inUv);
    const float determinant = (duvdx.x * duvdy.y) - (duvdx.y * duvdy.x);
    if (abs(determinant) < 1.0e-8)
    {
        return geometricNormal;
    }

    float3 tangent = normalize((dpdx * duvdy.y - dpdy * duvdx.y) / determinant);
    tangent = normalize(tangent - geometricNormal * dot(geometricNormal, tangent));
    // UV determinant alone includes screen-space winding. Compare against the
    // actual increasing-V derivative to preserve mirrored UVs and back faces.
    const float3 authoredBitangent = (dpdy * duvdx.x - dpdx * duvdy.x) / determinant;
    const float handedness = dot(cross(geometricNormal, tangent), authoredBitangent) < 0.0 ? -1.0 : 1.0;
    const float3 bitangent = normalize(cross(geometricNormal, tangent)) * handedness;
    float3 tangentNormal = terrain
        ? sampleTerrainNormal(input.terrainNormals[0], input.terrainSurface[0], input.inUv, tangent, bitangent, geometricNormal)
        : sampleAuthoredNormal(staticNormalTexture, surfaceUv);
    if (terrain)
    {
        for (uint layer = 0u; layer < 4u; ++layer)
        {
            if (input.inLayerTextures[layer] == kInvalidImportedTextureIndex) continue;
            const uint normalIndex = layer < 3u ? input.terrainNormals[layer + 1u] : input.terrainNormal4;
            // Missing normals are flat, so opaque overlays suppress the base relief.
            const uint props = layer < 3u ? input.terrainSurface[layer + 1u] : input.terrainSurface4;
            tangentNormal = lerp(tangentNormal, sampleTerrainNormal(normalIndex, props, input.inUv, tangent, bitangent, geometricNormal),
                authoredTerrainLayerWeight(input, layer));
        }
        tangentNormal = normalize(tangentNormal);
    }
    return normalize((tangent * tangentNormal.x) +
                     (bitangent * tangentNormal.y) +
                     (geometricNormal * tangentNormal.z));
}

// A two-sided surface's BACK face has the front face's normal, and nothing
// downstream fixes it.
//
// Fallout marks a great deal of geometry DRAW_BOTH via NiStencilProperty --
// fences, foliage cards, tent canvas, signs -- and the renderer honours it all
// the way to a VK_CULL_MODE_NONE pipeline. What it never did was flip the
// normal, so the back of every one of those surfaces shades with a normal
// pointing away from the viewer: N.L clamps to zero for any sun in front of it,
// and the face renders as flat ambient, i.e. near-black, regardless of where
// the sun is. It reads as "that mesh has a black slab attached to it".
//
// Gated on the material flag rather than applied to every backface, because a
// single-sided mesh only shows one when culling is switched off deliberately
// (ODAI_DEBUG_NO_CULL) and flipping there would hide the very thing that
// debug view exists to show.
float3 resolveShadingNormal(float3 worldNormal, uint flags, bool isFrontFace)
{
    const float3 normal = normalize(worldNormal);
    const bool flip = !isFrontFace && ((flags & kImportedMaterialFlagTwoSided) != 0u);
    return flip ? -normal : normal;
}

// AO is stored at half resolution. Use the actual render extent for UVs so
// odd-sized targets do not shift the contact regions by a pixel.
float sampleSsaoAmbientFactor(float4 screenPosition)
{
    // Main-camera screen-space buffers cannot describe the mirrored view.
    if (chunkPc.cascadeData.x > 0.5) return 1.0;
    const float2 fullResolutionExtent = max(camera.contactShadowConfig.xy, float2(1.0, 1.0));
    const float2 ssaoUv = clamp(screenPosition.xy / fullResolutionExtent, float2(0.0, 0.0), float2(1.0, 1.0));
    const float ssaoRaw = clamp(ssaoBlurTexture.SampleLevel(ssaoUv, 0.0).x, 0.0, 1.0);
    const float ssaoIntensity = clamp(camera.shadowConfig2.z, 0.0, 4.0);
    const float ssaoEnable = step(0.5, camera.shadowVoxelGridSize.w);
    return lerp(1.0, pow(max(ssaoRaw, 0.001), ssaoIntensity), ssaoEnable);
}

// Aerial perspective: distance haze, so a landscape reads as deep instead of
// flat.
//
// Not a fog constant. Extinction is wavelength-dependent (blue survives least,
// so distant terrain shifts toward the sky) and the inscattered light warms
// toward the sun, which is what makes a hill lit from behind glow at its edge.
// Both fall straight out of the same sun colour and sky strengths the skybox
// shades with, so the horizon and the terrain in front of it agree instead of
// meeting at a visible seam.
//
// Exterior only: an interior has no kilometres of air between the surface and
// the eye, and applying it there washes rooms out at their far wall.
// Value noise for breaking up terrain blend boundaries. Hash-based rather than a
// texture: this is sampled once per fragment and a dependent texture read would
// cost more than the arithmetic.
float terrainBlendHash(float2 p)
{
    float2 wrapped = frac(p * float2(123.34, 345.45));
    wrapped += dot(wrapped, wrapped + 34.345);
    return frac(wrapped.x * wrapped.y);
}

float terrainBlendNoise(float2 p)
{
    const float2 cell = floor(p);
    float2 f = frac(p);
    f = f * f * (3.0 - (2.0 * f));
    const float a = terrainBlendHash(cell);
    const float b = terrainBlendHash(cell + float2(1.0, 0.0));
    const float c = terrainBlendHash(cell + float2(0.0, 1.0));
    const float d = terrainBlendHash(cell + float2(1.0, 1.0));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

float3 applyAerialPerspective(float3 shaded, float3 worldPosition, float3 viewDirection)
{
    // Distance at which roughly 1/e of the surface's own colour survives. ~15000
    // Bethesda units is a little over 200 m: far enough that near geometry is
    // untouched, close enough that the far ridges of a cooked region sit back.
    //
    // An authored weather overrides it, because the record knows better: WTHR's
    // fog-far is the distance the weather is meant to be seen through, and it
    // ranges over an order of magnitude (25000 units for a toxic haze, 200000
    // for a clear western sky). Held at the constant, a clear day put Goodsprings
    // 1500 units away behind the same wall of air as a dust storm.
    //
    // The 1.4 pairs with tone_map.frag.slang's volumetric fog, which calibrates
    // its density the same way: the two atmospheres compose, so each takes half
    // the optical depth the record asks for at its fog-far distance.
    const float weatherWeight = saturate(camera.weatherSkyUpper.w);
    const float authoredFogFar = camera.weatherFog.w;
    // The DISTANCE is taken from the record whenever one is published, without
    // the weight -- unlike the colours below, which do lerp. A caller can then
    // say "this world is seen through 200 km of clear air" while leaving the
    // procedural sky gradient alone, which is what Oblivion's worldspaces need:
    // they name no climate, so nothing sets a colour, and the 15000-unit
    // fallback (~214 m, a dust-storm value) put Anvil behind a wall of milk.
    // FNV publishes weight 1 whenever it publishes a fog-far at all, so this is
    // byte-identical there.
    const float kAerialEFoldDistance =
        (authoredFogFar > 1.0) ? (authoredFogFar / 1.4) : 15000.0;
    const float3 cameraPosition = camera.shadowVoxelGridSize.xyz;
    const float viewDistance = length(worldPosition - cameraPosition);
    const float3 toSun = -normalize(camera.sunDirectionIntensity.xyz);

    // Blue extinguishes least, so it dominates what comes back from the air.
    const float3 extinctionPerUnit =
        float3(1.35, 1.12, 0.85) / kAerialEFoldDistance;
    const float3 transmittance = exp(-viewDistance * extinctionPerUnit);

    // Forward scattering: looking toward the sun through air brightens and warms
    // it. pow(,6) keeps the effect close to the sun rather than tinting the
    // whole sky.
    const float sunAlignment = saturate(dot(viewDirection, toSun));
    // The haze has to be the colour of the sky it hangs under. This constant is
    // a clear-blue-sky assumption, and under an authored weather it is simply
    // the wrong colour -- it washed a sunset town blue-grey while the sky above
    // it burned orange. WTHR's Fog channel is the authored answer, sampled at
    // this hour, and weight 0 leaves every other game byte-identical.
    const float3 skyInscatter =
        lerp(float3(0.40, 0.56, 0.82), camera.weatherFog.xyz, weatherWeight);
    const float3 sunInscatter = float3(1.00, 0.86, 0.66);
    const float3 inscatterColor =
        lerp(skyInscatter, sunInscatter, pow(sunAlignment, 6.0) * 0.85);

    // Scaled by the sun's own colour and the sky's rayleigh strength so dusk
    // haze goes warm and night haze goes dark, instead of staying daylight blue.
    const float skyStrength = max(camera.skyConfig0.x, 0.01);
    const float sunLuminance = dot(camera.sunColorShadow.xyz, float3(0.30, 0.59, 0.11));
    const float3 inscatter =
        inscatterColor * (skyStrength * 0.42) * max(sunLuminance, 0.03);

    return (shaded * transmittance) + (inscatter * (float3(1.0, 1.0, 1.0) - transmittance));
}

float4 sampleImportedAlbedo(FragmentInput input)
{
    const bool disableTextures = chunkPc.cascadeData.z > 0.5;
    if (input.inTextureIndex == kInvalidImportedTextureIndex)
    {
        // Untextured is not by itself a defect -- terrain quadrants and
        // vertex-coloured geometry take this path deliberately -- so the
        // highlight is opt-in rather than the default.
        if (chunkPc.materialParams.z > 0.5)
        {
            return float4(1.0, 0.0, 1.0, 1.0);
        }
        return float4(input.inColor.rgb, input.inColor.a);
    }
    float4 sampled = bindlessTextures[input.inTextureIndex].Sample(input.inUv);
    // The authored LOD atlas supplies land cover; Skyrim's shared noise map
    // restores smaller detail without repeating or replacing that atlas.
    // Three repeats per four-cell tile, aligned in world space across seams.
    if (uint(round(input.inLayerWeights.z * 255.0)) == 128u &&
        input.inLayerTextures.z != kInvalidImportedTextureIndex &&
        (input.inFlags & kImportedMaterialFlagTerrainLayers) == 0u) {
        const float2 detailUv = float2(input.inWorldPosition.x, -input.inWorldPosition.z) * (3.0 / 16384.0);
        const float detail = bindlessTextures[input.inLayerTextures.z].Sample(detailUv).r;
        sampled.rgb *= clamp(1.0 + 2.0 * (detail - input.inLayerWeights.w), 0.5, 1.5);
    }
    // VERTEX ALPHA MODULATES TEXTURE ALPHA, and it has to happen before the
    // test rather than after it. Bethesda feathers a road, path or dirt patch
    // into the ground with an alpha-TESTED overlay whose texture alpha is
    // uniform and whose vertex alpha ramps across the fringe; applying it after
    // the test would keep the hard cut and only fade what survived.
    //
    // Mirrored EXACTLY in imported_static_depthonly.frag.slang and
    // imported_static_normaldepth.frag.slang. The merged depth prepass requires
    // all three to discard the same fragments -- one of them keeping a fragment
    // the others cut lays depth main then fails to shade, which renders as a
    // hole rather than as a disagreement.
    const uint paletteFlags = uint(round(input.inLayerWeights.z * 255.0));
    float effectOpacity = input.inColor.a;
    if (input.lightingMaterial != 0xffffffffu) {
        const GpuImportedMaterial material = importedMaterials[input.lightingMaterial];
        if (material.sourceFlags.z == 0xffffffffu && (material.sourceFlags.x & 64u) != 0u) {
            const float facing = abs(dot(normalize(input.inWorldNormal),
                normalize(camera.shadowVoxelGridSize.xyz - input.inWorldPosition)));
            const float delta = material.animationPalette.w - material.animationPalette.z;
            const float t = abs(delta) > 0.00001 ? saturate((facing - material.animationPalette.z) / delta) : 0.0;
            effectOpacity *= lerp(material.environment.z, material.environment.w, t);
        }
    }
    const bool effectPalette = (input.inFlags & kImportedMaterialFlagTerrainLayers) == 0u &&
        input.inLayerTextures.z != kInvalidImportedTextureIndex && paletteFlags > 0u && paletteFlags <= 3u;
    if (effectPalette) {
        // Skyrim effect palettes use source alpha and material/vertex opacity
        // as independent lookup coordinates; multiplying them first loses the ramp.
        if ((paletteFlags & 2u) != 0u) {
            sampled.a = bindlessTextures[input.inLayerTextures.z].Sample(
                clamp(float2(sampled.a, effectOpacity), 0.001, 0.999)).a;
        } else {
            sampled.a *= effectOpacity;
        }
        if ((paletteFlags & 1u) != 0u) {
            sampled.rgb = bindlessTextures[input.inLayerTextures.z].Sample(
                clamp(float2(sampled.g, input.inLayerWeights.w), 0.001, 0.999)).rgb;
        }
    } else {
        sampled.a *= effectOpacity;
    }
    // Fallout's NiAlphaProperty test mode is GREATER: a fragment survives when
    // its alpha is strictly above the authored threshold, so discard on <=.
    if ((input.inFlags & kImportedMaterialFlagAlphaTest) != 0u)
    {
        // With multisampling, preserve the filtered alpha ramp and convert it
        // into sample coverage. A binary discard here aliases the interior
        // edges of leaf cards because ordinary MSAA only sees the card's outer
        // triangles. fwidth keeps the transition about one pixel wide as the
        // foliage recedes; alpha-to-coverage in the pipeline turns this value
        // into a per-sample mask which the temporal resolve can stabilize.
        if (camera.importedExteriorConfig.w > 1.5 &&
            (input.inFlags & kImportedMaterialFlagAlphaBlend) == 0u)
        {
            const float alphaWidth = max(fwidth(sampled.a), 1.0e-4);
            sampled.a = saturate(
                ((sampled.a - chunkPc.materialParams.x) / alphaWidth) + 0.5);
        }
        else if (sampled.a <= chunkPc.materialParams.x)
        {
            // ODAI_DEBUG_ALPHATEST_HIGHLIGHT paints what would be cut away instead
            // of cutting it. ODAI_DEBUG_NO_ALPHATEST answers "is alpha test doing
            // this"; this answers "WHICH surface", which is the harder half when a
            // scene draws 490 alpha-tested shapes and only one of them is wrong.
            if (chunkPc.materialParams.y > 0.5)
            {
                return float4(1.0, 0.0, 1.0, 1.0);
            }
            discard;
        }
    }
    // Fallout's landscape is a base texture per quadrant with additional layers
    // alpha-blended over it (ATXT/VTXT) -- roads, gravel, and the transitions
    // between ground types. Without this the terrain is one flat texture per
    // 2048-unit quadrant with a hard seam at every quadrant boundary.
    //
    // Layers composite in order, each a straight lerp by its own weight, which
    // is what the game's own layer stack does. The weights are independent
    // opacities, NOT a partition of unity, so they must not be normalized: a
    // post where two layers are both fully opaque means the later one wins, not
    // that they are each half strength.
    if ((input.inFlags & kImportedMaterialFlagTerrainLayers) != 0u)
    {
        const bool continuation = (input.inFlags &
            (kImportedMaterialFlagTerrain | kImportedMaterialFlagAlphaBlend)) ==
            (kImportedMaterialFlagTerrain | kImportedMaterialFlagAlphaBlend);
        float coverage = 0.0;
        if (continuation) sampled = float4(0.0);
        for (uint layer = 0u; layer < 4u; ++layer)
        {
            const uint layerTexture = input.inLayerTextures[layer];
            const float rawWeight = saturate(input.inLayerWeights[layer]);
            if (layerTexture == kInvalidImportedTextureIndex || rawWeight <= 0.0)
            {
                continue;
            }
            const float layerWeight = authoredTerrainLayerWeight(input, layer);
            if (layerWeight <= 0.0)
            {
                continue;
            }
            const float4 layerSample = bindlessTextures[layerTexture].Sample(input.inUv);
            sampled = float4(lerp(sampled.rgb, layerSample.rgb, layerWeight), sampled.a);
            coverage = lerp(coverage, 1.0, layerWeight);
        }
        // Straight-alpha output of this batch reproduces the ordered layer
        // stack when blended over the earlier terrain pass. Coverage is
        // computed per fragment from the same opacities, not interpolated
        // separately from vertex coverage.
        if (continuation)
            sampled = float4(sampled.rgb / max(coverage, 1e-8), coverage * input.inColor.a);
    }
    if (disableTextures)
    {
        return float4(input.inColor.rgb, input.inColor.a);
    }
    // Vertex color modulates a textured surface only where the cooker says the
    // color is authored data (kImportedSceneMaterialFlagVertexColorTint). For
    // Fallout terrain that is LAND's VCLR: the baked ambient and regional
    // palette the game itself shades landscape with.
    //
    // The bit is what makes this safe to do unconditionally. This used to blend
    // 25% toward `sampled.rgb * inColor * 1.6` for *everything* textured, back
    // when the only colors reaching here were
    // buildImportedScenePackedRenderData's fallbacks — a hash of the model path
    // for instanced statics, a height ramp for terrain. Both are noise, both
    // biased dark with blue lowest, which is what made cooked scenes read dark,
    // warm and over-saturated with a per-model hue cast. Those fallbacks still
    // exist and still must not tint anything; they just no longer set the bit.
    //
    // Untextured geometry is unaffected either way: it returns inColor as its
    // albedo at the early-out above.
    if ((input.inFlags & kImportedMaterialFlagVertexColorTint) != 0u &&
        !(effectPalette && (paletteFlags & 1u) != 0u))
    {
        return float4(sampled.rgb * input.inColor.rgb, sampled.a);
    }
    if(effectPalette && (paletteFlags & 1u)!=0u && input.lightingMaterial!=0xffffffffu) {
        const GpuImportedMaterial material=importedMaterials[input.lightingMaterial];
        if(material.animationState.y!=0u) sampled.rgb*=material.animationPalette.y;
    }
    return sampled;
}

float3 applyOrganicDistantMountainSnow(
    float3 albedo, float3 worldPosition, float3 shadingNormal, uint flags)
{
    if ((flags & kImportedMaterialFlagDistantLodTessellation) == 0u)
    {
        return albedo;
    }

    // BTO splits mountains into a snowy and a bare-rock shape. That is useful
    // authored coverage, but its boundary follows the deliberately coarse LOD
    // triangles and UV islands. Use the shape as a BIAS, then resolve the
    // actual edge from world-space slope and two broad noise octaves. Both
    // shapes therefore agree at their seam and the transition no longer traces
    // a straight triangle or texture line.
    const bool authoredSnow = (flags & kImportedMaterialFlagDistantLodSnow) != 0u;
    const float slopeDeposit = smoothstep(0.30, 0.82, shadingNormal.y);
    const float coarse = terrainBlendNoise(worldPosition.xz * (1.0 / 1150.0));
    const float fine = terrainBlendNoise(worldPosition.xz * (1.0 / 330.0));
    const float breakup = ((coarse * 0.68) + (fine * 0.32)) - 0.5;
    const float coverage =
        (authoredSnow ? 0.28 : -0.08) +
        ((slopeDeposit - 0.5) * 0.38) +
        (breakup * 0.55);
    const float snowMask = smoothstep(0.18, 0.62, coverage);

    // Recover rock under the bright portion of MountainSlab02 before laying
    // snow back down. Otherwise the baked pale stripe remains visible even
    // where the organic mask says exposed rock. Preserve hue and fine texture;
    // only compress implausibly bright texels toward a weathered-rock range.
    const float luma = dot(albedo, float3(0.2126, 0.7152, 0.0722));
    const float rockLuma = min(luma, 0.30 + (luma * 0.45));
    const float3 exposedRock =
        albedo * (rockLuma / max(luma, 0.025)) * float3(0.94, 0.98, 1.02);
    const float3 snowColor = lerp(
        albedo, float3(0.72, 0.78, 0.84), 0.38);
    return lerp(exposedRock, snowColor, snowMask);
}

float3 sampleImportedVoxelGi(float3 worldPosition, float3 normal)
{
    if (camera.voxelGiGridExtentStrength.w <= 0.0) return float3(0.0);
    const float cellSize = max(camera.voxelGiGridOriginCellSize.w, 0.001);
    const float3 gridOrigin = camera.voxelGiGridOriginCellSize.xyz;
    const float3 gridExtent = max(camera.voxelGiGridExtentStrength.xyz, float3(cellSize, cellSize, cellSize));
    const float3 uvwCenter = (worldPosition - gridOrigin) / gridExtent;
    if (any(uvwCenter < float3(0.0, 0.0, 0.0)) || any(uvwCenter > float3(1.0, 1.0, 1.0)))
    {
        return float3(0.0, 0.0, 0.0);
    }

    const float3 uvwForward = (worldPosition + (normal * (cellSize * 0.55)) - gridOrigin) / gridExtent;
    const float3 uvwInterior = (worldPosition - (normal * (cellSize * 0.35)) - gridOrigin) / gridExtent;
    const float3 giCenter = voxelGiVolume.SampleLevel(uvwCenter, 0.0).xyz;
    const float3 giForward =
        (any(uvwForward < float3(0.0, 0.0, 0.0)) || any(uvwForward > float3(1.0, 1.0, 1.0)))
            ? giCenter
            : voxelGiVolume.SampleLevel(uvwForward, 0.0).xyz;

    const float interiorOccupancy =
        (any(uvwInterior < float3(0.0, 0.0, 0.0)) || any(uvwInterior > float3(1.0, 1.0, 1.0)))
            ? 0.0
            : voxelGiOccupancyVolume.SampleLevel(uvwInterior, 0.0).x;
    const float oneSidedBlend = (interiorOccupancy > 0.5) ? 1.0 : 0.0;
    const float3 baseBlend = (giCenter * 0.70) + (giForward * 0.30);
    const float3 oneSidedBlendTarget = (giCenter * 0.20) + (giForward * 0.80);
    return lerp(baseBlend, oneSidedBlendTarget, oneSidedBlend) *
        max(camera.voxelGiGridExtentStrength.w, 0.0);
}

float giLumaFromColor(float3 color)
{
    return dot(color, float3(0.2126, 0.7152, 0.0722));
}

float3 sampleImportedVoxelGiDebug(float3 worldPosition, float3 normal)
{
    const float cellSize = max(camera.voxelGiGridOriginCellSize.w, 0.001);
    const float3 gridOrigin = camera.voxelGiGridOriginCellSize.xyz;
    const float3 gridExtent = max(camera.voxelGiGridExtentStrength.xyz, float3(cellSize, cellSize, cellSize));
    const float3 uvwCenter = (worldPosition - gridOrigin) / gridExtent;
    if (any(uvwCenter < float3(0.0, 0.0, 0.0)) || any(uvwCenter > float3(1.0, 1.0, 1.0)))
    {
        return float3(0.0, 0.0, 0.0);
    }

    const float occupancyCenter = voxelGiOccupancyVolume.SampleLevel(uvwCenter, 0.0).x;
    if (occupancyCenter > 0.5)
    {
        return sampleImportedVoxelGi(worldPosition + (normal * (cellSize * 0.90)), normal);
    }
    return sampleImportedVoxelGi(worldPosition, normal);
}

float3 sampleImportedVoxelGiOccupancyAlbedo(float3 worldPosition, float3 normal)
{
    const float cellSize = max(camera.voxelGiGridOriginCellSize.w, 0.001);
    const float3 gridOrigin = camera.voxelGiGridOriginCellSize.xyz;
    const float3 gridExtent = max(camera.voxelGiGridExtentStrength.xyz, float3(cellSize, cellSize, cellSize));
    const float3 uvwCenter = (worldPosition - gridOrigin) / gridExtent;
    if (any(uvwCenter < float3(0.0, 0.0, 0.0)) || any(uvwCenter > float3(1.0, 1.0, 1.0)))
    {
        return float3(0.0, 0.0, 0.0);
    }

    const float probeDistance = cellSize * 0.90;
    const float3 uvwForward = (worldPosition + (normal * probeDistance) - gridOrigin) / gridExtent;
    const float3 uvwBack = (worldPosition - (normal * probeDistance) - gridOrigin) / gridExtent;
    const float4 center = voxelGiOccupancyVolume.SampleLevel(uvwCenter, 0.0);
    const float4 forward =
        (any(uvwForward < float3(0.0, 0.0, 0.0)) || any(uvwForward > float3(1.0, 1.0, 1.0)))
            ? center
            : voxelGiOccupancyVolume.SampleLevel(uvwForward, 0.0);
    const float4 back =
        (any(uvwBack < float3(0.0, 0.0, 0.0)) || any(uvwBack > float3(1.0, 1.0, 1.0)))
            ? center
            : voxelGiOccupancyVolume.SampleLevel(uvwBack, 0.0);

    float4 best = center;
    if (forward.x > best.x)
    {
        best = forward;
    }
    if (back.x > best.x)
    {
        best = back;
    }
    return (best.x > 0.5) ? saturate(best.yzw) : float3(0.0, 0.0, 0.0);
}

float3 voxelGiFalseColor(float t)
{
    const float x = clamp(t, 0.0, 1.0);
    if (x < 0.25) return lerp(float3(0.02, 0.02, 0.10), float3(0.00, 0.42, 1.00), x / 0.25);
    if (x < 0.50) return lerp(float3(0.00, 0.42, 1.00), float3(0.00, 0.95, 0.45), (x - 0.25) / 0.25);
    if (x < 0.75) return lerp(float3(0.00, 0.95, 0.45), float3(1.00, 0.92, 0.12), (x - 0.50) / 0.25);
    return lerp(float3(1.00, 0.92, 0.12), float3(1.00, 0.16, 0.12), (x - 0.75) / 0.25);
}

#ifdef ODAI_RT_SHADOWS
static const float kPi = 3.14159265;
static const float kGoldenAngle = 2.39996323;

float2 rtDiskSampleOffset(int sampleIndex, int sampleCount)
{
    const float count = max(float(sampleCount), 1.0);
    const float radius = sqrt((float(sampleIndex) + 0.5) / count);
    const float angle = (float(sampleIndex) + 1.0) * kGoldenAngle;
    return float2(cos(angle), sin(angle)) * radius;
}

float hashRtShadowRotation(float3 worldPosition)
{
    return frac(sin(dot(worldPosition, float3(12.9898, 78.233, 37.719))) * 43758.5453);
}

float2 rotateRtDiskOffset(float2 offset, float angle)
{
    const float s = sin(angle);
    const float c = cos(angle);
    return float2((offset.x * c) - (offset.y * s), (offset.x * s) + (offset.y * c));
}

float sampleRayTracedShadowRay(float3 origin, float3 direction, float tMin, float tMax)
{
    if (tMax <= tMin)
    {
        return 1.0;
    }

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = tMin;
    ray.TMax = tMax;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER> rayQuery;
    rayQuery.TraceRayInline(shadowScene, 0, 0xFF, ray);
    while (rayQuery.Proceed()) {}
    return (rayQuery.CommittedStatus() == COMMITTED_NOTHING) ? 1.0 : 0.0;
}

float sampleRayTracedPointLightShadow(
    float3 worldPosition,
    float3 normal,
    float3 lightDirection,
    float lightDistance,
    float ndotl)
{
    const float originBias = lerp(0.45, 0.18, saturate(ndotl));
    const float3 origin = worldPosition + (normal * originBias) + (lightDirection * 0.12);
    return sampleRayTracedShadowRay(origin, lightDirection, 0.03, max(lightDistance - 0.30, 0.03));
}

float sampleRayTracedDirectionalShadow(float3 worldPosition, float3 normal, float ndotl)
{
    const float shadowMapReceiverOffset =
        lerp(camera.shadowConfig0.x, camera.shadowConfig0.y, 0.35) * (1.0 + (1.0 - ndotl));
    const float normalOffset = clamp(shadowMapReceiverOffset * 4.0, 0.18, 0.85);
    const float3 toSun = -normalize(camera.sunDirectionIntensity.xyz);
    const float3 shadowSamplePosition = worldPosition + (normal * normalOffset) + (toSun * 0.12);
    const float tMin = 0.03;
    const float tMax = max(camera.shadowCascadeSplits.w * 8.0, 4096.0);
    const int sampleCount = clamp(int(camera.shadowConfig4.x + 0.5), 1, 8);
    const float sunAngularRadiusDegrees = max(camera.shadowConfig4.y, 0.0);
    const float coneRadius = tan(sunAngularRadiusDegrees * (kPi / 180.0));

    if (sampleCount <= 1 || coneRadius <= 1e-5)
    {
        return sampleRayTracedShadowRay(shadowSamplePosition, toSun, tMin, tMax);
    }

    const float3 basisUp = (abs(toSun.y) < 0.999) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    const float3 tangent = normalize(cross(basisUp, toSun));
    const float3 bitangent = cross(toSun, tangent);
    const float rotationAngle = hashRtShadowRotation(worldPosition) * (2.0 * kPi);

    float visibility = 0.0;
    [unroll]
    for (int sampleIndex = 0; sampleIndex < 8; ++sampleIndex)
    {
        if (sampleIndex >= sampleCount) break;
        const float2 diskOffset = rotateRtDiskOffset(rtDiskSampleOffset(sampleIndex, sampleCount), rotationAngle);
        const float3 rayDirection = normalize(
            toSun +
            ((tangent * diskOffset.x) + (bitangent * diskOffset.y)) * coneRadius
        );
        visibility += sampleRayTracedShadowRay(shadowSamplePosition, rayDirection, tMin, tMax);
    }
    return visibility / float(sampleCount);
}
#endif

int interiorPointShadowFace(float3 lightToReceiver)
{
    const float3 a = abs(lightToReceiver);
    if (a.x >= a.y && a.x >= a.z)
    {
        return lightToReceiver.x >= 0.0 ? 0 : 1;
    }
    if (a.y >= a.z)
    {
        return lightToReceiver.y >= 0.0 ? 2 : 3;
    }
    return lightToReceiver.z >= 0.0 ? 4 : 5;
}

float sampleInteriorPointShadowMap(
    int lightIndex,
    float3 worldPosition,
    float3 normal,
    float3 lightPosition,
    float lightRadius,
    float ndotl)
{
    if (camera.interiorPointShadowParams.w < 0.5)
    {
        return 1.0;
    }
    const int slotCount = clamp(int(camera.interiorPointShadowParams.x + 0.5), 0, 35);
    const int shadowSlot = int(
        camera.interiorPointShadowLightIndices[lightIndex >> 2][lightIndex & 3] + 0.5);
    if (shadowSlot < 0 || shadowSlot >= slotCount)
    {
        return 1.0;
    }

    const float receiverOffset = 0.12 * (1.0 + (1.0 - ndotl));
    const float3 samplePosition = worldPosition + (normal * receiverOffset);
    const float3 lightToReceiver = samplePosition - lightPosition;
    const int face = interiorPointShadowFace(lightToReceiver);
    const int matrixIndex = (shadowSlot * 6) + face;
    const float4 shadowClip = mul(
        camera.interiorPointShadowViewProj[matrixIndex],
        float4(samplePosition, 1.0));
    if (shadowClip.w <= 0.0)
    {
        return 1.0;
    }
    const float3 shadowNdc = shadowClip.xyz / shadowClip.w;
    float2 localUv = (shadowNdc.xy * 0.5) + 0.5;
    if (any(localUv <= 0.0) || any(localUv >= 1.0) ||
        shadowNdc.z <= 0.0 || shadowNdc.z >= 1.0)
    {
        return 1.0;
    }

    const float faceScale = camera.interiorPointShadowParams.y;
    const float texel = camera.interiorPointShadowParams.z;
    // Keep the compare footprint inside its face. Adjacent faces share the
    // atlas image but not a projection, so crossing that edge is invalid.
    const float localInset = texel / max(faceScale, 1e-6);
    localUv = clamp(localUv, localInset, 1.0 - localInset);
    // Five 3x2 cubemap tiles fit per row at 256px faces in a 4096 atlas.
    // Derive the count from the published face scale so CPU and shader cannot
    // silently disagree if the atlas or face size changes together.
    const int cubesPerRow = max(1, int(1.0 / (3.0 * faceScale)));
    const float2 tileOrigin = float2(
        float(shadowSlot % cubesPerRow) * (3.0 * faceScale),
        float(shadowSlot / cubesPerRow) * (2.0 * faceScale));
    const float2 faceOrigin = float2(face % 3, face / 3) * faceScale;
    const float2 atlasUv = tileOrigin + faceOrigin + (localUv * faceScale);
    // Reverse-Z comparison: increasing the receiver reference moves it toward
    // the light and suppresses self-shadowing acne.
    // Express the bias as a small world-space distance. A constant NDC bias
    // grows quadratically with distance in this perspective projection and
    // erases the lower portion of actor shadows.
    const float shadowNear = max(2.0, lightRadius * 0.003);
    const float depthBias = (0.08 * shadowNear * lightRadius) /
        (max(lightRadius - shadowNear, 1.0) * max(shadowClip.w * shadowClip.w, 1.0));
    if (slotCount == 1) {
        // Stable tent PCF for the high-resolution single-light atlas. Clamp
        // each tap to this face so filtering never reads a neighbouring tile.
        const float2 lower = tileOrigin + faceOrigin + texel;
        const float2 upper = tileOrigin + faceOrigin + faceScale - texel;
        float visibility = 0.0;
        float weightSum = 0.0;
        [unroll] for (int y = -3; y <= 3; ++y) {
            [unroll] for (int x = -3; x <= 3; ++x) {
                const float weight = float((4 - abs(x)) * (4 - abs(y)));
                const float2 tap = clamp(atlasUv + float2(x, y) * (1.5 * texel), lower, upper);
                visibility += weight * shadowMap.SampleCmpLevelZero(tap, shadowNdc.z + depthBias);
                weightSum += weight;
            }
        }
        return visibility / weightSum;
    }
    return shadowMap.SampleCmpLevelZero(atlasUv, shadowNdc.z + depthBias);
}

// Authored soft lighting adds the difference between two smooth diffuse lobes.
// This is a light-dependent scattering approximation, not ambient or emission.
float skinSoftLobe(float cosine, float rolloff) {
    if (rolloff <= 0.0) return 0.0;
    const float wide = saturate((cosine + rolloff) / (1.0 + rolloff));
    const float narrow = saturate(cosine);
    return max(wide * wide * (3.0 - 2.0 * wide) - narrow * narrow * (3.0 - 2.0 * narrow), 0.0);
}

// Diffuse contribution of the local point lights, and — for surfaces that opted
// into a PBR material — their specular highlights accumulated into outSpecular.
// Non-PBR surfaces pass applySpecular=false and get exactly the pre-PBR result.
float3 evaluateImportedLocalLights(
    float3 worldPosition,
    float3 normal,
    float3 viewDirection,
    float3 albedo,
    PbrSurface surface,
    bool applySpecular,
    float2 screenPosition,
    float viewDepth,
    inout float3 outSpecular,
    float3 skinSoftMask, float skinRolloff, float3 skinSpecular, float skinGloss, float3 receiverNormal)
{
    const int lightCount = clamp(int(camera.importedLightConfig.x + 0.5), 0, 64);
    const float globalIntensity = max(camera.importedLightConfig.y, 0.0);
    if (lightCount <= 0 || globalIntensity <= 0.0)
    {
        return float3(0.0, 0.0, 0.0);
    }

    // CLUSTERED (Forward+): iterate only the lights the cull pass says reach
    // this fragment's cluster, found from SV_Position and view depth. The
    // fallback walks all of them, and is what runs when the cull pass did not
    // (grid dimensions zero -- see lightClustersActive) so a missing mask can
    // only ever cost performance, never light.
    uint2 mask;
    if (lightClustersActive() && chunkPc.cascadeData.x <= 0.5)
    {
        mask = clusterLightMask[lightClusterIndexForFragment(screenPosition, viewDepth)];
    }
    else if (lightClustersActive() && camera.lightClusterConfig1.z > 0.5)
    {
        // Use the mirrored position for cluster lookup only. Lighting continues
        // in authored world space; main-view masks cannot describe this view.
        float3 reflectedPosition = worldPosition;
        reflectedPosition.y = 2.0 * camera.lightClusterConfig1.w - reflectedPosition.y;
        const float4 reflectedView = mul(camera.view, float4(reflectedPosition, 1.0));
        const float4 clip = mul(camera.proj, reflectedView);
        const float2 uv = saturate(clip.xy / max(clip.w, 1e-6) * 0.5 + 0.5);
        const uint clusterCount = uint(camera.lightClusterConfig0.x + 0.5) *
            uint(camera.lightClusterConfig0.y + 0.5) * uint(camera.lightClusterConfig0.z + 0.5);
        mask = clusterLightMask[clusterCount + lightClusterIndexForFragment(
            uv * camera.contactShadowConfig.xy, max(-reflectedView.z, 0.0))];
    }
    else
    {
        const uint low = (lightCount >= 32) ? 0xffffffffu : ((1u << uint(lightCount)) - 1u);
        // Shifting a 32-bit word by 32 is undefined. Keep all upper bits
        // when the uploaded array is at its 64-light capacity.
        const uint high = lightCount >= 64 ? 0xffffffffu :
            (lightCount > 32 ? ((1u << uint(lightCount - 32)) - 1u) : 0u);
        mask = uint2(low, high);
    }

    uint2 contactMask = uint2(0u, 0u);
    if (camera.contactShadowConfig.z > 0.5 && chunkPc.cascadeData.x <= 0.5)
    {
        const uint2 contactExtent = max(
            uint2(camera.contactShadowConfig.xy + 0.5), uint2(1u, 1u));
        const uint2 contactPixel = min(uint2(screenPosition), contactExtent - 1u);
        contactMask = contactShadowMask[
            contactPixel.y * contactExtent.x + contactPixel.x];
    }

    float3 lighting = float3(0.0, 0.0, 0.0);
    [loop]
    while ((mask.x | mask.y) != 0u)
    {
        // Lowest set bit first, then clear it: the loop runs exactly as many
        // times as there are lights in this cluster, with no per-slot test.
        int lightIndex;
        if (mask.x != 0u)
        {
            lightIndex = int(firstbitlow(mask.x));
            mask.x &= mask.x - 1u;
        }
        else
        {
            lightIndex = 32 + int(firstbitlow(mask.y));
            mask.y &= mask.y - 1u;
        }
        const float4 positionRadius = camera.importedLightPositionRadius[lightIndex];
        const float4 colorIntensity = camera.importedLightColorIntensity[lightIndex];
        const float3 toLight = positionRadius.xyz - worldPosition;
        const float distanceSquared = dot(toLight, toLight);
        const float radius = max(positionRadius.w, 1.0);
        const float radiusSquared = radius * radius;
        if (distanceSquared >= radiusSquared)
        {
            continue;
        }

        const float distanceToLight = sqrt(max(distanceSquared, 1e-4));
        const float3 lightDirection = toLight / distanceToLight;
        const float ndotl = saturate(dot(normal, lightDirection));
        if (ndotl <= 0.0001 && skinRolloff <= 0.0)
        {
            continue;
        }
        const float normalizedDistance = saturate(distanceToLight / radius);
        const float falloff = saturate(1.0 - (normalizedDistance * normalizedDistance));
        const float attenuation = falloff * falloff;
        float visibility = 1.0;
#ifdef ODAI_RT_SHADOWS
        visibility = sampleRayTracedPointLightShadow(
            worldPosition,
            receiverNormal,
            lightDirection,
            distanceToLight,
            max(dot(receiverNormal, lightDirection), 0.0));
#else
        visibility = sampleInteriorPointShadowMap(
            lightIndex,
            worldPosition,
            receiverNormal,
            positionRadius.xyz,
            radius,
            max(dot(receiverNormal, lightDirection), 0.0));
#endif
        const uint contactBit = lightIndex < 32
            ? ((contactMask.x >> uint(lightIndex)) & 1u)
            : ((contactMask.y >> uint(lightIndex - 32)) & 1u);
        if (contactBit != 0u)
        {
            visibility = 0.0;
        }
        // Left exactly as it was pre-PBR, factoring included: this expression is
        // the legacy path for every surface without a material, and a reassociation
        // here would shift existing scenes by an ULP for no reason.
        lighting += colorIntensity.rgb * (colorIntensity.w * globalIntensity * ndotl * attenuation * visibility);
        const float3 skinRadiance = colorIntensity.rgb * (colorIntensity.w * globalIntensity * attenuation * visibility);
        lighting += skinRadiance * skinSoftMask * skinSoftLobe(dot(normal, lightDirection), skinRolloff);
        if (ndotl > 0.0001 && any(skinSpecular > 0.0)) {
            const float3 halfVector = lightDirection + viewDirection;
            const float3 halfDirection = halfVector * rsqrt(max(dot(halfVector, halfVector), 1e-8));
            outSpecular += skinRadiance * skinSpecular * pow(saturate(dot(normal, halfDirection)), skinGloss);
        }
        if (applySpecular)
        {
            const float3 radiance =
                colorIntensity.rgb * (colorIntensity.w * globalIntensity * attenuation * visibility);
            // kPbrDiffuseConventionScale: pbrDirectSpecular returns a normalized
            // BRDF, the diffuse term two lines up does not. See pbr.slang.
            outSpecular +=
                radiance * kPbrDiffuseConventionScale *
                pbrDirectSpecular(surface, albedo, normal, viewDirection, lightDirection);
        }
    }
    return lighting;
}

float3 evaluateImportedLocalLightDebug(float3 worldPosition)
{
    const int lightCount = clamp(int(camera.importedLightConfig.x + 0.5), 0, 64);
    const float globalIntensity = max(camera.importedLightConfig.y, 0.0);
    if (lightCount <= 0 || globalIntensity <= 0.0)
    {
        return float3(0.0, 0.0, 0.0);
    }

    float3 lighting = float3(0.0, 0.0, 0.0);
    [loop]
    for (int lightIndex = 0; lightIndex < 64; ++lightIndex)
    {
        if (lightIndex >= lightCount) break;
        const float4 positionRadius = camera.importedLightPositionRadius[lightIndex];
        const float4 colorIntensity = camera.importedLightColorIntensity[lightIndex];
        const float3 toLight = positionRadius.xyz - worldPosition;
        const float distanceSquared = dot(toLight, toLight);
        const float radius = max(positionRadius.w, 1.0);
        if (distanceSquared >= radius * radius)
        {
            continue;
        }

        const float distanceToLight = sqrt(max(distanceSquared, 1e-4));
        const float normalizedDistance = saturate(distanceToLight / radius);
        const float falloff = saturate(1.0 - (normalizedDistance * normalizedDistance));
        lighting += colorIntensity.rgb * (colorIntensity.w * globalIntensity * falloff * falloff);
    }
    return lighting;
}

int chooseShadowCascade(float viewDepth)
{
    if (viewDepth <= camera.shadowCascadeSplits.x) return 0;
    if (viewDepth <= camera.shadowCascadeSplits.y) return 1;
    if (viewDepth <= camera.shadowCascadeSplits.z) return 2;
    return 3;
}

// `singleTap` takes ONE comparison instead of the 3x3. Only the cascade blend
// passes it: that result is immediately lerped against the near cascade's full
// kernel across a band that exists to hide the seam, so nine taps there buy a
// softness nothing can see. Both call sites pass a literal, so the branch folds
// away in each inlined copy.
float sampleImportedShadowPcf(
    float3 worldPosition, float3 normal, int cascadeIndex, float ndotl, bool singleTap)
{
    const float cascadeT = float(cascadeIndex) / 3.0;
    const float normalOffset =
        lerp(camera.shadowConfig0.x, camera.shadowConfig0.y, cascadeT) * (1.0 + (1.0 - ndotl));
    const float3 shadowSamplePosition = worldPosition + (normal * normalOffset);
    const float4 shadowClip = mul(camera.lightViewProj[cascadeIndex], float4(shadowSamplePosition, 1.0));
    if (shadowClip.w <= 0.0) return 1.0;

    const float3 shadowNdc = shadowClip.xyz / shadowClip.w;
    const float2 shadowUvLocal = (shadowNdc.xy * 0.5) + 0.5;
    const float4 atlasUvRect = camera.shadowAtlasUvRects[cascadeIndex];
    const float2 shadowUv = atlasUvRect.xy + (shadowUvLocal * atlasUvRect.zw);
    const float shadowDepthRef = shadowNdc.z;

    if (
        shadowUvLocal.x <= 0.0 || shadowUvLocal.x >= 1.0 ||
        shadowUvLocal.y <= 0.0 || shadowUvLocal.y >= 1.0 ||
        shadowDepthRef <= 0.0 || shadowDepthRef >= 1.0)
    {
        return 1.0;
    }

    // From the uniform, NOT shadowMap.GetDimensions(). That query lowers to a
    // resinfo message the compiler will not hoist out of the fragment, and the
    // cascade blend below calls this function twice: 1.79 ms of the main pass
    // on Whiterun at 1080p, for a value that is a compile-time constant on the
    // CPU. See CameraUniform::shadowAtlasConfig.
    const float2 texelSize = float2(camera.shadowAtlasConfig.x, camera.shadowAtlasConfig.x);
    const float texelScale = max(texelSize.x, texelSize.y);
    const float bias =
        lerp(camera.shadowConfig0.z, camera.shadowConfig0.w, cascadeT) * texelScale +
        lerp(camera.shadowConfig1.x, camera.shadowConfig1.y, cascadeT) * texelScale * (1.0 - ndotl);
    if (singleTap)
    {
        return shadowMap.SampleCmpLevelZero(shadowUv, shadowDepthRef + bias);
    }

    const int kernelRadius = clamp(int(camera.shadowConfig3.w + 0.5), 1, 3);

    float visibility = 0.0;
    float weightSum = 0.0;
    // The default tent has a closed four-tap form; wider debug kernels
    // retain the general weighted loop.
    if (kernelRadius <= 1)
    {
        // Combine adjacent tent weights into hardware bilinear PCF taps.
        // This is the same nine-tap separable 1:2:1 filter, evaluated with
        // four comparisons; fractional texel position preserves its footprint.
        const float2 texelPosition = shadowUv / texelSize - 0.5;
        const float2 base = floor(texelPosition);
        const float2 f = frac(texelPosition);
        const float2 w0 = 3.0 - 2.0 * f;
        const float2 w1 = 1.0 + 2.0 * f;
        const float2 uv0 = (base + 0.5 - 1.0 + (2.0 - f) / w0) * texelSize;
        const float2 uv1 = (base + 0.5 + 1.0 + f / w1) * texelSize;
        visibility =
            shadowMap.SampleCmpLevelZero(float2(uv0.x, uv0.y), shadowDepthRef + bias) * w0.x * w0.y +
            shadowMap.SampleCmpLevelZero(float2(uv1.x, uv0.y), shadowDepthRef + bias) * w1.x * w0.y +
            shadowMap.SampleCmpLevelZero(float2(uv0.x, uv1.y), shadowDepthRef + bias) * w0.x * w1.y +
            shadowMap.SampleCmpLevelZero(float2(uv1.x, uv1.y), shadowDepthRef + bias) * w1.x * w1.y;
        weightSum = 16.0;
    }
    else
    {
        [loop]
        for (int y = -kernelRadius; y <= kernelRadius; ++y)
        {
            [loop]
            for (int x = -kernelRadius; x <= kernelRadius; ++x)
            {
                const float2 uv = shadowUv + float2(float(x), float(y)) * texelSize;
                const float wx = float(kernelRadius + 1 - abs(x));
                const float wy = float(kernelRadius + 1 - abs(y));
                const float weight = wx * wy;
                visibility += shadowMap.SampleCmpLevelZero(uv, shadowDepthRef + bias) * weight;
                weightSum += weight;
            }
        }
    }
    return visibility / max(weightSum, 0.0001);
}

float sampleImportedCascadedShadow(float3 worldPosition, float3 normal, float viewDepth, float ndotl)
{
    const int primaryCascade = chooseShadowCascade(viewDepth);
    float shadow = sampleImportedShadowPcf(worldPosition, normal, primaryCascade, ndotl, false);
    if (primaryCascade >= 3) return shadow;

    const float prevSplit = (primaryCascade == 0) ? 0.0 : camera.shadowCascadeSplits[primaryCascade - 1];
    const float split = camera.shadowCascadeSplits[primaryCascade];
    const float blendRange = max(camera.shadowConfig1.z, (split - prevSplit) * camera.shadowConfig1.w);
    const float blendT = smoothstep(split - blendRange, split, viewDepth);
    if (blendT <= 0.0) return shadow;

    // Single tap: this is the whole cost of the blend band, and the band is a
    // crossfade. Measured on Whiterun at 1080p, 9 taps -> 1 tap here took the
    // main pass 17.15 -> 15.13 ms; removing the blend entirely reached only
    // 14.41, i.e. this recovers three quarters of it and keeps the seam hidden.
    const float nextShadow =
        sampleImportedShadowPcf(worldPosition, normal, primaryCascade + 1, ndotl, true);
    return lerp(shadow, nextShadow, blendT);
}

// DebugView in src/render/renderer_types.h; change both together. Off is 0 and
// LinearDepth (10) belongs to the post pass, so nothing here handles it.
static const uint kDebugViewOff = 0u;
static const uint kDebugViewAlbedo = 1u;
static const uint kDebugViewNormal = 2u;
static const uint kDebugViewAlpha = 3u;
static const uint kDebugViewMaterialFlags = 4u;
static const uint kDebugViewRoughness = 5u;
static const uint kDebugViewMetallic = 6u;
static const uint kDebugViewMipLevel = 7u;
static const uint kDebugViewCascadeIndex = 8u;
static const uint kDebugViewTextureId = 9u;
static const uint kDebugViewShadow = 11u;
static const uint kDebugViewDirectRatio = 12u;
static const uint kDebugViewTerrainLayers = 13u;
static const uint kDebugViewAmbientOcclusion = 14u;
static const uint kDebugViewScreenSpaceGi = 15u;

float3 unpackScreenSpaceGiNormal(uint packed)
{
    const uint2 encoded = uint2(packed & 0xffffu, packed >> 16u);
    float2 oct = (float2(encoded) / 65535.0) * 2.0 - 1.0;
    float3 decoded = float3(oct, 1.0 - abs(oct.x) - abs(oct.y));
    if (decoded.z < 0.0)
    {
        decoded.xy = (1.0 - abs(decoded.yx)) *
            select(decoded.xy >= 0.0, float2(1.0, 1.0), float2(-1.0, -1.0));
    }
    return normalize(decoded);
}

float3 unpackScreenSpaceGiIrradiance(uint2 packed)
{
    return float3(
        f16tof32(packed.x & 0xffffu),
        f16tof32(packed.x >> 16u),
        f16tof32(packed.y & 0xffffu));
}

float3 sampleImportedScreenSpaceGi(
    float2 screenPosition, float viewDepth, float3 worldNormal)
{
    if (camera.screenSpaceGiConfig.z <= 0.5)
    {
        return float3(0.0, 0.0, 0.0);
    }
    const uint2 extent = max(
        uint2(camera.screenSpaceGiConfig.xy + 0.5), uint2(1u, 1u));
    const float2 recordPosition = (screenPosition - 2.5) * 0.25;
    const int2 base = int2(floor(recordPosition));
    const float2 fraction = frac(recordPosition);
    float3 accumulated = float3(0.0, 0.0, 0.0);
    float weightSum = 0.0;
    [unroll]
    for (int y = 0; y < 2; ++y)
    {
        [unroll]
        for (int x = 0; x < 2; ++x)
        {
            const int2 pixel = clamp(base + int2(x, y), int2(0, 0), int2(extent) - 1);
            const uint4 record = screenSpaceGiRecords[
                uint(pixel.y) * extent.x + uint(pixel.x)];
            const float candidateDepth = asfloat(record.z);
            if (candidateDepth <= 1e-4)
            {
                continue;
            }
            const float depthLimit = max(8.0, viewDepth * 0.01);
            if (abs(candidateDepth - viewDepth) > depthLimit ||
                dot(unpackScreenSpaceGiNormal(record.w), worldNormal) < 0.75)
            {
                continue;
            }
            const float weightX = x == 0 ? (1.0 - fraction.x) : fraction.x;
            const float weightY = y == 0 ? (1.0 - fraction.y) : fraction.y;
            const float weight = max(weightX * weightY, 1e-4);
            accumulated += unpackScreenSpaceGiIrradiance(record.xy) * weight;
            weightSum += weight;
        }
    }
    return weightSum > 0.0 ? accumulated / weightSum : float3(0.0, 0.0, 0.0);
}

// A blue->green->yellow->red ramp for scalar views. Monotonic in luminance as
// well as in hue, so it stays readable for someone who cannot separate the red
// and green ends -- the value is legible from brightness alone.
float3 debugRamp(float t)
{
    const float s = saturate(t);
    const float3 cold = lerp(float3(0.05, 0.10, 0.55), float3(0.10, 0.75, 0.35), saturate(s * 2.0));
    const float3 warm = lerp(float3(0.95, 0.85, 0.15), float3(0.85, 0.10, 0.10), saturate((s - 0.5) * 2.0));
    return (s < 0.5) ? cold : warm;
}

// Every view returns a display-ready colour: the post pass skips exposure,
// tonemapping and grading whenever a debug view is active, so what is returned
// here reaches the screen through nothing but the sRGB encode.
float4 debugViewColor(FragmentInput input, uint view, float3 normal, float viewDepth)
{
    const bool textured = input.inTextureIndex != kInvalidImportedTextureIndex;
    // Sampled WITHOUT the alpha-test discard in sampleImportedAlbedo. That
    // discard is exactly what these views exist to inspect, so running it first
    // would throw away every texel worth looking at.
    const float4 raw = textured
        ? bindlessTextures[input.inTextureIndex].Sample(input.inUv)
        : float4(input.inColor.rgb, input.inColor.a);

    if (view == kDebugViewAlbedo)
    {
        return float4(raw.rgb, 1.0);
    }
    if (view == kDebugViewNormal)
    {
        return float4((normal * 0.5) + 0.5, 1.0);
    }
    if (view == kDebugViewAlpha)
    {
        // Untextured geometry has no alpha channel to show. Flat magenta rather
        // than white, so "this surface cannot answer the question" never reads
        // as "this surface is fully opaque".
        if (!textured)
        {
            return float4(0.6, 0.0, 0.6, 1.0);
        }
        return float4(raw.aaa, 1.0);
    }
    if (view == kDebugViewTerrainLayers)
    {
        // Deliberately the RAW authored weights, with none of the noise
        // perturbation or smoothstep the lit path applies below. That is what
        // makes this an instrument: if a path boundary is wedge-shaped HERE it
        // is in the LAND data, and if it is smooth here and faceted in the lit
        // frame it is the stylization.
        if ((input.inFlags & kImportedMaterialFlagTerrainLayers) == 0u)
        {
            // Not terrain, or terrain with a base texture and nothing painted
            // over it. Near-black rather than black so it stays distinguishable
            // from the background, exactly as the material-flags view does.
            return float4(0.06, 0.06, 0.07, 1.0);
        }
        float3 color = float3(0.0, 0.0, 0.0);
        float covered = 0.0;
        for (uint layer = 0u; layer < 3u; ++layer)
        {
            if (input.inLayerTextures[layer] == kInvalidImportedTextureIndex)
            {
                continue;
            }
            const float weight = saturate(input.inLayerWeights[layer]);
            color[layer] = weight;
            covered = max(covered, weight);
        }
        // The BTXT base showing through, as grey: without it a post where every
        // layer is absent and one where they are all present read the same.
        const float baseVisible = 1.0 - covered;
        color += float3(0.35, 0.35, 0.35) * baseVisible;
        // A fourth layer exists in the format and has no channel left. Flag it
        // rather than dropping it silently, since "the fourth layer is doing
        // the thing I am looking at" is exactly the case this would hide.
        if (input.inLayerTextures[3] != kInvalidImportedTextureIndex &&
            input.inLayerWeights[3] > 0.0)
        {
            color = lerp(color, float3(1.0, 1.0, 0.0), saturate(input.inLayerWeights[3]));
        }
        return float4(saturate(color), 1.0);
    }
    if (view == kDebugViewMaterialFlags)
    {
        float3 color = float3(0.0, 0.0, 0.0);
        if ((input.inFlags & kImportedMaterialFlagAlphaTest) != 0u) { color.r += 0.9; }
        if ((input.inFlags & kImportedMaterialFlagAlphaBlend) != 0u) { color.g += 0.9; }
        if ((input.inFlags & kImportedMaterialFlagTwoSided) != 0u) { color.b += 0.9; }
        if ((input.inFlags & kImportedMaterialFlagUnlit) != 0u) { color.rg += 0.5; }
        // Dark grey, not black: a surface with no material flags at all is the
        // most important case this view reports, and it must be distinguishable
        // from the background rather than blending into it.
        if (all(color == float3(0.0, 0.0, 0.0))) { color = float3(0.12, 0.12, 0.14); }
        return float4(saturate(color), 1.0);
    }
    if (view == kDebugViewRoughness || view == kDebugViewMetallic)
    {
        float3 tint = float3(1.0, 1.0, 1.0);
        float3 emissive = float3(0.0, 0.0, 0.0);
        bool usePbr = false;
        PbrSurface surface =
            resolveImportedMaterialWithDefaults(input.inFlags, tint, emissive, usePbr);
        if (input.lightingMaterial != kInvalidImportedTextureIndex &&
            importedMaterials[input.lightingMaterial].sourceFlags.w != 0u) {
            surface.roughness = importedMaterials[input.lightingMaterial].emissiveRoughness.w;
            surface.metallic = 0.0;
        }
        const float value = (view == kDebugViewRoughness) ? surface.roughness : surface.metallic;
        return float4(debugRamp(value), 1.0);
    }
    if (view == kDebugViewMipLevel)
    {
        if (!textured)
        {
            return float4(0.6, 0.0, 0.6, 1.0);
        }
        // Answers whether a blurry surface is a mip-selection problem or simply
        // a low-resolution source. Ramped over 8 levels, which covers the whole
        // chain of a 512-1024px Fallout texture.
        const float lod = bindlessTextures[input.inTextureIndex].CalculateLevelOfDetail(input.inUv);
        return float4(debugRamp(lod / 8.0), 1.0);
    }
    if (view == kDebugViewCascadeIndex)
    {
        const int cascade = chooseShadowCascade(viewDepth);
        return float4(debugRamp(float(cascade) / 3.0), 1.0);
    }
    if (view == kDebugViewTextureId)
    {
        if (!textured)
        {
            return float4(0.6, 0.0, 0.6, 1.0);
        }
        // Hashed rather than ramped: adjacent bindless slots are unrelated
        // surfaces, so neighbouring values must look different, not similar.
        const uint h = (input.inTextureIndex * 2654435761u) ^ 0x9e3779b9u;
        return float4(
            float((h >> 0u) & 0xffu) / 255.0,
            float((h >> 8u) & 0xffu) / 255.0,
            float((h >> 16u) & 0xffu) / 255.0,
            1.0);
    }
    return float4(1.0, 0.0, 1.0, 1.0);
}

// Bounded relief for opaque static height materials. No depth/silhouette change.
float2 reliefUv(FragmentInput input)
{
    const float2 uv = input.inUv;
    const float2 dx = ddx(uv), dy = ddy(uv);
    const float3 px = ddx(input.inWorldPosition), py = ddy(input.inWorldPosition);
    if (input.lightingMaterial == kInvalidImportedTextureIndex ||
        (input.inFlags & (kImportedMaterialFlagAlphaTest | kImportedMaterialFlagAlphaBlend |
                         kImportedMaterialFlagTerrainLayers)) != 0u) return uv;
    const uint height = importedMaterials[input.lightingMaterial].relief.x;
    if (height == kInvalidImportedTextureIndex) return uv;
    const float det = dx.x * dy.y - dx.y * dy.x;
    if (abs(det) < 1e-8) return uv;
    const float3 n = normalize(input.inWorldNormal);
    float3 t = (px * dy.y - py * dx.y) / det;
    t -= n * dot(n, t);
    if (dot(t,t) < 1e-10) return uv;
    t = normalize(t);
    const float3 b0 = (py * dx.x - px * dy.x) / det;
    const float3 b = cross(n,t) * (dot(cross(n,t),b0) < 0 ? -1.0 : 1.0);
    const float3 v = normalize(camera.shadowVoxelGridSize.xyz - input.inWorldPosition);
    const float facing = dot(n,v);
    // Fade grazing angles instead of allowing long rays to crawl over edges.
    const float scale = 0.025 * smoothstep(0.1,0.3,facing);
    const float2 stepUv = -float2(dot(v,t),dot(v,b)) / max(facing,0.15) * (scale / 12.0);
    float2 current = uv;
    float previous = 0;
    float depth = 0;
    float delta = - (1.0 - bindlessTextures[NonUniformResourceIndex(height)].SampleGrad(current,dx,dy).r);
    for (uint i=0; i<12 && delta<0; ++i) {
        previous = delta;
        current += stepUv;
        depth += 1.0 / 12.0;
        delta = depth - (1.0 - bindlessTextures[NonUniformResourceIndex(height)].SampleGrad(current,dx,dy).r);
    }
    const float blend = delta > 0 ? saturate(delta / max(delta-previous,1e-6)) : 0;
    return current - stepUv * blend;
}

float4 main(FragmentInput input, bool isFrontFace : SV_IsFrontFace) : SV_Target0
{
    const FragmentInput originalInput = input;
    input.inUv = reliefUv(input);
    applyImportedLodTransition(input.inWorldPosition);
    // The mirrored planar pass contains only geometry above the water. Without
    // this clip, the riverbed is reflected upward and appears as a second,
    // inverted landscape in the surface. A small tolerance keeps coplanar bank
    // edges from flickering as the selected plane changes between cells.
    if (chunkPc.cascadeData.x > 0.5 &&
        input.inWorldPosition.y < chunkPc.materialParams.w - 0.25)
    {
        discard;
    }
    // Debug views replace the frame outright and deliberately run before the
    // unlit early-out and every lighting term below -- an "albedo" view that
    // still went through the self-lit branch would not be albedo.
    const uint debugView = uint(camera.tonemapConfig2.y + 0.5);
    // Shadow and DirectRatio are the exceptions: their inputs do not exist yet,
    // so they are handled further down instead of here. Without this they fall
    // into debugViewColor(), which does not know them and returns its default --
    // and two different views then render identically, which is exactly how
    // that mistake presents.
    if (debugView != kDebugViewOff && debugView != kDebugViewShadow &&
        debugView != kDebugViewDirectRatio && debugView != kDebugViewAmbientOcclusion &&
        debugView != kDebugViewScreenSpaceGi)
    {
        const float3 debugNormal =
            applyAuthoredStaticNormalMap(originalInput, resolveShadingNormal(input.inWorldNormal, input.inFlags, isFrontFace), input.inUv);
        const float debugViewDepth =
            max(-mul(camera.view, float4(input.inWorldPosition, 1.0)).z, 0.0);
        return debugViewColor(input, debugView, debugNormal, debugViewDepth);
    }
    float4 albedoFull = sampleImportedAlbedo(input);
    // Opaque DDS alpha can contain gloss or unused data. Only authored cutout
    // and blended materials may reduce coverage in the main MSAA pass.
    if ((input.inFlags & (kImportedMaterialFlagAlphaTest | kImportedMaterialFlagAlphaBlend)) == 0u)
    {
        albedoFull.a = 1.0;
    }
    if (chunkPc.cascadeData.w > 0.5) {
        return float4(saturate(albedoFull.rgb * 1.25), 1.0);
    }
    // Self-lit surfaces bypass shading entirely: a CRT screen or a neon tube
    // is a light source, and running it through the diffuse chain leaves it as
    // dark as whatever happens to be falling on it. Placed before the normal is
    // even read, because none of the shading below applies to one.
    //
    // The albedo is authored display-referred, like every other Fallout
    // texture, so it is scaled toward the exposure the rest of the scene sits
    // at rather than emitted at 1.0 -- which on an auto-exposed HDR frame keyed
    // to a sunlit desert would read as a dim grey card, not a lit screen.
    // Skyrim's BSLightingShaderProperty TreeAnim flag is carried through the
    // existing packed unlit bit, but its alpha-tested, two-sided branch cards
    // are foliage rather than emitters. Let those continue into the lighting
    // path below, where a broad wrap approximates the game's leaf transmission;
    // real CRT/glow materials still take the self-lit exit unchanged.
    const bool foliageLighting =
        (input.inFlags & (kImportedMaterialFlagUnlit |
                          kImportedMaterialFlagAlphaTest |
                          kImportedMaterialFlagTwoSided)) ==
        (kImportedMaterialFlagUnlit |
         kImportedMaterialFlagAlphaTest |
         kImportedMaterialFlagTwoSided);
    if ((input.inFlags & kImportedMaterialFlagUnlit) != 0u && !foliageLighting)
    {
        return float4(albedoFull.rgb * 3.0, albedoFull.a);
    }
    const bool treeLodLighting = (input.inFlags & ((1u << 13u) | (1u << 2u))) == (1u << 13u);
    // The tree atlas contains the crown's shading. Card orientation must not
    // relight each half as a solid wall, or the crossed planes become visible.
    float3 normal = treeLodLighting ? float3(0.0, 1.0, 0.0) :
        resolveShadingNormal(input.inWorldNormal, input.inFlags, isFrontFace);
    const float3 geometricNormal = normal;
    normal = applyAuthoredStaticNormalMap(originalInput, normal, input.inUv);
    // Slope-based rock/cliff blending. Steep faces (terrain skirts, cliff rims)
    // read as exposed rock or lighter cliff stone; flat faces are unaffected.
    // The welded terrain's smooth normals make this correct at elevation transitions.
    const float slope = saturate(1.0 - normal.y);

    // The material is resolved here rather than down in the shading block,
    // because the library's base-color tint modulates the *sampled* albedo and
    // so has to land before the terrain slope lerps below — those deliberately
    // override albedo on cliff faces, and tinting afterwards would fight them.
    float3 materialTint = float3(1.0, 1.0, 1.0);
    float3 materialEmissive = float3(0.0, 0.0, 0.0);
    bool usePbr = false;
    PbrSurface surface = resolveImportedMaterialWithDefaults(
        input.inFlags, materialTint, materialEmissive, usePbr);
    float3 authoredSpecularScale = float3(1.0);
    // LTEX exponent and TXST normal/gloss are blended in the same ordered
    // opacity stack as albedo; missing overlays suppress the underlying gloss.
    // Actor vertices reuse these slots for the animated normal basis and skin
    // parameters. Their changing bits must never select LAND gloss shading.
    if ((input.inFlags & kImportedMaterialFlagTerrain) != 0u &&
        (any((input.terrainSurface & uint4(0x8000u)) != uint4(0u)) ||
         (input.terrainSurface4 & 0x8000u) != 0u)) {
        float roughness = surface.roughness;
        float glossMask = 0.0;
        for (uint layer = 0; layer < 5u; ++layer) {
            if (layer > 0u && input.inLayerTextures[layer - 1u] == kInvalidImportedTextureIndex) continue;
            const uint props = layer < 4u ? input.terrainSurface[layer] : input.terrainSurface4;
            const uint normalMap = layer < 4u ? input.terrainNormals[layer] : input.terrainNormal4;
            const bool authored = (props & 0x8000u) != 0u;
            const float exponent = float(props & 255u);
            const float layerRoughness = authored
                ? clamp(pow(2.0 / (exponent + 2.0), 0.25), 0.04, 1.0) : surface.roughness;
            float layerMask = 0.0;
            if (authored) {
                // DNAM No Specular Map means uniform specular, not no lighting.
                layerMask = (props & 0x100u) != 0u ? 1.0 :
                    (normalMap != kInvalidImportedTextureIndex
                        ? bindlessTextures[NonUniformResourceIndex(normalMap)].Sample(input.inUv).a : 0.0);
            }
            const float weight = layer == 0u ? 1.0 : authoredTerrainLayerWeight(input, layer - 1u);
            roughness = lerp(roughness, layerRoughness, weight);
            glossMask = lerp(glossMask, layerMask, weight);
        }
        surface.roughness = roughness;
        surface.metallic = 0.0;
        authoredSpecularScale = float3(glossMask);
        usePbr = true;
    }
    bool authoredEnvironment = false;
    if (input.lightingMaterial != kInvalidImportedTextureIndex)
    {
        const GpuImportedMaterial material = importedMaterials[input.lightingMaterial];
        authoredEnvironment = material.sourceFlags.z == 1u && (material.sourceFlags.x & 128u) != 0u &&
            material.textures.z != kInvalidImportedTextureIndex && material.environment.x > 0.0;
        if (material.sourceFlags.w != 0u)
        {
            usePbr = true;
            surface.metallic = 0.0;
            surface.roughness = material.emissiveRoughness.w;
            float mask = 1.0;
            // Tangent-space Skyrim normal maps carry specular intensity in alpha.
            if (material.textures.x != kInvalidImportedTextureIndex)
                mask = bindlessTextures[material.textures.x].Sample(input.inUv).a;
            authoredSpecularScale = material.specularStrength.rgb * material.specularStrength.w * mask;
            materialEmissive = material.emissiveRoughness.rgb;
            if ((material.sourceFlags.y & (1u << 6u)) != 0u)
            {
                materialEmissive *= material.textures.y == kInvalidImportedTextureIndex
                    ? float3(0.0) : bindlessTextures[material.textures.y].Sample(input.inUv).rgb;
            }
        }
    }

    float3 albedo = albedoFull.rgb * materialTint;
    albedo = applyOrganicDistantMountainSnow(
        albedo, input.inWorldPosition, normal, input.inFlags);
    // Stylized slope tint (docs/stylized_low_poly.md): steep faces blend toward
    // flat rock greys so untextured low-poly terrain reads as cliff rather than
    // as a coloured ramp.
    //
    // Applied ONLY to untextured surfaces. It used to run unconditionally, which
    // meant it overwrote real albedo on anything sloped: on a cooked Fallout
    // scene a rock face measured (97,91,90) and a Joshua tree trunk (164,169,166)
    // -- near-perfectly neutral grey -- while the flat ground beside them kept
    // its warm (74,72,50). That is the whole "grey materials instead of textures"
    // symptom, and it is this lerp, not the texture pipeline.
    //
    // Gating on textured-ness rather than on
    // kImportedSceneMaterialFlagTerrainSlopeBlend keeps every existing scene
    // pixel-identical: the geometry this was authored for (the hex strategy map,
    // procedural low-poly) is untextured and still gets it. The reserved flag is
    // the right control if a TEXTURED surface ever wants the effect too.
    if (input.inTextureIndex == kInvalidImportedTextureIndex)
    {
        albedo = lerp(albedo, float3(0.40, 0.39, 0.36), smoothstep(0.35, 0.66, slope) * 0.6);
        albedo = lerp(albedo, float3(0.52, 0.51, 0.47), smoothstep(0.66, 0.92, slope) * 0.5);
    }
    const float3 sunDirection = normalize(camera.sunDirectionIntensity.xyz);
    const float sunIntensity = max(camera.sunDirectionIntensity.w, 0.0);
    const float3 shNormalIrradiance = evaluateShIrradiance(normal);
    const float3 shHemisphereIrradiance = evaluateShHemisphereIrradiance(normal);
    float3 ambientIrradiance = lerp(shNormalIrradiance, shHemisphereIrradiance, 0.6);
    if (foliageLighting) {
        // Both sides of a thin leaf receive sky illumination. Averaging keeps
        // ambient stable when the camera sees the reverse of the same card.
        const float3 oppositeAmbient = lerp(evaluateShIrradiance(-normal),
            evaluateShHemisphereIrradiance(-normal), 0.6);
        ambientIrradiance = 0.5 * (ambientIrradiance + oppositeAmbient);
    }
    const float ndotl = treeLodLighting ? 0.5 : max(dot(normal, -sunDirection), 0.0);
    const bool interiorMode = chunkPc.cascadeData.y > 0.5;
    const float diffuseWrap = interiorMode ? 0.35 : camera.importedExteriorConfig.x;
    // Thin-card front scattering and restrained back transmission. Ambient/GI
    // supplies indirect fill; a large constant sun floor made the crown glow.
    const float wrappedNdotL = foliageLighting
        ? foliageDirectLobe(dot(normal, -sunDirection))
        : saturate((ndotl * (1.0 - diffuseWrap)) + diffuseWrap);
    const float viewDepth = max(-mul(camera.view, float4(input.inWorldPosition, 1.0)).z, 0.0);
    const bool authoredInterior = interiorMode && camera.interiorAmbient.w > 0.5;
    float shadowVisibility = 1.0;
    // Soft lighting reaches beyond NdotL=0, so it still needs occlusion there.
    // The shadow diagnostic must not report skipped back-facing queries as white.
    const bool skinScattering = (input.inFlags & ((1u << 14u) | 4u)) == (1u << 14u) &&
        asfloat(input.terrainSurface.z) > 0.0;
    if (!authoredInterior && importedSunNeedsShadow(ndotl, foliageLighting, skinScattering, debugView == kDebugViewShadow))
    {
#ifdef ODAI_RT_SHADOWS
        shadowVisibility = sampleRayTracedDirectionalShadow(input.inWorldPosition, geometricNormal, max(dot(geometricNormal, -sunDirection), 0.0));
#else
        shadowVisibility = sampleImportedCascadedShadow(input.inWorldPosition, geometricNormal, viewDepth, max(dot(geometricNormal, -sunDirection), 0.0));
#endif
    }

    const float3 skyProbeNormal = float3(0.0, 1.0, 0.0);
    const float skyProbeNdotL = max(dot(skyProbeNormal, -sunDirection), 0.25);
    float skyVisibility = 1.0;
    if (interiorMode && !authoredInterior)
    {
#ifdef ODAI_RT_SHADOWS
        skyVisibility = sampleRayTracedDirectionalShadow(input.inWorldPosition, skyProbeNormal, skyProbeNdotL);
#else
        skyVisibility = sampleImportedCascadedShadow(input.inWorldPosition, skyProbeNormal, viewDepth, skyProbeNdotL);
#endif
    }
    // Interior sky-visibility term stays as-is; screen-space AO layers on top and is the
    // only source of contact/corner darkening for outdoor surfaces (previously hardcoded
    // to 1.0 here — see docs/stylized_low_poly.md). Scoped to ambient only, not direct
    // sun, so sunlit faces stay clean instead of muddying under an AO halo.
    const float ambientOcclusion =
        ((interiorMode && !authoredInterior) ? lerp(0.28, 1.0, skyVisibility) : 1.0) *
        importedAmbientOcclusion(sampleSsaoAmbientFactor(input.inScreenPosition), foliageLighting);
    // THE EXTERIOR FLOOR IS WHAT HID THE SHADOWS. It is added unconditionally,
    // so it is light a shadow cannot take away: at 0.18-0.21 it set a floor no
    // occluder could darken past, and putting EVERY pixel in full shadow moved
    // the frame by only 3.9% RMSE. The shadow maps were correct the whole time
    // (see the atlas dump); there was simply almost no direct light to remove.
    //
    // Kept nonzero deliberately -- a shadow that reaches pure black reads as a
    // hole, and the Mojave's sky bounce is real -- but it is now small next to
    // the sky irradiance that varies with the weather and the hour, rather than
    // dominating it.
    const float3 legacyAmbient = (
        (interiorMode ? float3(0.045, 0.047, 0.052) : float3(0.055, 0.060, 0.070)) +
        (ambientIrradiance * float3(0.92, 0.95, 1.00) * (interiorMode ? 0.22 : 0.58))) *
        (interiorMode ? 1.0 : camera.importedExteriorConfig.y);
    const float3 ambient = authoredInterior
        ? camera.interiorAmbient.xyz +
            ((camera.interiorDirectional.w > 0.5) ? ambientIrradiance * float3(0.92, 0.95, 1.00) * 0.22
                                                   : float3(0.0, 0.0, 0.0))
        : legacyAmbient;
    const float3 voxelGi = sampleImportedVoxelGi(input.inWorldPosition, normal) * 1.35;
    const float3 voxelGiDebug = sampleImportedVoxelGiDebug(input.inWorldPosition, normal);
    const int voxelGiDebugMode = int(camera.shadowVoxelGridOrigin.z + 0.5);
    if (voxelGiDebugMode == 1)
    {
        const float3 giClamped = max(voxelGiDebug, float3(0.0, 0.0, 0.0));
        const float peak = max(max(giClamped.x, giClamped.y), giClamped.z);
        const float3 hue = (peak > 0.0001) ? (giClamped / peak) : float3(0.0, 0.0, 0.0);
        const float intensity = clamp(log2(1.0 + (peak * 8.0)) / 4.0, 0.0, 1.0);
        return float4(hue * intensity, 1.0);
    }
    if (voxelGiDebugMode == 2)
    {
        const float giLuma = giLumaFromColor(voxelGiDebug);
        const float giMapped = clamp(log2(1.0 + (giLuma * 6.0)) / 3.0, 0.0, 1.0);
        return float4(voxelGiFalseColor(giMapped), 1.0);
    }
    if (voxelGiDebugMode == 3)
    {
        const float giLuma = giLumaFromColor(voxelGiDebug);
        const float giMapped = clamp(log2(1.0 + (giLuma * 4.0)) / 3.0, 0.0, 1.0);
        return float4(giMapped, giMapped, giMapped, 1.0);
    }
    if (voxelGiDebugMode == 4)
    {
        const float3 occupancyAlbedo = sampleImportedVoxelGiOccupancyAlbedo(input.inWorldPosition, normal);
        return float4(occupancyAlbedo, 1.0);
    }
    if (voxelGiDebugMode == 5)
    {
        const float3 lightDebug = max(evaluateImportedLocalLightDebug(input.inWorldPosition), float3(0.0, 0.0, 0.0));
        const float peak = max(max(lightDebug.x, lightDebug.y), lightDebug.z);
        const float3 hue = (peak > 0.0001) ? (lightDebug / peak) : float3(0.0, 0.0, 0.0);
        const float intensity = clamp(log2(1.0 + (peak * 2.0)) / 4.0, 0.0, 1.0);
        return float4(hue * intensity, 1.0);
    }
    const float3 cameraWorld = camera.shadowVoxelGridSize.xyz;
    const float3 viewDir = normalize(cameraWorld - input.inWorldPosition);

    // Metallic-roughness material, opt-in per vertex. Surfaces without the PBR
    // flag decode to a rough dielectric and take the branch-free legacy path:
    // specular stays zero, diffuse keeps its full weight, and the old fake-rim
    // term is preserved. See docs/ROADMAP.md (Core Rendering / PBR).
    // surface / usePbr are resolved up at the albedo site above, so the library
    // tint can be applied before the terrain slope lerps.

    float3 skinSoftMask = 0.0, skinSpecular = 0.0;
    float skinRolloff = 0.0, skinGloss = 1.0;
    if ((input.inFlags & ((1u << 14u) | 4u)) == (1u << 14u)) {
        if (input.inLayerTextures.y != kInvalidImportedTextureIndex) {
            skinSoftMask = bindlessTextures[NonUniformResourceIndex(input.inLayerTextures.y)].Sample(input.inUv).rgb;
            skinRolloff = max(asfloat(input.terrainSurface.z), 0.0);
        }
        if (input.inLayerTextures.z != kInvalidImportedTextureIndex)
            skinSpecular = input.inLayerWeights.rgb * max(asfloat(input.terrainSurface.x), 0.0) *
                bindlessTextures[NonUniformResourceIndex(input.inLayerTextures.z)].Sample(input.inUv).r;
        skinGloss = max(asfloat(input.terrainSurface.y), 1.0);
    }
    float3 specular = float3(0.0, 0.0, 0.0);
    const float3 importedLights =
        evaluateImportedLocalLights(
            input.inWorldPosition,
            normal,
            viewDir,
            albedo,
            surface,
            usePbr,
            input.inScreenPosition.xy,
            viewDepth,
            specular, skinSoftMask, skinRolloff, skinSpecular, skinGloss, geometricNormal) *
        ((interiorMode && !authoredInterior) ? 1.25 : 1.0);
    const float directShadowFactor = lerp(1.0, shadowVisibility, clamp(camera.sunColorShadow.w, 0.0, 1.0));

    // The wrap is a constant fill standing in for indirect bounce. Occlude
    // that fill separately from the cosine core so AO grounds contact regions
    // without darkening surfaces that receive direct sunlight.
    const float directCore = foliageLighting ? wrappedNdotL : ndotl * (1.0 - diffuseWrap);
    const float directFill = max(wrappedNdotL - directCore, 0.0);
    const float occludedWrap = directCore + (directFill * ambientOcclusion);
    float3 direct = authoredInterior
        ? camera.interiorDirectional.xyz * occludedWrap
        : camera.sunColorShadow.xyz *
            (sunIntensity * occludedWrap * directShadowFactor *
             (interiorMode ? 0.24 : 0.95 * camera.importedExteriorConfig.z));
    const float3 skinSunRadiance = authoredInterior ? camera.interiorDirectional.xyz :
        camera.sunColorShadow.xyz * sunIntensity * directShadowFactor *
        (interiorMode ? 0.24 : 0.95 * camera.importedExteriorConfig.z);
    direct += skinSunRadiance * skinSoftMask * skinSoftLobe(dot(normal, -sunDirection), skinRolloff);
    if (ndotl > 0.0001 && any(skinSpecular > 0.0)) {
        const float3 halfVector = viewDir - sunDirection;
        const float3 halfDirection = halfVector * rsqrt(max(dot(halfVector, halfVector), 1e-8));
        specular += skinSunRadiance * skinSpecular * pow(saturate(dot(normal, halfDirection)), skinGloss);
    }
    float3 screenSpaceGi = (
        (input.inFlags & kImportedMaterialFlagAlphaBlend) == 0u &&
        chunkPc.cascadeData.x <= 0.5)
        ? sampleImportedScreenSpaceGi(input.inScreenPosition.xy, viewDepth, normal) *
            camera.screenSpaceGiConfig.w
        : float3(0.0, 0.0, 0.0);
    const float3 directAndAmbient =
        (ambient * ambientOcclusion) + direct + importedLights;
    const float lightingLuma = dot(
        directAndAmbient, float3(0.2126, 0.7152, 0.0722));
    const float giLuma = dot(screenSpaceGi, float3(0.2126, 0.7152, 0.0722));
    const float giLimit = 0.35 * (lightingLuma + 0.05);
    screenSpaceGi *= min(1.0, giLimit / max(giLuma, 1e-5));
    if (voxelGiDebugMode == 6) return float4(albedo * (voxelGi + screenSpaceGi), 1.0);
    const float3 diffuseLight = directAndAmbient + voxelGi + screenSpaceGi;

    // Lighting-balance views. Here rather than in debugViewColor() because
    // neither input exists until this point.
    // Ambient occlusion on its own, as a clay render: white is unoccluded, dark
    // is occluded, and nothing else -- no albedo, no sun, no tonemap. Every
    // other way of looking at AO measures it THROUGH the ambient term, which is
    // albedo-weighted, so a bright texel darkens more than a dark one and the
    // difference image comes out looking like the diffuse texture. That makes
    // "is the AO wrong" and "is the texture busy" the same picture. This
    // separates them.
    //
    // Computed here rather than in debugViewColor() for the same reason Shadow
    // and DirectRatio are: the value does not exist until the ambient term has
    // been evaluated, so a view that forgets the early-out exemption above
    // falls through and renders as some other view entirely.
    if (debugView == kDebugViewAmbientOcclusion)
    {
        const float ao = importedAmbientOcclusion(sampleSsaoAmbientFactor(input.inScreenPosition), foliageLighting);
        return float4(ao, ao, ao, 1.0);
    }
    if (debugView == kDebugViewScreenSpaceGi)
    {
        const float peak = max(max(screenSpaceGi.x, screenSpaceGi.y), screenSpaceGi.z);
        const float3 hue = peak > 1e-5 ? screenSpaceGi / peak : float3(0.0, 0.0, 0.0);
        const float intensity = saturate(log2(1.0 + peak * 16.0) * 0.25);
        return float4(hue * intensity, 1.0);
    }
    if (debugView == kDebugViewShadow)
    {
        return float4(shadowVisibility, shadowVisibility, shadowVisibility, 1.0);
    }
    if (debugView == kDebugViewDirectRatio)
    {
        const float directLuma = dot(direct, float3(0.299, 0.587, 0.114));
        const float ambientLuma =
            dot(ambient * ambientOcclusion, float3(0.299, 0.587, 0.114));
        const float ratio = directLuma / max(directLuma + ambientLuma, 1e-5);
        return float4(ratio, ratio, ratio, 1.0);
    }

    if (usePbr)
    {
        // Sun specular uses the same radiance and shadow term the diffuse sun
        // does, minus the wrapped-NdotL softening (that wrap is a diffuse
        // stylization; a specular lobe wrapped past the terminator reads wrong).
        const float3 sunRadiance = authoredInterior
            ? camera.interiorDirectional.xyz
            : camera.sunColorShadow.xyz *
                (sunIntensity * directShadowFactor *
                 (interiorMode ? 0.24 : 0.62 * camera.importedExteriorConfig.z));
        // kPbrDiffuseConventionScale converts pbrDirectSpecular's normalized BRDF
        // into the same units as the `direct` diffuse term above, which omits the
        // Lambert 1/pi. Without it a metal loses all of its diffuse to
        // pbrDiffuseScale() and gets back only 1/pi of the specular that should
        // replace it, so it renders ~3x dark. See pbr.slang for the derivation.
        specular += sunRadiance * kPbrDiffuseConventionScale *
                    pbrDirectSpecular(surface, albedo, normal, viewDir, -sunDirection);

        // Ambient/GI specular so metals still read as metal with no analytic
        // light on them. Fed by the same irradiance the diffuse term uses --
        // which is exactly why this one takes NO kPbrDiffuseConventionScale: the
        // split-sum factor is a reflectance, and being handed irradiance instead
        // of radiance already carries the pi. See pbr.slang.
        const float ndotv = saturate(dot(normal, viewDir));
        if (!authoredEnvironment) specular += pbrAmbientSpecular(
            surface,
            albedo,
            ((ambient * ambientOcclusion) + voxelGi),
            ndotv);
    }

    const float rim = pow(1.0 - saturate(dot(normal, viewDir)), 2.0);
    // The rim term is a stand-in Fresnel for surfaces with no real material;
    // PBR surfaces get a physical one from pbrFresnelSchlick instead.
    const bool authoredNoSpecular = (input.inFlags & ((1u << 15u) | 4u)) == (1u << 15u);
    const float rimWeight = (usePbr || authoredNoSpecular) ? 0.0 : (interiorMode ? 0.010 : 0.022);
    // Emissive is added after the lighting sum, not folded into albedo: it is
    // radiance the surface produces, so it must not be scaled by incoming light
    // or by pbrDiffuseScale (a fully metallic emitter still glows).
    specular *= authoredSpecularScale;
    if (authoredEnvironment) {
        const GpuImportedMaterial material = importedMaterials[input.lightingMaterial];
        if (material.sourceFlags.z == 1u && (material.sourceFlags.x & 128u) != 0u &&
            material.textures.z != kInvalidImportedTextureIndex && material.environment.x > 0.0) {
            float mask = material.textures.w != kInvalidImportedTextureIndex
                ? bindlessTextures[material.textures.w].Sample(input.inUv).r
                : (material.textures.x != kInvalidImportedTextureIndex
                    ? bindlessTextures[material.textures.x].Sample(input.inUv).a : 1.0);
            const float3 reflected = reflect(-viewDir,normal);
            // Engine coordinates are (Skyrim X, Skyrim Z, -Skyrim Y).
            const float3 cubeDirection = float3(reflected.x,-reflected.z,reflected.y);
            specular += bindlessCubes[NonUniformResourceIndex(material.textures.z)].SampleLevel(cubeDirection,
                surface.roughness * material.environment.y).rgb * mask * material.environment.x * ambientOcclusion;
        }
    }
    float3 shaded =
        ((diffuseLight * albedo * pbrDiffuseScale(surface.metallic)) + specular +
         (float3(1.0, 0.98, 0.94) * (rim * rimWeight)) + materialEmissive);

    if (!interiorMode)
    {
        shaded = applyAerialPerspective(shaded, input.inWorldPosition, -viewDir);
    }
    else if (authoredInterior && camera.interiorFogRange.y > camera.interiorFogRange.x + 0.001)
    {
        const float fogFactor = saturate(
            (viewDepth - camera.interiorFogRange.x) /
            (camera.interiorFogRange.y - camera.interiorFogRange.x));
        shaded = lerp(shaded, camera.interiorFog.xyz, fogFactor);
    }

    // Fog-of-war visibility blend. Only applied when the fog map is active
    // (strategy map mode). The fog texture is a blurred per-tile R8 map where
    // 0=hidden, ~0.39=explored, 1=visible. Bilinear sampling gives smooth
    // gradients at tile boundaries. Animated noise at mid-values creates a
    // wispy, rolling-clouds effect at the explored/hidden boundary.
    if (camera.fogMapConfig.w > 0.5)
    {
        const float2 fogUv = float2(
            input.inWorldPosition.x * camera.fogMapConfig.x,
            input.inWorldPosition.z * camera.fogMapConfig.y
        );
        const float fogRaw = bindlessTextures[kBindlessIndexFogMap].Sample(fogUv).x;

        // Animated noise: strongest at the mid-range boundary zone.
        const float time = camera.skyConfig1.z;
        const float wx = input.inWorldPosition.x;
        const float wz = input.inWorldPosition.z;
        const float noise =
            sin(wx * 0.017 + time * 0.008) * cos(wz * 0.015 - time * 0.006) * 0.5
            + sin(wx * 0.031 - time * 0.005) * cos(wz * 0.027 + time * 0.007) * 0.5;
        // Mask noise to the transitional zone (roughly 0.1–0.7 in fogRaw).
        const float boundaryMask =
            smoothstep(0.05, 0.45, fogRaw) * (1.0 - smoothstep(0.45, 0.80, fogRaw));
        const float fogFactor = saturate(fogRaw + boundaryMask * noise * 0.22);

        // Color zones:
        //   fogFactor ≈ 0.00 → dark animated shroud (hidden, incl. terrain near boundary)
        //   fogFactor ≈ 0.39 → cool desaturated blue-grey (explored, not visible)
        //   fogFactor ≈ 1.00 → full shaded terrain color (visible)
        const float grayscale = dot(shaded, float3(0.299, 0.587, 0.114));
        const float3 exploredColor =
            float3(grayscale * 0.50, grayscale * 0.55, grayscale * 0.68) * 0.50;
        const float3 shroudColor = float3(0.030, 0.030, 0.048);

        float3 foggedColor;
        if (fogFactor < 0.30)
        {
            // Hidden zone: blend shroud to explored.
            foggedColor = lerp(shroudColor, exploredColor, fogFactor / 0.30);
        }
        else if (fogFactor < 0.72)
        {
            // Explored zone: blend explored to full visible.
            foggedColor = lerp(exploredColor, shaded, (fogFactor - 0.30) / 0.42);
        }
        else
        {
            foggedColor = shaded;
        }
        return float4(foggedColor, albedoFull.a);
    }

    return float4(shaded, albedoFull.a);
}
