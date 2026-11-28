#pragma once

// Shared by the water shader and CPU regression fixtures. Missing opaque depth
// is deep/unknown water, not a shoreline; foreground depth is dry geometry.
inline float waterShoreCoverage(float waterDepth, float opaqueDepth) {
    if (!(opaqueDepth > 0.0001f)) return 1.0f;
    const float width = waterDepth * 0.001f > 2.0f ? waterDepth * 0.001f : 2.0f;
    const float distance = opaqueDepth - waterDepth;
    if (distance <= 0.0f) return 0.0f;
    if (distance >= width) return 1.0f;
    const float t = distance / width;
    return t * t * (3.0f - 2.0f * t);
}

// Reject color taps that belong to a different depth surface or to geometry
// above water. Bilinear RGB alone can bleed a dry pylon into a submerged hit.
inline float waterRefractionTapWeight(float tapDepth, float hitDepth,
                                      float tapHeight, float waterHeight,
                                      float bilinearWeight) {
    if (!(tapDepth > 0.0001f) || !(hitDepth > 0.0001f) ||
        !(tapHeight < waterHeight) || !(bilinearWeight > 0.0f)) return 0.0f;
    const float tolerance = hitDepth * 0.002f > 3.0f ? hitDepth * 0.002f : 3.0f;
    const float delta = tapDepth > hitDepth ? tapDepth - hitDepth : hitDepth - tapDepth;
    return delta <= tolerance ? bilinearWeight : 0.0f;
}

// A covered planar reflection is the sole image source. Keeping a fixed SSR
// contribution beneath it exposes a second, differently projected silhouette.
inline float waterReflectionChannel(float localReflection, float planarReflection,
                                    float planarCoverage) {
    const float weight = planarCoverage < 0.0f ? 0.0f :
                         (planarCoverage > 1.0f ? 1.0f : planarCoverage);
    return localReflection * (1.0f - weight) + planarReflection * weight;
}

// Limit raster refraction to a local footprint; a depth buffer has no hidden
// geometry with which to reconstruct a long displaced pylon or boat silhouette.
inline float waterRefractionOffsetScale(float displacementPixels, float requestedLimit) {
    const float limit = requestedLimit < 8.0f ? requestedLimit : 8.0f;
    if (!(displacementPixels > 0.0f) || !(limit > 0.0f)) return 0.0f;
    return displacementPixels > limit ? limit / displacementPixels : 1.0f;
}

// Optional presentation control: fade distant screen-space transmission into
// body color while retaining near-surface detail. Zero preserves authored optics.
inline float waterTransmissionVisibility(float travel, float halfVisibilityDistance) {
    if (!(halfVisibilityDistance > 0.0f)) return 1.0f;
    const float ratio = (travel > 0.0f ? travel : 0.0f) / halfVisibilityDistance;
    return 1.0f / (1.0f + ratio * ratio);
}
