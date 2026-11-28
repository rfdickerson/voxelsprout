#pragma once
// Shared CPU/Slang policy for thin foliage cards. Artistic approximation, not
// decoded SpeedTree material semantics. Indirect illumination comes from ambient/GI.
#ifdef __cplusplus
namespace odai::render {
#define ODAI_FOLIAGE_INLINE inline
#else
#define ODAI_FOLIAGE_INLINE
#endif
ODAI_FOLIAGE_INLINE float foliageDirectLobe(float normalDotLight) {
    const float cosine = normalDotLight < -1.0f ? -1.0f :
        (normalDotLight > 1.0f ? 1.0f : normalDotLight);
    const float front = cosine > 0.0f ? cosine : 0.0f;
    const float back = cosine < 0.0f ? -cosine : 0.0f;
    return 0.65f * front + 0.45f * back + 0.08f * (1.0f - front - back);
}
// Thin cutout sprays are porous; screen-depth AO treats their overlap as solid.
// Soften only indirect occlusion, preserving all directional shadow tests.
ODAI_FOLIAGE_INLINE float importedAmbientOcclusion(float occlusion, bool foliage) {
    const float bounded = occlusion < 0.0f ? 0.0f : (occlusion > 1.0f ? 1.0f : occlusion);
    return foliage ? 0.65f + 0.35f * bounded : bounded;
}
ODAI_FOLIAGE_INLINE bool importedSunNeedsShadow(float normalDotLight,
    bool foliage, bool skinScattering, bool debugShadow) {
    // Transmission and wrap can carry direct sunlight when N.L <= 0.
    return normalDotLight > 0.0001f || foliage || skinScattering || debugShadow;
}
#undef ODAI_FOLIAGE_INLINE
#ifdef __cplusplus
}
#endif
