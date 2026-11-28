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
    return 0.65f * front + 0.25f * back + 0.08f * (1.0f - front - back);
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
