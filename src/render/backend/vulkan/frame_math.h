#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "math/math.h"
#include "render/renderer_types.h"

namespace odai::render {

inline float celestialNightVisibility(float sunElevationDegrees) {
    const float t = std::clamp(-sunElevationDegrees / 6.0f, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float authoredNightAmbientWeight(bool enabled, float lightingWeight,
                                        float sunElevationDegrees) {
    if (!enabled) return 0.0f;
    const float t = std::clamp(1.0f - sunElevationDegrees / 6.0f, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t) * std::clamp(lightingWeight, 0.0f, 1.0f);
}


// Homogeneous clip-plane rejection stays valid for boxes crossing the eye.
// Dividing by w and keeping every box with a behind-camera corner defeats
// culling for whole cells behind the viewer.
inline bool importedBoundsIntersectClip(const float low[3], const float high[3],
                                       const math::Matrix4& matrix, float margin) {
    for (int axis = 0; axis < 3; ++axis)
        if (!std::isfinite(low[axis]) || !std::isfinite(high[axis]) || low[axis] > high[axis]) return true;
    unsigned outsideAll = 63u;
    for (unsigned corner = 0; corner < 8; ++corner) {
        const auto clip = math::multiply(matrix, math::Vector4{
            (corner & 1u) ? high[0] : low[0], (corner & 2u) ? high[1] : low[1],
            (corner & 4u) ? high[2] : low[2], 1.0f});
        if (!std::isfinite(clip.x) || !std::isfinite(clip.y) ||
            !std::isfinite(clip.z) || !std::isfinite(clip.w)) return true;
        const float slack = std::max(margin, 0.0f) * std::abs(clip.w);
        unsigned outside = 0u;
        if (clip.x < -clip.w - slack) outside |= 1u;
        if (clip.x >  clip.w + slack) outside |= 2u;
        if (clip.y < -clip.w - slack) outside |= 4u;
        if (clip.y >  clip.w + slack) outside |= 8u;
        if (clip.z < -slack) outside |= 16u;
        if (clip.z > clip.w + slack) outside |= 32u;
        outsideAll &= outside;
    }
    return outsideAll == 0u;
}

// Precompute each view's planes once rather than transforming eight corners
// for every static shape. Eye-crossing/behind-eye boxes retain the original
// homogeneous test, including its abs(w) margin semantics.
struct ImportedShapeClipTest {
    math::Matrix4 matrix;
    float margin;
    std::array<std::array<float, 4>, 6> planes{};
    std::array<float, 4> maximumPlaneMagnitude{};
    bool planesFinite = true;
#if defined(__AVX2__)
    // One lane per plane, padding the last two lanes with neutral zero planes.
    alignas(32) std::array<std::array<float, 8>, 4> planeColumns{};
#endif

    ImportedShapeClipTest(const math::Matrix4& view, float clipMargin)
        : matrix(view), margin(std::max(clipMargin, 0.0f)) {
        for (unsigned column = 0; column < 4; ++column) {
            const float w = matrix(3, column);
            planes[0][column] = matrix(0, column) + (1 + margin) * w;
            planes[1][column] = -matrix(0, column) + (1 + margin) * w;
            planes[2][column] = matrix(1, column) + (1 + margin) * w;
            planes[3][column] = -matrix(1, column) + (1 + margin) * w;
            planes[4][column] = matrix(2, column) + margin * w;
            planes[5][column] = -matrix(2, column) + (1 + margin) * w;
            for (const auto& plane : planes) {
                planesFinite &= std::isfinite(plane[column]);
                maximumPlaneMagnitude[column] = std::max(maximumPlaneMagnitude[column], std::abs(plane[column]));
            }
#if defined(__AVX2__)
            for (unsigned plane = 0; plane < planes.size(); ++plane)
                planeColumns[column][plane] = planes[plane][column];
#endif
        }
    }

    bool intersectsAllPlanes(const float low[3], const float high[3]) const {
        float minimumW = matrix(3, 3);
        for (unsigned axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(low[axis]) || !std::isfinite(high[axis]) || low[axis] > high[axis]) return true;
            minimumW += matrix(3, axis) * (matrix(3, axis) >= 0 ? low[axis] : high[axis]);
        }
        if (!std::isfinite(minimumW) || minimumW <= 0)
            return importedBoundsIntersectClip(low, high, matrix, margin);
        bool rejected = false;
        for (const auto& plane : planes) {
            float distance = plane[3];
            float magnitude = std::abs(plane[3]);
            for (unsigned axis = 0; axis < 3; ++axis) {
                distance += plane[axis] * (plane[axis] >= 0 ? high[axis] : low[axis]);
                magnitude += std::abs(plane[axis]) * std::max(std::abs(low[axis]), std::abs(high[axis]));
            }
            if (!std::isfinite(distance) || !std::isfinite(magnitude)) return true;
            // Plane extraction and corner transforms round differently. Keep
            // borderline shapes rather than risking a missing edge/caster.
            rejected |= distance < -16 * std::numeric_limits<float>::epsilon() * magnitude;
        }
        return !rejected;
    }
    bool intersects(const float low[3], const float high[3]) const {
        float minimumW = matrix(3, 3);
        float bound = maximumPlaneMagnitude[3];
        for (unsigned axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(low[axis]) || !std::isfinite(high[axis]) || low[axis] > high[axis]) return true;
            minimumW += matrix(3, axis) * (matrix(3, axis) >= 0 ? low[axis] : high[axis]);
            bound += maximumPlaneMagnitude[axis] * std::max(std::abs(low[axis]), std::abs(high[axis]));
        }
        // An aggregate bound guarantees that later plane arithmetic is finite
        // before we permit an early rejection. Keep the old path for overflow
        // and malformed matrices, preserving its conservative behavior.
        if (!std::isfinite(bound)) return intersectsAllPlanes(low, high);
        if (!planesFinite) return intersectsAllPlanes(low, high);
        if (!std::isfinite(minimumW) || minimumW <= 0)
            return importedBoundsIntersectClip(low, high, matrix, margin);
#if defined(__AVX2__)
        __m256 distance = _mm256_load_ps(planeColumns[3].data());
        const __m256 sign = _mm256_set1_ps(-0.0f);
        __m256 magnitude = _mm256_andnot_ps(sign, distance);
        for (unsigned axis = 0; axis < 3; ++axis) {
            const __m256 coefficient = _mm256_load_ps(planeColumns[axis].data());
            const __m256 positive = _mm256_cmp_ps(coefficient, _mm256_setzero_ps(), _CMP_GE_OQ);
            const __m256 support = _mm256_blendv_ps(_mm256_set1_ps(low[axis]),
                _mm256_set1_ps(high[axis]), positive);
            const __m256 extent = _mm256_set1_ps(std::max(std::abs(low[axis]), std::abs(high[axis])));
#if defined(__FMA__)
            distance = _mm256_fmadd_ps(coefficient, support, distance);
            magnitude = _mm256_fmadd_ps(_mm256_andnot_ps(sign, coefficient), extent, magnitude);
#else
            distance = _mm256_add_ps(distance, _mm256_mul_ps(coefficient, support));
            magnitude = _mm256_add_ps(magnitude, _mm256_mul_ps(_mm256_andnot_ps(sign, coefficient), extent));
#endif
        }
        const __m256 slack = _mm256_mul_ps(_mm256_set1_ps(-16 * std::numeric_limits<float>::epsilon()), magnitude);
        return (_mm256_movemask_ps(_mm256_cmp_ps(distance, slack, _CMP_LT_OQ)) & 63) == 0;
#else
        for (const auto& plane : planes) {
            float distance = plane[3];
            for (unsigned axis = 0; axis < 3; ++axis)
                distance += plane[axis] * (plane[axis] >= 0 ? high[axis] : low[axis]);
            if (distance >= 0) continue;
            float magnitude = std::abs(plane[3]);
            for (unsigned axis = 0; axis < 3; ++axis)
                magnitude += std::abs(plane[axis]) * std::max(std::abs(low[axis]), std::abs(high[axis]));
            if (distance < -16 * std::numeric_limits<float>::epsilon() * magnitude) return false;
        }
        return true;
#endif
    }

};

inline constexpr std::uint32_t screenSpaceGiQuarterExtent(std::uint32_t fullExtent) {
    return std::max(1u, (fullExtent + 3u) / 4u);
}

inline bool screenSpaceGiHistorySampleAccepted(
    float storedDepth,
    float expectedDepth,
    float normalAgreement) {
    if (storedDepth <= 1e-4f || expectedDepth <= 1e-4f || normalAgreement < 0.5f) {
        return false;
    }
    return std::abs(storedDepth - expectedDepth) <=
        std::max(12.0f, expectedDepth * 0.02f);
}

inline float screenSpaceGiClampedLuminance(float indirectLuminance, float directLuminance) {
    return std::clamp(indirectLuminance, 0.0f,
                      0.35f * (std::max(directLuminance, 0.0f) + 0.05f));
}

struct VoxelGiComputeFlags {
    bool gridMoved;
    bool sunDirectionChanged;
    bool sunColorChanged;
    bool shChanged;
    bool computeSettingsChanged;
    bool lightingChanged;
    bool needsOccupancyUpload;
    bool needsComputeUpdate;
};

inline math::Vector3 computeCameraForward(float yawDegrees, float pitchDegrees) {
    const float yawRadians = math::radians(yawDegrees);
    const float pitchRadians = math::radians(pitchDegrees);
    const float cosPitch = std::cos(pitchRadians);
    return math::Vector3{
        std::cos(yawRadians) * cosPitch,
        std::sin(pitchRadians),
        std::sin(yawRadians) * cosPitch
    };
}

inline math::Matrix4 computeCameraView(const CameraPose& camera) {
    // Form the basis at the origin. Constructing target = eye + unitForward
    // first rounds the direction at Skyrim's large world coordinates; lookAt
    // then subtracts eye again and turns that rounding into camera rotation.
    auto view = math::lookAt(math::Vector3{0, 0, 0},
        computeCameraForward(camera.yawDegrees, camera.pitchDegrees),
        math::Vector3{0, 1, 0});
    for (int row = 0; row < 3; ++row) {
        view(row, 3) = -(view(row, 0) * camera.x + view(row, 1) * camera.y +
                         view(row, 2) * camera.z);
    }
    return view;
}

inline math::Vector3 computeSunDirection(float yawDegrees, float pitchDegrees) {
    const float yawRadians = math::radians(yawDegrees);
    const float pitchRadians = math::radians(pitchDegrees);
    const float sunCosPitch = std::cos(pitchRadians);
    math::Vector3 sunDirection{
        std::cos(yawRadians) * sunCosPitch,
        std::sin(pitchRadians),
        std::sin(yawRadians) * sunCosPitch
    };
    if (math::lengthSquared(sunDirection) <= 0.0001f) {
        sunDirection = math::Vector3{-0.58f, -0.42f, -0.24f};
    }
    return sunDirection;
}

inline float computeVoxelGiAxisOrigin(float cameraAxis, float halfSpan, float cellSize) {
    return std::floor((cameraAxis - halfSpan) / cellSize) * cellSize;
}

inline float computeVoxelGiStableOriginY(
    float desiredOriginY,
    float previousOriginY,
    bool hasPreviousFrameState,
    float verticalFollowThreshold
) {
    if (!hasPreviousFrameState) {
        return desiredOriginY;
    }
    if (std::abs(desiredOriginY - previousOriginY) < verticalFollowThreshold) {
        return previousOriginY;
    }
    return desiredOriginY;
}

inline VoxelGiComputeFlags computeVoxelGiFlags(
    const std::array<math::Vector3, 9>& shIrradiance,
    const std::array<std::array<float, 3>, 9>& previousShIrradiance,
    const std::array<float, 3>& gridOrigin,
    const std::array<float, 3>& previousGridOrigin,
    bool hasPreviousFrameState,
    bool worldDirty,
    bool occupancyInitialized,
    const math::Vector3& sunDirection,
    const math::Vector3& previousSunDirection,
    const math::Vector3& sunColor,
    const math::Vector3& previousSunColor,
    float bounceStrength,
    float previousBounceStrength,
    float diffusionSoftness,
    float previousDiffusionSoftness,
    float gridMoveThreshold,
    float lightingChangeThreshold,
    float tuningChangeThreshold
) {
    const bool gridMoved =
        !hasPreviousFrameState ||
        std::abs(gridOrigin[0] - previousGridOrigin[0]) > gridMoveThreshold ||
        std::abs(gridOrigin[1] - previousGridOrigin[1]) > gridMoveThreshold ||
        std::abs(gridOrigin[2] - previousGridOrigin[2]) > gridMoveThreshold;

    const bool sunDirectionChanged =
        !hasPreviousFrameState ||
        std::abs(sunDirection.x - previousSunDirection.x) > lightingChangeThreshold ||
        std::abs(sunDirection.y - previousSunDirection.y) > lightingChangeThreshold ||
        std::abs(sunDirection.z - previousSunDirection.z) > lightingChangeThreshold;

    const bool sunColorChanged =
        !hasPreviousFrameState ||
        std::abs(sunColor.x - previousSunColor.x) > lightingChangeThreshold ||
        std::abs(sunColor.y - previousSunColor.y) > lightingChangeThreshold ||
        std::abs(sunColor.z - previousSunColor.z) > lightingChangeThreshold;

    bool shChanged = !hasPreviousFrameState;
    if (!shChanged) {
        for (std::size_t coeffIndex = 0; coeffIndex < shIrradiance.size(); ++coeffIndex) {
            const std::array<float, 3>& previousCoeff = previousShIrradiance[coeffIndex];
            const math::Vector3& currentCoeff = shIrradiance[coeffIndex];
            if (std::abs(currentCoeff.x - previousCoeff[0]) > lightingChangeThreshold ||
                std::abs(currentCoeff.y - previousCoeff[1]) > lightingChangeThreshold ||
                std::abs(currentCoeff.z - previousCoeff[2]) > lightingChangeThreshold) {
                shChanged = true;
                break;
            }
        }
    }

    const bool computeSettingsChanged =
        !hasPreviousFrameState ||
        std::abs(bounceStrength - previousBounceStrength) > tuningChangeThreshold ||
        std::abs(diffusionSoftness - previousDiffusionSoftness) > tuningChangeThreshold;

    const bool lightingChanged = sunDirectionChanged || sunColorChanged || shChanged;
    const bool needsOccupancyUpload = worldDirty || gridMoved || !occupancyInitialized;
    const bool needsComputeUpdate =
        needsOccupancyUpload || lightingChanged || computeSettingsChanged || !hasPreviousFrameState;

    return VoxelGiComputeFlags{
        gridMoved,
        sunDirectionChanged,
        sunColorChanged,
        shChanged,
        computeSettingsChanged,
        lightingChanged,
        needsOccupancyUpload,
        needsComputeUpdate
    };
}

} // namespace odai::render
