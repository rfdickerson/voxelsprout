#pragma once

#include <array>
#include <string_view>

namespace odai::render {

struct QualityPreset {
    std::string_view name;
    // Startup defaults. Explicit per-setting environment overrides win.
    std::array<const char*, 10> values;
};

inline constexpr std::array<const char*, 10> qualitySettingNames = {
    "ODAI_RENDER_SCALE",
    "ODAI_MSAA", "ODAI_TAA", "ODAI_GI", "ODAI_FNV_EXTERIOR_GI",
    "ODAI_FNV_AO", "ODAI_AO_DOWNSCALE", "ODAI_SHADOW_FAR_RESOLUTION",
    "ODAI_SHADOW_DISTANCE", "ODAI_WATER_REFLECTION_DIVISOR"
};

// Preserve native scene pixels and temporal AA at every quality level. Spend
// less on lighting and reflected views rather than lowering scene resolution.
inline constexpr std::array<QualityPreset, 3> qualityPresets = {{
    {"high", {"1", "1", "1", "on", "on",
              "xegtao", "2", "2048", "50000", "2"}},
    {"balanced", {"1", "1", "1", "off", "off",
                  "xegtao", "2", "1024", "50000", "4"}},
    {"low", {"1", "1", "1", "off", "off",
             "off", "2", "512", "12000", "4"}}
}};

inline constexpr const QualityPreset* findQualityPreset(std::string_view name) {
    for (const auto& preset : qualityPresets)
        if (preset.name == name) return &preset;
    return nullptr;
}

} // namespace odai::render
