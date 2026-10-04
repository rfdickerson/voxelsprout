#pragma once
#include "ui/ui_types.h"
#include <algorithm>
#include <cmath>

namespace odai::ui {
// Platform adapters resolve density explicitly; backing ratio only converts pointers.
// Existing Px widget fields remain framebuffer pixels until explicitly migrated.
struct DisplayMetrics {
    UiVec2 windowExtent{}, framebufferExtent{};
    UiVec2 contentScale{1, 1};
    float density = 1, userUiScale = 1, userTextScale = 1;
    float safeLeft = 0, safeTop = 0, safeRight = 0, safeBottom = 0;
    static float positive(float value, float fallback = 1) {
        return std::isfinite(value) && value > 0 ? value : fallback;
    }
    bool drawable() const {
        return std::isfinite(windowExtent.x) && std::isfinite(windowExtent.y) &&
            std::isfinite(framebufferExtent.x) && std::isfinite(framebufferExtent.y) &&
            windowExtent.x > 0 && windowExtent.y > 0 &&
            framebufferExtent.x > 0 && framebufferExtent.y > 0;
    }
    float layoutScale() const { return positive(density) * std::clamp(positive(userUiScale), .75f, 2.f); }
    float fontPixels(float semanticSize) const {
        return semanticSize * layoutScale() * std::clamp(positive(userTextScale), 1.f, 2.f);
    }
    UiVec2 pointerRatio() const {
        return drawable() ? UiVec2{framebufferExtent.x / windowExtent.x, framebufferExtent.y / windowExtent.y} : UiVec2{};
    }
    UiVec2 safeOrigin() const { return {inset(safeLeft), inset(safeTop)}; }
    UiVec2 availableExtent() const {
        if (!drawable()) return {};
        return {std::max(0.f, framebufferExtent.x - inset(safeLeft) - inset(safeRight)) / layoutScale(),
                std::max(0.f, framebufferExtent.y - inset(safeTop) - inset(safeBottom)) / layoutScale()};
    }
    UiVec2 toFramebuffer(UiVec2 logical) const {
        auto origin = safeOrigin();
        return {origin.x + logical.x * layoutScale(), origin.y + logical.y * layoutScale()};
    }
    UiVec2 pointerToLogical(UiVec2 window) const {
        if (!drawable()) return {};
        auto ratio = pointerRatio(), origin = safeOrigin();
        return {(window.x * ratio.x - origin.x) / layoutScale(), (window.y * ratio.y - origin.y) / layoutScale()};
    }
private:
    static float inset(float v) { return std::isfinite(v) ? std::max(0.f, v) : 0.f; }
};
struct SemanticMetrics {
    float body = 18, secondary = 16, heading = 24, compactWidth = 900;
    static SemanticMetrics couch() { return {28, 24, 36, 900}; }
};
}
