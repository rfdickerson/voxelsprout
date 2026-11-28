#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace odai::engine {

// Godot-style maximum-FPS pacing: accumulate deadlines instead of adding a
// fresh delay to every frame's work. Keep at most one interval of schedule debt
// after a stall. Clock and waiting stay outside this class for deterministic tests.
class FrameDeadline {
public:
    FrameDeadline(double maxFps, std::int64_t nowUs)
        : m_periodUs(std::isfinite(maxFps) && maxFps >= 1.0 && maxFps <= 1000.0
                         ? static_cast<std::int64_t>(1000000.0 / maxFps) : 0),
          m_targetUs(nowUs) {}

    void rebase(std::int64_t nowUs) { m_targetUs = nowUs; }
    bool enabled() const { return m_periodUs != 0; }
    std::int64_t advance() { return m_targetUs += m_periodUs; }
    std::int64_t targetUs() const { return m_targetUs; }
    void bound(std::int64_t nowUs) {
        if (enabled()) m_targetUs = std::clamp(m_targetUs, nowUs - m_periodUs, nowUs + m_periodUs);
    }

private:
    std::int64_t m_periodUs = 0;
    std::int64_t m_targetUs = 0;
};

} // namespace odai::engine
