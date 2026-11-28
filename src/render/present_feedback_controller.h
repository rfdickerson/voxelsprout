#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace odai::render {

// Present-stage-local clocks may have unrelated origins. Calibrate each stage
// independently into the same host timeline; reject uncertain/invalid samples.
class PresentFeedbackClock {
public:
    bool calibrate(std::int64_t before, std::int64_t after, std::uint64_t pixelNow,
                   std::uint64_t readyNow, std::uint64_t deviation) {
        const auto limit = std::uint64_t(std::numeric_limits<std::int64_t>::max());
        m_valid = before >= 0 && after >= before && pixelNow && readyNow && pixelNow <= limit && readyNow <= limit &&
            deviation <= 500'000 && std::uint64_t((after-before)/2) <= 500'000-deviation;
        if (m_valid) {
            const auto midpoint = before + (after-before)/2;
            m_pixelOffset = midpoint - static_cast<std::int64_t>(pixelNow);
            m_readyOffset = midpoint - static_cast<std::int64_t>(readyNow);
        }
        return m_valid;
    }
    std::int64_t pixel(std::uint64_t time) const { return convert(time, m_pixelOffset); }
    std::int64_t ready(std::uint64_t time) const { return convert(time, m_readyOffset); }
private:
    std::int64_t convert(std::uint64_t time, std::int64_t offset) const {
        if (!m_valid || !time || time > std::uint64_t(std::numeric_limits<std::int64_t>::max())) return 0;
        const auto value = static_cast<std::int64_t>(time);
        if (offset > 0 && value > std::numeric_limits<std::int64_t>::max()-offset) return 0;
        return value + offset;
    }
    bool m_valid = false;
    std::int64_t m_pixelOffset = 0, m_readyOffset = 0;
};

// All observations have been calibrated into host steady-clock nanoseconds.
// Fixed/unknown refresh uses integral refresh periods; known VRR permits a
// non-integral period. The requested FPS is a ceiling, not a cadence promise.
class PresentFeedbackController {
public:
    void reset() { *this = {}; }
    void configure(double maxFps, std::int64_t refreshNs, bool variable) {
        if (!std::isfinite(maxFps) || maxFps < 1 || maxFps > 1000 || refreshNs <= 0 || refreshNs > 1'000'000'000) {
            reset(); return;
        }
        const auto requested = static_cast<std::int64_t>(std::ceil(1e9 / maxFps));
        const auto period = variable ? std::max(requested, refreshNs) :
            std::max(std::int64_t{1}, static_cast<std::int64_t>(std::ceil(double(requested) / refreshNs - 0.001))) * refreshNs;
        if (period != m_period || refreshNs != m_refresh) reset();
        m_period = period; m_refresh = refreshNs;
    }
    void observe(std::int64_t pixelNs, std::int64_t frameStartNs, std::int64_t readyNs) {
        if (!m_period || pixelNs <= m_lastPixel || pixelNs <= 0) return;
        if (frameStartNs > 0 && readyNs >= frameStartNs) {
            // Fast increases, slow decreases. First-pixel delays do not inflate
            // the work budget; queue-operations-end measures render readiness.
            const auto work = std::clamp(readyNs - frameStartNs, std::int64_t{1'000'000}, m_period * 4);
            m_work = std::max(work, m_work - 50'000);
        }
        if (!m_anchor) m_anchor = pixelNs;
        const auto cycles = static_cast<std::int64_t>(std::llround(double(pixelNs - m_anchor) / m_refresh));
        m_error = pixelNs - (m_anchor + cycles * m_refresh);
        m_anchor += std::clamp(m_error / 8, std::int64_t{-100'000}, std::int64_t{100'000});
        m_lastPixel = pixelNs;
    }
    std::int64_t deadline(std::int64_t nowNs) const {
        if (!m_anchor || m_lastPixel - nowNs > m_refresh || nowNs - m_lastPixel > 250'000'000 || !m_period) return 0;
        const auto lead = std::clamp(m_work + 1'500'000, m_period / 2, m_period - 500'000);
        auto start = m_anchor + m_period - lead;
        // Never repay missed periods with a burst, or use the same deadline
        // twice. Keep new frame starts at least half a period apart.
        const auto floor = std::max(nowNs, m_lastStart + m_period / 2);
        if (start < floor) start += ((floor - start + m_period - 1) / m_period) * m_period;
        return start;
    }
    void started(std::int64_t nowNs) { m_lastStart = nowNs; }
    std::int64_t period() const { return m_period; }
    std::int64_t phaseError() const { return m_error; }
    std::int64_t feedbackAge(std::int64_t nowNs) const { return m_lastPixel ? std::max(std::int64_t{0}, nowNs-m_lastPixel) : 0; }
private:
    std::int64_t m_period = 0, m_refresh = 0, m_anchor = 0, m_lastPixel = 0, m_lastStart = 0;
    std::int64_t m_work = 10'500'000, m_error = 0;
};

} // namespace odai::render
