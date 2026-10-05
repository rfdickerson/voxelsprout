#pragma once

namespace odai::engine {
// Diagnostic-only preparation. No measured frame is discarded after Ready.
class BenchmarkPreload {
public:
    struct Step { bool advanceRoute = false; bool resetRoute = false; bool extraFrame = true; };
    explicit BenchmarkPreload(int warmupFrames = 240) : m_warmup(warmupFrames) {}
    bool ready() const { return m_phase == Phase::Ready; }
    Step tick(bool resourcesReady, bool routeFinished) {
        if (m_phase == Phase::Ready) return {true, false, false};
        if (!resourcesReady) { m_stable = 0; return {}; }
        if (m_phase == Phase::Rehearsal) {
            if (!routeFinished) return {true, false, true};
            m_phase = Phase::Return;
            m_stable = 0;
            return {false, true, true};
        }
        if (m_phase == Phase::Warmup) {
            if (m_warmup > 0) --m_warmup;
            if (m_warmup == 0) m_phase = Phase::Ready;
            return {false, false, false};
        }
        if (++m_stable < 8) return {};
        m_stable = 0;
        if (m_phase == Phase::Initial) m_phase = Phase::Rehearsal;
        else m_phase = m_warmup > 0 ? Phase::Warmup : Phase::Ready;
        return {};
    }
private:
    enum class Phase { Initial, Rehearsal, Return, Warmup, Ready };
    Phase m_phase = Phase::Initial;
    int m_stable = 0;
    int m_warmup;
};
} // namespace odai::engine
