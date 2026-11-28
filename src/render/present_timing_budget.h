#pragma once
#include <cstdint>

namespace odai::render {

// Bounds diagnostic requests independently of GPU/presentation queue depth.
// Full instrumentation skips a request; ordinary presentation still proceeds.
class PresentTimingBudget {
public:
    static constexpr std::uint32_t capacity = 64;
    bool canRequest() const { return m_pending < capacity; }
    bool accepted() {
        if (!canRequest()) return false;
        ++m_pending;
        return true;
    }
    void completed() { if (m_pending) --m_pending; }
    void reset() { m_pending = 0; }
    std::uint32_t pending() const { return m_pending; }
private:
    std::uint32_t m_pending = 0;
};

} // namespace odai::render
