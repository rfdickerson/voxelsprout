#pragma once

#include <array>
#include <cassert>
#include <cstdint>

namespace odai::render {

// Tracks accepted presents for one swapchain, independently of GPU timelines.
// A timed-out wait leaves the queue intact. Completion of N retires all IDs
// <= N, including requests replaced without display; it is not a scanout count.
class PresentCompletionQueue {
public:
    static constexpr std::uint32_t capacity = 3;
    static constexpr std::uint32_t timeoutLimit = 3;
    void reset() { *this = {}; }
    [[nodiscard]] std::uint32_t timeouts() const { return m_timeouts; }
    bool noteTimeout() { return ++m_timeouts >= timeoutLimit; }
    [[nodiscard]] std::uint64_t allocateId() { return m_nextId++; }
    [[nodiscard]] std::uint32_t pending() const { return m_count; }
    [[nodiscard]] bool canSubmit() const { return m_count < capacity; }
    [[nodiscard]] std::uint64_t oldest() const { return m_count ? m_pending[0] : 0; }
    [[nodiscard]] std::uint64_t completed() const { return m_completed; }
    void accept(std::uint64_t id) {
        assert(canSubmit() && id > m_completed && id < m_nextId);
        assert(m_count == 0 || id > m_pending[m_count - 1]);
        m_pending[m_count++] = id;
    }
    void completeThrough(std::uint64_t id) {
        assert(id < m_nextId);
        if (id <= m_completed) return;
        m_completed = id;
        std::uint32_t retired = 0;
        while (retired < m_count && m_pending[retired] <= id) ++retired;
        for (std::uint32_t i = retired; i < m_count; ++i) m_pending[i - retired] = m_pending[i];
        m_count -= retired;
    }
private:
    std::array<std::uint64_t, capacity> m_pending{};
    std::uint64_t m_nextId = 1;
    std::uint64_t m_completed = 0;
    std::uint32_t m_count = 0;
    std::uint32_t m_timeouts = 0;
};

} // namespace odai::render
