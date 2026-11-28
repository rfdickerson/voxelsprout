#pragma once

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>

namespace odai::core {

// Explicit foreground operations, not a job scheduler. Indivisible driver and
// callback overruns remain visible even when surrounding work is resumable.
enum class PublicationStage : std::uint8_t {
    None, Cell, Retirement, ActorTextures, ActorMesh, ActorAvatar,
    CellTextures, CellVertices, CellDraws, CellGeometry, CellPublish, CellActivation, CellAwaitGpu, CellArena
};

inline constexpr const char* publicationStageName(PublicationStage stage) {
    switch (stage) {
    case PublicationStage::Cell: return "cell";
    case PublicationStage::CellTextures: return "cell_textures";
    case PublicationStage::CellVertices: return "cell_vertices";
    case PublicationStage::CellDraws: return "cell_draws";
    case PublicationStage::CellGeometry: return "cell_geometry";
    case PublicationStage::CellArena: return "cell_arena";
    case PublicationStage::CellPublish: return "cell_publish";
    case PublicationStage::CellActivation: return "cell_activation";
    case PublicationStage::CellAwaitGpu: return "cell_await_gpu";
    case PublicationStage::Retirement: return "retirement";
    case PublicationStage::ActorTextures: return "actor_textures";
    case PublicationStage::ActorMesh: return "actor_mesh";
    case PublicationStage::ActorAvatar: return "actor_avatar";
    default: return "none";
    }
}

struct PublicationBudgetStats {
    double allowanceMs = 1.0;
    double sliceLimitMs = 0.25;
    double consumedMs = 0;
    double largestSliceMs = 0;
    PublicationStage largestStage = PublicationStage::None;
    std::uint64_t slices = 0;
    std::uint64_t deferred = 0;
    std::uint64_t sliceOverruns = 0;
};

// A test clock makes exhaustion/overshoot deterministic. Only scoped work is
// charged: rendering or simulation between slices does not consume allowance.
template<class Clock = std::chrono::steady_clock>
class BasicPublicationBudget {
public:
    using Duration = std::chrono::nanoseconds;

    class Slice {
    public:
        Slice(BasicPublicationBudget* budget, PublicationStage stage)
            : m_budget(budget), m_stage(stage) {
            if (!m_budget) { m_admitted = true; return; } // explicit startup path
            assert(!m_budget->m_inSlice);
            m_admitted = m_budget->available();
            if (!m_admitted) { ++m_budget->m_stats.deferred; return; }
            m_budget->m_inSlice = true;
            m_start = Clock::now();
        }
        Slice(const Slice&) = delete;
        Slice& operator=(const Slice&) = delete;
        ~Slice() {
            if (!m_budget || !m_admitted) return;
            const auto elapsed = std::chrono::duration_cast<Duration>(Clock::now() - m_start);
            m_budget->m_consumed += elapsed;
            auto& stats = m_budget->m_stats;
            stats.consumedMs = milliseconds(m_budget->m_consumed);
            const double ms = milliseconds(elapsed);
            if (ms > stats.largestSliceMs) {
                stats.largestSliceMs = ms;
                stats.largestStage = m_stage;
            }
            ++stats.slices;
            stats.sliceOverruns += elapsed > m_budget->m_sliceLimit;
            m_budget->m_inSlice = false;
        }
        void setStage(PublicationStage stage) { m_stage = stage; }
        explicit operator bool() const { return m_admitted; }
        bool exhausted() const {
            if (!m_budget) return false;
            if (!m_admitted) return true;
            const auto elapsed = std::chrono::duration_cast<Duration>(Clock::now() - m_start);
            return elapsed >= m_budget->m_sliceLimit ||
                m_budget->m_consumed + elapsed >= m_budget->m_allowance;
        }
    private:
        BasicPublicationBudget* m_budget;
        PublicationStage m_stage;
        typename Clock::time_point m_start{};
        bool m_admitted = false;
    };

    // Called once by the engine loop, never by individual publication clients.
    void beginFrame(Duration allowance = std::chrono::milliseconds(1),
                    Duration sliceLimit = std::chrono::microseconds(250),
                    std::uint64_t workLimit = 256) {
        assert(!m_inSlice);
        m_active = true;
        m_allowance = std::max(Duration::zero(), allowance);
        m_sliceLimit = std::max(Duration::zero(), sliceLimit);
        m_consumed = Duration::zero();
        m_workLimit = workLimit;
        m_stats = {};
        m_stats.allowanceMs = milliseconds(m_allowance);
        m_stats.sliceLimitMs = milliseconds(m_sliceLimit);
    }
    void endFrame() { assert(!m_inSlice); m_active = false; }
    bool active() const { return m_active; }
    bool available() const { return m_active && m_consumed < m_allowance && m_stats.slices < m_workLimit; }
    const PublicationBudgetStats& stats() const { return m_stats; }

private:
    static double milliseconds(Duration value) {
        return std::chrono::duration<double, std::milli>(value).count();
    }
    bool m_active = false, m_inSlice = false;
    std::uint64_t m_workLimit = 0;
    Duration m_allowance{}, m_sliceLimit{}, m_consumed{};
    PublicationBudgetStats m_stats{};
};

using PublicationBudget = BasicPublicationBudget<>;

} // namespace odai::core
