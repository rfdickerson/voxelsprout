#pragma once
#include "render/imported_gi.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

namespace odai::render {
struct ImportedGiTriangle {
    std::size_t chunkIndex = 0;
    float p0[3] = {}, p1[3] = {}, p2[3] = {}, albedo[3] = {};
};
// Resident chunks own immutable triangle blocks. A preparation snapshot copies
// only this small list of references, never the complete resident geometry.
using ImportedGiGeometry = std::vector<std::shared_ptr<const std::vector<ImportedGiTriangle>>>;
inline constexpr uint32_t kImportedGiOccupancyResolution = 64;
inline constexpr float kImportedGiOccupancyCellSize = 32.0f;
struct ImportedGiOccupancyChunk {
    int32_t worldMinX = 0, worldMinY = 0, worldMinZ = 0;
    std::vector<uint32_t> voxels;
};
struct ImportedGiOccupancyResult {
    std::uint64_t worldVersion = 0;
    std::array<float, 3> origin{};
    std::vector<ImportedGiOccupancyChunk> chunks;
    uint32_t cellCount = 0;
    std::array<int, 3> cellMin{64, 64, 64}, cellMax{-1, -1, -1};
    float preparationMs = 0;
};
inline ImportedGiOccupancyResult
prepareImportedGiOccupancy(const ImportedGiGeometry& geometry, std::array<float, 3> origin,
                           std::uint64_t worldVersion, std::stop_token stop = {},
                           const std::atomic<std::uint64_t>* currentVersion = nullptr,
                           std::optional<std::uint64_t> requestGeneration = std::nullopt) {
    ImportedGiOccupancyResult result;
    result.origin = origin;
    result.worldVersion = worldVersion;
    const auto started = std::chrono::steady_clock::now();
    constexpr uint32_t kOccupancyResolution = kImportedGiOccupancyResolution;
    constexpr float kOccupancyCellSize = kImportedGiOccupancyCellSize;
    constexpr int kImportedGiChunkSize = 32;
    constexpr uint32_t kVoxelGiChunkVoxelCount = 32u * 32u * 32u;
    constexpr uint32_t kImportedGiVoxelType = 250u;
    auto& chunks = result.chunks;
    if (geometry.empty()) {
        return result;
    }
    chunks.reserve(8u);
    const int32_t originX = static_cast<int32_t>(std::floor(origin[0]));
    const int32_t originY = static_cast<int32_t>(std::floor(origin[1]));
    const int32_t originZ = static_cast<int32_t>(std::floor(origin[2]));
    for (int cz = 0; cz < 2; ++cz) {
        for (int cy = 0; cy < 2; ++cy) {
            for (int cx = 0; cx < 2; ++cx) {
                ImportedGiOccupancyChunk chunk{};
                const int worldChunkSize =
                    static_cast<int>(kImportedGiChunkSize * kOccupancyCellSize);
                chunk.worldMinX = originX + (cx * worldChunkSize);
                chunk.worldMinY = originY + (cy * worldChunkSize);
                chunk.worldMinZ = originZ + (cz * worldChunkSize);
                chunk.voxels.assign(kVoxelGiChunkVoxelCount, 0u);
                chunks.push_back(std::move(chunk));
            }
        }
    }
    const auto packVoxel = [&](const float albedo[3]) {
        const uint32_t r = static_cast<uint32_t>(std::clamp(albedo[0], 0.0f, 1.0f) * 255.0f + 0.5f);
        const uint32_t g = static_cast<uint32_t>(std::clamp(albedo[1], 0.0f, 1.0f) * 255.0f + 0.5f);
        const uint32_t b = static_cast<uint32_t>(std::clamp(albedo[2], 0.0f, 1.0f) * 255.0f + 0.5f);
        return kImportedGiVoxelType | (r << 8u) | (g << 16u) | (b << 24u);
    };
    const auto markCell = [&](int gx, int gy, int gz, const float albedo[3]) {
        if (gx < 0 || gy < 0 || gz < 0 || gx >= static_cast<int>(kOccupancyResolution) ||
            gy >= static_cast<int>(kOccupancyResolution) ||
            gz >= static_cast<int>(kOccupancyResolution)) {
            return;
        }
        const int chunkX = std::clamp(gx / kImportedGiChunkSize, 0, 1);
        const int chunkY = std::clamp(gy / kImportedGiChunkSize, 0, 1);
        const int chunkZ = std::clamp(gz / kImportedGiChunkSize, 0, 1);
        const int localX = gx - (chunkX * kImportedGiChunkSize);
        const int localY = gy - (chunkY * kImportedGiChunkSize);
        const int localZ = gz - (chunkZ * kImportedGiChunkSize);
        const std::size_t chunkIndex =
            static_cast<std::size_t>((chunkZ * 4) + (chunkY * 2) + chunkX);
        const std::size_t voxelIndex =
            static_cast<std::size_t>(localX) +
            (static_cast<std::size_t>(kImportedGiChunkSize) *
             (static_cast<std::size_t>(localZ) +
              (static_cast<std::size_t>(kImportedGiChunkSize) * static_cast<std::size_t>(localY))));
        if (chunkIndex >= chunks.size() || voxelIndex >= chunks[chunkIndex].voxels.size()) {
            return;
        }
        if (chunks[chunkIndex].voxels[voxelIndex] == 0u) {
            ++result.cellCount;
            result.cellMin[0] = std::min(result.cellMin[0], gx);
            result.cellMin[1] = std::min(result.cellMin[1], gy);
            result.cellMin[2] = std::min(result.cellMin[2], gz);
            result.cellMax[0] = std::max(result.cellMax[0], gx);
            result.cellMax[1] = std::max(result.cellMax[1], gy);
            result.cellMax[2] = std::max(result.cellMax[2], gz);
        }
        chunks[chunkIndex].voxels[voxelIndex] = packVoxel(albedo);
    };
    for (const auto& block : geometry) {
        for (const ImportedGiTriangle& triangle : *block) {
            if (stop.stop_requested() ||
                (currentVersion && currentVersion->load(std::memory_order_relaxed) != requestGeneration.value_or(worldVersion)))
                return {};
            const float minX = std::min({triangle.p0[0], triangle.p1[0], triangle.p2[0]});
            const float minY = std::min({triangle.p0[1], triangle.p1[1], triangle.p2[1]});
            const float minZ = std::min({triangle.p0[2], triangle.p1[2], triangle.p2[2]});
            const float maxX = std::max({triangle.p0[0], triangle.p1[0], triangle.p2[0]});
            const float maxY = std::max({triangle.p0[1], triangle.p1[1], triangle.p2[1]});
            const float maxZ = std::max({triangle.p0[2], triangle.p1[2], triangle.p2[2]});
            const float gridMaxX =
                origin[0] + static_cast<float>(kOccupancyResolution) * kOccupancyCellSize;
            const float gridMaxY =
                origin[1] + static_cast<float>(kOccupancyResolution) * kOccupancyCellSize;
            const float gridMaxZ =
                origin[2] + static_cast<float>(kOccupancyResolution) * kOccupancyCellSize;
            if (maxX < origin[0] || maxY < origin[1] || maxZ < origin[2] || minX > gridMaxX ||
                minY > gridMaxY || minZ > gridMaxZ) {
                continue;
            }
            const int gx0 = std::clamp(
                static_cast<int>(std::floor((minX - origin[0]) / kOccupancyCellSize)) - 1, 0,
                static_cast<int>(kOccupancyResolution) - 1);
            const int gy0 = std::clamp(
                static_cast<int>(std::floor((minY - origin[1]) / kOccupancyCellSize)) - 1, 0,
                static_cast<int>(kOccupancyResolution) - 1);
            const int gz0 = std::clamp(
                static_cast<int>(std::floor((minZ - origin[2]) / kOccupancyCellSize)) - 1, 0,
                static_cast<int>(kOccupancyResolution) - 1);
            const int gx1 = std::clamp(
                static_cast<int>(std::floor((maxX - origin[0]) / kOccupancyCellSize)) + 1, 0,
                static_cast<int>(kOccupancyResolution) - 1);
            const int gy1 = std::clamp(
                static_cast<int>(std::floor((maxY - origin[1]) / kOccupancyCellSize)) + 1, 0,
                static_cast<int>(kOccupancyResolution) - 1);
            const int gz1 = std::clamp(
                static_cast<int>(std::floor((maxZ - origin[2]) / kOccupancyCellSize)) + 1, 0,
                static_cast<int>(kOccupancyResolution) - 1);
            for (int gz = gz0; gz <= gz1; ++gz) {
                if (stop.stop_requested() ||
                    (currentVersion &&
                     currentVersion->load(std::memory_order_relaxed) != requestGeneration.value_or(worldVersion)))
                    return {};
                for (int gy = gy0; gy <= gy1; ++gy) {
                    for (int gx = gx0; gx <= gx1; ++gx) {
                        const odai::math::Vector3 center{
                            origin[0] + (gx + 0.5f) * kOccupancyCellSize,
                            origin[1] + (gy + 0.5f) * kOccupancyCellSize,
                            origin[2] + (gz + 0.5f) * kOccupancyCellSize};
                        if (importedGiTriangleOverlapsCell(triangle.p0, triangle.p1, triangle.p2,
                                                           center, kOccupancyCellSize * 0.5f)) {
                            markCell(gx, gy, gz, triangle.albedo);
                        }
                    }
                }
            }
        }
    }
    result.preparationMs =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
    return result;
}

// One running preparation, one coalesced request and one completed result.
// Jobs only see immutable geometry; no renderer or Vulkan state crosses
// threads.
class ImportedGiOccupancyWorker {
  public:
    ~ImportedGiOccupancyWorker() { stop(); }
    void request(std::shared_ptr<const ImportedGiGeometry> triangles, std::array<float, 3> origin,
                 std::uint64_t version) {
        std::lock_guard lock(m_mutex);
        const auto generation = m_requestGeneration.fetch_add(1, std::memory_order_relaxed) + 1;
        m_completed.reset();
        m_pending = Request{std::move(triangles), origin, version, generation};
        if (!m_thread.joinable())
            m_thread = std::jthread([this](std::stop_token stop) { run(stop); });
        m_cv.notify_one();
    }
    std::optional<ImportedGiOccupancyResult> take(std::uint64_t version) {
        std::lock_guard lock(m_mutex);
        auto result = std::exchange(m_completed, std::nullopt);
        if (result && result->worldVersion != version)
            return std::nullopt;
        return result;
    }
    void stop() {
        if (m_thread.joinable()) {
            m_thread.request_stop();
            m_cv.notify_all();
            m_thread.join(); // shutdown only, never the frame path
        }
        std::lock_guard lock(m_mutex);
        m_pending.reset();
        m_completed.reset();
    }

  private:
    struct Request {
        std::shared_ptr<const ImportedGiGeometry> triangles;
        std::array<float, 3> origin;
        std::uint64_t version;
        std::uint64_t generation;
    };
    void run(std::stop_token stop) {
        while (!stop.stop_requested()) {
            std::optional<Request> request;
            {
                std::unique_lock lock(m_mutex);
                m_cv.wait(lock, [&] { return stop.stop_requested() || m_pending.has_value(); });
                if (stop.stop_requested())
                    return;
                request = std::exchange(m_pending, std::nullopt);
            }
            auto result = prepareImportedGiOccupancy(*request->triangles, request->origin,
                                                     request->version, stop, &m_requestGeneration,
                                                     request->generation);
            if (stop.stop_requested())
                return;
            std::lock_guard lock(m_mutex);
            if (request->generation == m_requestGeneration.load(std::memory_order_relaxed))
                m_completed = std::move(result);
        }
    }
    // Camera-origin changes also supersede work within the same world version.
    std::atomic<std::uint64_t> m_requestGeneration{0};
    std::mutex m_mutex;
    std::condition_variable m_cv;
    std::optional<Request> m_pending;
    std::optional<ImportedGiOccupancyResult> m_completed;
    std::jthread m_thread;
};
} // namespace odai::render
