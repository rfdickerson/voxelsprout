#pragma once

#include <coroutine>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <utility>

namespace odai::render {

enum class ImportedUploadStage { Textures, Vertices, Draws, Geometry, AwaitGpu, Publish, Arena };
enum class ImportedUploadStatus { Pending, Complete, Failed };
struct ImportedUploadProgress {
    ImportedUploadStatus status = ImportedUploadStatus::Pending;
    ImportedUploadStage stage = ImportedUploadStage::Textures;
    std::size_t chunkIndex = static_cast<std::size_t>(-1);
};

// One imported-scene upload, executed only on the renderer's owning thread.
// Suspension retains the existing upload routine's local resource guards;
// cancellation destroys them. No worker scheduling or alternate render path.
class ImportedSceneUpload {
public:
    struct promise_type {
        bool succeeded = false;
        std::uint64_t generation = 0;
        std::size_t chunkIndex = static_cast<std::size_t>(-1);
        ImportedUploadStage stage = ImportedUploadStage::Textures;
        ImportedSceneUpload get_return_object() {
            return ImportedSceneUpload{std::coroutine_handle<promise_type>::from_promise(*this)};
        }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        std::suspend_always yield_value(ImportedUploadStage next) noexcept { stage = next; return {}; }
        void return_value(bool value) noexcept { succeeded = value; }
        void unhandled_exception() { std::terminate(); }
    };
    ImportedSceneUpload() = default;
    ImportedSceneUpload(ImportedSceneUpload&& other) noexcept : m_handle(std::exchange(other.m_handle, {})) {}
    ImportedSceneUpload& operator=(ImportedSceneUpload&& other) noexcept {
        if (this != &other) { reset(); m_handle = std::exchange(other.m_handle, {}); }
        return *this;
    }
    ImportedSceneUpload(const ImportedSceneUpload&) = delete;
    ImportedSceneUpload& operator=(const ImportedSceneUpload&) = delete;
    ~ImportedSceneUpload() { reset(); }
    void reset() { if (m_handle) { m_handle.destroy(); m_handle = {}; } }
    void advance() { if (m_handle && !m_handle.done()) m_handle.resume(); }
    bool done() const { return !m_handle || m_handle.done(); }
    bool succeeded() const { return m_handle && m_handle.done() && m_handle.promise().succeeded; }
    ImportedUploadStage stage() const { return m_handle ? m_handle.promise().stage : ImportedUploadStage::Textures; }
    void setGeneration(std::uint64_t value) { if (m_handle) m_handle.promise().generation = value; }
    std::uint64_t generation() const { return m_handle ? m_handle.promise().generation : 0; }
    void setChunkIndex(std::size_t index) { if (m_handle) m_handle.promise().chunkIndex = index; }
    std::size_t chunkIndex() const { return m_handle ? m_handle.promise().chunkIndex : static_cast<std::size_t>(-1); }
private:
    explicit ImportedSceneUpload(std::coroutine_handle<promise_type> handle) : m_handle(handle) {}
    std::coroutine_handle<promise_type> m_handle{};
};

} // namespace odai::render
