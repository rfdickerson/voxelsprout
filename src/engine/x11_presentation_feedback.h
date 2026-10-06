#pragma once

#include <cstdint>
#include <memory>

struct GLFWwindow;

namespace odai::engine {

// Optional X Present UST/MSC capture. This consumes only its own special-event
// queue, leaving GLFW input events and the renderer's presentation queue alone.
class X11PresentationFeedback {
public:
    static std::unique_ptr<X11PresentationFeedback> open(GLFWwindow* window, const char* path);
    ~X11PresentationFeedback();
    void poll(std::uint64_t cpuFrame);

private:
    struct Impl;
    explicit X11PresentationFeedback(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
};

} // namespace odai::engine
