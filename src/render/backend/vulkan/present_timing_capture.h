#pragma once
#include <vulkan/vulkan.h>
#include "render/present_timing_budget.h"
#include "render/present_feedback_controller.h"
#include "render/renderer_types.h"
#include <array>
#include <cstdint>
#include <fstream>

namespace odai::render {

// Optional Wayland timing capture and calibrated frame-start pacing. A bounded
// results queue never turns instrumentation into presentation backpressure.
class PresentTimingCapture {
public:
    static bool supportsSurface(VkInstance instance, VkPhysicalDevice physicalDevice, VkSurfaceKHR surface);
    bool begin(VkInstance instance, VkPhysicalDevice physicalDevice, VkDevice device, VkSwapchainKHR swapchain, std::uint64_t generation);
    void end();
    void poll();
    PresentFeedbackPacingStats pace(double maxFps);
#if defined(VK_EXT_present_timing)
    bool prepare(VkPresentTimingInfoEXT& info);
    void submitted(VkResult result, std::uint64_t presentId);
private:
    static constexpr std::uint32_t capacity = PresentTimingBudget::capacity;
    VkDevice m_device = VK_NULL_HANDLE;
    VkSwapchainKHR m_swapchain = VK_NULL_HANDLE;
    PFN_vkGetPastPresentationTimingEXT m_getPast = nullptr;
    PFN_vkGetSwapchainTimingPropertiesEXT m_getProperties = nullptr;
    std::uint64_t m_generation = 0, m_domainId = 0;
    PresentTimingBudget m_budget;
    bool m_active = false, m_warnedFull = false;
    VkSwapchainTimingPropertiesEXT m_properties{};
    std::uint64_t m_propertiesCounter = 0, m_domainCounter = 0;
    PFN_vkGetCalibratedTimestampsKHR m_calibrate = nullptr;
    VkTimeDomainKHR m_domainType{};
    bool m_pacingRequested = false, m_calibrationSupported = false, m_calibrated = false;
    PresentFeedbackClock m_clock;
    std::int64_t m_calibratedAt = 0, m_frameStart = 0;
    PresentFeedbackController m_controller;
    struct Submission { std::uint64_t id = 0; std::int64_t start = 0; };
    std::array<Submission, capacity> m_submissions{};
    std::ofstream m_csv;
    bool m_fileAttempted = false;
    std::array<VkPastPresentationTimingEXT, capacity> m_results{};
    std::array<std::array<VkPresentStageTimeEXT, 4>, capacity> m_stages{};
#endif
};

} // namespace odai::render
