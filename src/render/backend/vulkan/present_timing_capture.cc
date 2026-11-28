#include "render/backend/vulkan/present_timing_capture.h"
#include "core/log.h"
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>
#include <thread>
#include <limits>
#include <string_view>

namespace odai::render {
namespace {
std::int64_t steadyNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}


bool PresentTimingCapture::supportsSurface(VkInstance instance, VkPhysicalDevice physicalDevice, VkSurfaceKHR surface) {
#if defined(VK_EXT_present_timing) && defined(VK_KHR_present_id2)
    const auto getCaps = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR>(
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceSurfaceCapabilities2KHR"));
    if (!getCaps) return false;
    VkPresentTimingSurfaceCapabilitiesEXT timing{};
    timing.sType = VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT;
    VkSurfaceCapabilitiesPresentId2KHR ids{};
    ids.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR;
    timing.pNext = &ids;
    VkSurfaceCapabilities2KHR caps{};
    caps.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR;
    caps.pNext = &timing;
    VkPhysicalDeviceSurfaceInfo2KHR info{};
    info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR;
    info.surface = surface;
    const char* pacing = std::getenv("ODAI_PRESENT_PACING");
    const VkPresentStageFlagsEXT requiredStages = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT |
        ((pacing && std::string_view(pacing) == "1") ? VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT : 0);
    return getCaps(physicalDevice, &info, &caps) == VK_SUCCESS && timing.presentTimingSupported &&
        ids.presentId2Supported && (timing.presentStageQueries & requiredStages) == requiredStages;
#else
    (void)instance; (void)physicalDevice; (void)surface;
    return false;
#endif
}

bool PresentTimingCapture::begin(VkInstance instance, VkPhysicalDevice physicalDevice, VkDevice device, VkSwapchainKHR swapchain, std::uint64_t generation) {
#if defined(VK_EXT_present_timing)
    m_device = device; m_swapchain = swapchain; m_generation = generation;
    m_budget.reset(); m_active = false; m_warnedFull = false;
    m_properties = {};
    m_properties.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_TIMING_PROPERTIES_EXT;
    m_propertiesCounter = 0;
    const auto setQueue = reinterpret_cast<PFN_vkSetSwapchainPresentTimingQueueSizeEXT>(
        vkGetDeviceProcAddr(device, "vkSetSwapchainPresentTimingQueueSizeEXT"));
    const auto getDomains = reinterpret_cast<PFN_vkGetSwapchainTimeDomainPropertiesEXT>(
        vkGetDeviceProcAddr(device, "vkGetSwapchainTimeDomainPropertiesEXT"));
    m_getPast = reinterpret_cast<PFN_vkGetPastPresentationTimingEXT>(vkGetDeviceProcAddr(device, "vkGetPastPresentationTimingEXT"));
    m_getProperties = reinterpret_cast<PFN_vkGetSwapchainTimingPropertiesEXT>(vkGetDeviceProcAddr(device, "vkGetSwapchainTimingPropertiesEXT"));
    if (!setQueue || !getDomains || !m_getPast || !m_getProperties) return false;
    VkSwapchainTimeDomainPropertiesEXT domains{};
    domains.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_TIME_DOMAIN_PROPERTIES_EXT;
    std::uint64_t counter = 0;
    if (getDomains(device, swapchain, &domains, &counter) != VK_SUCCESS || !domains.timeDomainCount) return false;
    std::vector<VkTimeDomainKHR> types(domains.timeDomainCount);
    std::vector<std::uint64_t> ids(domains.timeDomainCount);
    domains.pTimeDomains = types.data(); domains.pTimeDomainIds = ids.data();
    if (getDomains(device, swapchain, &domains, &counter) != VK_SUCCESS || !domains.timeDomainCount) return false;
    m_domainId = ids[0];
    m_domainType = types[0];
    m_calibrated = false; m_calibratedAt = 0; m_frameStart = 0;
    m_controller.reset(); m_submissions = {};
    const char* pacing = std::getenv("ODAI_PRESENT_PACING");
    m_pacingRequested = pacing && std::string_view(pacing) == "1";
    m_calibrate = reinterpret_cast<PFN_vkGetCalibratedTimestampsKHR>(vkGetDeviceProcAddr(device, "vkGetCalibratedTimestampsKHR"));
    m_calibrationSupported = false;
    if (m_pacingRequested) {
        const auto getCalibratable = reinterpret_cast<PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR"));
        std::uint32_t count = 0;
        if (getCalibratable && getCalibratable(physicalDevice, &count, nullptr) == VK_SUCCESS) {
            std::vector<VkTimeDomainKHR> available(count);
            if (getCalibratable(physicalDevice, &count, available.data()) == VK_SUCCESS)
                m_calibrationSupported = m_calibrate && std::find(available.begin(), available.end(), m_domainType) != available.end();
        }
        VOX_LOGI("render") << "present feedback pacing: calibrationSupported=" << (m_calibrationSupported ? "yes" : "no");
    }
    m_domainCounter = counter;
    if (setQueue(device, swapchain, capacity) != VK_SUCCESS) return false;
    if (!m_fileAttempted) {
        m_fileAttempted = true;
        if (const char* path = std::getenv("ODAI_PRESENT_TIMING_CSV")) {
            m_csv.open(path);
            if (!m_csv) {
                VOX_LOGW("render") << "EXT present timing: cannot open capture " << path;
                return false;
            }
            m_csv << "version,swapchain_generation,present_id,report_complete,stage,time_ns,time_domain,time_domain_id,refresh_duration_ns,refresh_interval_ns,timing_properties_counter,time_domains_counter\n";
        }
    }
    if (std::getenv("ODAI_PRESENT_TIMING_CSV") && !m_csv.is_open()) return false;
    m_active = true;
    VOX_LOGI("render") << "EXT present timing: first-pixel-out capture enabled generation=" << generation
        << " resultsCapacity=" << capacity << " timeDomain=" << static_cast<int>(types[0]) << " timeDomainId=" << m_domainId;
    return true;
#else
    (void)instance; (void)physicalDevice; (void)device; (void)swapchain; (void)generation;
    return false;
#endif
}

void PresentTimingCapture::end() {
#if defined(VK_EXT_present_timing)
    poll();
    if (m_budget.pending()) {
        VOX_LOGI("render") << "EXT present timing: retiring generation=" << m_generation
            << " unavailableReports=" << m_budget.pending();
    }
    if (m_csv.is_open()) m_csv.flush();
    m_active = false; m_swapchain = VK_NULL_HANDLE; m_budget.reset();
#endif
}

#if defined(VK_EXT_present_timing)
bool PresentTimingCapture::prepare(VkPresentTimingInfoEXT& info) {
    if (!m_active) return false;
    if (!m_budget.canRequest()) {
        if (!m_warnedFull) {
            VOX_LOGW("render") << "EXT present timing: feedback queue full; continuing without new timing requests";
        }
        m_warnedFull = true;
        return false;
    }
    info.timeDomainId = m_domainId;
    info.presentStageQueries = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT;
    if (m_pacingRequested) info.presentStageQueries |= VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT;
    // MAILBOX uses zero Vulkan target time; calibrated feedback controls CPU starts.
    return true;
}

void PresentTimingCapture::submitted(VkResult result, std::uint64_t presentId) {
    if (result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR) {
        m_budget.accepted();
        m_submissions[presentId % capacity] = {presentId, m_frameStart};
    }
    else {
        VOX_LOGW("render") << "EXT present timing: presentation failed (" << result << "); disabling capture until recreation";
        m_active = false;
    }
}
#endif

PresentFeedbackPacingStats PresentTimingCapture::pace(double maxFps) {
    PresentFeedbackPacingStats stats{};
#if defined(VK_EXT_present_timing)
    auto now = steadyNs();
    m_frameStart = now;
    if (!m_active || !m_pacingRequested || !m_calibrationSupported) return stats;
    if (!m_calibrated || now - m_calibratedAt > 1'000'000'000) {
        std::array<VkSwapchainCalibratedTimestampInfoEXT, 2> locals{};
        std::array<VkCalibratedTimestampInfoKHR, 2> infos{};
        const std::uint32_t count = m_domainType == VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT ? 2 : 1;
        for (std::uint32_t i = 0; i < count; ++i) {
            locals[i].sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CALIBRATED_TIMESTAMP_INFO_EXT;
            locals[i].swapchain = m_swapchain; locals[i].timeDomainId = m_domainId;
            locals[i].presentStage = i == 0 ? VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT : VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT;
            infos[i].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
            infos[i].timeDomain = m_domainType;
            if (m_domainType == VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT || m_domainType == VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT)
                infos[i].pNext = &locals[i];
        }
        std::array<std::uint64_t, 2> timestamps{};
        std::uint64_t deviation = 0;
        const auto before = steadyNs();
        const auto result = m_calibrate(m_device, count, infos.data(), timestamps.data(), &deviation);
        const auto after = steadyNs();
        PresentFeedbackClock candidate;
        const bool valid = result == VK_SUCCESS && candidate.calibrate(before, after, timestamps[0],
            count == 1 ? timestamps[0] : timestamps[1], deviation);
        if (valid) {
            m_clock = candidate;
            m_calibrated = true;
            m_calibratedAt = after;
        } else if (!m_calibrated || after - m_calibratedAt > 2'000'000'000) {
            m_calibrated = false;
            m_controller.reset();
            return stats;
        }
        // Retry uncertain refreshes next frame, retaining the last accepted
        // mapping for at most two seconds instead of disrupting its cadence.
    }
    poll();
    m_controller.configure(maxFps, static_cast<std::int64_t>(m_properties.refreshDuration),
                           m_properties.refreshInterval == std::numeric_limits<std::uint64_t>::max());
    now = steadyNs();
    const auto target = m_controller.deadline(now);
    if (!target || !m_active) return stats;
    stats.locked = true;
    stats.periodMs = m_controller.period() / 1e6;
    stats.phaseErrorMs = m_controller.phaseError() / 1e6;
    stats.feedbackAgeMs = m_controller.feedbackAge(now) / 1e6;
    if (target > now) std::this_thread::sleep_until(std::chrono::steady_clock::time_point(
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::nanoseconds(target))));
    const auto after = steadyNs();
    stats.waitMs = (after-now) / 1e6;
    stats.lateMs = std::max(std::int64_t{0},after-target) / 1e6;
    m_frameStart = after;
    m_controller.started(after);
#else
    (void)maxFps;
#endif
    return stats;
}

void PresentTimingCapture::poll() {
#if defined(VK_EXT_present_timing)
    if (!m_active) return;
    const VkResult propertiesResult = m_getProperties(m_device, m_swapchain, &m_properties, &m_propertiesCounter);
    if (propertiesResult != VK_SUCCESS) {
        VOX_LOGW("render") << "EXT present timing: properties unavailable (" << propertiesResult << "); disabling capture";
        m_active = false;
        return;
    }
    for (std::size_t index = 0; index < capacity; ++index) {
        m_results[index] = {};
        m_results[index].sType = VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_EXT;
        m_results[index].presentStageCount = static_cast<std::uint32_t>(m_stages[index].size());
        m_results[index].pPresentStages = m_stages[index].data();
    }
    VkPastPresentationTimingInfoEXT info{};
    info.sType = VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_INFO_EXT;
    info.swapchain = m_swapchain;
    info.flags = VK_PAST_PRESENTATION_TIMING_ALLOW_OUT_OF_ORDER_RESULTS_BIT_EXT;
    VkPastPresentationTimingPropertiesEXT results{};
    results.sType = VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_PROPERTIES_EXT;
    results.presentationTimingCount = capacity; results.pPresentationTimings = m_results.data();
    const VkResult result = m_getPast(m_device, &info, &results);
    if (result != VK_SUCCESS && result != VK_INCOMPLETE) {
        VOX_LOGW("render") << "EXT present timing: results unavailable (" << result << "); disabling capture";
        m_active = false;
        return;
    }
    for (std::uint32_t index = 0; index < results.presentationTimingCount; ++index) {
        const auto& record = m_results[index];
        if (record.reportComplete) m_budget.completed();
        if (m_calibrated && record.reportComplete && record.timeDomainId == m_domainId && record.timeDomain == m_domainType) {
            std::int64_t pixel = 0, ready = 0;
            for (std::uint32_t i = 0; i < std::min<std::uint32_t>(record.presentStageCount, 4); ++i) {
                const auto& stage = record.pPresentStages[i];
                if (!stage.time) continue;
                if (stage.stage == VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT) pixel = m_clock.pixel(stage.time);
                if (stage.stage == VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT) ready = m_clock.ready(stage.time);
            }
            const auto& submission = m_submissions[record.presentId % capacity];
            m_controller.observe(pixel, submission.id == record.presentId ? submission.start : 0, ready);
        }
        if (!m_csv.is_open()) continue;
        const auto write = [&](VkPresentStageFlagsEXT stage, std::uint64_t time) {
            m_csv << "1," << m_generation << ',' << record.presentId << ',' << record.reportComplete
                << ',' << stage << ',' << time << ',' << static_cast<int>(record.timeDomain) << ',' << record.timeDomainId
                << ',' << m_properties.refreshDuration << ',' << m_properties.refreshInterval
                << ',' << results.timingPropertiesCounter << ',' << results.timeDomainsCounter << '\n';
        };
        // A complete record with no stage timestamp is retained as unavailable,
        // rather than manufacturing a CPU timestamp for a replaced frame.
        if (!record.presentStageCount) write(0, 0);
        for (std::uint32_t stage = 0; stage < std::min<std::uint32_t>(record.presentStageCount, 4); ++stage)
            write(record.pPresentStages[stage].stage, record.pPresentStages[stage].time);
    }
    if (results.timeDomainsCounter != m_domainCounter) {
        VOX_LOGW("render") << "EXT present timing: time domains changed; disabling capture until recreation";
        m_active = false;
        m_controller.reset();
    }

#endif
}

} // namespace odai::render
