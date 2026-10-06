#pragma once

#include <algorithm>
#include <cstdint>

namespace odai::render {

// GPU frame slots do not include the compositor's displayed and pending images.
// MAILBOX replacement can release either asynchronously, so reserve both without
// allowing more GPU submissions in flight. Zero maximum means no surface limit.
constexpr std::uint32_t chooseSwapchainImageCount(std::uint32_t minimum,
                                                 std::uint32_t maximum,
                                                 std::uint32_t gpuFrameSlots,
                                                 bool mailbox,
                                                 std::uint32_t requested = 0) {
    const auto desired = std::max({minimum, requested, gpuFrameSlots + (mailbox ? 2u : 0u)});
    return maximum ? std::min(desired, maximum) : desired;
}

} // namespace odai::render
