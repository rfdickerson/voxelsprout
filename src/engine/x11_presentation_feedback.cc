#include "engine/x11_presentation_feedback.h"
#include "core/log.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <cstdlib>
#include <fstream>
#include <utility>
#include <type_traits>

#if defined(__linux__) && __has_include(<xcb/present.h>) && __has_include(<X11/Xlib.h>)
#define ODAI_X11_PRESENT_FEEDBACK 1
#define GLFW_EXPOSE_NATIVE_X11
#include <GLFW/glfw3native.h>
#include <xcb/present.h>
#include <xcb/xcbext.h>
#include <dlfcn.h>
#endif

namespace odai::engine {

struct X11PresentationFeedback::Impl {
    std::ofstream stream;
#if defined(ODAI_X11_PRESENT_FEEDBACK)
    void* xlib = nullptr;
    void* xcb = nullptr;
    void* present = nullptr;
    xcb_connection_t* connection = nullptr;
    xcb_special_event_t* events = nullptr;
    xcb_window_t window = 0;
    xcb_present_event_t eventId = 0;
    std::uint32_t stamp = 0;
    bool selected = false;
    decltype(&::xcb_present_select_input_checked) selectInput = nullptr;
    decltype(&::xcb_unregister_for_special_event) unregisterEvents = nullptr;
    decltype(&::xcb_poll_for_special_event) pollEvent = nullptr;
    decltype(&::xcb_flush) flush = nullptr;

    ~Impl() {
        if (events) {
            unregisterEvents(connection, events);
        }
        if (selected) {
            selectInput(connection, eventId, window, 0);
            flush(connection);
        }
        if (present) dlclose(present);
        if (xcb) dlclose(xcb);
        if (xlib) dlclose(xlib);
    }
#endif
};

X11PresentationFeedback::X11PresentationFeedback(std::unique_ptr<Impl> impl)
    : m_impl(std::move(impl)) {}
X11PresentationFeedback::~X11PresentationFeedback() = default;

std::unique_ptr<X11PresentationFeedback> X11PresentationFeedback::open(GLFWwindow* window, const char* path) {
#if defined(ODAI_X11_PRESENT_FEEDBACK)
    if (glfwGetPlatform() != GLFW_PLATFORM_X11) {
        VOX_LOGW("presentation-feedback") << "X Present capture requires the X11 window platform";
        return nullptr;
    }
    auto impl = std::make_unique<Impl>();
    // These are optional native-system APIs. They add no dependency to ordinary
    // Vulkan operation on Wayland or to builds without X Present headers.
    impl->xlib = dlopen("libX11-xcb.so.1", RTLD_NOW | RTLD_LOCAL);
    impl->xcb = dlopen("libxcb.so.1", RTLD_NOW | RTLD_LOCAL);
    impl->present = dlopen("libxcb-present.so.0", RTLD_NOW | RTLD_LOCAL);
    if (!impl->xlib || !impl->xcb || !impl->present) {
        VOX_LOGW("presentation-feedback") << "native X Present libraries unavailable";
        return nullptr;
    }
    const auto load = [](auto& function, void* library, const char* name) {
        function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(dlsym(library, name));
        return function != nullptr;
    };
    using GetConnection = xcb_connection_t* (*)(Display*);
    GetConnection getConnection = nullptr;
    decltype(&::xcb_generate_id) generateId = nullptr;
    decltype(&::xcb_get_extension_data) extensionData = nullptr;
    decltype(&::xcb_register_for_special_xge) registerEvents = nullptr;
    decltype(&::xcb_request_check) requestCheck = nullptr;
    auto* extension = static_cast<xcb_extension_t*>(dlsym(impl->present, "xcb_present_id"));
    if (!extension || !load(getConnection, impl->xlib, "XGetXCBConnection") ||
        !load(generateId, impl->xcb, "xcb_generate_id") ||
        !load(extensionData, impl->xcb, "xcb_get_extension_data") ||
        !load(registerEvents, impl->xcb, "xcb_register_for_special_xge") ||
        !load(requestCheck, impl->xcb, "xcb_request_check") ||
        !load(impl->selectInput, impl->present, "xcb_present_select_input_checked") ||
        !load(impl->unregisterEvents, impl->xcb, "xcb_unregister_for_special_event") ||
        !load(impl->pollEvent, impl->xcb, "xcb_poll_for_special_event") ||
        !load(impl->flush, impl->xcb, "xcb_flush")) {
        VOX_LOGW("presentation-feedback") << "native X Present API unavailable";
        return nullptr;
    }
    impl->connection = getConnection(glfwGetX11Display());
    if (!impl->connection) return nullptr;
    const auto* support = extensionData(impl->connection, extension);
    if (!support || !support->present) {
        VOX_LOGW("presentation-feedback") << "X server lacks Present extension";
        return nullptr;
    }
    impl->window = static_cast<xcb_window_t>(glfwGetX11Window(window));
    impl->eventId = generateId(impl->connection);
    impl->events = registerEvents(impl->connection, extension, impl->eventId, &impl->stamp);
    if (!impl->events) return nullptr;
    auto* error = requestCheck(impl->connection, impl->selectInput(impl->connection,
        impl->eventId, impl->window, XCB_PRESENT_EVENT_MASK_COMPLETE_NOTIFY));
    if (error) {
        VOX_LOGW("presentation-feedback") << "cannot select Present completion events: " << unsigned(error->error_code);
        std::free(error);
        return nullptr;
    }
    impl->selected = true;
    impl->stream.open(path);
    if (!impl->stream) {
        VOX_LOGW("presentation-feedback") << "cannot open capture: " << path;
        return nullptr;
    }
    impl->stream << "cpu_frame,serial,ust_us,msc,kind,mode\n";
    impl->flush(impl->connection);
    VOX_LOGI("presentation-feedback") << "X Present UST/MSC capture enabled; timestamps are server events, not CPU poll time";
    return std::unique_ptr<X11PresentationFeedback>(new X11PresentationFeedback(std::move(impl)));
#else
    (void)window;
    (void)path;
    VOX_LOGW("presentation-feedback") << "X Present capture unavailable in this build";
    return nullptr;
#endif
}

void X11PresentationFeedback::poll(std::uint64_t cpuFrame) {
#if defined(ODAI_X11_PRESENT_FEEDBACK)
    while (auto* raw = m_impl->pollEvent(m_impl->connection, m_impl->events)) {
        const auto* event = reinterpret_cast<const xcb_present_complete_notify_event_t*>(raw);
        if (event->event_type == XCB_PRESENT_COMPLETE_NOTIFY && event->window == m_impl->window) {
            m_impl->stream << cpuFrame << ',' << event->serial << ',' << event->ust << ',' << event->msc
                << ',' << unsigned(event->kind) << ',' << unsigned(event->mode) << '\n';
        }
        std::free(raw);
    }
#else
    (void)cpuFrame;
#endif
}

} // namespace odai::engine
