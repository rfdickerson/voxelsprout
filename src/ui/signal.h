#pragma once

#include <functional>
#include <memory>
#include <deque>
#include <tuple>
#include <type_traits>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

// Lightweight signal/slot system for the UI framework.
//
// Signal<Args...>: a multi-listener broadcast. connect() adds a listener;
// emit() fires all listeners in connection order. clear() disconnects all.
//
// SlotRegistry: maps string slot names to void() callables. wire(root) walks
// a widget tree and connects each widget's slotName to its activated signal.
// Use this to wire JSON-authored "on_click" strings to game callbacks:
//
//   SlotRegistry reg;
//   reg.on("build_farm", [&]{ game.buildFarm(city); });
//   reg.wire(*root);
//
// JSON schema:
//   { "type": "Button", "id": "build_btn", "on_click": "build_farm", ... }

namespace odai::ui {

class Widget;

// Connections use weak ownership: either endpoint may be destroyed first.
class ScopedConnection {
public:
    ScopedConnection() = default;
    explicit ScopedConnection(std::function<void()> disconnect) : disconnect_(std::move(disconnect)) {}
    ScopedConnection(const ScopedConnection&) = delete;
    ScopedConnection& operator=(const ScopedConnection&) = delete;
    ScopedConnection(ScopedConnection&& other) noexcept : disconnect_(std::move(other.disconnect_)) { other.disconnect_ = {}; }
    ScopedConnection& operator=(ScopedConnection&& other) noexcept {
        if (this != &other) { disconnect(); disconnect_ = std::move(other.disconnect_); other.disconnect_ = {}; }
        return *this;
    }
    ~ScopedConnection() { disconnect(); }
    void disconnect() { if (disconnect_) { auto fn = std::move(disconnect_); disconnect_ = {}; fn(); } }
private:
    std::function<void()> disconnect_;
};

template<typename... Args>
class Signal {
public:
    using Fn = std::function<void(Args...)>;
private:
    struct Listener { Fn fn; bool live = true; };
    struct State {
        std::vector<std::shared_ptr<Listener>> listeners;
        std::deque<std::tuple<std::decay_t<Args>...>> pending;
        bool dispatching = false;
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();
public:
    ~Signal() { clear(); }
    Signal() = default;
    Signal(const Signal&) = delete;
    Signal& operator=(const Signal&) = delete;

    // Legacy persistent subscription. New owners should retain connectScoped().
    void connect(Fn fn) { state_->listeners.push_back(std::make_shared<Listener>(Listener{std::move(fn)})); }
    [[nodiscard]] ScopedConnection connectScoped(Fn fn) {
        auto listener = std::make_shared<Listener>(Listener{std::move(fn)});
        state_->listeners.push_back(listener);
        return ScopedConnection([weak = std::weak_ptr<Listener>(listener)] {
            if (auto item = weak.lock()) item->live = false;
        });
    }
    void emit(Args... args) const {
        auto state = state_; // A callback may destroy the signal itself.
        state->pending.emplace_back(args...);
        if (state->dispatching) return;
        state->dispatching = true;
        try {
            while (!state->pending.empty()) {
                auto event = std::move(state->pending.front());
                state->pending.pop_front();
                auto snapshot = state->listeners;
                for (const auto& listener : snapshot)
                    if (listener->live) std::apply(listener->fn, event);
                std::erase_if(state->listeners, [](const auto& item) { return !item->live; });
            }
        } catch (...) {
            state->pending.clear();
            state->dispatching = false;
            throw;
        }
        state->dispatching = false;
    }
    void clear() {
        for (auto& listener : state_->listeners) listener->live = false;
        state_->listeners.clear();
        state_->pending.clear();
    }
    [[nodiscard]] bool empty() const {
        return std::none_of(state_->listeners.begin(), state_->listeners.end(), [](const auto& item) { return item->live; });
    }
};

class SlotRegistry {
public:
    // Register a named callback. Overwrites any existing registration.
    void on(std::string slotName, std::function<void()> fn) {
        m_slots[std::move(slotName)] = std::move(fn);
    }

    // Walk the widget tree rooted at `root` and connect each widget whose
    // slotName is non-empty to the registered callable. Unregistered names
    // are silently ignored (keeps JSON forward-compatible).
    void wire(Widget& root) const;

private:
    std::unordered_map<std::string, std::function<void()>> m_slots;
};

}  // namespace odai::ui
