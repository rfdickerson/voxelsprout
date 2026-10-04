# UI-001: DPI-aware, adaptive RPG user interface

Status: Partial

## Goal

Provide a readable, responsive UI for Morrowind, Oblivion, Fallout 3/New Vegas,
and Skyrim, usable with mouse and keyboard or an Xbox controller. Extend the
existing retained UI library with a consistent display, input, focus, and event
contract. Panels, buttons, sliders, text boxes, and rich text must work together
as reusable building blocks for inventory, dialogue, journals, settings, and
character creation.

This document defines the implementation contract. The foundations below are
partially implemented; their presence does not certify the complete capability.

## Existing implementation and gaps

| Foundation | Current evidence | Planned work |
|---|---|---|
| Retained tree and CPU draw lists | `src/ui/widget.h`, `ui_context.{h,cc}`, `ui_draw_list.h` | Add consistent layout metrics, focus, capture, and input ownership. |
| Display scaling | `GameApp::contentScale()` in `src/engine/game_app.cc`; application-specific sizing in `BethesdaApp` | Centralize policy; distinguish display density from available layout area and user readability preferences. |
| Basic widgets | `src/ui/widgets/` already contains all five requested widget types, stacks, scrolling, and modals | Complete common behavior rather than create a second widget library. Stack layout currently occurs during drawing; move layout before hit testing. |
| Controller navigation | `nav_input.h` has actions, repeat, and stick hysteresis; `nav_focus.h` has spatial navigation | Integrate with the retained tree using stable identity and focus scopes. Existing focus uses rebuilt list indices. |
| Text | Font atlases, SDF support, styled spans, links, and cached rich-text layout | Make sizes and cache invalidation consistent; improve editing and controller access. Current text box exposes basic append/backspace/submit behavior. |
| Observers | `Signal` supports multiple listeners; several widgets also expose single callbacks | Add scoped subscriptions and typed change/commit events with defined lifetime and dispatch behavior. |
| Tests | `odai_ui_tests`, `odai_swf_font_tests`, HARNESS-006 | Add retained-widget input and layout coverage. Existing headless inventory intents do not prove widget pixels or complete controller integration. |

Source paths in this table are relative to the repository root, or to `src/ui/`
where only a basename is shown. Implementation must read each owning subsystem's
local `AGENTS.md` before editing it.

## Dependencies and ownership

- `odai_ui` owns platform-independent metrics, layout, widgets, focus, text, and
  signals. It remains CPU-only and usable without GLFW or Vulkan.
- The application/platform layer supplies window size, framebuffer size, display
  content scale, keyboard/text input, pointer input, and mapped gamepad state.
- The existing renderer owns font/icon texture uploads and Vulkan UI drawing.
  UI composites at native framebuffer resolution independently of 3D render scale
  and temporal upscaling, through the existing explicit rendering path.
- Bethesda screen adapters translate widget events into existing session commands
  and refresh displayed state from session results. Widgets do not own gameplay.
- [HARNESS-006](../harness/HARNESS-006-headless-ui-testing.md) provides flow replay;
  [HARNESS-004](../harness/HARNESS-004-visual-regression-testing.md) provides the
  visual-regression foundation. Both need targeted evidence for this capability.
- [MECH-001](../mechanics/MECH-001-player-inventory.md) supplies a real integration
  slice. Completion of every game's menus is not a dependency of this foundation.

## Required behavior

### UI-001-A: Display metrics and readable sizing

Use explicit coordinate spaces: OS window coordinates, framebuffer pixels, and
UI logical units. Introduce a single display-metrics value containing window and
framebuffer extents, per-axis pointer conversion ratios, platform content scale,
safe-area insets, user UI scale, and user text scale. Validate zero/nonfinite
values; a minimized window suspends layout/drawing without division by zero.

Resolve one uniform density factor `D` in framebuffer pixels per UI unit at the
platform boundary. Keep its platform policy distinct from pointer conversion:
OS text scaling and framebuffer/window ratios need not match, particularly on
X11. The existing clamping policy needs explicit platform fixtures before it is
retained or changed. Use supported OS scale hints rather than inferring physical
monitor size or viewing distance from resolution alone.

Proposed sizing contract:

```text
layout scale = resolved density D * user UI scale U
available UI extent = safe framebuffer extent / layout scale
font pixel height = semantic font size * layout scale * user text scale T
pointer framebuffer position = window position * framebuffer/window ratio
pointer UI position = (pointer framebuffer position - safe-area origin) / layout scale
```

Use logical units for new layout metrics and one explicit transform to draw-list
pixels, clips, and hit tests. Do not silently reinterpret existing `Px` fields;
migrate callers with named conversion boundaries. Apply each scale exactly once.

Initial tunable defaults: 18-unit body text, 16-unit secondary text, 24-unit
headings, UI scale 0.75–2.0, and independent text scale 1.0–2.0. An explicit couch
preset uses 28-unit body text and larger controls. Connecting a controller changes
prompts and input focus, not the player's chosen text size. Save preferences in
application settings without changing gameplay-save or scene serialization.

Reflow when density, extent, safe area, theme metrics, or either scale changes.
Invalidate dependent text measurements and cached rich-text geometry. Refresh
font resources at suitable raster sizes or supported SDF scales, with bounded
cache growth and renderer-safe retirement of old atlases. No per-frame rebaking.

### UI-001-B: Screen-aware layout

Layout uses available logical width and height after scaling. Small windows
switch to stacked views, tabs, or scrolling; wide windows may show adjacent
inventory/details panels. Keep readable text sizes instead of shrinking an entire
screen until it fits. Constrain long reading columns on ultrawide screens.

Extend current containers with a small measure/arrange contract: padding, gap,
minimum/preferred/maximum size, alignment, and fill. Measure wrapped text before
arranging controls. Run layout before input hit testing and focus navigation;
drawing must not be the step that makes hit rectangles correct.

Use an initial compact breakpoint below 900 available UI units in width; also
test height constraints so short windows retain access to primary actions.
Breakpoints and font defaults are theme policy, not duplicated screen constants.
Controls grow to fit larger text. At the supported minimum 768×432 logical
window, all actions remain reachable through reflow/scrolling at supported text
scales. No invisible off-screen confirmation or close buttons.

### UI-001-C: Mouse, keyboard, and Xbox controller

Retain pointer input and semantic navigation as distinct inputs feeding one
widget interaction model. Aggregate physical sources before deriving action
edges, so a held direction never becomes a fresh press every frame.

| Operation | Mouse / keyboard | Xbox controller |
|---|---|---|
| Focus/navigation | Pointer, Tab/Shift+Tab; arrows where appropriate | D-pad or left stick |
| Activate | Left click, Enter/Space | A |
| Cancel/back | Escape | B |
| Previous/next tab | Ctrl+Tab / Ctrl+Shift+Tab | LB/RB |
| Adjust focused slider | Drag or Left/Right; Home/End | Left/Right, with timed repeat |
| Scroll reading pane | Wheel, Page Up/Down | Right stick |
| Open/close menu | Existing mapped menu binding | Menu button |

These are default mappings, resolved through the application's action mapping.
Context consumes editing keys before general navigation. One action has one
owner: a modal consumes Cancel before the underlying menu or gameplay sees it.

Focus belongs to a stable widget identity within a screen scope. Skip hidden and
disabled controls, scroll focused content into view, keep focus through reflow,
and choose a deterministic neighbor if its widget disappears. Tab order is
explicit or tree-based; directional navigation may reuse spatial scoring.
Modals trap focus and restore it to the opener when closed.

Provide pointer capture for dragging and cancel it on widget removal, window
focus loss, or screen closure. A stationary pointer must not steal controller
focus. Switch prompt glyphs on meaningful device activity; ignore stick drift.
Disconnecting a controller clears held actions and repeat state without losing
screen state; reconnection resumes normally. UI consumption prevents simultaneous
gameplay activation, including the release edge after a menu closes.

### UI-001-D: Widget contracts

| Widget | Required behavior |
|---|---|
| Panel | Background/border, padding, child layout, clipping, visibility and disabled propagation; optional scrolling through existing scroll containers. |
| Button | Label/icon, visible hover/focus/pressed/disabled states; exactly one activation for a completed click or Accept gesture; cancel a pointer click released outside. |
| Slider | Explicit min/max/step, clamping, pointer capture, keyboard/controller adjustment, visible value, change and commit events. Left/Right adjusts while focused; Up/Down or Tab can leave the control. |
| Text box | Single-line UTF-8 value, caret, selection, insertion/deletion, Home/End, clipboard integration through the platform adapter, horizontal scrolling, validation, maximum length, submit and cancel. Editing must not split UTF-8 sequences; specify grapheme-safe movement/deletion for supported text. |
| Rich text | Read-only wrapped styled spans, colors, icons, links and tooltips; scrolling, keyboard/controller link focus and activation, and accessible tooltip access without hover. Reflow and hit regions agree with rendered text. |

Text boxes must support a controller-only name-entry flow. A focused text box
opens an in-engine on-screen keyboard with A (or a platform keyboard where
available); editing is staged until confirm, and B cancels it. Physical keyboard
entry uses the same validation and commit path. Define text editing actions
separately from Unicode text events instead of encoding control keys as text.

Reuse the existing rich-text dialect. Handle malformed markup deterministically,
escape literal user text, and bound parsing/layout work. Links emit identifiers
to a screen observer; markup cannot execute scripts or open arbitrary resources.
Document supported glyph coverage and fallback. Full multilingual shaping/IME
support requires a separate capability and is not claimed by this one.

### UI-001-E: Observable events

Extend the existing typed `Signal` mechanism rather than introduce a global bus.
Observers can register independently and disconnect individually. A move-only
scoped connection disconnects when its owner is destroyed and remains safe if
the signal dies first. Screen teardown must leave no callbacks into dead objects.

Provide typed activation, value-changed, value-committed, text-changed,
text-submitted, focus-changed, and link-activated events as appropriate. Payloads
contain stable source identity, owned values (including old/new values for
changes), and input origin. No borrowed widget pointers in deferred events.

Dispatch contract:

1. Update widget state before notifying observers; listeners run in registration
   order on the UI thread.
2. Listeners added during dispatch first run on the next event. A listener
   disconnected before its turn does not run. Self-disconnection is safe.
3. Queue nested emissions until the current event finishes. Defer tree removal
   and screen transitions until input dispatch completes; discard pending events
   whose screen/source generation is no longer live.
4. An unchanged value produces no change event. Programmatic setters default to
   silent updates; explicit notification identifies a programmatic origin.
5. Dragging/repeat emits changes as values change; release emits one commit if
   the interaction changed the value. Cancellation restores the initial slider
   value with a change notification when needed, and emits no commit.

Screen observers translate events into session commands. After command handling,
refresh widgets silently from authoritative session state, avoiding feedback
loops. Rendering emits no gameplay or observer events. Worker threads marshal
results to the application update boundary before touching the UI.

## Implementation sequence

| Phase | Small coherent change | Exit evidence |
|---|---|---|
| 1. Metrics and layout | Add display metrics, semantic style sizes, explicit coordinate transforms, and measure/arrange for required containers. | Scale, resize, clipping, and pointer round-trip tests; no stale first-frame hit rectangles. |
| 2. Interaction | Connect semantic actions to retained widgets; stable focus, modal scopes, capture, input consumption, and prompt switching. | Pointer/keyboard/controller event replay, repeat timing, focus restoration, disconnect tests. |
| 3. Observer lifetime | Extend signals with scoped connections and dispatch rules; adapt existing callbacks incrementally. | Multi-observer ordering, reentrancy, disconnect and teardown tests; no duplicate legacy/new notifications. |
| 4. Widget completion | Apply metrics, interaction and typed events to all required widgets; text editing and on-screen keyboard. | Shared widget fixture exercises every widget through actual input dispatch. |
| 5. RPG integration | Migrate one existing inventory screen; add a compact settings/name-entry fixture and journal/dialogue rich-text fixture. | Same inventory command and displayed result through mouse/keyboard and controller; controller-only text entry. |
| 6. Presentation and certification | Native-resolution captures, platform DPI transitions, regression checks, and documentation. | All acceptance gates below, evidence recorded, then status update. |

Keep existing runtime screens working during migration. Use temporary adapters
for legacy pixel sizing and single callbacks, with one authoritative notification
path. Do not replace all game menus at once. No new render graph, scripting
system, engine plugin mechanism, or changes to imported-scene formats.

## Verification and Definition of Done

All of the following are required before UI-001 is Implemented:

- CPU metrics/layout tests cover density 1.0, 1.25, 1.5, and 2.0; independent UI
  and text scaling; safe areas; zero-sized windows; and changed scale/extent in
  the same frame as pointer input. Include X11-style differing content-scale and
  backing-ratio fixtures. Rendered and input coordinates agree within one pixel.
- Synthetic retained-widget fixtures exercise 768×432 and 1280×720 logical
  windows, 1920×1080 and 3840×2160 framebuffers, and a 3440×1440 ultrawide case.
  Record each fixture's window size, framebuffer size, resolved density, and
  user scales explicitly. Test text scale 1.0, 1.5, and 2.0 and couch mode.
  Every required action remains reachable; wrapped text and clips stay in bounds.
- Each interactive widget has equivalent pointer/keyboard/controller outcomes,
  visible focus, disabled behavior, and exact event-count assertions. Test modal
  trapping, focus removal, scrolling, drag cancellation, and device switching.
- Text fixtures cover selection replacement, multibyte and combining text,
  limits, malformed markup, long unbroken words, rich-text link focus, and
  controller-only entry, confirm, and cancel.
- Observer fixtures cover multiple listeners, self/other disconnection, addition
  during emission, nested events, owner destruction, screen closure in a
  callback, and silent model refresh without recursive commands.
- Extend HARNESS-006 using the same production input/dispatch path, not direct
  callback invocation. Assert visible UI state and resulting inventory state;
  equivalent replays produce equivalent snapshots and intentional failures fail.
- Run `odai_ui_tests`, `odai_swf_font_tests`, headless inventory/replay tests, and
  the full configured CTest suite. Preserve headless operation without display,
  GPU, or retail assets. Add targeted tests before changing each behavior.
- Render fixed synthetic content with deterministic fonts and inspect native
  framebuffer captures for glyph clarity, focus, clipping, and fractional-scale
  alignment. GPU captures complement CPU geometry assertions. The headless
  intent runner alone cannot certify visual quality.
- Manually verify an Xbox controller, disconnect/reconnect, window resize, and
  monitor/content-scale transitions on supported window backends. Record backend
  and scale inputs; missing platform evidence remains an explicit limitation.
- Check an optimized build for idle layout/font-cache churn and bounded resource
  growth over repeated scale/screen changes. No font rebake or full text reflow
  on unchanged frames; no new claim of PERF-001 compliance from this check.

Suggested commands once implementation exists:

```bash
python3 tools/ai/nav.py owner src/ui/ui_context.h
python3 tools/ai/nav.py tests src/ui/ui_context.h
cmake --build --preset linux-vcpkg -j
ctest --test-dir build-linux --output-on-failure -R '^odai_(ui_tests|swf_font_tests|headless_ui_inventory|headless_ui_replay)$'
ctest --test-dir build-linux --output-on-failure
```

Confirm registration in the active configuration; run the headless scenarios in
the headless build when they are not registered in the full build. Use focused
test targets as well as navigation results, since include-based associations are
not complete behavioral coverage. Keep retail assets and scene captures local.
If Skyrim scene evidence is used, follow the local JK's Skyrim + SMIM profile,
768×432 logical window, and native-DPI rendering preferences.

Record completed gates and remaining gaps in this document. Update
`docs/PARITY.md` only with verified implementation status; use Partial while
required behavior or evidence remains incomplete.

## Implementation evidence (2026-10-03)

Partial foundations implemented:

- `display_metrics.h` defines explicit pointer/logical/framebuffer conversions,
  safe extents, validated scale defaults, independent UI/text preferences, and
  semantic font defaults. It is CPU-only; platform adapters and renderer resource
  migration are still required. Existing pixel fields retain their meaning.
- Retained widgets have a recursive layout boundary. Stacks arrange before
  `UiContext` dispatches input, eliminating first-input dependence on drawing.
  Measure/arrange constraints, wrapping, and adaptive screen policies remain.
- Signals offer move-only scoped connections safe across endpoint destruction,
  live disconnection during dispatch, registration order, and queued nested
  emissions. Legacy persistent subscriptions remain supported. Screen generation
  filtering and typed widget payload migration remain.
- `odai_ui_tests` covers density 1/1.25/1.5/2 with differing backing ratios,
  independent text scaling, safe-origin round trips, minimized extents,
  first-input stack layout, nested emission, self/other disconnection, additions
  during dispatch, and observer/signal destruction.

Verification: UI and SWF font targets rebuilt; all 66 configured CTest tests passed,
including existing headless inventory and replay scenarios. These existing
scenarios have not yet been extended to retained-widget production dispatch.

Remaining gates: platform density policy/settings integration; complete constrained
layout and fixture matrix; stable focus/modal/capture/controller ownership;
complete slider and UTF-8/grapheme text editing; controller keyboard; accessible
rich-text links; typed generation-aware widget events; inventory/settings/reading
screen migration; deterministic framebuffer capture inspection; manual Xbox and
monitor/backend transitions; optimized cache/resource-churn evidence. UI-001 is
not Implemented and no visual or hardware acceptance is claimed.
