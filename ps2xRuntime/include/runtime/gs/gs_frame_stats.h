#pragma once

#include <cstdint>
#include <functional>

// Vsync intervals since start in which the guest drew into a buffer the CRT is
// showing. A game that composes each finished frame into a fixed display
// buffer (DQ8 does, and never flips DISPFB) touches it once per frame it
// shows, so the rate is its frame rate; a game that flips DISPFB never draws
// there, and is counted by watching DISPFB instead. A free function rather
// than a GS member: gs_frontend.h reaches the whole recompiled corpus through
// ps2_runtime.h, and a member would rebuild all of it.
uint64_t gsDisplayFrameCount();

// With a backend that prepares pictures on its own thread, several are on their
// way to the window at a time. True: the next of them can be shown at once, by
// GS::latchHostPresentationFrame(). For the window thread.
bool gsPresentationReady();
// Whether the backend is one of those: the call GS::latchHostPresentationFrame()
// wants run in order with the draws need not have run when it goes on.
bool gsPresentationsQueued();

// What became of the frames drawn, on their way to the window.
struct GSPictureStats
{
    uint64_t merged = 0u;     // drawn over by the next one before a vblank asked for them
    uint64_t refused = 0u;    // too many on their way already
    uint64_t shown = 0u;
    uint64_t delayNanos = 0u; // from the vblank to the window, of the shown ones
};
GSPictureStats gsPictureStats();

class GS;
// The guest's thread, at each vblank. `inOrder` calls what it is given once
// the draws so far went to the GS.
void gsVBlank(GS &gs, const std::function<void(const std::function<void()> &)> &inOrder);
