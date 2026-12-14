#pragma once

#include <cstdint>

// Vsync intervals since start in which the guest drew into a buffer the CRT is
// showing. A game that composes each finished frame into a fixed display
// buffer (DQ8 does, and never flips DISPFB) touches it once per frame it
// shows, so the rate is its frame rate; a game that flips DISPFB never draws
// there, and is counted by watching DISPFB instead. A free function rather
// than a GS member: gs_frontend.h reaches the whole recompiled corpus through
// ps2_runtime.h, and a member would rebuild all of it.
uint64_t gsDisplayFrameCount();
